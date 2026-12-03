"""Phase 1 cost model for one run directory.

    uv run python -m benchmarks.measurement.cost_model results/<run_dir>

Fits, per condition and per metric (kv_ready_ms, e2e_first_token_ms), on individual rows
with validity == valid and prep_ok only:
  recompute conditions   t(N) = a + b*N + c*N^2   (ms, ms/token, ms/token^2)
  restore conditions     t(N) = d + e*N           (ms, ms/token)
Ordinary least squares on all usable rows (not on medians). Writes costmodel.json,
costmodel.md and figures/D_*, E_*, F_* into the run directory, then regenerates
report.md (benchmarks.measurement.report), which links the cost-model section. Source files are not
modified.

Guards: a fit needs >= params + 2 distinct N; fits are flagged (never silently trusted)
when coefficients are nonphysical (negative per-token slope, curve decreasing or
non-positive inside the measured range), uncertain (|coef| < 2 SE), or poor (a per-N
median residual > 15 %); "reliable" also requires a formal run of a >= 7B model.
R^2 < 0.98 and a negative quadratic term are reported as notes (non-blocking). Crossover is
reported from observed medians at measured N; a fitted crossover is reported only as
interpolation inside the measured range, never extrapolated.

Chunked prefill (design R1): N > meta.prefill_step is a different regime (several
prefill chunks), so the main fits use N <= prefill_step only. Rows above it get their
own fit in costmodel.json "long_segment" when they have enough distinct N, otherwise
only their observed medians. raw_read modes (no decode) get a linear fit of raw_read_ms
in "raw_read" and take no part in the crossover. Partial-hit modes (partial<P>_<state>)
are neither recompute nor restore: no fit; "partial" lists their per-N medians of
e2e_first_token_ms, kv_ready_ms and partial_prefill_ms (hit ratio -> latency).
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from benchmarks.measurement import report as rep

METRICS = ["kv_ready_ms", "e2e_first_token_ms"]
RECOMPUTE = {"recompute", "recompute_postpurge", "recompute_last"}
FINAL_MODELS = ("Llama-3.1-8B", "Qwen2.5-7B")  # CLAUDE.md: cost model only from >= 7B
R2_MIN, REL_RESID_MAX = 0.98, 0.15


def _form(mode):
    return "quadratic" if mode in RECOMPUTE else "linear"


def fit(ns, ys, form):
    """OLS fit. Returns coefficients, SEs, diagnostics; None if too few distinct N."""
    ns, ys = np.asarray(ns, float), np.asarray(ys, float)
    deg = 2 if form == "quadratic" else 1
    distinct = np.unique(ns)
    if len(distinct) < deg + 2:
        return {"status": "insufficient_data",
                "reason": f"{len(distinct)} distinct N; need >= {deg + 2} for a {form} fit "
                          "with residual degrees of freedom"}
    X = np.vander(ns, deg + 1, increasing=True)
    coef, *_ = np.linalg.lstsq(X, ys, rcond=None)
    pred = X @ coef
    resid = ys - pred
    dof = len(ys) - (deg + 1)
    sigma2 = float(resid @ resid / dof) if dof > 0 else float("nan")
    cov = sigma2 * np.linalg.pinv(X.T @ X)
    se = np.sqrt(np.clip(np.diag(cov), 0, None))
    ss_tot = float(((ys - ys.mean()) ** 2).sum())
    r2 = 1 - float(resid @ resid) / ss_tot if ss_tot > 0 else float("nan")
    per_n = []
    for n in distinct:
        m = ns == n
        med = float(np.median(ys[m]))
        p = float(np.polyval(coef[::-1], n))
        per_n.append({"n": int(n), "count": int(m.sum()), "median_ms": med, "fit_ms": p,
                      "median_residual_ms": med - p,
                      "median_rel_residual": (med - p) / p if p else None})
    return {"status": "ok", "coef": coef.tolist(), "se": se.tolist(), "r2": r2,
            "mae_ms": float(np.abs(resid).mean()), "rmse_ms": float(np.sqrt((resid ** 2).mean())),
            "max_abs_residual_ms": float(np.abs(resid).max()), "n_points": int(len(ys)),
            "distinct_n": distinct.astype(int).tolist(), "residual_dof": int(dof),
            "per_n": per_n}


def flags_for(res, form, lo, hi):
    flags = []
    c = res["coef"]
    se = res["se"]
    grid = np.linspace(lo, hi, 200)
    curve = np.polyval(c[::-1], grid)
    if (curve <= 0).any():
        flags.append("nonphysical: predicted latency <= 0 inside measured range")
    if form == "linear":
        if c[1] < 0:
            flags.append("nonphysical: negative per-token slope e")
    else:
        slope = c[1] + 2 * c[2] * grid
        if (slope < 0).any():
            flags.append("nonphysical: curve decreases with N inside measured range")
        if c[2] < 0:
            flags.append("note: negative quadratic term c (sub-linear growth); do not extrapolate")
    names = ["a", "b", "c"] if form == "quadratic" else ["d", "e"]
    for name, v, s in zip(names, c, se):
        if s > 0 and abs(v) < 2 * s:
            flags.append(f"uncertain: {name} not distinguishable from 0 (|{name}| < 2 SE)")
    if res["r2"] < R2_MIN:
        flags.append(f"note: R^2 {res['r2']:.4f} < {R2_MIN} (expected when the slope is small "
                     "relative to row scatter; judge by per-N residuals)")
    worst = max(abs(p["median_rel_residual"] or 0) for p in res["per_n"])
    if worst > REL_RESID_MAX:
        flags.append(f"poor fit: worst per-N median residual {worst:.1%} > {REL_RESID_MAX:.0%}")
    return flags


def coef_table(res, form):
    names, units = ((["a", "b", "c"], ["ms", "ms/token", "ms/token^2"]) if form == "quadratic"
                    else (["d", "e"], ["ms", "ms/token"]))
    return {k: {"value": v, "se": s, "unit": u}
            for k, v, s, u in zip(names, res["coef"], res["se"], units)}


def observed_crossover(rows, metric, rec, res_mode, ns):
    """Sign of (recompute - restore) median at each measured N with usable rows on both."""
    pts = []
    for n in ns:
        a = rows[(rows.n == n) & (rows["mode"] == rec) & rows.usable][metric]
        b = rows[(rows.n == n) & (rows["mode"] == res_mode) & rows.usable][metric]
        if len(a) and len(b):
            pts.append({"n": int(n), "recompute_median_ms": float(a.median()),
                        "restore_median_ms": float(b.median()),
                        "restore_faster_all_obs": bool(b.max() < a.min()),
                        "recompute_faster_all_obs": bool(a.max() < b.min())})
    if not pts:
        return {"status": "no paired data", "points": []}
    faster = {p["restore_median_ms"] < p["recompute_median_ms"] for p in pts}
    verdict = ("restore faster at every measured N with data" if faster == {True} else
               "recompute faster at every measured N with data" if faster == {False} else
               "sign change between measured N: observed crossover")
    return {"status": verdict, "points": pts}


def fitted_crossover(fr, fs, lo, hi):
    """Roots of recompute(N) - restore(N) inside [lo, hi] only (interpolation)."""
    if fr.get("status") != "ok" or fs.get("status") != "ok":
        return {"status": "not available (missing fit)"}
    a, b, c = fr["coef"]
    d, e = fs["coef"]
    roots = np.roots([c, b - e, a - d]) if c != 0 else np.roots([b - e, a - d])
    inside = sorted(float(r.real) for r in roots if abs(r.imag) < 1e-9 and lo <= r.real <= hi)
    return {"status": "interpolated root(s) inside measured range" if inside else
            "no fitted crossover inside measured range (not extrapolated)",
            "roots_n": inside, "measured_range": [lo, hi]}


def plot_metric(rows, models, metric, meta, path):
    modes = rep.modes_in(rows)
    fig, ax = plt.subplots(figsize=(8, 5))
    for mode in modes:
        color, marker = rep.style_for(mode, modes)
        ok = rows[(rows["mode"] == mode) & rows.usable]
        cond = rows.loc[rows["mode"] == mode, "condition"].iloc[0]
        if ok.empty:
            continue
        ax.scatter(ok.n, ok[metric], s=18, marker=marker, color=color, alpha=0.55,
                   edgecolor="none", zorder=3)
        med = ok.groupby("n")[metric].median()
        ax.plot(med.index, med.values, marker=marker, color=color, lw=0, ms=8,
                markeredgecolor=rep.SURFACE, markeredgewidth=1.5, zorder=4, label=f"{cond} (median)")
        f = models[mode][metric]
        if f.get("status") == "ok":
            lo, hi = min(f["distinct_n"]), max(f["distinct_n"])
            g = np.geomspace(lo, hi, 200)
            ax.plot(g, np.polyval(f["coef"][::-1], g), color=color, lw=2, ls="--", zorder=2)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ns = sorted(rows.n.unique())
    ax.set_xticks(ns, [str(n) for n in ns])
    ax.set_xlabel("prefix length N (tokens, log2)")
    ax.set_ylabel(f"{metric} (log)")
    ax.set_title(f"{'D' if metric == 'kv_ready_ms' else 'E'}. {metric} vs N — "
                 f"{meta.get('model', '?')}", loc="left")
    handles, labels = ax.get_legend_handles_labels()
    handles.append(plt.Line2D([], [], color=rep.INK2, lw=2, ls="--"))
    labels.append("OLS fit (measured range only)")
    ax.legend(handles, labels, loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=8)
    fig.text(0.01, 0.01, "Small points: individual valid + prep_ok rows. Large: per-N median. "
             "Dashed: fit drawn only over measured N.", fontsize=7, color=rep.INK2)
    rep.banner(fig, meta)
    fig.tight_layout(rect=(0, 0.03, 1, 0.96))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_residuals(models, modes, meta, path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, metric in zip(axes, METRICS):
        for mode in modes:
            f = models[mode][metric]
            if f.get("status") != "ok":
                continue
            color, marker = rep.style_for(mode, modes)
            x = [p["n"] for p in f["per_n"]]
            y = [100 * p["median_rel_residual"] for p in f["per_n"]]
            ax.plot(x, y, marker=marker, color=color, lw=1.5, label=mode)
        ax.axhline(0, color=rep.AXIS, lw=1)
        for s in (-REL_RESID_MAX, REL_RESID_MAX):
            ax.axhline(100 * s, color=rep.STATUS["invalid"], lw=0.8, ls=":")
        ax.set_xscale("log", base=2)
        ns = sorted({p["n"] for m in modes for p in models[m][metric].get("per_n", [])})
        if ns:
            ax.set_xticks(ns, [str(n) for n in ns])
        ax.set_title(f"F. Median residual / fit — {metric}", loc="left")
        ax.set_xlabel("N")
    axes[0].set_ylabel("(median − fit) / fit, %")
    if axes[1].get_legend_handles_labels()[0]:
        axes[1].legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=8)
    else:
        for ax in axes:
            ax.text(0.5, 0.5, "no fit available (insufficient data)", ha="center",
                    transform=ax.transAxes, color=rep.INK2)
    rep.banner(fig, meta)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", type=Path)
    args = ap.parse_args()
    run = args.run_dir.resolve()
    meta, summary, rows, samples = rep.load(run)
    all_modes = rep.modes_in(rows)
    raw_modes = [m for m in all_modes if m.startswith("raw_")]
    partial_modes = [m for m in all_modes if m.startswith("partial")]
    modes = [m for m in all_modes if m not in raw_modes and m not in partial_modes]
    step = int(meta.get("prefill_step") or 2048)
    long_rows = rows[rows.n > step]
    rows = rows[rows.n <= step]
    ns = sorted(int(n) for n in rows.n.unique())
    exploratory = rep.exploratory(meta)
    debug_model = not any(k in meta.get("model", "") for k in FINAL_MODELS)

    models, counts = {}, {}
    for mode in modes:
        sub = rows[rows["mode"] == mode]
        ok = sub[sub.usable]
        counts[mode] = {int(n): {"used": int(((sub.n == n) & sub.usable).sum()),
                                 "total": int((sub.n == n).sum())} for n in ns}
        models[mode] = {}
        for metric in METRICS:
            form = _form(mode)
            res = fit(ok.n, ok[metric], form)
            if res["status"] == "ok":
                lo, hi = min(res["distinct_n"]), max(res["distinct_n"])
                res["form"] = form
                res["coefficients"] = coef_table(res, form)
                res["measured_range_n"] = [lo, hi]
                res["flags"] = flags_for(res, form, lo, hi)
                blocking = [f for f in res["flags"] if not f.startswith("note:")]
                res["reliable"] = not blocking and not exploratory and not debug_model
            models[mode][metric] = res

    cross = {}
    for metric in METRICS:
        for rec in [m for m in modes if m in RECOMPUTE]:
            for res_mode in [m for m in modes if m not in RECOMPUTE]:
                fr, fs = models[rec][metric], models[res_mode][metric]
                lo = max(min(fr.get("distinct_n", [0])), min(fs.get("distinct_n", [0])))
                hi = min(max(fr.get("distinct_n", [0])), max(fs.get("distinct_n", [0])))
                cross[f"{metric}:{rec}_vs_{res_mode}"] = {
                    "observed": observed_crossover(rows, metric, rec, res_mode, ns),
                    "fitted_interpolation": fitted_crossover(fr, fs, lo, hi)}

    long_segment = {}
    for mode in modes:
        ok = long_rows[(long_rows["mode"] == mode) & long_rows.usable]
        long_segment[mode] = {}
        for metric in METRICS:
            res = fit(ok.n, ok[metric], _form(mode)) if len(ok) else {"status": "no rows"}
            res["observed_medians_ms"] = {int(n): float(g.median())
                                          for n, g in ok.groupby("n")[metric]}
            long_segment[mode][metric] = res
    raw_read = {}
    for mode in raw_modes:
        sub = pd.concat([rows, long_rows])
        ok = sub[(sub["mode"] == mode) & sub.usable]
        res = fit(ok.n, ok["raw_read_ms"], "linear")
        res["observed_medians_ms"] = {int(n): float(g.median())
                                      for n, g in ok.groupby("n")["raw_read_ms"]}
        raw_read[mode] = res

    partial = {}
    for mode in partial_modes:
        sub = pd.concat([rows, long_rows])
        ok = sub[(sub["mode"] == mode) & sub.usable]
        partial[mode] = {int(n): {m: float(g[m].median()) for m in
                                  ("e2e_first_token_ms", "kv_ready_ms", "partial_prefill_ms")
                                  if m in g} | {"used": int(len(g)), "k": int(g["partial_k"].iloc[0])}
                         for n, g in ok.groupby("n")}

    conditions = {m: rows.loc[rows["mode"] == m, "condition"].iloc[0] for m in modes}
    write_ms = {int(n): v.get("write_ms_nocache_fullfsync")
                for n, v in meta.get("reference", {}).items()}
    out = {
        "run_dir": run.name, "model": meta.get("model"), "snapshot": meta.get("snapshot"),
        "kv_dtype": sorted({v.get("kv_dtype") for v in meta.get("reference", {}).values()}),
        "versions": {"mlx": meta.get("mlx"), "mlx_lm": meta.get("mlx_lm"),
                     "git_sha": meta.get("git_sha")},
        "run_class": meta.get("run_class"), "exploratory": exploratory,
        "debug_model": debug_model, "conditions": conditions,
        "fit_method": "OLS on individual rows with validity == valid and prep_ok",
        "thresholds": {"r2_min": R2_MIN, "per_n_median_rel_residual_max": REL_RESID_MAX},
        "sample_counts": counts, "excluded_rows": int((~rows.usable).sum()),
        "models": models, "crossover": cross,
        "prefill_step": step, "main_fit_range": f"N <= {step}",
        "long_segment": long_segment, "raw_read": raw_read, "partial": partial,
        "kv_write_ms_reference_pass": write_ms,
        "caveats": [
            "cold_after_global_purge: purge drops the whole unified buffer cache, not only "
            "the KV file; stricter than a cache where only the KV file is cold.",
            "KV write cost (reference pass, F_NOCACHE + F_FULLFSYNC) is excluded from the "
            "restore latencies; kv_write_ms_reference_pass is listed for information only.",
            "Prefill computes lm_head logits for all N positions (meta.logits_policy). The "
            "model describes this mlx_lm implementation; serving-engine validation pending.",
            "Restore at N not a multiple of KVCache.step pays a cache expansion copy in "
            "decode1 (in e2e_first_token_ms, not in kv_ready_ms); recompute pays its padding "
            "inside kv_ready_ms.",
        ],
    }
    (run / "costmodel.json").write_text(json.dumps(out, indent=2))

    # every non-raw row, long N included; fits are drawn over their own range only
    plot_rows = pd.concat([rows, long_rows])
    plot_rows = plot_rows[~plot_rows["mode"].isin(raw_modes + partial_modes)]
    figs = run / "figures"
    figs.mkdir(exist_ok=True)
    for metric, name in zip(METRICS, ("D_costmodel_kv_ready.png", "E_costmodel_e2e.png")):
        plot_metric(plot_rows, models, metric, meta, figs / name)
    plot_residuals(models, modes, meta, figs / "F_costmodel_residuals.png")
    write_md(run, out, modes, ns)
    rep.main([str(run)])
    print(f"wrote costmodel.json, costmodel.md and figures D/E/F in {run}")


def _f(x, d=4):
    return "–" if x is None else f"{x:.{d}g}"


def write_md(run, out, modes, ns):
    L = [f"# Phase 1 cost model — {run.name}", ""]
    if out["exploratory"]:
        L += ["> **EXPLORATORY run.** Fits below are not a cost model.", ""]
    if out["debug_model"]:
        L += ["> **DEBUG MODEL (< 7B).** Never report these fits as the cost model.", ""]
    L += [f"Model `{out['model']}`, snapshot `{Path(out['snapshot'] or '').name}`, KV dtype "
          f"{out['kv_dtype']}, mlx {out['versions']['mlx']}, mlx_lm {out['versions']['mlx_lm']}, "
          f"git {str(out['versions']['git_sha'])[:8]}.", "",
          f"Fit: {out['fit_method']}. Excluded rows (not valid or prep failed): "
          f"{out['excluded_rows']}. Measured N: {ns}.", "",
          "## Usable rows per N (used/total)", ""]
    L += rep.md_table(["condition"] + [str(n) for n in ns],
                      [[out["conditions"][m]] + [f"{out['sample_counts'][m][n]['used']}/"
                                                 f"{out['sample_counts'][m][n]['total']}" for n in ns]
                       for m in modes])
    L += ["", "## Fits", ""]
    body = []
    for m in modes:
        for metric in METRICS:
            f = out["models"][m][metric]
            if f["status"] != "ok":
                body.append([out["conditions"][m], metric, "–", "–", "–", "–", f["reason"]])
                continue
            co = ", ".join(f"{k}={_f(v['value'])}±{_f(v['se'], 2)} {v['unit']}"
                           for k, v in f["coefficients"].items())
            body.append([out["conditions"][m], metric, co, f"{f['r2']:.4f}", f"{f['mae_ms']:.3g}",
                         "yes" if f["reliable"] else "no",
                         "; ".join(f["flags"]) or ("exploratory run" if out["exploratory"] else "none")])
    L += rep.md_table(["condition", "metric", "coefficients (± SE)", "R²", "MAE ms",
                       "reliable", "flags"], body)
    L += ["", "## Restore vs recompute crossover", "",
          "Observed = per-N medians of usable rows. Fitted = roots of the two fits, reported "
          "only inside the measured range (interpolation, not evidence). No extrapolation.", ""]
    body = []
    for k, v in out["crossover"].items():
        fi = v["fitted_interpolation"]
        roots = fi.get("roots_n")
        body.append([k, v["observed"]["status"],
                     fi["status"] + (f": N≈{', '.join(f'{r:.0f}' for r in roots)}" if roots else "")])
    L += rep.md_table(["comparison", "observed", "fitted (interpolation only)"], body)
    L += ["", "## Caveats", "", *[f"- {c}" for c in out["caveats"]], "",
          "KV write time in the reference pass (excluded from return latency), ms: "
          f"{out['kv_write_ms_reference_pass']}", "",
          "![D](figures/D_costmodel_kv_ready.png)", "![E](figures/E_costmodel_e2e.png)",
          "![F](figures/F_costmodel_residuals.png)"]
    (run / "costmodel.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
