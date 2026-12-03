"""Per-run report: writes report.md and figures/*.png inside an existing run directory.

    uv run python -m benchmarks.measurement.report results/<run_dir>

Reads runs_validated.csv, samples.csv, meta.json (and summary.json if present). Never
modifies those files. Figures:
  A  e2e_first_token_ms vs N by condition: valid + prep_ok rows only, every
     observation, median, n used/total; missing data marked, never zero.
  B  aligned time series: process metrics (pid_footprint, pid_rss, per-row
     mlx_peak_bytes) and system metrics (compressor, swap used, swap-in/out rate,
     pressure) in separate panels; model load and measured windows shaded.
  C  valid / invalid / unknown row counts by N and mode; prep failures separately.
Forced runs are labelled EXPLORATORY everywhere. No cost-model fit, no crossover
extrapolation; speedups only where both conditions have usable rows.
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import LogLocator, MaxNLocator, ScalarFormatter  # noqa: E402
import pandas as pd  # noqa: E402

MODE_ORDER = ["recompute", "recompute_postpurge", "warm", "cold", "warm_idle",
              "restore_natural"]
# Reference categorical palette, fixed slot order (dataviz skill), plus distinct markers
# so identity never relies on color alone.
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
MARKERS = ["o", "s", "^", "D", "v"]
STATUS = {"valid": "#0ca30c", "invalid": "#d03b3b", "unknown": "#fab219",
          "prep_failed": "#ec835a"}
INK, INK2, GRID, AXIS, SURFACE = "#0b0b0b", "#52514e", "#e1e0d9", "#c3c2b7", "#fcfcfb"
REQUIRED = ["n", "mode", "e2e_first_token_ms", "kv_ready_ms", "validity", "prep_ok",
            "run_class", "t0_ns", "t_end_ns"]
GIB = 2**30

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2,
    "ytick.color": INK2, "text.color": INK, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold",
    "legend.frameon": False,
})


# --- loading ---------------------------------------------------------------------

def load(run: Path):
    meta = json.loads((run / "meta.json").read_text())
    summary = json.loads((run / "summary.json").read_text()) if (run / "summary.json").exists() else {}
    rows = pd.read_csv(run / "runs_validated.csv")
    missing = [c for c in REQUIRED if c not in rows.columns]
    if missing:
        sys.exit(f"{run.name}: runs_validated.csv lacks {missing}; this schema predates the "
                 "first-token timing (commit 7422d3f) and is not supported by this report.")
    if "condition" not in rows.columns:
        rows["condition"] = rows["mode"]
    rows["usable"] = rows["validity"].eq("valid") & rows["prep_ok"].astype(bool)
    samples = pd.read_csv(run / "samples.csv") if (run / "samples.csv").exists() else None
    return meta, summary, rows, samples


def modes_in(rows) -> list[str]:
    present = list(dict.fromkeys(rows["mode"]))
    return [m for m in MODE_ORDER if m in present] + [m for m in present if m not in MODE_ORDER]


def style_for(mode: str, modes: list[str]):
    i = modes.index(mode)
    return SERIES[i % len(SERIES)], MARKERS[i % len(MARKERS)]


def exploratory(meta) -> bool:
    return meta.get("run_class", "formal") != "formal"


def banner(fig, meta):
    if exploratory(meta):
        fig.text(0.5, 0.995, f"EXPLORATORY — run_class={meta.get('run_class')} (preflight failed, "
                 "forced). Not for conclusions.", ha="center", va="top", fontsize=10,
                 fontweight="bold", color=STATUS["invalid"])


def unavailable(meta, rows, samples) -> list[str]:
    out = []
    cols = set(samples.columns) if samples is not None else set()
    if samples is None:
        out.append("samples.csv (all time-series metrics)")
    for c, why in [("pid_footprint", "process phys_footprint (incl. MLX/Metal buffers)"),
                   ("pid_diskio_read", "process disk bytes read"),
                   ("pid_pageins", "process pageins")]:
        if samples is not None and (c not in cols or (samples[c] < 0).all()):
            out.append(f"`{c}`: {why}")
    if "model_load_window_ns" not in meta:
        out.append("model load window (sampler started after the model load)")
    out.append("MLX memory time series: only per-row `mlx_peak_bytes` (MLX allocator peak "
               "within each row) is recorded")
    for c in ("load_majflt", "decode1_majflt"):
        if c not in rows.columns:
            out.append(f"`{c}` (process fault counters)")
    return out


# --- figures -------------------------------------------------------------------

def fig_latency(rows, meta, path):
    modes = modes_in(rows)
    ns = sorted(rows["n"].unique())
    fig, ax = plt.subplots(figsize=(8, 4.8))
    width = 0.8 / len(modes)
    for j, mode in enumerate(modes):
        color, marker = style_for(mode, modes)
        cond = rows.loc[rows["mode"] == mode, "condition"].iloc[0]
        for i, n in enumerate(ns):
            x = i - 0.4 + width * (j + 0.5)
            sub = rows[(rows["n"] == n) & (rows["mode"] == mode)]
            ok = sub[sub["usable"]]["e2e_first_token_ms"]
            if len(ok):
                jitter = [(k - (len(ok) - 1) / 2) * width * 0.12 for k in range(len(ok))]
                ax.scatter([x + d for d in jitter], ok, s=36, marker=marker, color=color,
                           edgecolor=SURFACE, linewidth=1.5, zorder=3)
                ax.hlines(ok.median(), x - width * 0.4, x + width * 0.4, color=INK, lw=2, zorder=4)
                ax.annotate(f"n={len(ok)}/{len(sub)}", (x, ok.max()), textcoords="offset points",
                            xytext=(0, 7), ha="center", fontsize=7, color=INK2)
            else:
                ax.scatter([x], [0.03], marker="x", s=40, color=color, zorder=3,
                           transform=ax.get_xaxis_transform(), clip_on=False)
                ax.text(x, 0.07, f"no valid\ndata\n0/{len(sub)}", ha="center", va="bottom",
                        fontsize=7, color=INK2, transform=ax.get_xaxis_transform())
        ax.scatter([], [], marker=marker, color=color, s=36, label=cond)
    if rows["usable"].any():  # log scale needs at least one positive point
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1, 1.5, 2, 3, 4, 5, 6, 7, 8)))
        ax.yaxis.set_major_formatter(ScalarFormatter())
        ax.yaxis.set_minor_locator(LogLocator(base=10, subs=()))
    ax.set_xticks(range(len(ns)), [f"N={n}" for n in ns])
    ax.set_xlim(-0.6, len(ns) - 0.4)
    ax.set_ylabel("e2e_first_token_ms (log scale)")
    ax.set_xlabel("prefix length N (tokens)")
    ax.set_title(f"A. End-to-end first-token latency — {meta.get('model', '?')}", loc="left")
    handles, labels = ax.get_legend_handles_labels()
    keep = {l: h for h, l in zip(handles, labels)}
    keep["median"] = plt.Line2D([], [], color=INK, lw=2)
    ax.legend(keep.values(), keep.keys(), loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=8)
    fig.text(0.01, 0.01, "Points: rows with validity == valid and prep_ok. Black bar: median of "
             "those rows. 'no valid data' = no usable row (not zero).", fontsize=7, color=INK2)
    banner(fig, meta)
    fig.tight_layout(rect=(0, 0.03, 1, 0.96))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_timeseries(rows, samples, meta, path):
    page = meta.get("page_size", 16384)
    t00 = samples["t_ns"].min()
    t = (samples["t_ns"] - t00) / 1e9
    fig, axes = plt.subplots(4, 1, figsize=(10, 9), sharex=True,
                             gridspec_kw={"height_ratios": [1.2, 1, 1, 0.6]})
    ax_p, ax_m, ax_s, ax_pr = axes

    # PROCESS panel
    if "pid_footprint" in samples and (samples["pid_footprint"] >= 0).any():
        ax_p.plot(t, samples["pid_footprint"] / GIB, color=SERIES[0], lw=2, label="pid_footprint")
    else:
        ax_p.text(0.01, 0.55, "pid_footprint: unavailable (not recorded in this run)",
                  transform=ax_p.transAxes, fontsize=8, color=STATUS["invalid"], va="top")
    ax_p.plot(t, samples["pid_rss"] / GIB, color=SERIES[1], lw=1.5, ls="--",
              label="pid_rss (excludes MLX/Metal buffers)")
    if "mlx_peak_bytes" in rows:
        ax_p.scatter((rows["t_end_ns"] - t00) / 1e9, rows["mlx_peak_bytes"] / GIB, s=24,
                     marker="D", color=SERIES[2], edgecolor=SURFACE, zorder=3,
                     label="mlx_peak_bytes per row (MLX allocator)")
    ax_p.set_ylabel("GiB")
    ax_p.set_title("PROCESS — this benchmark only", loc="left")

    # SYSTEM memory
    ax_m.plot(t, samples["compressor_pages"] * page / GIB, color=SERIES[0], lw=2,
              label="compressor occupied (compressor_pages)")
    ax_m.plot(t, samples["swap_used"] / GIB, color=SERIES[1], lw=2, label="swap_used")
    ax_m.set_ylabel("GiB")
    ax_m.set_title("SYSTEM — all processes (separate series, not summed)", loc="left")

    # SYSTEM swap activity
    dt = (samples["t_ns"].diff() / 1e9).where(lambda s: s > 0)
    ax_s.plot(t, samples["swapins"].diff() / dt, color=SERIES[0], lw=1.5, label="swap-ins")
    ax_s.plot(t, samples["swapouts"].diff() / dt, color=SERIES[1], lw=1.5, label="swap-outs")
    ax_s.set_ylabel("pages / s")
    ax_s.set_title("SYSTEM — swap activity", loc="left")

    # SYSTEM pressure
    ax_pr.step(t, samples["pressure_level"], where="post", color=INK, lw=1.5)
    ax_pr.set_yticks([1, 2, 4], ["1 normal", "2 warning", "4 critical"])
    ax_pr.set_ylim(0.5, 4.5)
    ax_pr.set_title("SYSTEM — kern.memorystatus_vm_pressure_level", loc="left")
    ax_pr.set_xlabel("seconds since first sample")

    # shading: model load and measured windows
    load_win = meta.get("model_load_window_ns")
    for ax in axes:
        if load_win:
            ax.axvspan((load_win[0] - t00) / 1e9, (load_win[1] - t00) / 1e9,
                       color=INK2, alpha=0.15, lw=0)
        for _, r in rows.iterrows():
            ax.axvspan((r["t0_ns"] - t00) / 1e9, (r["t_end_ns"] - t00) / 1e9,
                       color=STATUS.get(r["validity"], INK2), alpha=0.18, lw=0)
    if not load_win:
        ax_p.text(0.01, 0.42, "model load: not sampled (sampler started after load)",
                  transform=ax_p.transAxes, fontsize=8, color=INK2, va="top")
    shade = [mpatches.Patch(color=STATUS[k], alpha=0.35, label=f"measured window: {k}")
             for k in ("valid", "invalid", "unknown")]
    if load_win:
        shade.insert(0, mpatches.Patch(color=INK2, alpha=0.3, label="model load"))
    for ax in (ax_p, ax_m, ax_s):
        ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=7)
    ax_pr.legend(handles=shade, loc="upper left", bbox_to_anchor=(1.01, 1.6), fontsize=7)
    fig.suptitle(f"B. Memory time series — {meta.get('model', '?')}", x=0.01, ha="left",
                 y=0.975, fontsize=11, fontweight="bold")
    banner(fig, meta)
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_validity(rows, meta, path):
    modes = modes_in(rows)
    groups = [(n, m) for n in sorted(rows["n"].unique()) for m in modes]
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(10, 5.5), sharex=True,
                                  gridspec_kw={"height_ratios": [2.2, 1]})
    w = 0.26
    for k, status in enumerate(("valid", "invalid", "unknown")):
        vals = [((rows["n"] == n) & (rows["mode"] == m) & (rows["validity"] == status)).sum()
                for n, m in groups]
        xs = [i + (k - 1) * w for i in range(len(groups))]
        ax.bar(xs, vals, width=w - 0.03, color=STATUS[status], label=status)
        for x, v in zip(xs, vals):
            ax.text(x, v + 0.05, str(v), ha="center", va="bottom", fontsize=7, color=INK2)
    ax.set_ylabel("rows")
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_title("C. Row validity by N and mode (validity only; prep separate below)", loc="left")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=8)
    prep = [((rows["n"] == n) & (rows["mode"] == m) & ~rows["prep_ok"].astype(bool)).sum()
            for n, m in groups]
    ax2.bar(range(len(groups)), prep, width=0.5, color=STATUS["prep_failed"],
            label="prep_ok == False")
    for x, v in enumerate(prep):
        ax2.text(x, v + 0.05, str(v), ha="center", va="bottom", fontsize=7, color=INK2)
    ax2.set_ylim(0, max(max(prep), 1) * 1.4)
    ax2.set_ylabel("rows")
    ax2.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax2.set_title("Preparation failures (prep_ok == False)", loc="left")
    ax2.legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=8)
    ax2.set_xticks(range(len(groups)), [f"N={n}\n{m}" for n, m in groups], fontsize=7)
    banner(fig, meta)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path, dpi=150)
    plt.close(fig)


# --- report.md -------------------------------------------------------------------

def md_table(header, body) -> list[str]:
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header),
            *["| " + " | ".join(str(c) for c in r) + " |" for r in body]]


def _f(x, d=2):
    return "–" if x is None or pd.isna(x) else f"{x:.{d}f}"


def write_report(run, meta, summary, rows, samples, figs):
    ex = exploratory(meta)
    snap = Path(meta.get("snapshot", "")).name
    ref = meta.get("reference", {})
    kv_dtype = sorted({v.get("kv_dtype") for v in ref.values()}) if ref else ["unavailable"]
    pre = meta.get("preflight", {})
    failed = [k for k, v in pre.get("checks", {}).items() if v["status"] == "FAIL"]
    cfg = meta.get("config", {})
    L = [f"# Run report — {run.name}", ""]
    if ex:
        L += [f"> **EXPLORATORY — run_class={meta.get('run_class')}.** Preflight failed "
              f"({', '.join(failed) or 'see meta.json'}) and the run was forced. Every number "
              "and figure here is exploratory and excluded from scientific conclusions.", ""]
    L += ["Generated by `analysis/report.py` from runs_validated.csv, samples.csv and meta.json. "
          "Source files are not modified. No cost-model fit and no crossover extrapolation.", "",
          "## Run metadata", ""]
    env = {k: v for k, v in meta.get("env", {}).items() if v} if "env" in meta else "unavailable"
    L += md_table(["field", "value"], [
        ["model", meta.get("model", "unavailable")],
        ["model revision (snapshot)", snap or "unavailable"],
        ["weight format", f"{cfg.get('quantization')} (torch_dtype {cfg.get('torch_dtype')})"],
        ["KV dtype (reference pass)", ", ".join(map(str, kv_dtype))],
        ["KV bytes/token (config)", meta.get("kv_bytes_per_token_expected", "unavailable")],
        ["mlx / mlx_lm", f"{meta.get('mlx')} / {meta.get('mlx_lm')}"],
        ["python / macOS", f"{(str(meta.get('python') or 'unavailable').split() or ['?'])[0]} / "
                           f"{meta.get('macos', 'unavailable')}"],
        ["device", meta.get("device_info", {}).get("device_name", "unavailable")],
        ["git", f"{meta.get('git_sha', '')[:8]} (dirty={meta.get('git_dirty')})"],
        ["env (allowlist, set only)", env],
        ["run_class / preflight failures", f"{meta.get('run_class')} / {failed or 'none'}"],
        ["reps / warmup / prefill_step", f"{meta.get('reps')} / {meta.get('warmup')} / "
                                         f"{meta.get('prefill_step')}"],
        ["mode order per rep", meta.get("modes_order_per_rep")
                               or f"{meta.get('mode_order')} (meta.mode_orders; row order_in_rep)"],
    ])
    L += ["", "## Unavailable metrics", "", *[f"- {u}" for u in unavailable(meta, rows, samples)]]

    modes = modes_in(rows)
    ns = sorted(rows["n"].unique())
    body, med = [], {}
    for n in ns:
        for m in modes:
            sub = rows[(rows["n"] == n) & (rows["mode"] == m)]
            ok = sub[sub["usable"]]
            e2e = ok["e2e_first_token_ms"]
            med[(n, m)] = e2e.median() if len(ok) else None
            g = lambda c: _f(ok[c].median()) if len(ok) and c in ok else "–"
            body.append([n, sub["condition"].iloc[0], f"{len(ok)}/{len(sub)}",
                         int((sub["validity"] != "valid").sum()),
                         int((~sub["prep_ok"].astype(bool)).sum()),
                         f"{_f(e2e.median())} [{_f(e2e.quantile(0.9))}]" if len(ok) else "no usable rows",
                         g("kv_ready_ms"), g("decode1_ms"), g("decode2_ms")])
    L += ["", "## Per-condition summary (rows with validity == valid and prep_ok)", "",
          "Median and p90 are over per-row values (linear interpolation); columns are not additive.", ""]
    L += md_table(["N", "condition", "used/total", "not valid", "prep failed",
                   "e2e_first_token_ms median [p90]", "kv_ready_ms median",
                   "decode1_ms median", "decode2_ms median"], body)

    sp = []
    for n in ns:
        for base in ("recompute",):
            for m in modes:
                if m in ("recompute", "recompute_postpurge") or base not in modes:
                    continue
                a, b = med.get((n, base)), med.get((n, m))
                if a is None or b is None:
                    lacking = [c for c, v in ((base, a), (m, b)) if v is None]
                    sp.append([n, f"{base} / {m}", f"n/a — no usable rows for {', '.join(lacking)}"])
                else:
                    sp.append([n, f"{base} / {m}", f"{a / b:.1f}x" + (" (exploratory)" if ex else "")])
    if sp:
        L += ["", "## Ratio of e2e_first_token_ms medians", "",
              "Computed only when both conditions have usable rows.", ""]
        L += md_table(["N", "ratio", "value"], sp)

    reasons = {}
    for s in rows["invalid_reasons"].dropna():
        for r in filter(None, str(s).split(";")):
            reasons[r.split("=")[0]] = reasons.get(r.split("=")[0], 0) + 1
    vc = rows["validity"].value_counts().to_dict()
    L += ["", "## Validity", "",
          f"valid {vc.get('valid', 0)}, invalid {vc.get('invalid', 0)}, unknown "
          f"{vc.get('unknown', 0)}; prep_ok == False {int((~rows['prep_ok'].astype(bool)).sum())}. "
          f"Reason counts: {reasons or 'none'}.", "",
          "Swap-in counters are system-wide. A longer measured window is exposed to more "
          "background activity, so validity rates are not comparable across modes with "
          "different window lengths and say nothing about speed.", ""]
    from benchmarks.measurement.writes import accounting, md_lines
    L += ["## SSD writes over the sampled span", "",
          "Device writes are system-wide (every process, swap included); this process = the "
          "bench's own disk writes; other = device − this process − swapout (see "
          "analysis/writes.py). Runs sampled before the disk columns were added have swapout only.", "",
          *md_lines(accounting(samples)), ""]
    L += ["## Figures", ""] + [f"![{name}](figures/{name})" for name in figs]
    if (run / "costmodel.md").exists():
        L += ["", "## Cost model", "",
              "See [costmodel.md](costmodel.md) and costmodel.json (analysis/cost_model.py).", "",
              *[f"![{n}](figures/{n})" for n in ("D_costmodel_kv_ready.png", "E_costmodel_e2e.png",
                                                 "F_costmodel_residuals.png")
                if (run / "figures" / n).exists()]]

    raw_cols = [c for c in ["n", "rep", "mode", "e2e_first_token_ms", "kv_ready_ms",
                            "decode1_ms", "decode2_ms", "mlx_peak_bytes", "swapins_delta",
                            "swapouts_delta", "pressure_start", "pressure_end", "resident_before",
                            "purge_rc", "prep_ok", "validity", "invalid_reasons"] if c in rows]
    fmt = lambda v: "" if pd.isna(v) else (f"{v:.2f}" if isinstance(v, float) else v)
    L += ["", "## All rows (raw, including invalid)", ""]
    L += md_table(raw_cols, [[fmt(r[c]) for c in raw_cols] for _, r in rows.iterrows()])
    (run / "report.md").write_text("\n".join(L) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", type=Path)
    args = ap.parse_args(argv)
    run = args.run_dir.resolve()
    meta, summary, rows, samples = load(run)
    out = run / "figures"
    out.mkdir(exist_ok=True)
    figs = ["A_e2e_first_token.png", "B_memory_timeseries.png", "C_validity_counts.png"]
    fig_latency(rows, meta, out / figs[0])
    if samples is not None:
        fig_timeseries(rows, samples, meta, out / figs[1])
    else:
        figs.remove(figs[1])
    fig_validity(rows, meta, out / figs[-1])
    write_report(run, meta, summary, rows, samples, figs)
    print(f"wrote {run / 'report.md'} and {', '.join(figs)} in {out}")


if __name__ == "__main__":
    main()
