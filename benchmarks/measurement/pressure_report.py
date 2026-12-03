"""Cross-run analysis of controlled-pressure runs (bench/recompute_vs_restore_pressure).

    uv run python -m benchmarks.measurement.pressure_report results/<run_L0> results/<run_L1> ... [--out DIR]

Writes results/<timestamp>_pressure_analysis/ (or --out): combined_rows.csv (every
validated row of every input run, with level / hog_gib / wired_limit / run_class columns),
pressure.md, and figures:
  P1  median e2e_first_token_ms vs hog GiB, one panel per (wired limit, N), by mode;
      valid + prep_ok rows only; levels without usable rows are marked, never zero.
  P2  e2e_first_token_ms vs swap-ins in the timed region (system-wide), per mode.
  P3  resident_before vs hog GiB for warm and restore_natural.
Replicates: "Across runs" takes each run's median per
(wired, hog GiB, N, mode) and reports the number of runs and sessions (boots: meta
boot_time, else the run's date), their mean, min and max, and the spread (max - min) /
mean; the per-run recompute / restore ratio is aggregated the same way. A condition with
one run is marked "single run".
Process-level pageins (pid_pageins_delta) are tabulated next to system swap-ins so
"we were paged" can be told from "someone else swapped". Never modifies input runs.
Forced runs are labelled EXPLORATORY.
"""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from benchmarks.measurement.report import INK2, MARKERS, SERIES, STATUS, _f, md_table  # noqa: E402
from benchmarks.measurement.harness.preflight import REPO_ROOT  # noqa: E402

MODES = ["recompute", "warm", "cold", "restore_natural"]


def load_runs(paths: list[Path]) -> pd.DataFrame:
    frames = []
    for p in paths:
        meta = json.loads((p / "meta.json").read_text())
        if meta.get("run_kind") != "pressure":
            sys.exit(f"{p.name}: run_kind={meta.get('run_kind')!r}, not a pressure run")
        df = pd.read_csv(p / "runs_validated.csv")
        df["run"] = p.name
        df["wired_limit"] = meta.get("wired_limit", {}).get("policy")
        df["settled"] = meta.get("settle", {}).get("settled")
        df["model"] = meta.get("model")
        df["session"] = (f"boot {meta['boot_time']}" if meta.get("boot_time")
                         else f"date {p.name[:8]}")
        frames.append(df)
    rows = pd.concat(frames, ignore_index=True)
    rows["usable"] = rows["validity"].eq("valid") & rows["prep_ok"].astype(bool)
    return rows


def modes_in(rows) -> list[str]:
    present = set(rows["mode"])
    return [m for m in MODES if m in present]


def table(rows) -> list[str]:
    body = []
    keys = ["wired_limit", "hog_gib", "level_label", "n", "mode"]
    for k, g in rows.groupby(keys, sort=True):
        ok = g[g["usable"]]
        med = lambda c: _f(ok[c].median()) if len(ok) and ok[c].notna().any() else "–"
        body.append([*map(str, k), f"{len(ok)}/{len(g)}", med("e2e_first_token_ms"),
                     med("kv_ready_ms"), med("decode1_ms"), med("resident_before"),
                     med("swapins_delta"), med("pid_pageins_delta"),
                     str(g["pressure_max"].max())])
    return md_table(["wired", "hog GiB", "level", "N", "mode", "used/total", "e2e med ms",
                     "kv_ready med ms", "decode1 med ms", "resident_before med",
                     "swapins med (system)", "pageins med (process)", "pressure max"], body)


def replicates(rows) -> list[str]:
    ok = rows[rows["usable"]]
    per_run = (ok.groupby(["wired_limit", "hog_gib", "n", "mode", "run", "session"])
               ["e2e_first_token_ms"].median().reset_index())
    rec = per_run[per_run["mode"] == "recompute"].set_index(["run", "n"])["e2e_first_token_ms"]
    per_run["ratio"] = [rec.get((r.run, r.n)) / r.e2e_first_token_ms
                        if r.mode != "recompute" and (r.run, r.n) in rec.index else None
                        for r in per_run.itertuples()]
    body = []
    for key, g in per_run.groupby(["wired_limit", "hog_gib", "n", "mode"]):
        e, k = g["e2e_first_token_ms"], len(g)
        ratio = g["ratio"].dropna()
        body.append([*map(str, key), str(k), str(g["session"].nunique()),
                     _f(e.mean()), _f(e.min()), _f(e.max()),
                     f"{(e.max() - e.min()) / e.mean():.1%}" if k > 1 else "single run",
                     f"{ratio.mean():.1f} [{ratio.min():.1f}, {ratio.max():.1f}]" if len(ratio) else "–"])
    return md_table(["wired", "hog GiB", "N", "mode", "runs", "sessions", "mean of run medians ms",
                     "min", "max", "spread", "recompute / this: mean [min, max]"], body)


def ratios(rows) -> list[str]:
    body = []
    for (w, gib, n), g in rows[rows["usable"]].groupby(["wired_limit", "hog_gib", "n"]):
        med = g.groupby("mode")["e2e_first_token_ms"].median()
        if "recompute" not in med:
            continue
        body.append([str(w), str(gib), str(n)] + [
            _f(med["recompute"] / med[m]) if m in med else "–" for m in MODES[1:]])
    return md_table(["wired", "hog GiB", "N", *[f"recompute / {m}" for m in MODES[1:]]], body)


def fig_e2e_vs_load(rows, path, exploratory):
    wireds = sorted(rows["wired_limit"].dropna().unique())
    ns = sorted(rows["n"].unique())
    modes = modes_in(rows)
    fig, axes = plt.subplots(len(wireds), len(ns), figsize=(3.4 * len(ns), 3.0 * len(wireds)),
                             squeeze=False, sharex=True)
    for i, w in enumerate(wireds):
        for j, n in enumerate(ns):
            ax = axes[i][j]
            sub = rows[(rows["wired_limit"] == w) & (rows["n"] == n)]
            for k, m in enumerate(modes):
                g = sub[sub["mode"] == m]
                ok = g[g["usable"]]
                med = ok.groupby("hog_gib")["e2e_first_token_ms"].median()
                ax.plot(med.index, med.values, marker=MARKERS[k], color=SERIES[k], lw=1.4,
                        label=m)
                ax.scatter(ok["hog_gib"], ok["e2e_first_token_ms"], s=10, color=SERIES[k],
                           alpha=0.35, lw=0)
                missing = sorted(set(g["hog_gib"]) - set(med.index))
                ax.scatter(missing, [0.02] * len(missing), marker="x", color=SERIES[k],
                           transform=ax.get_xaxis_transform(), clip_on=False)
            if sub["usable"].any():
                ax.set_yscale("log")
            ax.set_title(f"wired {w}\nN={n}", loc="left", fontsize=9)
            if j == 0:
                ax.set_ylabel("e2e_first_token_ms")
            if i == len(wireds) - 1:
                ax.set_xlabel("hog GiB (controlled)")
    axes[0][-1].legend(loc="upper left", bbox_to_anchor=(1.02, 1), fontsize=8)
    fig.suptitle("P1. First-token latency vs memory load (valid rows; x = no usable row)"
                 + ("  — EXPLORATORY" if exploratory else ""), x=0.01, ha="left",
                 color=STATUS["invalid"] if exploratory else "black")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_e2e_vs_swapins(rows, path, exploratory):
    modes = modes_in(rows)
    fig, axes = plt.subplots(1, len(modes), figsize=(3.4 * len(modes), 3.2), squeeze=False)
    for k, m in enumerate(modes):
        ax = axes[0][k]
        ok = rows[rows["usable"] & (rows["mode"] == m)]
        for j, n in enumerate(sorted(ok["n"].unique())):
            g = ok[ok["n"] == n]
            ax.scatter(g["swapins_delta"].clip(lower=0) + 1, g["e2e_first_token_ms"], s=14,
                       marker=MARKERS[j % len(MARKERS)], color=SERIES[j % len(SERIES)],
                       label=f"N={n}", lw=0)
        if len(ok):
            ax.set_xscale("log")
            ax.set_yscale("log")
        ax.set_title(m, loc="left")
        ax.set_xlabel("system swap-ins in timed region + 1 (pages)")
        if k == 0:
            ax.set_ylabel("e2e_first_token_ms")
    axes[0][-1].legend(loc="upper left", bbox_to_anchor=(1.02, 1), fontsize=8)
    fig.suptitle("P2. Latency vs swap-ins (system-wide, not attributed)"
                 + ("  — EXPLORATORY" if exploratory else ""), x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_residency(rows, path, exploratory):
    fig, ax = plt.subplots(figsize=(6, 3.2))
    for k, m in enumerate(["warm", "restore_natural"]):
        g = rows[(rows["mode"] == m) & rows["resident_before"].notna()]
        for j, (key, gg) in enumerate(g.groupby(["wired_limit", "n"])):
            med = gg.groupby("hog_gib")["resident_before"].median()
            ax.plot(med.index, med.values, marker=MARKERS[j % len(MARKERS)],
                    color=SERIES[(2 * k + j) % len(SERIES)], ls="-" if k == 0 else "--",
                    lw=1.2, label=f"{m} wired={key[0]} N={key[1]}")
    ax.set_ylim(-0.05, 1.05)
    ax.set_xlabel("hog GiB (controlled)")
    ax.set_ylabel("resident_before (fraction)")
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1), fontsize=7)
    ax.set_title("P3. KV-file page-cache residency before restore (all rows)"
                 + ("  — EXPLORATORY" if exploratory else ""), loc="left")
    ax.text(0, -0.28, "warm: read just before; restore_natural: read, then held "
            "--natural-hold-s under load", transform=ax.transAxes, fontsize=7, color=INK2)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)
    rows = load_runs(args.runs)
    out = args.out or (REPO_ROOT / "results" / "measurement" /
                       f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_pressure_analysis")
    (out / "figures").mkdir(parents=True, exist_ok=True)
    rows.to_csv(out / "combined_rows.csv", index=False)
    exploratory = bool((rows["run_class"] != "formal").any())
    fig_e2e_vs_load(rows, out / "figures" / "P1_e2e_vs_load.png", exploratory)
    fig_e2e_vs_swapins(rows, out / "figures" / "P2_e2e_vs_swapins.png", exploratory)
    fig_residency(rows, out / "figures" / "P3_residency.png", exploratory)
    L = ["# Controlled-pressure analysis", ""]
    if exploratory:
        L += ["> **EXPLORATORY**: at least one input run is not formal. Not for conclusions.", ""]
    L += ["Inputs: " + ", ".join(f"`{p.name}`" for p in args.runs), "",
          f"Models: {', '.join(sorted(rows['model'].dropna().unique()))}. Unsettled runs: "
          f"{sorted(rows.loc[rows['settled'] != True, 'run'].unique()) or 'none'}", "",  # noqa: E712
          "Statistics over rows with validity == valid and prep_ok. Swap-ins and pressure are "
          "covariates in these runs; system counters are not attributed to a process.", "",
          "## Per condition", "", *table(rows), "",
          "## recompute / restore (median e2e)", "", *ratios(rows), "",
          "## Across runs (replicates)", "", *replicates(rows), "",
          "## Figures", "", "![P1](figures/P1_e2e_vs_load.png)", "",
          "![P2](figures/P2_e2e_vs_swapins.png)", "", "![P3](figures/P3_residency.png)", ""]
    (out / "pressure.md").write_text("\n".join(L))
    print(f"wrote {out}/pressure.md, combined_rows.csv and figures P1-P3")


if __name__ == "__main__":
    main()
