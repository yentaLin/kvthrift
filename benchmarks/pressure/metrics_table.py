"""All report metrics (figures.METRICS) for every arm, as one Markdown table per setting.

    python -m benchmarks.pressure.metrics_table [OUT.md] [--settings relief_warm relief_budget2]
                                                [--latex ../final_report/tab_a1.tex]

--latex also writes the warm-start table (means only, Volatile counters left out) as LaTeX for the
final report's Table A1 (metrics as rows, arms as columns) (the report \\input's it).

Reads the newest results/reports/<UTC>_<setting>/csv/runs.csv of each setting (make it first with
scripts/figures.sh relief results/runs/<setting> --name <setting>).  Cell = mean over the arm's valid
runs, with the range when there is more than one run; "-" = not measured for that arm.
"""

import argparse
import glob
import os
import time

import numpy as np
import pandas as pd

from benchmarks.paths import REPORTS
from .figures import ARMS, METRICS

# left out: the OS disk-write counter was recorded only in later runs, so its means mix different seeds
SKIP = {"disk_written_mib"}


# which direction is better; metrics not listed (KV volumes, Volatile counters) are not ranked
LOWER = {"swap_during_mib", "swap_total_mib", "s_below_line", "recovery_s", "app_slow_touches", "victim_slow_returns",
         "ttft_p90_during_s", "ttft_p90_after_s", "tpot_median_ms", "return_ttft_max_s", "return_slowdown_max",
         "released_ttft_median_s", "released_ttft_max_s", "recomputed_tokens"}
HIGHER = {"goodput_during"}
# arms that never release KV, and metrics that only exist once KV has been released
NO_RELEASE = {"none", "vllm"}
AFTER_RELEASE = {"kv_released_mib", "kv_read_back_mib", "ssd_written_mib", "recomputed_tokens",
                 "released_ttft_median_s", "released_ttft_max_s", "released_turns", "released_from_purgeable",
                 "released_from_back", "released_from_recomputed"}


def fmt(v):
    m = v.abs().max()
    return (lambda x: f"{x:.0f}") if m >= 100 else (lambda x: f"{x:.2f}") if m < 10 else (lambda x: f"{x:.1f}")


def cell(v, k, bold=False):
    v = v.dropna().astype(float) * k
    if not len(v):
        return "-"
    if (v == 0).all():
        return "**0**" if bold else "0"
    f = fmt(v)
    t = f(v.mean()) if len(v) == 1 else f"{f(v.mean())} ({f(v.min())}-{f(v.max())})"
    return f"**{t}**" if bold else t


def best(runs, arms, col, k):
    """Arms whose mean is the best (ties by the shown rounding); arms whose every run was stopped are not
    ranked (their metrics cover only part of the window)."""
    if col not in LOWER | HIGHER or col not in runs:
        return set()
    ranked = [a for a in arms if runs.loc[runs.strategy == a, "survived"].astype(bool).any()
              and not (col in AFTER_RELEASE and a in NO_RELEASE)]
    means = {a: runs.loc[runs.strategy == a, col].dropna().astype(float).mean() * k for a in ranked}
    means = {a: m for a, m in means.items() if np.isfinite(m)}
    if len(means) < 2:
        return set()
    f = fmt(pd.Series(list(means.values())))
    target = (min if col in LOWER else max)(means.values())
    tied = {a for a, m in means.items() if f(m) == f(target)}
    return tied if len(tied) <= len(means) / 2 else set()   # most arms tied: no winner to mark


def table(runs: pd.DataFrame) -> str:
    arms = [a for a in ARMS if a in set(runs.strategy)]
    head = "| Metric | " + " | ".join(ARMS[a][0] for a in arms) + " |"
    lines = [head, "|" + "---|" * (len(arms) + 1)]
    seeds = ["seeds (stopped)"] + [
        f"{', '.join(map(str, sorted(runs[runs.strategy == a].seed)))} ({int((~runs[runs.strategy == a].survived.astype(bool)).sum())})"
        for a in arms]
    lines.append("| " + " | ".join(seeds) + " |")
    for group, ms in METRICS.items():
        lines.append(f"| **{group}** |" + " |" * len(arms))
        for col, title, k in ms:
            if col in SKIP:
                continue
            b = best(runs, arms, col, k)
            vals = [("n/a" if col in AFTER_RELEASE and a in NO_RELEASE else
                     cell(runs.loc[runs.strategy == a, col], k, a in b)) if col in runs else "-" for a in arms]
            lines.append(f"| {title} | " + " | ".join(vals) + " |")
    return "\n".join(lines)


# column order and two-line headers for the LaTeX table (our method first)
TEX_ARMS = [("kvthrift", "\\textbf{KVThrift}"), ("lruvalue", "Value\\\\Admission"), ("valueorder", "Value\\\\Order"),
            ("storeall", "Store\\\\All"), ("dropall", "Drop\\\\All"), ("mzcache", "mzCache$^*$\\\\Trigger"),
            ("fixedcap", "Fixed\\\\KV Cap"),
            ("vllm", "vLLM-\\\\Metal"), ("none", "No\\\\Release")]


# decimal places per row (Table A1), matching how the paper quotes each metric
TEX_DECIMALS = {"swap_during_mib": 0, "swap_total_mib": 0, "s_below_line": 1, "recovery_s": 1, "app_slow_touches": 0,
                "goodput_during": 1, "tpot_median_ms": 1, "recomputed_tokens": 1}

# row labels in the paper's terms (Table A1)
TEX_TITLES = {"swap_during_mib": "Swap, app open (MiB)", "swap_total_mib": "Swap, whole run (MiB)",
              "s_below_line": "Time below the reserve (s)", "recovery_s": "Recovery after the app closes (s)",
              "app_slow_touches": "App slow touches", "victim_slow_returns": "Idle program slow returns",
              "return_ttft_max_s": "Return TTFT, slower of 2 (s)", "return_slowdown_max": "Return / first build (x)",
              "ssd_written_mib": "KV written (GiB)"}


def tex_cell(v, k, bold, f):
    v = v.dropna().astype(float) * k
    if not len(v):
        return "--"
    t = "0" if (v == 0).all() else f(v.mean())
    return f"\\textbf{{{t}}}" if bold else t


def latex(runs: pd.DataFrame, src: str) -> str:
    arms = [(a, h) for a, h in TEX_ARMS if a in set(runs.strategy)]
    ids = [a for a, _ in arms]
    out = ["% generated by benchmarks/pressure/metrics_table.py --latex from " + src + "; do not edit by hand",
           "\\begin{table}[H]",
           "\\caption{All report metrics, warm start: mean over the valid seeds of each arm. \\textbf{Bold}: best "
           "among arms with at least one run not stopped (lower is better, except goodput); no bold where most arms tie. "
           "n/a: the arm never releases KV. Stopped runs cover only part of the window. Fixed KV Cap releases "
           "whenever the KV exceeds 2\\,GiB, whatever the free memory. Reserve: $F+R+N$ (Section~\\ref{sec:design}). Recovery: seconds "
           "after the app closes until the median TTFT of 5 chat turns is within 1.2$\\times$ of its value before the app. "
           "App slow touches: page touches by the other app that took over 1\\,ms. Idle program slow returns: times a "
           "small idle test program came back to its 64\\,MiB and its p99 page touch took over 1\\,ms. Return / first "
           "build: return TTFT divided by the TTFT when that conversation was first built (the slower of 2).}",
           "\\label{tab:a1}", "\\vskip 0.1in", "\\centering\\scriptsize", "\\setlength{\\tabcolsep}{3pt}",
           "\\resizebox{\\textwidth}{!}{%",
           "\\begin{tabular}{@{}l" + "r" * len(arms) + "@{}}", "\\toprule",
           "Metric & " + " & ".join(f"\\shortstack[r]{{{h}}}" for _, h in arms) + " \\\\", "\\midrule"]
    seeds = [f"{len(runs[runs.strategy == a])} ({int((~runs[runs.strategy == a].survived.astype(bool)).sum())})" for a in ids]
    out.append("Seeds (stopped) & " + " & ".join(seeds) + " \\\\")
    for group, ms in METRICS.items():
        if group == "volatile":
            continue
        out.append(f"\\midrule\\multicolumn{{{len(arms) + 1}}}{{@{{}}l}}{{\\emph{{{ {'kv': 'KV'}.get(group, group.capitalize())}}}}} \\\\")
        for col, title, k in ms:
            if col in SKIP:
                continue
            if col not in runs:
                continue
            b = best(runs, ids, col, k)
            f = (lambda d: (lambda x: f"{x:.{d}f}"))(TEX_DECIMALS.get(col, 2))   # one format per row, as in the paper
            vals = ["n/a" if col in AFTER_RELEASE and a in NO_RELEASE else tex_cell(runs.loc[runs.strategy == a, col], k, a in b, f)
                    for a in ids]
            out.append(TEX_TITLES.get(col, title).replace("%", "\\%") + " & " + " & ".join(vals) + " \\\\")
    out += ["\\bottomrule", "\\end{tabular}}", "\\end{table}", ""]
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", nargs="?", default="dev_notes/current_results.md")
    ap.add_argument("--settings", nargs="+", default=["relief_warm", "relief_budget2"])
    ap.add_argument("--latex", help="also write the relief_warm table as LaTeX (final report Table A1)")
    a = ap.parse_args()
    parts = [f"# Current results: all report metrics per arm\n\nUpdated {time.strftime('%Y-%m-%d %H:%M %Z')}. "
             "Mean over valid runs (range when more than one). \"stopped\" = hit the 2 GiB swap stop "
             "(still valid). **Bold** = best mean in that row (lower is better, except goodput); arms whose every "
             "run was stopped (vLLM-Metal, No Release) are not ranked, and KV volumes and Volatile counters are "
             "not ranked (more or less is not better by itself). Metric definitions: "
             "`benchmarks/pressure/figures.py` `METRICS`. \"0\" = exactly 0 in every run; \"n/a\" = the arm never "
             "releases KV, so the row does not apply; no bold when most arms tie. "
             "KV written = engine writes (`llm.csv` `written_mib`).\n"]
    for s in a.settings:
        reps = sorted(glob.glob(os.path.join(str(REPORTS), f"*_{s}", "csv", "runs.csv")))
        if not reps:
            continue
        runs = pd.read_csv(reps[-1])
        if a.latex and s == "relief_warm":
            open(a.latex, "w").write(latex(runs, os.path.relpath(os.path.dirname(os.path.dirname(reps[-1])))))
            print("written:", a.latex)
        parts.append(f"## {s}\n\nSource: `{os.path.relpath(os.path.dirname(os.path.dirname(reps[-1])))}`\n\n{table(runs)}\n")
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    open(a.out, "w").write("\n".join(parts))
    print("written:", a.out)


if __name__ == "__main__":
    main()
