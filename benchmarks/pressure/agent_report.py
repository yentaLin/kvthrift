"""Agentic runs: how long until every request is served, and where the time went.

    python -m benchmarks.pressure.agent_report RUN_DIR [RUN_DIR ...]      one row of the figure per run

Per agent (one SWE-agent trajectory, a chain of dependent LLM steps), from agents_plan.csv (what the
workload planned) and llm.csv (what was served; failed requests do not count):
    complete       every planned step was served without error (a failed step ends the agent)
    completion_s   common arrival (all agents arrive together: the first request of the run) -> last
                   token of its last step; only for complete agents
    service_s      sum over steps of the engine time (request sent -> last token)
    tool_s         sum of the tool times the agent waited before its steps (from the plan, the same
                   in every run)
    queue_s        waiting for the engine, which serves one request at a time: before the first step
                   (request sent - arrival) and before each later step (request sent - tool returned)
    gen_mismatch   steps whose generated token count differs from the plan (fewer or more; should be 0)
    read_back_mib, recomputed_tokens, stall_s   restores and recomputes of its KV
completion_s = service_s + tool_s + queue_s (up to the turn-end cache clear).
Per run:
    all_steps_ok   every agent complete (every planned step served without error) and no safety stop
    gen_exact      every step generated exactly the planned number of tokens
    valid          the run's start state passed (meta valid; e.g. less than 1 GiB of swap in use)
    comparable     all three: only these runs are a fixed amount of work under fair conditions
    makespan_s / mean_completion_s   only for comparable runs (arrival -> last token of the last agent);
    raw_makespan_s is kept for every run whose agents all finished, as plumbing evidence
Figures use comparable runs only (excluded runs are listed in runs.csv with the reason).

Figure (gantt.pdf/png): one panel per run, one lane per agent; a bar per LLM step from request to
last token, coloured by what the step found (KV in memory / read back / partly recomputed / unknown
for vLLM-Metal); the gaps are tool time and queueing; shaded: the other app is open; a cross marks
an agent that did not finish.  makespan.pdf/png: makespan and mean completion per run.

Writes results/<UTC>_1b_agent_report/ (agents.csv, steps.csv, runs.csv, gantt, makespan, meta.json).
"""

import argparse
import json
import os
import time

import numpy as np
import pandas as pd

from .paper_figs import COL2, paper_style, save
from .timeline import NAMES, TURN_KIND, load

HERE = os.path.dirname(os.path.abspath(__file__))
from benchmarks.paths import RESULTS


def analyse(d):
    r = load(d)
    meta = r["meta"]
    name = NAMES.get(r["label"], r["label"])
    runname = os.path.basename(d.rstrip("/"))
    plan = pd.read_csv(os.path.join(d, "agents_plan.csv"))
    t = r["turns"].copy()                         # failed requests are already removed by load()
    t = t[t["role"] == "chat"].sort_values(["conv", "turn"])
    arrival = t["t"].min() if len(t) else 0.0
    steps, agents = [], []
    for conv, pl in plan.groupby("conv"):
        pl = pl.sort_values("step").reset_index(drop=True)
        g = t[t["conv"] == conv].sort_values("turn").reset_index(drop=True)
        planned = int(pl["planned_steps"].iloc[0])
        complete = len(g) == planned and list(g["turn"]) == list(range(planned))
        if len(g):
            ready = (g["t_done"] + g["think_s"].shift(-1).fillna(0)).shift(1)   # when the previous tool returned
            ready.iloc[0] = arrival
            g["queue_s"] = (g["t"] - ready).clip(lower=0)
            g["service_s"] = g["t_done"] - g["t"]
            want = pl.set_index("step")["gen_tokens"]
            g["mismatch"] = g["new_tokens"] != g["turn"].map(want)
        for _, x in g.iterrows():
            steps.append({"run": runname, "strategy": name, "seed": r["s"].get("seed"), "agent": x["conv_hash"],
                          "step": int(x["turn"]), "t_start": round(x["t"], 3), "t_done": round(x["t_done"], 3),
                          "service_s": round(x["service_s"], 3), "queue_s": round(x["queue_s"], 3),
                          "tool_before_s": round(x["think_s"], 3), "ttft_s": round(x["ttft_user"], 3), "kind": x["kind"],
                          "new_tokens": int(x["new_tokens"]), "planned_tokens": int(want.get(int(x["turn"]), -1)),
                          "read_back_mib": round(float(x.get("restore_read_mib", 0) or 0), 1),
                          "recomputed_tokens": int(x.get("recomputed_tokens", 0) or 0)})
        col = lambda k: float(g[k].fillna(0).sum()) if len(g) and k in g else 0.0   # noqa: E731
        agents.append({"run": runname, "strategy": name, "seed": r["s"].get("seed"), "agent": pl["agent"].iloc[0],
                       "planned_steps": planned, "steps_done": len(g), "complete": complete,
                       "last_done_s": round(g["t_done"].iloc[-1], 2) if len(g) else np.nan,
                       "completion_s": round(g["t_done"].iloc[-1] - arrival, 2) if complete else np.nan,
                       "service_s": round(col("service_s"), 2), "queue_s": round(col("queue_s"), 2),
                       "tool_s": round(col("think_s"), 2), "gen_mismatch": int(g["mismatch"].sum()) if len(g) else 0,
                       "read_back_mib": round(col("restore_read_mib"), 1),
                       "recomputed_tokens": int(col("recomputed_tokens")), "stall_s": round(col("stall_s"), 3)})
    ag = pd.DataFrame(agents)
    done = bool(len(ag)) and bool(ag["complete"].all()) and not meta.get("abort_reason")
    exact = bool(len(ag)) and int(ag["gen_mismatch"].sum()) == 0
    valid = bool(meta.get("valid", True))
    comparable = done and exact and valid
    why = [x for x, bad in ((f"safety stop: {meta.get('abort_reason')}", bool(meta.get("abort_reason"))),
                            (f"agents complete {int(ag['complete'].sum())}/{len(ag)}", not bool(ag["complete"].all()) if len(ag) else True),
                            (f"{int(ag['gen_mismatch'].sum())} steps with a generation length off plan", not exact),
                            ("invalid start: " + "; ".join(meta.get("invalid_reasons") or []), not valid)) if bad]
    raw = round(ag["last_done_s"].max() - arrival, 1) if done else np.nan
    sw = r["swap_at"](r["end"]) - r["swap_at"](0.0)
    run = {"run": runname, "strategy": name, "seed": r["s"].get("seed"),
           "comparable": comparable, "all_steps_ok": done, "gen_exact": exact, "valid": valid,
           "excluded_because": " | ".join(why), "agents_complete": f"{int(ag['complete'].sum())}/{len(ag)}",
           "makespan_s": raw if comparable else np.nan,
           "mean_completion_s": round(ag["completion_s"].mean(), 1) if comparable else np.nan,
           "raw_makespan_s": raw,
           "steps_served": int(ag["steps_done"].sum()), "steps_planned": int(ag["planned_steps"].sum()),
           "gen_mismatch": int(ag["gen_mismatch"].sum()), "queue_s_total": round(ag["queue_s"].sum(), 1),
           "read_back_mib": round(ag["read_back_mib"].sum(), 0), "recomputed_tokens": int(ag["recomputed_tokens"].sum()),
           "swap_written_mib": round(sw, 0),
           "ssd_written_mib": round(float(r["checks"]["written_mib"].fillna(0).sum()), 0)
           if len(r["checks"]) and "written_mib" in r["checks"] else 0.0}
    return r, pd.DataFrame(steps), ag, run


def gantt(plt, out, results):
    n = len(results)
    lanes_n = [max(1, st["agent"].nunique()) for _, st, _, _ in results]
    height = 0.5 + sum(0.28 * k + 0.35 for k in lanes_n)
    fig, axes = plt.subplots(n, 1, figsize=(COL2, height), sharex=True, squeeze=False,
                             gridspec_kw={"height_ratios": lanes_n})
    xmax = max(r["end"] for r, _, _, _ in results)
    for ax, (r, st, ag, run) in zip(axes[:, 0], results):
        if np.isfinite(r["t_open"]):
            ax.axvspan(r["t_open"], r["t_close"] if np.isfinite(r["t_close"]) else r["end"], color="#e9e6df", lw=0, zorder=0)
        lanes = list(dict.fromkeys(st["agent"]))
        for i, a in enumerate(lanes):
            s = st[st["agent"] == a]
            ax.plot([s["t_start"].min(), s["t_done"].max()], [i, i], color="0.75", lw=0.6, zorder=1)
            for kind, (_, c) in TURN_KIND.items():
                x = s[s["kind"] == kind]
                if len(x):
                    ax.barh([i] * len(x), x["t_done"] - x["t_start"], left=x["t_start"], height=0.6, color=c,
                            lw=0, zorder=2, label=kind)
            if not bool(ag.loc[ag["agent"] == a, "complete"].iloc[0]):
                ax.scatter(s["t_done"].max(), i, marker="x", s=14, color="#B03A2E", lw=1.0, zorder=3)
        ax.set_yticks(range(len(lanes)))
        ax.set_yticklabels([f"agent {i + 1}" for i in range(len(lanes))])
        ax.set_ylim(-0.6, len(lanes) - 0.4)
        ax.invert_yaxis()
        ax.set_title(f"{run['strategy']} (seed {run['seed']})" + ("" if run["comparable"] else " [EXCLUDED]"),
                     loc="left", pad=2)
        ax.grid(axis="y", visible=False)
        ax.set_xlim(0, xmax)
    axes[-1, 0].set_xlabel("Time (s)")
    h, l = [], []
    for ax in axes[:, 0]:
        for hh, ll in zip(*ax.get_legend_handles_labels()):
            if ll not in l:
                h.append(hh)
                l.append(ll)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.3 / height))
    fig.legend(h, l, loc="upper center", ncol=len(l), bbox_to_anchor=(0.5, 1.0))
    save(fig, out, "gantt")
    plt.close(fig)


def makespan_fig(plt, out, runs):
    df = pd.DataFrame(runs)
    df = df[df["comparable"]]
    if not len(df):
        return
    strat = list(dict.fromkeys(df["strategy"]))
    fig, ax = plt.subplots(figsize=(3.25, 1.9))
    for i, s in enumerate(strat):
        x = df[df["strategy"] == s]
        done = x
        if len(done):
            ax.bar(i, done["makespan_s"].mean(), width=0.6, color="#2a78d6", alpha=0.3, lw=0)
            ax.scatter([i] * len(done), done["makespan_s"], s=12, color="#2a78d6", zorder=3, label="makespan")
            ax.scatter([i + 0.15] * len(done), done["mean_completion_s"], s=12, marker="D", color="#eb6834", zorder=3,
                       label="mean completion")
    ax.set_xticks(range(len(strat)))
    ax.set_xticklabels(strat, rotation=25, ha="right")
    ax.set_ylabel("Time (s)")
    h, l = ax.get_legend_handles_labels()
    keep = dict(zip(l, h))
    ax.legend(keep.values(), keep.keys(), frameon=False, loc="upper left")
    fig.tight_layout()
    save(fig, out, "makespan")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out-root", default=os.path.join(RESULTS, "pressure"))
    ap.add_argument("--include-excluded", action="store_true",
                    help="draw the gantt for runs that are not comparable too (plumbing only; titles say so)")
    a = ap.parse_args()
    results = [analyse(d) for d in a.runs]
    out = os.path.join(a.out_root, time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + "_1b_agent_report")
    os.makedirs(out)
    pd.concat([s for _, s, _, _ in results]).to_csv(os.path.join(out, "steps.csv"), index=False)
    ag = pd.concat([g for _, _, g, _ in results])
    ag.to_csv(os.path.join(out, "agents.csv"), index=False)
    runs = [x for _, _, _, x in results]
    pd.DataFrame(runs).to_csv(os.path.join(out, "runs.csv"), index=False)
    plt = paper_style()
    shown = [x for x in results if x[3]["comparable"] or a.include_excluded]
    if shown:
        gantt(plt, out, shown)
    else:
        print("no comparable run: no gantt (use --include-excluded for plumbing runs)")
    makespan_fig(plt, out, runs)
    json.dump({"experiment": "1b_agent_report", "runs": [os.path.basename(d.rstrip("/")) for d in a.runs]},
              open(os.path.join(out, "meta.json"), "w"), indent=2)
    with pd.option_context("display.width", 220, "display.max_columns", 20):
        print(pd.DataFrame(runs).drop(columns=["run"]).to_string(index=False))
        print()
        print(ag.drop(columns=["run"]).to_string(index=False))
    print(f"written: {out}")


if __name__ == "__main__":
    main()
