"""Agentic runs (real.md 7.22): how long until every request is served, and where the time went.

    python -m pressure_score.agent_report RUN_DIR [RUN_DIR ...]      one row of the figure per run

Per agent (one SWE-agent trajectory, a chain of dependent LLM steps):
    completion_s   first request sent -> last token of its last step
    service_s      sum over steps of the engine time (request sent -> last token)
    tool_s         sum of the tool times between steps (from the workload, the same in every run)
    queue_s        sum over steps of (request sent - tool returned): waiting for the engine, which serves
                   one request at a time
    read_back_mib, recomputed_tokens, stall_s   restores and recomputes of its KV
Per run: makespan (first request of any agent -> last token of the last agent), whether every agent
finished (meta agents_done; a safety stop ends a run early and its unfinished agents have no
completion time), swap written and SSD written.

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


def analyse(d):
    r = load(d)
    t = r["turns"].copy()
    t = t[t["role"] == "chat"].sort_values(["conv", "turn"])
    meta = r["meta"]
    name = NAMES.get(r["label"], r["label"])
    steps, agents = [], []
    for conv, g in t.groupby("conv"):
        g = g.sort_values("turn").reset_index(drop=True)
        ready = (g["t_done"] + g["think_s"].shift(-1).fillna(0)).shift(1)   # when the previous tool returned
        g["tool_s"] = g["think_s"]
        g["queue_s"] = (g["t"] - ready).clip(lower=0).fillna(0.0)
        g["service_s"] = g["t_done"] - g["t"]
        for _, x in g.iterrows():
            steps.append({"run": os.path.basename(d.rstrip("/")), "strategy": name, "seed": r["s"].get("seed"),
                          "agent": x["conv_hash"], "step": int(x["turn"]), "t_start": round(x["t"], 3),
                          "t_done": round(x["t_done"], 3), "service_s": round(x["service_s"], 3),
                          "queue_s": round(x["queue_s"], 3), "ttft_s": round(x["ttft_user"], 3), "kind": x["kind"],
                          "read_back_mib": round(float(x.get("restore_read_mib", 0) or 0), 1),
                          "recomputed_tokens": int(x.get("recomputed_tokens", 0) or 0)})
        agents.append({"run": os.path.basename(d.rstrip("/")), "strategy": name, "seed": r["s"].get("seed"),
                       "agent": g["conv_hash"].iloc[0], "steps_done": len(g),
                       "first_start_s": round(g["t"].iloc[0], 2), "last_done_s": round(g["t_done"].iloc[-1], 2),
                       "completion_s": round(g["t_done"].iloc[-1] - g["t"].iloc[0], 2),
                       "service_s": round(g["service_s"].sum(), 2), "queue_s": round(g["queue_s"].sum(), 2),
                       "tool_s": round(g["think_s"].iloc[:-1].sum(), 2),
                       "read_back_mib": round(float(g.get("restore_read_mib", pd.Series(0)).fillna(0).sum()), 1),
                       "recomputed_tokens": int(g.get("recomputed_tokens", pd.Series(0)).fillna(0).sum()),
                       "stall_s": round(float(g.get("stall_s", pd.Series(0)).fillna(0).sum()), 3)})
    ag = pd.DataFrame(agents)
    done = bool(meta.get("agents_done"))
    sw = r["swap_at"](r["end"]) - r["swap_at"](0.0)
    run = {"run": os.path.basename(d.rstrip("/")), "strategy": name, "seed": r["s"].get("seed"),
           "all_agents_done": done, "safety_stop": meta.get("abort_reason") or "",
           "makespan_s": round(ag["last_done_s"].max() - ag["first_start_s"].min(), 1) if done and len(ag) else np.nan,
           "mean_completion_s": round(ag["completion_s"].mean(), 1) if done and len(ag) else np.nan,
           "steps_served": int(ag["steps_done"].sum()) if len(ag) else 0,
           "queue_s_total": round(ag["queue_s"].sum(), 1) if len(ag) else 0.0,
           "read_back_mib": round(ag["read_back_mib"].sum(), 0) if len(ag) else 0.0,
           "recomputed_tokens": int(ag["recomputed_tokens"].sum()) if len(ag) else 0,
           "swap_written_mib": round(sw, 0),
           "ssd_written_mib": round(float(r["checks"]["written_mib"].fillna(0).sum()), 0)
           if len(r["checks"]) and "written_mib" in r["checks"] else 0.0}
    return r, pd.DataFrame(steps), ag, run


def gantt(plt, out, results):
    n = len(results)
    fig, axes = plt.subplots(n, 1, figsize=(COL2, 0.25 + 0.85 * n), sharex=True, squeeze=False)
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
            if not run["all_agents_done"]:
                ax.scatter(s["t_done"].max(), i, marker="x", s=14, color="#B03A2E", lw=1.0, zorder=3)
        ax.set_yticks(range(len(lanes)))
        ax.set_yticklabels([f"agent {i + 1}" for i in range(len(lanes))])
        ax.set_ylim(-0.6, len(lanes) - 0.4)
        ax.invert_yaxis()
        ax.set_title(f"{run['strategy']} (seed {run['seed']})", loc="left", pad=2)
        ax.grid(axis="y", visible=False)
        ax.set_xlim(0, xmax)
    axes[-1, 0].set_xlabel("Time (s)")
    h, l = [], []
    for ax in axes[:, 0]:
        for hh, ll in zip(*ax.get_legend_handles_labels()):
            if ll not in l:
                h.append(hh)
                l.append(ll)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.3 / (0.25 + 0.85 * n)))
    fig.legend(h, l, loc="upper center", ncol=len(l), bbox_to_anchor=(0.5, 1.0))
    save(fig, out, "gantt")
    plt.close(fig)


def makespan_fig(plt, out, runs):
    df = pd.DataFrame(runs)
    strat = list(dict.fromkeys(df["strategy"]))
    fig, ax = plt.subplots(figsize=(3.25, 1.9))
    for i, s in enumerate(strat):
        x = df[df["strategy"] == s]
        done = x[x["all_agents_done"]]
        if len(done):
            ax.bar(i, done["makespan_s"].mean(), width=0.6, color="#2a78d6", alpha=0.3, lw=0)
            ax.scatter([i] * len(done), done["makespan_s"], s=12, color="#2a78d6", zorder=3, label="makespan")
            ax.scatter([i + 0.15] * len(done), done["mean_completion_s"], s=12, marker="D", color="#eb6834", zorder=3,
                       label="mean completion")
        for _ in x[~x["all_agents_done"]].itertuples():
            ax.text(i, ax.get_ylim()[1] * 0.05 if ax.get_ylim()[1] > 1 else 5, "stopped", ha="center", fontsize=6,
                    color="#B03A2E", rotation=90)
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
    ap.add_argument("--out-root", default=os.path.join(HERE, "results"))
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
    gantt(plt, out, results)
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
