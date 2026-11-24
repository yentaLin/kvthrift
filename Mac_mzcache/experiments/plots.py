"""Figures from results/*.csv -> results/figs/*.png.   python -m experiments.plots"""

import csv
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .common import RESULTS

FIGS = os.path.join(RESULTS, "figs")
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]      # categorical slots, fixed order
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "font.family": "Helvetica Neue", "font.size": 10, "text.color": INK, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": GRID, "axes.linewidth": 1,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 1, "axes.axisbelow": True, "lines.linewidth": 2, "lines.markersize": 7,
    "lines.markeredgecolor": SURFACE, "lines.markeredgewidth": 2, "legend.frameon": False,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left", "figure.dpi": 160,
})


def read(name):
    path = os.path.join(RESULTS, name)
    if not os.path.exists(path):
        return []
    with open(path) as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k, v in r.items():
            try:
                r[k] = float(v)
            except (TypeError, ValueError):
                pass
    return rows


def save(fig, name, note=None):
    if note:
        import textwrap
        w = int(fig.get_figwidth() * 26)
        fig.text(0.01, -0.02, "\n".join(textwrap.wrap(note, w)), fontsize=7.5, color=INK2, ha="left", va="top")
    os.makedirs(FIGS, exist_ok=True)
    path = os.path.join(FIGS, name)
    fig.savefig(path, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    print("wrote", path)


def med(rows, key):
    return float(np.median([r[key] for r in rows]))


def fig1(tag="1b"):
    rows = read(f"exp1_restore_{tag}.csv")
    if not rows:
        return
    ns = sorted({int(r["n"]) for r in rows})
    sel = lambda m, n: [r for r in rows if r["mode"] == m and r["n"] == n]
    note = (f"{rows[0]['model'].split('/')[-1]}, 16 GB M1, {len(sel('stored', ns[0]))} repetitions, median with min-max. "
            f"At the start: memory pressure level {int(rows[0]['pressure_level'])}, {rows[0]['swap_used_mib'] / 1024:.1f} GB swap in use.")
    # (a) resume latency by state
    fig, ax = plt.subplots(figsize=(6.4, 3.9))
    for (m, label), c in zip((("dropped", "Dropped, recomputed"), ("stored", "On SSD, restored"), ("resident", "Resident")), (C[1], C[0], C[2])):
        y = [med(sel(m, n), "ttft_ms") for n in ns]
        lo = [min(r["ttft_ms"] for r in sel(m, n)) for n in ns]
        hi = [max(r["ttft_ms"] for r in sel(m, n)) for n in ns]
        ax.fill_between(ns, lo, hi, color=c, alpha=0.12, linewidth=0)
        ax.plot(ns, y, marker="o", color=c, label=label)
        ax.annotate(f"{y[-1]:,.0f} ms", (ns[-1], y[-1]), xytext=(8, 0), textcoords="offset points", va="center", color=INK, fontsize=9)
    ax.set_yscale("log")
    ax.set_xscale("log", base=2)
    ax.set_xticks(ns, [f"{n:,}" for n in ns])
    ax.set_xlim(ns[0] * 0.9, ns[-1] * 1.45)
    ax.set_xlabel("Tokens already in the conversation")
    ax.set_ylabel("Time to first token (ms, log scale)")
    ax.set_title("Returning to a conversation: restore from SSD vs recompute")
    ax.legend(loc="upper left")
    save(fig, f"fig1a_restore_vs_recompute_{tag}.png", note)
    # (b) overlap ablation, two panels with their own scales (small multiples, not a dual axis)
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.7))
    for ax, (ovl, noovl, title) in zip(axes, (("stored", "stored_noovl", "KV on SSD"),
                                              ("stored+weights", "stored+weights_noovl", "KV on SSD and all weight layers unloaded"))):
        x = np.arange(len(ns))
        a = [med(sel(ovl, n), "ttft_ms") for n in ns]
        b = [med(sel(noovl, n), "ttft_ms") for n in ns]
        ax.bar(x - 0.17, a, 0.3, color=C[0], label="Restore overlapped with prefill")
        ax.bar(x + 0.17, b, 0.3, color=C[1], label="Restore first, then prefill")
        for xi, (u, v) in enumerate(zip(a, b)):
            ax.annotate(f"{(u / v - 1) * 100:+.0f}%", (xi - 0.17, u), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8.5, color=INK)
        ax.set_xticks(x, [f"{n:,}" for n in ns])
        ax.grid(axis="x", visible=False)
        ax.set_xlabel("Tokens already in the conversation")
        ax.set_title(title, fontsize=10)
    axes[0].set_ylabel("Time to first token (ms)")
    axes[0].legend(loc="upper left", fontsize=8.5)
    fig.suptitle("Overlapping restoration with prefill", x=0.01, ha="left", fontweight="bold", fontsize=11)
    fig.tight_layout()
    save(fig, f"fig1b_overlap_{tag}.png", note)


POL = [("value", "KVThrift (value)"), ("value+cap", "KVThrift + recompute cap"), ("lru+write", "LRU + write everything"),
       ("discard", "Discard only"), ("oracle", "Oracle")]


def fig2():
    rows = read("exp2_policies.csv")
    if not rows:
        return
    pis = sorted({r["pi0"] for r in rows})
    seeds = len({r["seed"] for r in rows})
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.9))
    panels = (("written_mib", "SSD writes (MiB)"), ("ttft_mean_ms", "Mean time to first token of returning conversations (ms)"),
              ("ttft_max_ms", "Worst time to first token (ms)"))
    for ax, (key, title) in zip(axes, panels):
        for (p, label), c in zip(POL, C):
            ys = [[r[key] for r in rows if r["policy"] == p and r["pi0"] == pi and (key == "written_mib" or r["n_return"] > 0)] for pi in pis]
            xs = [pi for pi, y in zip(pis, ys) if y]
            ax.plot(xs, [np.mean(y) for y in ys if y], marker="o", color=c, label=label)
        ax.set_title(title, fontsize=9.5)
        ax.set_xticks(pis, [f"{int(p * 100)}%" for p in pis])
        ax.set_xlabel("Conversations that had already ended")
        ax.set_ylim(bottom=0)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper left", bbox_to_anchor=(0.005, 0.93), ncol=5, fontsize=9, handlelength=1.6, columnspacing=1.6)
    fig.suptitle("Same bytes released by every policy: what it costs in writes and in resume latency", x=0.01, ha="left", fontweight="bold", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    k = int(rows[0]["k"])
    save(fig, "fig2_policies.png", f"Llama-3.2-1B, {k} conversations x 768 tokens, 60% of KV released, gaps from held-out WildChat, mean of {seeds} seeds. "
         f"Survival model fitted on the other half of WildChat (34.9% last turns); it is not told the x-axis value.")


def fig3():
    rows, curve = read("exp3_calibration.csv"), read("exp3_survival_curve.csv")
    if not rows:
        return
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.8))
    ax = axes[0]
    ax.plot([r["x_s"] for r in curve], [r["S"] for r in curve], color=C[0])
    ax.set_xscale("log")
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Gap x between a reply and the next message (s)")
    ax.set_ylabel("S(x) = Pr(gap > x)")
    ax.set_title("Survival function of inter-turn gaps", fontsize=10)
    ax = axes[1]
    ages = sorted({r["age_s"] for r in rows})
    get = lambda m, k: [next(r[k] for r in rows if r["model"] == m and r["age_s"] == a) for a in ages]
    ax.plot(ages, get("fitted", "predicted"), color=C[0], label="Predicted, fitted on WildChat", zorder=2)
    ax.plot(ages, get("prior", "predicted"), color=C[1], label="Predicted, built-in prior", zorder=2)
    ax.plot(ages, get("fitted", "actual"), marker="o", markersize=8, linestyle="none", color=C[2],
            label="Observed on held-out conversations", zorder=3)
    ax.set_xscale("log")
    ax.set_ylim(0, None)
    ax.set_xlabel("Seconds the conversation has been idle")
    ax.set_ylabel("Pr(returns within 30 min)")
    ax.set_title("Return probability is calibrated once fitted", fontsize=10)
    ax.legend(fontsize=8.5)
    fig.tight_layout()
    save(fig, "fig3_survival_calibration.png", "WildChat shard 0: 29,929 conversations to fit, 29,928 held out. Gap = time between consecutive assistant timestamps.")


def fig4():
    rows, ret = read("exp4_price_timeline.csv"), read("exp4_price_return.csv")
    if not rows:
        return
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.9), sharey=True)
    for ax, (p, title) in zip(axes, (("budget", "Budget controller, KV only (midterm design)"), ("price", "Memory price, KV and weights (evolved)"))):
        r = [x for x in rows if x["policy"] == p]
        t = [x["t_s"] for x in r]
        w, k = np.array([x["weights_loaded_mib"] for x in r]), np.array([x["kv_resident_mib"] for x in r])
        hot = [x["t_s"] for x in r if x["score"] > 0.5]
        ax.axvspan(min(hot) - 5, max(hot) + 5, color="#f0efec", zorder=0)
        ax.text((min(hot) + max(hot)) / 2, (w + k).max() * 1.03, "memory pressure", ha="center", fontsize=8.5, color=INK2)
        ax.fill_between(t, 0, w, step="post", color=C[0], alpha=0.85, linewidth=0, label="Model weights")
        ax.fill_between(t, w, w + k, step="post", color=C[1], alpha=0.85, linewidth=0, label="KV cache")
        ax.step(t, w, where="post", color=SURFACE, linewidth=2)
        rr = [x for x in ret if x["policy"] == p]
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Seconds")
        ax.text(0.98, 0.5, "TTFT when they return\n" + "\n".join(f"idle {lab}: {x['ttft_ms']:,.0f} ms" for lab, x in zip(("10 s", "2 min", "20 min", "2 h"), rr)),
                transform=ax.transAxes, ha="right", va="center", fontsize=8.5, color=INK,
                bbox=dict(facecolor=SURFACE, edgecolor=GRID, boxstyle="round,pad=0.5"))
        ax.set_ylim(0, (w + k).max() * 1.12)
    axes[0].set_ylabel("Resident memory (MiB)")
    axes[0].legend(loc="lower left", fontsize=8.5)
    fig.suptitle("What is released as pressure persists", x=0.01, ha="left", fontweight="bold", fontsize=11)
    fig.tight_layout()
    save(fig, "fig4_price_timeline.png", "Llama-3.2-1B, 4 conversations x 1,024 tokens. The pressure score is scripted (0.8 for 140 s), not measured. One run.")


def fig5():
    rows = read("exp5_probation.csv")
    if not rows:
        return
    pols = [("lru+write", "LRU + write everything"), ("value", "KVThrift (value)"), ("value+probation", "KVThrift + probation")]
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.7))
    x = np.arange(len(pols))
    m = lambda p, k: float(np.mean([r[k] for r in rows if r["policy"] == p]))
    w1, w2 = [m(p, "written1_mib") for p, _ in pols], [m(p, "written2_mib") for p, _ in pols]
    ax = axes[0]
    ax.bar(x, w1, 0.42, color=C[0], label="First pressure episode", edgecolor=SURFACE, linewidth=2)
    ax.bar(x, w2, 0.42, bottom=w1, color=C[1], label="Second pressure episode", edgecolor=SURFACE, linewidth=2)
    for xi, (u, v) in enumerate(zip(w1, w2)):
        ax.annotate(f"{u + v:.0f}", (xi, u + v), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=9)
    ax.set_title("SSD writes (MiB)", fontsize=10)
    ax.legend(fontsize=8.5, loc="upper right")
    ax = axes[1]
    t1, t2 = [m(p, "ttft1_mean_ms") for p, _ in pols], [m(p, "ttft2_mean_ms") for p, _ in pols]
    ax.bar(x - 0.17, t1, 0.3, color=C[0], label="After first episode")
    ax.bar(x + 0.17, t2, 0.3, color=C[1], label="After second episode")
    for xi, (u, v) in enumerate(zip(t1, t2)):
        ax.annotate(f"{u:.0f}", (xi - 0.17, u), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8.5)
        ax.annotate(f"{v:.0f}", (xi + 0.17, v), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8.5)
    ax.set_title("Mean time to first token on return (ms)", fontsize=10)
    ax.legend(fontsize=8.5, loc="upper left")
    for ax in axes:
        ax.set_xticks(x, [l for _, l in pols], fontsize=8.5)
        ax.grid(axis="x", visible=False)
        ax.set_ylim(0, ax.get_ylim()[1] * 1.12)
    fig.suptitle("Two pressure episodes, every conversation returns after each", x=0.01, ha="left", fontweight="bold", fontsize=11)
    fig.tight_layout()
    save(fig, "fig5_probation.png", f"Llama-3.2-1B, 5 conversations x 1,024 tokens idle 20 s to 8 h, 75% of KV released per episode, mean of {len({r['rep'] for r in rows})} runs. "
         "All conversations return, which is the worst case for dropping.")


def fig6(tag="1b"):
    rows = read(f"exp6_q8_quality_{tag}.csv")
    if not rows:
        return
    a, b = np.array([r["nll_fp16"] for r in rows]), np.array([r["nll_q8"] for r in rows])
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    lim = [0, max(a.max(), b.max()) * 1.05]
    ax.plot(lim, lim, color=GRID, linewidth=1.5, zorder=1)
    ax.scatter(a, b, s=46, color=C[0], edgecolor=SURFACE, linewidth=1.5, zorder=2)
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("Loss per token with exact FP16 KV (nats)")
    ax.set_ylabel("Loss per token after 8-bit round trip (nats)")
    ax.set_title("8-bit KV barely moves the loss")
    ax.text(0.04, 0.96, f"perplexity {np.exp(a.mean()):.2f} -> {np.exp(b.mean()):.2f}\ntop-1 agreement {np.mean([r['top1_agree'] for r in rows]) * 100:.1f}%",
            transform=ax.transAxes, va="top", fontsize=9)
    model = str(rows[0].get("model", "Llama-3.2-1B")).split("/")[-1]
    save(fig, f"fig6_q8_quality_{tag}.png", f"{model}, {len(rows)} WildChat samples, 512-token prefix quantized, next 128 tokens scored.")


def fig7():
    rows, summ = read("exp7_features_by_turn.csv"), read("exp7_features_summary.csv")
    if not rows:
        return
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.9))
    ax = axes[0]
    buckets = ["1", "2", "3-4", "5-8", "9+"]
    for a, c, lab in zip((60, 300, 1200), C, ("idle 1 min", "idle 5 min", "idle 20 min")):
        y = [next(r["return_rate"] for r in rows if r["age_s"] == a and str(r["turn_bucket"]).replace(".0", "") == b) for b in buckets]
        ax.plot(range(5), y, marker="o", color=c, label=lab)
        ax.annotate(lab, (4, y[-1]), xytext=(8, 0), textcoords="offset points", va="center", fontsize=8.5, color=INK)
    ax.set_xticks(range(5), buckets)
    ax.set_xlim(-0.3, 5.1)
    ax.set_ylim(0, 0.8)
    ax.set_xlabel("Turns so far in the conversation")
    ax.set_ylabel("Pr(returns within 30 min)")
    ax.set_title("First-turn conversations return least", fontsize=10)
    ax.legend(fontsize=8.5, loc="upper left", ncol=3, columnspacing=1.2, handlelength=1.4)
    ax = axes[1]
    keys = [("auc_turn", "Turn index"), ("auc_total_len", "Characters so far"), ("auc_reply_len", "Last reply length"),
            ("auc_user_len", "Last user message length"), ("auc_table_model", "Turn x reply length (held out)")]
    r = next(x for x in summ if x["age_s"] == 300)
    vals = [r[k] for k, _ in keys]
    ax.barh(range(len(keys)), [v - 0.5 for v in vals], left=0.5, height=0.5, color=C[0])
    for i, v in enumerate(vals):
        ax.annotate(f"{v:.2f}", (max(v, 0.5), i), xytext=(5, 0), textcoords="offset points", va="center", fontsize=9)
    ax.axvline(0.5, color=INK2, linewidth=1)
    ax.set_yticks(range(len(keys)), [l for _, l in keys])
    ax.invert_yaxis()
    ax.set_xlim(0.45, 1.0)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("AUC at 5 min idle (0.5 = idle time alone, 1.0 = oracle)")
    ax.set_title("Features separate returners only weakly", fontsize=10)
    fig.tight_layout()
    save(fig, "fig7_features.png", "WildChat shard 0, 172,418 replies. Left: held-out half. At a fixed idle time, idle time alone cannot rank conversations, so its AUC is 0.5.")


def fig8():
    rows = read("exp2_policies.csv") + read("exp2b_policies.csv")
    if not rows:
        return
    names = [("lru+write", "LRU + write everything"), ("lru+write+q8", "LRU + write everything, 8-bit"), ("value", "KVThrift"),
             ("value+q8", "KVThrift, 8-bit"), ("value+cap", "KVThrift + recompute cap"), ("value+hint", "KVThrift + app hints"),
             ("value+hint+q8", "KVThrift + app hints, 8-bit"), ("discard", "Discard only"), ("oracle", "Oracle")]
    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    for p, lab in names:
        rs = [r for r in rows if r["policy"] == p]
        if not rs:
            continue
        w = sum(r["written_mib"] for r in rs)
        t = sum(r["ttft_sum_ms"] for r in rs) / max(1, sum(r["n_return"] for r in rs))
        base = p.startswith("lru") or p in ("discard", "oracle")
        ax.scatter([w], [t], s=70, color=C[1] if base else C[0], edgecolor=SURFACE, linewidth=2, zorder=3,
                   label=("Baselines and bound" if p == "lru+write" else "KVThrift variants" if p == "value" else None))
        off = {"oracle": (-4, 16), "value+hint": (10, -16), "value+hint+q8": (-6, -18), "lru+write+q8": (6, -18),
               "value+q8": (-10, 12), "value": (8, 8)}.get(p, (8, 5))
        ax.annotate(lab, (w, t), xytext=off, textcoords="offset points", fontsize=8.5, color=INK,
                    arrowprops=dict(arrowstyle="-", color=GRID, linewidth=1) if p in ("oracle", "value+hint", "value+hint+q8") else None)
    ax.set_xlabel("Total SSD writes over all runs (MiB)")
    ax.set_ylabel("Mean time to first token of returning conversations (ms)")
    ax.set_xlim(-60, 1950)
    ax.set_ylim(0, None)
    ax.set_title("Writes versus resume latency: lower left is better")
    ax.legend(loc="upper right", fontsize=8.5)
    save(fig, "fig8_tradeoff.png", "Llama-3.2-1B, 8 conversations x 768 tokens, 60% of KV released, 3 seeds x 5 ended-fractions (53 returns in total). "
         "App hints: the engine is told which conversations are over. Oracle is told who returns.")


def fig9():
    rows = read("sim_robustness.csv")
    if not rows:
        return
    scen = list(dict.fromkeys(r["scenario"] for r in rows))
    pols = [("lru+write+q8", "Write everything, 8-bit"), ("value", "KVThrift"), ("value+q8", "KVThrift, 8-bit"),
            ("value+hint+q8", "KVThrift + end hints, 8-bit")]
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 5.6), sharey=True)
    y = np.arange(len(scen))[::-1]
    for ax, (key, title, scale) in zip(axes, (("writes_vs_all", "SSD writes, % of writing everything in FP16", 100),
                                              ("p_slow_return", "Returns that are noticeably slow, %", 100))):
        for yi in y:
            ax.axhline(yi, color=GRID, linewidth=1, zorder=0)
        for (p, lab), c in zip(pols, C):
            x = [next(r[key] for r in rows if r["scenario"] == sc and r["policy"] == p) * scale for sc in scen]
            ax.scatter(x, y, s=62, color=c, edgecolor=SURFACE, linewidth=1.8, zorder=3, label=lab)
        ax.set_title(title, fontsize=10)
        ax.grid(axis="y", visible=False)
        ax.set_xlim(left=-2)
    axes[0].set_yticks(y, scen, fontsize=8.5)
    axes[0].set_ylim(-0.6, len(scen) - 0.4)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper left", bbox_to_anchor=(0.005, 0.94), ncol=4, fontsize=9, columnspacing=1.6, handletextpad=0.3)
    fig.suptitle("How robust are the conclusions?  Simulated policies across workloads, sizes and errors", x=0.01, ha="left", fontweight="bold", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    n = int(rows[0]["trials"])
    save(fig, "fig9_robustness.png", f"Simulation, {n:,} trials per row; decision rule as in thrift/policy.py, costs measured on Llama-3.2-1B (8B rows: recompute from the midterm, the rest assumed). "
         "Validated against the 120 real runs (writes within 8%, mean TTFT within 20 ms). 'Noticeably slow' = more than 0.2 s over twice the resident TTFT. End hints are perfect.")


def fig10():
    rows = read("exp10_feedback_timeline.csv")
    if not rows:
        return
    sits = [("stable", "Tight but stable"), ("ours", "Pressure is ours"), ("not ours", "Pressure is not ours")]
    ctls = [("fixed cut (old)", "Fixed cut (old)"), ("feedback (new)", "Feedback, reversible first (new)")]
    fig, axes = plt.subplots(2, 3, figsize=(10.6, 5.4), sharex=True)
    for j, (sit, title) in enumerate(sits):
        for i, (key, ylab) in enumerate((("resident_mib", "KV resident in memory (MiB)"), ("written_mib", "Written to SSD (MiB)"))):
            ax = axes[i][j]
            for (ctl, lab), c in zip(ctls, C):
                r = [x for x in rows if x["situation"] == sit and x["controller"] == ctl]
                ax.step([x["step"] for x in r], [x[key] for x in r], where="post", color=c, label=lab)
                ax.annotate(f"{r[-1][key]:.0f}", (r[-1]["step"], r[-1][key]), xytext=(5, 0), textcoords="offset points", va="center", fontsize=8.5, color=INK)
            ax.set_ylim(-4, 104)
            ax.set_xlim(0, 66)
            if i == 0:
                ax.set_title(title, fontsize=10)
            else:
                ax.set_xlabel("Idle time (s)")
            if j == 0:
                ax.set_ylabel(ylab)
    h, l = axes[0][0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper left", bbox_to_anchor=(0.005, 0.94), ncol=2, fontsize=9, handlelength=1.6)
    fig.suptitle("The feedback controller stops when releasing does not help", x=0.01, ha="left", fontweight="bold", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    save(fig, "fig10_feedback.png", "Llama-3.2-1B, 3 idle conversations (96 MiB of KV), scripted signal in a closed loop: 'ours' = the flow falls in proportion to what we release, "
         "'not ours' = the flow stays high whatever we do. One run each. No real memory pressure was created.")


if __name__ == "__main__":
    for f in (fig1, fig2, fig3, fig4, fig5, fig6, fig7, fig8, fig9, fig10):
        f()
