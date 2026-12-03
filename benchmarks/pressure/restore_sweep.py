"""Time to first token of a conversation that comes back after part of its KV was released
(mzCache's main experiment, Fig. 9 there).

    python -m benchmarks.pressure.restore_sweep                 8B, about 6-8 minutes: you launch it
    python -m benchmarks.pressure.restore_sweep --model mlx-community/Llama-3.2-1B-Instruct-4bit \\
        --contexts 512 1024 --reps 1 --allow-battery       plumbing only (1B is not a cost model)

For each context length L (--contexts) one conversation of L random tokens is prefilled.  Then, for
each share of its KV still in memory (--remaining: 1.0 = nothing released ... 0.0 = all released)
and each way of releasing it:
    store   the released blocks are written to the SSD (FP16) and read back when the turn comes
            (our engine's restore: layer by layer, overlapped with the prefill)
    drop    the released blocks are dropped and recomputed when the turn comes
a fresh conversation per mode is released accordingly (later blocks first, rear layers first within a block, as
mzCache's backward-out), the MLX cache is cleared, and a short query (--query-tokens, mzCache uses
8) is sent with one generated token.  TTFT and its parts (read stall, recomputed tokens, bytes read)
come from the engine (SwapinStats).  Each point is repeated --reps times.

The machine is idle apart from this process; the point is the cost of bringing KV back, not
pressure.  --max-write-gb caps SSD writes; the KV store is deleted at the end.
Output: results/<UTC>_1b_restore_sweep_<model>/ (meta.json, restore.csv, restore.pdf/.png).
"""

import argparse
import csv
import json
import os
import random
import shutil
import time

HERE = os.path.dirname(os.path.abspath(__file__))
from benchmarks.paths import PROFILES, RESULTS
MiB = 2**20


def plot(run: str):
    import pandas as pd
    from .plot_style import COL2, paper_style, save
    plt = paper_style()
    df = pd.read_csv(os.path.join(run, "restore.csv"))
    g = df.groupby(["context_tokens", "mode", "remaining"])["ttft_s"].agg(["mean", "min", "max"]).reset_index()
    colors = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
    fig, axes = plt.subplots(1, 2, figsize=(COL2, 1.9), sharey=False)
    for ax, mode in zip(axes, ("store", "drop")):
        for i, L in enumerate(sorted(g["context_tokens"].unique())):
            x = g[(g["context_tokens"] == L) & (g["mode"] == mode)].sort_values("remaining")
            if not len(x):
                continue
            ax.errorbar(x["remaining"] * 100, x["mean"], yerr=[x["mean"] - x["min"], x["max"] - x["mean"]],
                        color=colors[i % 4], marker="o", ms=3, lw=1.2, capsize=1.5, elinewidth=0.6, label=f"{L} tokens")
        ax.set_xlabel("KV remaining in memory (%)")
        ax.set_ylabel("TTFT (s)")
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_title("Restore from SSD" if mode == "store" else "Recompute", loc="left", pad=2)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=len(l), bbox_to_anchor=(0.5, 1.08))
    fig.tight_layout(w_pad=2.0)
    save(fig, run, "restore")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="mlx-community/Llama-3.1-8B-Instruct-4bit")
    ap.add_argument("--contexts", type=int, nargs="+", default=[2048, 4096, 8192])
    ap.add_argument("--remaining", type=float, nargs="+", default=[1.0, 0.75, 0.5, 0.25, 0.0])
    ap.add_argument("--modes", nargs="+", choices=["store", "drop"], default=["store", "drop"])
    ap.add_argument("--drop-max-tokens", type=int, default=4096,
                    help="skip recompute for longer contexts (8192 tokens of 8B take about a minute per trial)")
    ap.add_argument("--query-tokens", type=int, default=8)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--max-write-gb", type=float, default=5.0)
    ap.add_argument("--out-root", default=os.path.join(RESULTS, "pressure"))
    ap.add_argument("--allow-battery", action="store_true")
    a = ap.parse_args()

    from engine import osmem
    from .run_control import git, machine_state, on_ac
    if not a.allow_battery and not on_ac():
        raise SystemExit("not on AC power (use --allow-battery for a smoke test)")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    tag = a.model.split("/")[-1].replace("-Instruct-4bit", "")
    run = os.path.join(a.out_root, time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + f"_1b_restore_sweep_{tag}")
    os.makedirs(run)
    store = os.path.join(run, "kv_store")
    meta = {"experiment": "1b_restore_sweep", "settings": vars(a), "commit": git("rev-parse", "HEAD"),
            "dirty": bool(git("status", "--porcelain")), "start_state": machine_state(),
            "machine": {"total_mib": osmem.total_memory() / MiB}}
    print(f"run: {run}", flush=True)
    rows = []
    fields = ["context_tokens", "mode", "remaining", "rep", "released_mib", "written_mib", "ttft_s", "read_mib",
              "stall_s", "recomputed_tokens", "compute_s", "release_s"]
    try:
        from engine.engine import MacKVEngine
        from engine.profile import load_profile
        from policy.policy import ThriftPolicy
        prof = load_profile(os.path.join(PROFILES, f"device_profile_{a.model.split('/')[-1]}.json"))
        eng = MacKVEngine(a.model, store_dir=store, profile=prof, auto_profile=prof is None)
        eng.kv.write_limit_bytes = int(a.max_write_gb * 1e9)
        rng = random.Random(a.seed)
        pols = {"store": ThriftPolicy(0, budget="fixed", admission="always", victim_order="lru"),
                "drop": ThriftPolicy(0, budget="fixed", admission="never", victim_order="lru")}
        for p in pols.values():
            p.attach(eng)
        for L in a.contexts:
            for mode in a.modes:
                if mode == "drop" and L > a.drop_max_tokens:
                    continue
                # a fresh conversation per mode: blocks that already have an SSD copy are released for free
                # and read back, so a conversation used for "store" can never show a recompute
                cid = f"L{L}_{mode}"
                eng.generate_from_prompt(cid, [rng.randrange(1000, 30000) for _ in range(L)], max_tokens=1)
                eng.core.clear_cache()
                for rem in a.remaining:
                    for rep in range(a.reps):
                        ctx = eng.kv.contexts[cid]
                        resident = eng.kv.resident_bytes(ctx)
                        need = int(round((1.0 - rem) * resident))
                        t0 = time.perf_counter()
                        st = pols[mode].release(eng, need, time.time()) if need > 0 else None
                        rel_s = time.perf_counter() - t0
                        eng.core.clear_cache()
                        q = [rng.randrange(1000, 30000) for _ in range(a.query_tokens)]
                        r = eng.generate_from_prompt(cid, list(ctx.tokens) + q, max_tokens=1)
                        eng.core.clear_cache()
                        sw = r.swapin
                        row = {"context_tokens": L, "mode": mode, "remaining": rem, "rep": rep,
                               "released_mib": round(st.freed_bytes / MiB, 1) if st else 0.0,
                               "written_mib": round(st.written_bytes / MiB, 1) if st else 0.0,
                               "ttft_s": round(r.ttft_s, 4), "read_mib": round(sw.read_bytes / MiB, 1),
                               "stall_s": round(sw.stall_s, 4), "recomputed_tokens": sw.recomputed_tokens,
                               "compute_s": round(sw.compute_s, 4), "release_s": round(rel_s, 4)}
                        rows.append(row)
                        print("  ", row, flush=True)
    finally:
        if os.path.isdir(store):
            meta["kv_store_bytes"] = sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(store) for f in fs)
            shutil.rmtree(store, ignore_errors=True)
        with open(os.path.join(run, "restore.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)
        meta["end_state"] = machine_state()
        json.dump(meta, open(os.path.join(run, "meta.json"), "w"), indent=2)
    plot(run)
    print(f"done: {run}")


if __name__ == "__main__":
    main()
