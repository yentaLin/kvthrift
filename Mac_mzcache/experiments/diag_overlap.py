"""Why does overlapped restore slow down the prefill compute at 4,096 tokens on 8B?

exp1_restore (2026-11-21, Llama-3.1-8B-4bit, N=4096): overlapped restore 1,195 ms vs 745 ms without
overlap, in all three repetitions.  The prefill thread barely waited for the restore (7 ms); the
compute itself went from 406 to 1,080 ms.  At N <= 2048 overlap was 20-38% faster.

Same setup as exp1_restore (prefill N tokens, write the KV to the SSD once, then time the first
token of a 16-token follow-up), but only the restore variants that separate the explanations:

  resident     nothing released (compute floor)
  noovl        restore finished before prefill (exp1 stored_noovl)
  ovl          restore overlapped, 2 read threads at user_initiated QoS (exp1 stored)
  ovl_read1    overlapped, 1 read thread            -> fewer concurrent threads: contention?
  ovl_bgqos    overlapped, 2 read threads at background QoS -> CPU scheduling between threads?
  ovl_switch   overlapped, Python switch interval 0.1 ms instead of 5 ms -> GIL hand-off delay?

Each mode also records, for every layer, its compute time and how many restore jobs of later
layers were still pending while it ran (results/diag_overlap_layers_<tag>.csv).  If the slow
layers are the ones computed while reads are pending, the slowdown comes from running alongside
the restore threads; if they are slow after the reads have finished, it comes from somewhere else.

    python -m experiments.diag_overlap --model mlx-community/Llama-3.1-8B-Instruct-4bit \\
        --n 2048 4096 --reps 5 --tag 8b

KV writes: N=4096 on 8B writes 512 MiB once (the SSD copy is reused); aborts above --max-write-gb.
The temporary KV directory is deleted at the end.  Modes run in a shuffled order per repetition.
"""

import argparse
import random
import shutil
import sys
import tempfile

import mlx.core as mx

from mzmac import MzEngine
from mzmac.threadpool import DEFAULT_CORE_CONFIGS, CoreType, ThreadPool

from .common import MiB, env_note, shared_profile, write_csv

MODES = ["resident", "noovl", "ovl", "ovl_read1", "ovl_bgqos", "ovl_switch"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mlx-community/Llama-3.2-1B-Instruct-4bit")
    ap.add_argument("--n", type=int, nargs="+", default=[2048, 4096])
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--tag", default="1b")
    ap.add_argument("--max-write-gb", type=float, default=5.0)
    a = ap.parse_args()
    cap = int(a.max_write_gb * 1e9)
    tmp = tempfile.mkdtemp(prefix="mzmac_diag_")
    eng = MzEngine(a.model, store_dir=tmp, prefill_step=512, verbose=True, profile=shared_profile(a.model))
    kv, core = eng.kv, eng.core
    core.trace_layers = True
    default_pool = core.pool
    pools = {
        "ovl_read1": ThreadPool({**DEFAULT_CORE_CONFIGS, CoreType.READ: (1, "user_initiated")}),
        "ovl_bgqos": ThreadPool({**DEFAULT_CORE_CONFIGS, CoreType.READ: (2, "background")}),
    }
    switch0 = sys.getswitchinterval()
    note = env_note()
    print("machine state:", note)
    rng = random.Random(0)
    vocab = eng.model.args.vocab_size
    follow = [rng.randrange(1000, vocab - 1000) for _ in range(16)]
    eng.generate("warm", [rng.randrange(1000, vocab - 1000) for _ in range(600)], max_tokens=1, stop=False)
    eng.close_context("warm")
    rows, layer_rows = [], []
    try:
        for n in a.n:
            if n % 256:
                raise SystemExit(f"N={n} must be a multiple of 256")
            toks = [rng.randrange(1000, vocab - 1000) for _ in range(n)]
            eng.generate("c", toks, max_tokens=1, stop=False)
            ctx = kv.contexts["c"]
            plan = [(rep, m) for rep in range(a.reps + 1) for m in rng.sample(MODES, len(MODES))]
            for rep, mode in plan:                     # rep 0 is a warm-up, not recorded
                eng.overlap = mode != "noovl"
                core.pool = pools.get(mode, default_pool)
                if mode != "resident":
                    core.swapout(ctx, 0.0)
                if kv.written_bytes > cap:
                    raise SystemExit(f"KV writes reached {kv.written_bytes / 1e9:.2f} GB > --max-write-gb {a.max_write_gb}")
                mx.clear_cache()
                if mode == "ovl_switch":
                    sys.setswitchinterval(1e-4)
                try:
                    r = eng.generate("c", follow, max_tokens=1, stop=False)
                finally:
                    sys.setswitchinterval(switch0)
                    core.pool = default_pool
                    eng.overlap = True
                s = r.swapin
                if rep:
                    rows.append({"model": a.model, "n": n, "mode": mode, "rep": rep, "ttft_ms": r.ttft_s * 1e3,
                                 "stall_ms": s.stall_s * 1e3, "assemble_ms": s.assemble_s * 1e3,
                                 "compute_ms": s.compute_s * 1e3, "read_mib": s.read_bytes / MiB,
                                 "kv_written_total_mib": kv.written_bytes / MiB, **note})
                    for step, layer, t_ms, c_ms, pending in s.extra.get("layers", []):
                        layer_rows.append({"n": n, "mode": mode, "rep": rep, "step": step, "layer": layer,
                                           "start_ms": t_ms * 1e3, "compute_ms": c_ms * 1e3,
                                           "pending_jobs": pending})
                kv.truncate(ctx, n)
            eng.close_context("c")
            line = []
            for m in MODES:
                v = sorted((x for x in rows if x["n"] == n and x["mode"] == m), key=lambda x: x["ttft_ms"])
                v = v[len(v) // 2]
                line.append(f"{m}={v['ttft_ms']:.0f} (compute {v['compute_ms']:.0f})")
            print(f"N={n}: median TTFT ms  " + "  ".join(line), flush=True)
    finally:
        if rows:
            write_csv(f"diag_overlap_{a.tag}.csv", rows)
            write_csv(f"diag_overlap_layers_{a.tag}.csv", layer_rows)
        for p in pools.values():
            p.shutdown()
        eng.close()
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
