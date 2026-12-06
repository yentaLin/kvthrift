"""Resume latency by state of the conversation, inside the full system.

For each context length N and repetition: prefill N tokens, put the conversation into one
state, then time the first token of a 16-token follow-up.

  resident        nothing released (lower bound)
  stored          all KV on the SSD, restore overlapped with prefill   (mzCache swapin_generate)
  stored_noovl    all KV on the SSD, restore finished before prefill   (no-overlap ablation)
  dropped         all KV dropped, recomputed
  stored+weights  KV on the SSD and every weight layer unloaded, overlapped
  stored+weights_noovl

    python -m benchmarks.sim.restore_vs_recompute [--model REPO] [--n 512 1024 2048 4096] [--reps 5] [--max-write-gb 5]

With `--q8`, weights stay resident and `--q8-modes` selects resident, FP16 SSD,
RAM q8, SSD q8, or the mzCache split with FP16 or q8 SSD. Each mode starts
from an independently prefilled copy of the same prompt. Sample 1 includes a
new backup where needed, later samples reuse it. The CSV tracks release time,
actual RAM/SSD cells and payload bytes, and checks that restore did not
recompute or reload weights. The cumulative KV payload ceiling is checked
before writing each cell.

Each context is prefilled once per N and its SSD copy is kept between measurements (a second
release of the same KV writes nothing), so the KV of each N is written about once.  After every
measurement the 16-token follow-up is trimmed off again.  The 'dropped' repetitions run after the
others for each N, because a drop deletes the SSD copy.  (Before 2026-11-21 the script prefilled
and wrote the context afresh for every measurement; on 8B that would write about 4x the 5 GB cap.)

After each weight-unload measurement, two more follow-ups run with nothing released and are
recorded as after_reload_1 / after_reload_2.  On 8B (2026-11-21) the first turn after a weight
reload was up to 2.8x slower in its compute, whatever its mode; before 2026-11-22 that turn was
the next randomly ordered mode, which made overlapped restore at N=4096 look 60% slower than
non-overlapped restore.
"""

import argparse
import math
import random
import shutil
import tempfile
import time

import mlx.core as mx

from engine import MacKVEngine
from engine.types import KVState, SwapStats, TOKENS_PER_CHUNK
from engine.weights import WeightManager

from .common import MiB, env_note, shared_profile, write_csv

MODES = ["resident", "stored", "stored_noovl", "dropped", "stored+weights", "stored+weights_noovl"]
AFTER = ["after_reload_1", "after_reload_2"]   # resident follow-ups right after a weight reload
Q8_MODES = ("resident", "stored", "ram_q8", "stored_q8", "hybrid_f16", "hybrid_q8")


def q8_release(engine, ctx, mode):
    """Apply the complete first-stage ladder, keeping its compressed RAM split."""
    stats = SwapStats()
    if mode == "resident":
        return stats
    core = engine.core
    if mode.startswith("hybrid"):
        actions, _ = core.ladder(ctx)
    else:
        op = "compress" if mode == "ram_q8" else "store"
        actions = [(op, col, layer) for layer in reversed(range(core.n_layers))
                   for col in reversed(ctx.columns)]
    for op, col, layer in actions:
        if op == "store" and mode.endswith("_q8"):
            core.apply("compress", col, layer, stats)
        core.apply(op, col, layer, stats)
    core.clear_cache()
    return stats


def compare_q8(a):
    rows = []
    note = env_note()
    print("machine state:", note, flush=True)
    with tempfile.TemporaryDirectory(prefix="kvthrift_restore_vs_recompute_q8_") as directory:
        eng = MacKVEngine(a.model, store_dir=directory, prefill_step=512,
                       profile=shared_profile(a.model), compression="q8")
        kv = eng.kv
        kv.write_limit_bytes = int(a.max_write_gb * 1e9)
        rng = random.Random(0)
        vocab = eng.model.args.vocab_size
        follow = rng.choices(range(1000, vocab - 1000), k=16)
        try:
            eng.generate("warm", rng.choices(range(1000, vocab - 1000), k=600), max_tokens=1, stop=False)
            eng.close_context("warm")
            for n in a.n:
                tokens = rng.choices(range(1000, vocab - 1000), k=n)
                for mode in rng.sample(a.q8_modes, len(a.q8_modes)):
                    eng.generate("c", tokens, max_tokens=1, stop=False)
                    ctx = kv.contexts["c"]
                    for rep in range(a.reps):
                        started = time.perf_counter()
                        released = q8_release(eng, ctx, mode)
                        release_ms = (time.perf_counter() - started) * 1e3
                        entries = [(col, entry) for col in ctx.columns for entry in col.entries]
                        ram_cells = sum(e.state == KVState.COMPRESSED for _, e in entries)
                        stored = [(col, e) for col, e in entries if e.state == KVState.STORED]
                        q8_cells = sum(e.backup == "q8" for _, e in stored)
                        expected_read = sum(kv.q8_bytes(c.n) if e.backup == "q8" else kv.cell_bytes(c.n)
                                            for c, e in stored)
                        if mode.startswith("hybrid") and (not ram_cells or not stored):
                            raise RuntimeError("The hybrid mode needs both RAM q8 and SSD cells. Increase --n.")
                        if stored and q8_cells != (len(stored) if mode.endswith("_q8") else 0):
                            raise RuntimeError(f"Unexpected SSD backup format for {mode}")
                        if mode == "ram_q8" and ram_cells != len(entries):
                            raise RuntimeError("Not all KV cells were compressed in RAM")
                        if mode.startswith("stored") and len(stored) != len(entries):
                            raise RuntimeError("Not all KV cells were moved to the SSD")
                        result = eng.generate("c", follow, max_tokens=1, stop=False)
                        stats = result.swapin
                        if stats.recomputed_tokens or stats.reloaded_layers or stats.read_bytes != expected_read:
                            raise RuntimeError(f"Unexpected restore accounting for {mode}")
                        rows.append({
                            "model": a.model, "n": n, "mode": mode, "rep": rep + 1,
                            "fresh_ssd_copy": bool(released.written_bytes), "release_ms": release_ms,
                            "freed_mib": released.freed_bytes / MiB, "written_mib": released.written_bytes / MiB,
                            "ram_q8_cells": ram_cells, "ssd_q8_cells": q8_cells,
                            "ssd_f16_cells": len(stored) - q8_cells, "read_mib": stats.read_bytes / MiB,
                            "ttft_ms": result.ttft_s * 1e3, "stall_ms": stats.stall_s * 1e3,
                            "assemble_ms": stats.assemble_s * 1e3, "compute_ms": stats.compute_s * 1e3,
                            "recomputed_tokens": stats.recomputed_tokens, "reloaded_layers": stats.reloaded_layers,
                            "first_token": result.tokens[0], **note,
                        })
                        kv.truncate(ctx, n)
                    eng.close_context("c")
        finally:
            if rows:
                write_csv(f"restore_vs_recompute_q8_{a.tag}.csv", rows)
            eng.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mlx-community/Llama-3.2-1B-Instruct-4bit")
    ap.add_argument("--n", type=int, nargs="+", default=[512, 1024, 2048, 4096])
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--tag", default="1b")
    ap.add_argument("--max-write-gb", type=float, default=5.0)
    ap.add_argument("--q8", action="store_true", help="Compare q8 restore paths with weights kept loaded")
    ap.add_argument("--q8-modes", nargs="+", choices=Q8_MODES, default=list(Q8_MODES))
    a = ap.parse_args()
    if (a.reps < 1 or not math.isfinite(a.max_write_gb) or int(a.max_write_gb * 1e9) < 1
            or any(n < 1 or n % TOKENS_PER_CHUNK for n in a.n)):
        ap.error("Require positive repetitions and allowance, and lengths divisible by the KV column size")
    if a.q8:
        compare_q8(a)
        return
    cap = int(a.max_write_gb * 1e9)
    tmp = tempfile.mkdtemp(prefix="kvthrift_restore_vs_recompute_")
    eng = MacKVEngine(a.model, store_dir=tmp, prefill_step=512, verbose=True, profile=shared_profile(a.model))
    kv, core = eng.kv, eng.core
    kv.write_limit_bytes = cap
    wm = WeightManager(eng.model, eng.model_path)
    note = env_note()
    print("machine state:", note)
    rng = random.Random(0)
    vocab = eng.model.args.vocab_size
    follow = [rng.randrange(1000, vocab - 1000) for _ in range(16)]
    eng.generate("warm", [rng.randrange(1000, vocab - 1000) for _ in range(600)], max_tokens=1, stop=False)
    eng.close_context("warm")
    rows = []

    def measure(n, mode, rep):
        r = eng.generate("c", follow, max_tokens=1, stop=False)
        s = r.swapin
        if rep:
            rows.append({"model": a.model, "n": n, "mode": mode, "rep": rep, "ttft_ms": r.ttft_s * 1e3,
                         "stall_ms": s.stall_s * 1e3, "assemble_ms": s.assemble_s * 1e3,
                         "compute_ms": s.compute_s * 1e3, "read_mib": s.read_bytes / MiB,
                         "recomputed_tokens": s.recomputed_tokens, "reloaded_layers": s.reloaded_layers,
                         "kv_written_total_mib": kv.written_bytes / MiB, **note})
        kv.truncate(eng.kv.contexts["c"], n)  # trim the follow-up; the n-token columns and their SSD copies stay

    others = [m for m in MODES if m != "dropped"]
    try:
        for n in a.n:
            toks = [rng.randrange(1000, vocab - 1000) for _ in range(n)]
            eng.generate("c", toks, max_tokens=1, stop=False)
            ctx = kv.contexts["c"]
            plan = [(rep, m) for rep in range(a.reps + 1) for m in rng.sample(others, len(others))]
            plan += [(rep, "dropped") for rep in range(a.reps + 1)]   # a drop deletes the SSD copy: do these last
            for rep, mode in plan:                    # rep 0 is a warm-up, not recorded
                core.weights = eng.weights = wm if "weights" in mode else None
                eng.overlap = "noovl" not in mode
                if mode == "dropped":
                    for col in ctx.columns:
                        core.apply("drop", col)
                elif mode != "resident":
                    core.swapout(ctx, 0.0)
                mx.clear_cache()
                measure(n, mode, rep)
                core.weights = eng.weights = None
                eng.overlap = True
                if "weights" in mode:                 # the turns after a reload, kept apart from the other modes
                    for m in AFTER:
                        mx.clear_cache()
                        measure(n, m, rep)
            eng.close_context("c")
            last = {m: sorted(x["ttft_ms"] for x in rows if x["n"] == n and x["mode"] == m)[a.reps // 2] for m in MODES + AFTER}
            print(f"N={n}: median TTFT ms " + "  ".join(f"{m}={v:.0f}" for m, v in last.items())
                  + f"  (KV written so far {kv.written_bytes / 2**30:.2f} GiB)", flush=True)
    finally:
        if rows:
            write_csv(f"restore_vs_recompute_{a.tag}.csv", rows)
        eng.close()
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
