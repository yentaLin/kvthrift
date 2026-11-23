"""Resume latency by state of the conversation, inside the full system.

For each context length N and repetition: prefill N tokens, put the conversation into one
state, then time the first token of a 16-token follow-up.

  resident        nothing released (lower bound)
  stored          all KV on the SSD, restore overlapped with prefill   (mzCache swapin_generate)
  stored_noovl    all KV on the SSD, restore finished before prefill   (no-overlap ablation)
  dropped         all KV dropped, recomputed
  stored+weights  KV on the SSD and every weight layer unloaded, overlapped
  stored+weights_noovl

    python -m experiments.exp1_restore [--model REPO] [--n 512 1024 2048 4096] [--reps 5] [--max-write-gb 5]

Each context is prefilled once per N and its SSD copy is kept between measurements (a second
release of the same KV writes nothing), so the KV of each N is written about once.  After every
measurement the 16-token follow-up is trimmed off again.  The 'dropped' repetitions run after the
others for each N, because a drop deletes the SSD copy.  (Before 2026-11-21 the script prefilled
and wrote the context afresh for every measurement; on 8B that would write about 4x the 5 GB cap.)

After each weight-unload measurement, two more follow-ups run with nothing released and are
recorded as after_reload_1 / after_reload_2.  On 8B (2026-11-21) the first turn after a weight
reload was up to 2.8x slower in its compute, whatever its mode; before 2026-11-22 that turn was
the next randomly ordered mode, which made overlapped restore at N=4096 look 60% slower than
non-overlapped restore (experiments/diag_overlap.py, results/diag_overlap_8b.csv).
"""

import argparse
import random
import shutil
import tempfile

import mlx.core as mx

from mzmac import MzEngine
from mzmac.weights import WeightManager

from .common import MiB, env_note, shared_profile, write_csv

MODES = ["resident", "stored", "stored_noovl", "dropped", "stored+weights", "stored+weights_noovl"]
AFTER = ["after_reload_1", "after_reload_2"]   # resident follow-ups right after a weight reload


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mlx-community/Llama-3.2-1B-Instruct-4bit")
    ap.add_argument("--n", type=int, nargs="+", default=[512, 1024, 2048, 4096])
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--tag", default="1b")
    ap.add_argument("--max-write-gb", type=float, default=5.0)
    a = ap.parse_args()
    cap = int(a.max_write_gb * 1e9)
    tmp = tempfile.mkdtemp(prefix="mzmac_exp1_")
    eng = MzEngine(a.model, store_dir=tmp, prefill_step=512, verbose=True, profile=shared_profile(a.model))
    kv, core = eng.kv, eng.core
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
            if n % 256:
                raise SystemExit(f"N={n} must be a multiple of 256 (the column size) so the follow-up can be trimmed off")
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
                if kv.written_bytes > cap:
                    raise SystemExit(f"KV writes reached {kv.written_bytes / 1e9:.2f} GB > --max-write-gb {a.max_write_gb}")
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
            write_csv(f"exp1_restore_{a.tag}.csv", rows)
        eng.close()
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
