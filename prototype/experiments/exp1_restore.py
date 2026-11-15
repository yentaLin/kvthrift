"""Resume latency by state of the conversation, inside the full system.

For each context length N and repetition: prefill N tokens, put the conversation into one
state, then time the first token of a 16-token follow-up.

  resident        nothing released (lower bound)
  stored          all KV on the SSD, restore overlapped with prefill   (mzCache swapin_generate)
  stored_noovl    all KV on the SSD, restore finished before prefill   (no-overlap ablation)
  dropped         all KV dropped, recomputed
  stored+weights  KV on the SSD and every weight layer unloaded, overlapped
  stored+weights_noovl

    python -m experiments.exp1_restore [--model REPO] [--n 512 1024 2048 4096] [--reps 5]
"""

import argparse
import random
import shutil
import tempfile

import mlx.core as mx

from mzmac import MzEngine
from mzmac.weights import WeightManager

from .common import MiB, env_note, write_csv

MODES = ["resident", "stored", "stored_noovl", "dropped", "stored+weights", "stored+weights_noovl"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mlx-community/Llama-3.2-1B-Instruct-4bit")
    ap.add_argument("--n", type=int, nargs="+", default=[512, 1024, 2048, 4096])
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--tag", default="1b")
    a = ap.parse_args()
    tmp = tempfile.mkdtemp(prefix="mzmac_exp1_")
    eng = MzEngine(a.model, store_dir=tmp, prefill_step=512, verbose=True)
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
    for n in a.n:
        toks = [rng.randrange(1000, vocab - 1000) for _ in range(n)]
        for rep in range(a.reps + 1):                 # rep 0 is a warm-up, not recorded
            for mode in rng.sample(MODES, len(MODES)):
                eng.generate("c", toks, max_tokens=1, stop=False)
                ctx = kv.contexts["c"]
                core.weights = eng.weights = wm if "weights" in mode else None
                eng.overlap = "noovl" not in mode
                if mode == "dropped":
                    for col in ctx.columns:
                        core.apply("drop", col)
                elif mode != "resident":
                    core.swapout(ctx, 0.0)
                mx.clear_cache()
                r = eng.generate("c", follow, max_tokens=1, stop=False)
                s = r.swapin
                if rep:
                    rows.append({"model": a.model, "n": n, "mode": mode, "rep": rep, "ttft_ms": r.ttft_s * 1e3,
                                 "stall_ms": s.stall_s * 1e3, "assemble_ms": s.assemble_s * 1e3,
                                 "compute_ms": s.compute_s * 1e3, "read_mib": s.read_bytes / MiB,
                                 "recomputed_tokens": s.recomputed_tokens, "reloaded_layers": s.reloaded_layers,
                                 **note})
                core.weights = eng.weights = None
                eng.overlap = True
                eng.close_context("c")
        last = {m: sorted(x["ttft_ms"] for x in rows if x["n"] == n and x["mode"] == m)[a.reps // 2] for m in MODES}
        print(f"N={n}: median TTFT ms " + "  ".join(f"{m}={v:.0f}" for m, v in last.items()))
    write_csv(f"exp1_restore_{a.tag}.csv", rows)
    eng.close()
    shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
