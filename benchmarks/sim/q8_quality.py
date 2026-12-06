"""Quality after restoring from 8-bit KV (the lossy Compressed state).

For each WildChat sample: prefill 512 tokens, then score the next 128 tokens (teacher forced)
twice: with the exact FP16 KV, and with the KV quantized to 8 bits and back, one 256-token
column at a time, exactly as kv_state.compress_chunk does.  Reports perplexity and how often
the top-1 prediction changes.

    python -m benchmarks.sim.q8_quality [--model REPO] [--samples 40]
"""

import argparse

import mlx.core as mx
import numpy as np
import pyarrow.parquet as pq
from mlx_lm import load
from mlx_lm.models.cache import KVCache, make_prompt_cache

from engine import kernels
from engine.kv_state import joined_kv, set_joined_kv

from .common import WILDCHAT, write_csv

PREFIX, EVAL, CHUNK = 512, 128, 256


def q8_roundtrip(a):
    x = np.array(a[0])
    out = [kernels.q8_decompress_one(*kernels.q8_compress_one(x[:, s:s + CHUNK, :])) for s in range(0, x.shape[1], CHUNK)]
    return mx.array(np.concatenate(out, axis=1))[None]


def score(model, caches, nxt):
    logits = model(mx.array([nxt[:-1]]), cache=caches)[0].astype(mx.float32)
    logp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    tgt = mx.array(nxt[1:])
    nll = -mx.take_along_axis(logp, tgt[:, None], axis=-1)[:, 0]
    return np.array(nll), np.array(mx.argmax(logits, axis=-1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mlx-community/Llama-3.2-1B-Instruct-4bit")
    ap.add_argument("--samples", type=int, default=40)
    ap.add_argument("--tag", default="1b")
    a = ap.parse_args()
    model, tok = load(a.model)
    pf = pq.ParquetFile(WILDCHAT)
    rows, seen = [], 0
    for batch in pf.iter_batches(batch_size=200, columns=["conversation", "language"]):
        for conv, lang in zip(batch.column("conversation").to_pylist(), batch.column("language").to_pylist()):
            if lang != "English":
                continue
            text = "\n\n".join(f"{t['role']}: {t['content']}" for t in conv)
            ids = tok.encode(text)
            if len(ids) < PREFIX + EVAL + 1:
                continue
            ids = ids[:PREFIX + EVAL + 1]
            cache = make_prompt_cache(model)
            mx.eval(model(mx.array([ids[:PREFIX]]), cache=cache))
            exact = [joined_kv(c) for c in cache]
            lossy = [(q8_roundtrip(k), q8_roundtrip(v)) for k, v in exact]
            err = float(np.mean([np.abs(np.array(k1[0]).astype(np.float32) - np.array(k0[0]).astype(np.float32)).mean()
                                 / (np.abs(np.array(k0[0]).astype(np.float32)).mean() + 1e-9) for (k0, _), (k1, _) in zip(exact, lossy)]))
            res = {}
            for name, st in (("fp16", exact), ("q8", lossy)):
                cs = []
                for k, v in st:
                    c = KVCache()
                    set_joined_kv(c, k, v)
                    cs.append(c)
                res[name] = score(model, cs, ids[PREFIX:])
            rows.append({"model": a.model, "sample": seen, "nll_fp16": float(res["fp16"][0].mean()), "nll_q8": float(res["q8"][0].mean()),
                         "top1_agree": float((res["fp16"][1] == res["q8"][1]).mean()), "rel_err_k": err})
            seen += 1
            if seen >= a.samples:
                break
        if seen >= a.samples:
            break
    n0, n1 = np.mean([r["nll_fp16"] for r in rows]), np.mean([r["nll_q8"] for r in rows])
    print(f"{seen} samples: perplexity FP16 {np.exp(n0):.3f}  q8 {np.exp(n1):.3f}  (ratio {np.exp(n1 - n0):.4f}); "
          f"top-1 agreement {np.mean([r['top1_agree'] for r in rows]):.4f}, min {min(r['top1_agree'] for r in rows):.3f}")
    write_csv(f"q8_quality_{a.tag}.csv", rows)


if __name__ == "__main__":
    main()
