"""Phase 1 (minimal): recompute (prefill) vs SSD restore of a contiguous mlx_lm KV cache.

    uv run python -m bench.phase1_recompute_vs_restore \
        --model mlx-community/Llama-3.2-1B-Instruct-4bit --n 256 1024 --reps 5

Modes per rep, interleaved in this order:
  recompute            prefill N tokens from an empty cache
  warm                 restore from a KV file that is fully in the page cache
  cold                 sudo -n purge, verify residency == 0 with mincore, restore
  recompute_postpurge  sudo -n purge, then prefill (does purge hurt the weights?)

Timing points (all after mx.eval + mx.synchronize):
  t0            empty cache built / file closed, MLX buffer cache cleared
  t_load_ret    restore only: load_prompt_cache returned (mx.load is lazy, so no I/O yet)
  t_kv_ready    all K/V arrays of N tokens materialized         -> kv_ready_ms
  t_decode      one decode step on that cache, logits eval'd    -> decode_ms

Assertions:
  (a) cache.state bytes / N == KV bytes/token from config.json (before any timing)
  (b) decode logits after restore are bitwise equal to the reference recompute
  (c) per N, median cold kv_ready_ms > median warm kv_ready_ms
(b) and (c) are checked after all CSVs are written; failures exit with status 1.
"""

import argparse
import os
import statistics
import sys

import mlx.core as mx
from mlx_lm.models.cache import load_prompt_cache, make_prompt_cache

from harness import kvio
from harness.meta import collect
from harness.model import cache_dtype, cache_state_bytes, expected_kv_bytes_per_token, load_model
from harness.runner import CsvLog, RunDir, Sampler, install_sigterm_handler
from harness.timing import ms, now_ns, sync

FIELDS = ["n", "rep", "mode", "t0_ns", "load_returned_ms", "kv_ready_ms", "decode_ms",
          "purge_ms", "resident_before", "valid", "logits_match", "kv_bytes", "file_bytes",
          "mlx_peak_bytes", "mlx_cache_bytes_before"]


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="mlx-community/Llama-3.2-1B-Instruct-4bit")
    ap.add_argument("--n", type=int, nargs="+", default=[256, 1024])
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--warmup", type=int, default=1,
                    help="untimed prefill+decode and warm restore+decode per N")
    ap.add_argument("--prefill-step", type=int, default=2048)
    ap.add_argument("--max-write-gb", type=float, default=5.0)
    ap.add_argument("--no-cold", action="store_true",
                    help="skip cold and recompute_postpurge (no sudo needed)")
    ap.add_argument("--sampler-hz", type=float, default=10.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", default="phase1")
    return ap.parse_args()


# --- timed primitives ------------------------------------------------------------

def _reset_mlx_memory() -> int:
    mx.clear_cache()
    mx.reset_peak_memory()
    return mx.get_cache_memory()


def prefill(model, tokens, step, cache):
    """Chunked prefill, same per-chunk eval/clear_cache as mlx_lm generate_step.
    Returns last-position logits (lazy)."""
    n = tokens.shape[1]
    for i in range(0, n, step):
        out = model(tokens[:, i:i + step], cache=cache)
        if i + step < n:
            mx.eval([c.state for c in cache])
            mx.clear_cache()
    return out[:, -1, :]


def timed_prefill(model, tokens, step, next_tok):
    """Returns (row fields, decode logits)."""
    cache = make_prompt_cache(model)
    cache_before = _reset_mlx_memory()
    t0 = sync()
    last = prefill(model, tokens, step, cache)
    t_kv = sync(last, [c.state for c in cache])
    kv_bytes = cache_state_bytes(cache)
    logits = model(next_tok, cache=cache)
    t_dec = sync(logits)
    row = {"t0_ns": t0, "kv_ready_ms": ms(t0, t_kv), "decode_ms": ms(t_kv, t_dec),
           "kv_bytes": kv_bytes,
           "mlx_peak_bytes": mx.get_peak_memory(), "mlx_cache_bytes_before": cache_before}
    return row, logits


def timed_restore(model, path, next_tok):
    cache_before = _reset_mlx_memory()
    t0 = sync()
    cache = load_prompt_cache(path)
    t_ret = now_ns()
    t_kv = sync([c.state for c in cache])
    kv_bytes = cache_state_bytes(cache)
    logits = model(next_tok, cache=cache)
    t_dec = sync(logits)
    row = {"t0_ns": t0, "load_returned_ms": ms(t0, t_ret), "kv_ready_ms": ms(t0, t_kv),
           "decode_ms": ms(t_kv, t_dec), "kv_bytes": kv_bytes,
           "mlx_peak_bytes": mx.get_peak_memory(), "mlx_cache_bytes_before": cache_before}
    return row, logits


# --- main ---------------------------------------------------------------------------

def main():
    args = parse_args()
    install_sigterm_handler()
    do_cold = not args.no_cold
    if do_cold and not kvio.purge_available():
        user = os.environ.get("USER", "<you>")
        sys.exit("cold mode needs passwordless `sudo -n /usr/sbin/purge`, which is not configured.\n"
                 "Either rerun with --no-cold, or add it yourself:\n"
                 f"  sudo visudo -f /etc/sudoers.d/purge   # line: {user} ALL=(root) NOPASSWD: /usr/sbin/purge")

    model, _, config, snapshot = load_model(args.model)
    bpt_expected = expected_kv_bytes_per_token(config)
    est_write = sum(n * bpt_expected + (1 << 20) for n in args.n)
    budget = kvio.WriteBudget(args.max_write_gb)
    budget.check(est_write)  # fail before doing anything

    run = RunDir(args.name)
    print(f"results -> {run.path}")
    modes = ["recompute", "warm"] + (["cold", "recompute_postpurge"] if do_cold else [])
    log = CsvLog(run.file("runs.csv"), FIELDS)
    failures: list[str] = []
    refs = {}
    meta_extra = {
        "model": args.model, "snapshot": str(snapshot),
        "config": {k: config.get(k) for k in ("num_hidden_layers", "num_key_value_heads",
                                               "num_attention_heads", "hidden_size", "head_dim",
                                               "torch_dtype", "vocab_size", "quantization")},
        "kv_bytes_per_token_expected": bpt_expected,
        "prefill_step": args.prefill_step, "warmup": args.warmup, "reps": args.reps,
        "modes_order_per_rep": modes, "purge_cmd": kvio.PURGE_CMD if do_cold else None,
        "timing_points": "t0/t_kv_ready/t_decode after mx.eval+mx.synchronize; see bench docstring",
    }

    with kvio.KVTempDir() as tmp, Sampler(run.file("samples.csv"), args.sampler_hz):
        meta_extra["kv_tmp_dir"] = tmp
        try:
            # Reference pass per N: assertion (a), reference logits, write KV file once.
            mx.random.seed(args.seed)
            for n in args.n:
                tokens = mx.random.randint(0, config["vocab_size"], (1, n))
                mx.eval(tokens)
                cache = make_prompt_cache(model)
                last = prefill(model, tokens, args.prefill_step, cache)
                mx.eval(last, [c.state for c in cache])
                bpt = cache_state_bytes(cache) / n
                dtype = cache_dtype(cache)
                assert bpt == bpt_expected, (
                    f"(a) N={n}: measured {bpt} B/token != config {bpt_expected} B/token")
                next_tok = mx.argmax(last, axis=-1, keepdims=True)
                path = os.path.join(tmp, f"kv_n{n}.safetensors")
                t_w = now_ns()
                fbytes = kvio.save_cache_uncached(path, cache, budget, n * bpt_expected + (1 << 20))
                write_ms = ms(t_w, now_ns())
                ref_logits = model(next_tok, cache=cache)
                mx.eval(ref_logits)
                refs[n] = dict(tokens=tokens, next_tok=next_tok, logits=ref_logits, path=path,
                               file_bytes=fbytes)
                meta_extra.setdefault("reference", {})[n] = {
                    "kv_bytes_per_token_measured": bpt, "kv_dtype": dtype,
                    "file_bytes": fbytes, "write_ms_nocache_fullfsync": write_ms,
                    "resident_after_write": kvio.resident_fraction(path)}
                del cache, last
                print(f"N={n}: (a) ok, {bpt:.0f} B/token {dtype}, file {fbytes} B, "
                      f"write {write_ms:.1f} ms")
            run.write_json("meta.json", collect(vars(args), **meta_extra))

            for n in args.n:
                r = refs[n]
                for _ in range(args.warmup):
                    timed_prefill(model, r["tokens"], args.prefill_step, r["next_tok"])
                    timed_restore(model, r["path"], r["next_tok"])

                for rep in range(args.reps):
                    for mode in modes:
                        row = {"n": n, "rep": rep, "mode": mode, "valid": True,
                               "file_bytes": r["file_bytes"]}
                        if mode in ("cold", "recompute_postpurge"):
                            row["purge_ms"] = kvio.purge()
                        if mode == "warm":  # untimed read so every page is resident
                            c = load_prompt_cache(r["path"])
                            mx.eval([x.state for x in c])
                            del c
                        if mode in ("warm", "cold"):
                            row["resident_before"] = kvio.resident_fraction(r["path"])
                            if mode == "cold":
                                row["valid"] = row["resident_before"] == 0.0
                            t, logits = timed_restore(model, r["path"], r["next_tok"])
                        else:
                            t, logits = timed_prefill(model, r["tokens"], args.prefill_step,
                                                      r["next_tok"])
                        row.update(t)
                        row["logits_match"] = mx.array_equal(logits, r["logits"]).item()
                        if mode in ("warm", "cold") and not row["logits_match"]:
                            failures.append(f"(b) N={n} rep={rep} {mode}: logits differ from recompute")
                        log.write(row)
                        del logits
                    print(f"N={n} rep {rep + 1}/{args.reps} done")
        finally:
            log.close()

    summary = summarize(log.rows, args.n, modes)
    if do_cold:
        for n in args.n:
            s = summary["per_n"][n]
            if s.get("cold", {}).get("count", 0) == 0:
                failures.append(f"(c) N={n}: no valid cold rep (residency never reached 0)")
            elif s["cold"]["kv_ready_ms_median"] <= s["warm"]["kv_ready_ms_median"]:
                failures.append(f"(c) N={n}: cold median {s['cold']['kv_ready_ms_median']:.2f} ms "
                                f"<= warm median {s['warm']['kv_ready_ms_median']:.2f} ms")
    summary["failures"] = failures
    summary["write_bytes_total"] = budget.written
    run.write_json("summary.json", summary)
    md = render_md(summary, args, modes)
    with open(run.file("summary.md"), "w") as f:
        f.write(md)
    print(md)
    if failures:
        print("ASSERTION FAILURES:\n  " + "\n  ".join(failures), file=sys.stderr)
        sys.exit(1)


def _stats(xs):
    return {"median": statistics.median(xs), "min": min(xs), "max": max(xs)} if xs else {}


def summarize(rows, ns, modes):
    per_n = {}
    for n in ns:
        per_n[n] = {}
        for mode in modes:
            rs = [r for r in rows if r["n"] == n and r["mode"] == mode]
            ok = [r for r in rs if r["valid"]]
            kv, dec = _stats([r["kv_ready_ms"] for r in ok]), _stats([r["decode_ms"] for r in ok])
            per_n[n][mode] = {"count": len(ok), "invalid": len(rs) - len(ok),
                              **{f"kv_ready_ms_{k}": v for k, v in kv.items()},
                              **{f"decode_ms_{k}": v for k, v in dec.items()}}
            if mode in ("warm", "cold") and rs:
                per_n[n][mode]["resident_before_min"] = min(r["resident_before"] for r in rs)
                per_n[n][mode]["resident_before_max"] = max(r["resident_before"] for r in rs)
                per_n[n][mode]["load_returned_ms_median"] = statistics.median(
                    r["load_returned_ms"] for r in rs)
        if "recompute_postpurge" in modes:
            a = per_n[n]["recompute"]["kv_ready_ms_median"]
            b = per_n[n]["recompute_postpurge"]["kv_ready_ms_median"]
            per_n[n]["purge_effect_on_recompute"] = {
                "recompute_median_ms": a, "postpurge_median_ms": b, "ratio": b / a}
    return {"per_n": per_n}


def render_md(summary, args, modes):
    lines = [f"# Phase 1 summary — {args.model}", "",
             f"prefill_step={args.prefill_step}, reps={args.reps}, warmup={args.warmup}", "",
             "| N | mode | valid/total | kv_ready ms median [min, max] | decode ms median |",
             "|---|---|---|---|---|"]
    for n, per in summary["per_n"].items():
        for mode in modes:
            s = per[mode]
            if not s["count"]:
                lines.append(f"| {n} | {mode} | 0/{s['invalid']} | – | – |")
                continue
            lines.append(f"| {n} | {mode} | {s['count']}/{s['count'] + s['invalid']} | "
                         f"{s['kv_ready_ms_median']:.2f} [{s['kv_ready_ms_min']:.2f}, "
                         f"{s['kv_ready_ms_max']:.2f}] | {s['decode_ms_median']:.2f} |")
    if "recompute_postpurge" in modes:
        lines += ["", "## Purge effect on recompute (weights evicted?)", "",
                  "| N | recompute median ms | after purge median ms | ratio |", "|---|---|---|---|"]
        for n, per in summary["per_n"].items():
            e = per["purge_effect_on_recompute"]
            lines.append(f"| {n} | {e['recompute_median_ms']:.2f} | {e['postpurge_median_ms']:.2f} "
                         f"| {e['ratio']:.3f} |")
    lines += ["", f"KV bytes written: {summary['write_bytes_total']}",
              "Assertions: " + ("all passed" if not summary["failures"] else
                                "; ".join(summary["failures"]))]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
