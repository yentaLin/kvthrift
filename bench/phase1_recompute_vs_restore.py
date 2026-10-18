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
  (c) per N, median cold kv_ready_ms > median *valid* warm kv_ready_ms
(b) and (c) are checked after all CSVs are written; failures exit with status 1.

Preflight (harness.preflight) gates the start; --force runs anyway, labelled
run_class=forced (results dir suffix _FORCED), excluded from conclusions.

Validity (harness.validity): runs.csv is written live (raw). After the sampler stops,
runs_validated.csv adds validity = valid|invalid|unknown per row from the boundary
swap counters, sampled pressure / power, and (cold only) purge rc + zero residency.
Summaries use only validity == valid rows. Analysis must read runs_validated.csv.
"""

import argparse
import os
import statistics
import sys

import mlx.core as mx
from mlx_lm.models.cache import load_prompt_cache, make_prompt_cache

from harness import kvio, validity
from harness.meta import collect, end_state
from harness.preflight import gate
from harness.model import cache_dtype, cache_state_bytes, expected_kv_bytes_per_token, load_model
from harness.runner import CsvLog, RunDir, Sampler, install_sigterm_handler
from harness.timing import ms, now_ns, sync

FIELDS = ["n", "rep", "mode", "t0_ns", "t_end_ns", "load_returned_ms", "kv_ready_ms",
          "decode_ms", "purge_rc", "purge_ms", "resident_before", "logits_match", "kv_bytes",
          "file_bytes", "mlx_peak_bytes", "mlx_cache_bytes_before", *validity.BOUNDARY_FIELDS]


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
    ap.add_argument("--force", action="store_true",
                    help="run even if preflight fails; labelled run_class=forced")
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
    sync()
    b0 = validity.snap()
    t0 = sync()
    last = prefill(model, tokens, step, cache)
    t_kv = sync(last, [c.state for c in cache])
    kv_bytes = cache_state_bytes(cache)
    logits = model(next_tok, cache=cache)
    t_dec = sync(logits)
    b1 = validity.snap()
    row = {"t0_ns": t0, "t_end_ns": t_dec, **validity.boundary_fields(b0, b1),
           "kv_ready_ms": ms(t0, t_kv), "decode_ms": ms(t_kv, t_dec),
           "kv_bytes": kv_bytes,
           "mlx_peak_bytes": mx.get_peak_memory(), "mlx_cache_bytes_before": cache_before}
    return row, logits


def timed_restore(model, path, next_tok):
    cache_before = _reset_mlx_memory()
    sync()
    b0 = validity.snap()
    t0 = sync()
    cache = load_prompt_cache(path)
    t_ret = now_ns()
    t_kv = sync([c.state for c in cache])
    kv_bytes = cache_state_bytes(cache)
    logits = model(next_tok, cache=cache)
    t_dec = sync(logits)
    b1 = validity.snap()
    row = {"t0_ns": t0, "t_end_ns": t_dec, **validity.boundary_fields(b0, b1),
           "load_returned_ms": ms(t0, t_ret), "kv_ready_ms": ms(t0, t_kv),
           "decode_ms": ms(t_kv, t_dec), "kv_bytes": kv_bytes,
           "mlx_peak_bytes": mx.get_peak_memory(), "mlx_cache_bytes_before": cache_before}
    return row, logits


# --- main ---------------------------------------------------------------------------

def main():
    args = parse_args()
    install_sigterm_handler()
    do_cold = not args.no_cold
    pre = gate([args.model], cold=do_cold, force=args.force)
    if do_cold and pre["checks"]["purge_available"]["status"] != "PASS":
        user = os.environ.get("USER", "<you>")
        sys.exit("cold mode needs passwordless `sudo -n /usr/sbin/purge`, which is not configured.\n"
                 "Either rerun with --no-cold, or add it yourself:\n"
                 f"  sudo visudo -f /etc/sudoers.d/kvbench   # line: {user} ALL=(root) NOPASSWD: /usr/sbin/purge")
    run_class = pre["run_class"]

    model, _, config, snapshot = load_model(args.model)
    bpt_expected = expected_kv_bytes_per_token(config)
    est_write = sum(n * bpt_expected + (1 << 20) for n in args.n)
    budget = kvio.WriteBudget(args.max_write_gb)
    budget.check(est_write)  # fail before doing anything

    run = RunDir(args.name, run_class)
    print(f"results -> {run.path}")
    modes = ["recompute", "warm"] + (["cold", "recompute_postpurge"] if do_cold else [])
    log = CsvLog(run.file("runs.csv"), FIELDS)
    failures: list[str] = []
    refs = {}
    meta_extra = {
        "run_class": run_class, "preflight": pre,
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
                        row = {"n": n, "rep": rep, "mode": mode, "file_bytes": r["file_bytes"]}
                        if mode in ("cold", "recompute_postpurge"):
                            row["purge_rc"], row["purge_ms"] = kvio.purge()
                        if mode == "warm":  # untimed read so every page is resident
                            c = load_prompt_cache(r["path"])
                            mx.eval([x.state for x in c])
                            del c
                        if mode in ("warm", "cold"):
                            row["resident_before"] = kvio.resident_fraction(r["path"])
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

    rows = validity.validate(log.rows, run.file("samples.csv"), run_class=run_class,
                             sampler_hz=args.sampler_hz)
    vlog = CsvLog(run.file("runs_validated.csv"),
                  FIELDS + validity.VALIDATED_FIELDS + ["valid"])
    for row in rows:
        vlog.write(row)
    vlog.close()

    summary = summarize(rows, args.n, modes)
    summary["run_class"] = run_class
    summary["validity_counts"] = {v: sum(r["validity"] == v for r in rows)
                                  for v in ("valid", "invalid", "unknown")}
    reasons = {}
    for r in rows:
        for reason in filter(None, r["invalid_reasons"].split(";")):
            key = reason.split("=")[0]
            reasons[key] = reasons.get(key, 0) + 1
    summary["invalid_reason_counts"] = reasons
    summary["end_state"] = end_state()
    if do_cold:
        for n in args.n:
            s = summary["per_n"][n]
            if s.get("cold", {}).get("count", 0) == 0:
                failures.append(f"(c) N={n}: no valid cold rep (residency never reached 0)")
            elif s["warm"]["count"] == 0:
                failures.append(f"(c) N={n}: no valid warm rep to compare against")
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
                              "kv_ready_ms_median_all_rows": (statistics.median(
                                  r["kv_ready_ms"] for r in rs) if rs else None),
                              **{f"kv_ready_ms_{k}": v for k, v in kv.items()},
                              **{f"decode_ms_{k}": v for k, v in dec.items()}}
            if mode in ("warm", "cold") and rs:
                per_n[n][mode]["resident_before_min"] = min(r["resident_before"] for r in rs)
                per_n[n][mode]["resident_before_max"] = max(r["resident_before"] for r in rs)
                per_n[n][mode]["load_returned_ms_median"] = statistics.median(
                    r["load_returned_ms"] for r in rs)
        if "recompute_postpurge" in modes:
            a = per_n[n]["recompute"].get("kv_ready_ms_median")
            b = per_n[n]["recompute_postpurge"].get("kv_ready_ms_median")
            per_n[n]["purge_effect_on_recompute"] = {
                "recompute_median_ms": a, "postpurge_median_ms": b,
                "ratio": b / a if a and b else None}
    return {"per_n": per_n}


def render_md(summary, args, modes):
    lines = [f"# Phase 1 summary — {args.model}", ""]
    if summary["run_class"] != "formal":
        lines += [f"> **RUN CLASS: {summary['run_class'].upper()}.** Preflight failed and the run "
                  "was forced. Smoke check only; exclude from all conclusions.", ""]
    vc = summary["validity_counts"]
    lines += [f"prefill_step={args.prefill_step}, reps={args.reps}, warmup={args.warmup}", "",
              f"Rows: {vc['valid']} valid, {vc['invalid']} invalid, {vc['unknown']} unknown. "
              f"Reasons: {summary['invalid_reason_counts'] or 'none'}", "",
              "| N | mode | valid/total | kv_ready ms median [min, max] (valid) | decode ms median "
              "(valid) | kv_ready ms median, all rows (not for conclusions) |",
              "|---|---|---|---|---|---|"]
    for n, per in summary["per_n"].items():
        for mode in modes:
            s = per[mode]
            all_rows = s["kv_ready_ms_median_all_rows"]
            all_rows = f"{all_rows:.2f}" if all_rows is not None else "–"
            if not s["count"]:
                lines.append(f"| {n} | {mode} | 0/{s['invalid']} | – | – | {all_rows} |")
                continue
            lines.append(f"| {n} | {mode} | {s['count']}/{s['count'] + s['invalid']} | "
                         f"{s['kv_ready_ms_median']:.2f} [{s['kv_ready_ms_min']:.2f}, "
                         f"{s['kv_ready_ms_max']:.2f}] | {s['decode_ms_median']:.2f} | {all_rows} |")
    if "recompute_postpurge" in modes:
        lines += ["", "## Purge effect on recompute (weights evicted?)", "",
                  "| N | recompute median ms | after purge median ms | ratio |", "|---|---|---|---|"]
        for n, per in summary["per_n"].items():
            e = per["purge_effect_on_recompute"]
            f = lambda x, d=2: f"{x:.{d}f}" if x is not None else "–"
            lines.append(f"| {n} | {f(e['recompute_median_ms'])} | {f(e['postpurge_median_ms'])} "
                         f"| {f(e['ratio'], 3)} |")
    lines += ["", f"KV bytes written: {summary['write_bytes_total']}",
              "Assertions: " + ("all passed" if not summary["failures"] else
                                "; ".join(summary["failures"]))]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
