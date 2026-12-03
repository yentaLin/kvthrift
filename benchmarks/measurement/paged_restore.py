"""Phase 1b: paged KV restore and KV write cost, laid out like vllm-metal's fs tier.

    # step 1 (design B2): every layout x chunk size x write mode, 1 thread, sequential
    uv run python -m benchmarks.measurement.paged_restore --model REPO --n 256 1024 2048 --reps 5
    # step 2: the engine-like configuration, threads x read order
    uv run python -m benchmarks.measurement.paged_restore --model REPO --layouts per_chunk \
        --blocks-per-chunk 1 --write-modes buffered --threads 1 4 --orders seq shuffled

vllm-metal's fs tier (upstream vllm/v1/kv_offload/tiering/fs) stores one file per chunk
of blocks_per_chunk blocks, written to <path>.tmp with os.write and os.replace'd, with
buffered I/O on macOS (no O_DIRECT), and loads with os.readv on a thread pool. Here:

KV bytes. A block is --block-tokens tokens (16, the vllm-metal kernel block size; the
runtime value per model is model_runner._paged_block_size, confirm before formal runs).
A block's bytes are all layers' K and V for its tokens, laid out (layers, K/V, kv_heads,
block_tokens, head_dim) FP16. N must be a multiple of --block-tokens (the engine
offloads full blocks only).

Layouts. single: one file, chunk j at offset j * chunk_bytes, read with os.preadv at that
offset. per_chunk: one file per chunk (fs tier).

Write rows (kind=write, timed): every chunk file written from host bytes. Modes:
  buffered       open .tmp, os.write, close, os.replace; no fsync (fs tier on macOS)
  nocache_fsync  F_NOCACHE fd, os.write, F_FULLFSYNC, close, os.replace (this harness)
Recorded: write_ms, files, bytes, process diskio_byteswritten delta (bytes the kernel
attributed to us so far: buffered writes may reach the SSD later), mean page-cache
residency of the files after the write, system free and compressor pages before/after.
d2h_ms (MLX cache -> host bytes, once per N) is in meta.reference.
Every byte written is charged to --max-write-gb; files live in KVTempDir.

Read rows (kind=read, timed; benchmarks.measurement.harness.measure end points):
  t0 -> t_io     every chunk read into one preallocated host buffer (--threads I/O
                 threads; threads never touch MLX, rule 4); chunk order seq | shuffled
  t_io -> t_kv   main thread: reorder blocks into per-layer K/V, mx.array, KVCache.state,
                 eval (the scatter: an mlx_lm contiguous cache stands in for the paged pool)
  t_kv -> t_tok1, t_tok2   decode1 / decode2 with the reference continuation
States: paged_warm (all files read first, residency 1 required) and paged_cold
(sudo -n purge, residency 0 required). Assertion (b): decode logits bitwise equal to
the reference. Validity is the idle-baseline rule set (benchmarks.measurement.harness.validity).

Reads do not depend on the write mode, so per (N, layout, chunk size) the files are
written once per write mode and the reads use the last ones.
"""

import argparse
import itertools
import os
import random
import sys

import mlx.core as mx
import numpy as np
from mlx_lm.models.cache import KVCache

from benchmarks.measurement.recompute_vs_restore import _f, _stats
from benchmarks.measurement.harness import kvio, measure, validity, vmstat
from benchmarks.measurement.harness.paged_io import files_of, plan, read_chunks, write_files
from benchmarks.measurement.harness.meta import collect, end_state
from benchmarks.measurement.harness.model import (WIRED_POLICIES, apply_wired_limit, expected_kv_bytes_per_token,
                           load_config, load_model)
from benchmarks.measurement.harness.preflight import gate
from benchmarks.measurement.harness.runner import CsvLog, RunDir, Sampler, install_sigterm_handler
from benchmarks.measurement.harness.timing import ms, now_ns, sync

LAYOUTS = ("single", "per_chunk")
WRITE_MODES = ("buffered", "nocache_fsync")
ORDERS = ("seq", "shuffled")
FIELDS = (["kind", "n", "layout", "blocks_per_chunk", "write_mode", "state", "threads",
           "order", "rep", "mode", "files", "bytes", "t0_ns", "t_end_ns", "write_ms",
           "diskio_written_delta", "resident_after_write", "free_pages_before",
           "free_pages_after", "compressor_pages_before", "compressor_pages_after",
           "io_ms", "assemble_ms", "kv_ready_ms", "decode1_ms", "decode2_ms",
           "e2e_first_token_ms", "purge_rc", "purge_ms", "resident_before", "prep_ok",
           "logits1_match", "logits2_match", *measure.THERMAL_FIELDS,
           *validity.BOUNDARY_FIELDS])


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="mlx-community/Llama-3.2-1B-Instruct-4bit")
    ap.add_argument("--n", type=int, nargs="+", default=[256, 1024, 2048])
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--block-tokens", type=int, default=16)
    ap.add_argument("--layouts", nargs="+", choices=LAYOUTS, default=list(LAYOUTS))
    ap.add_argument("--blocks-per-chunk", type=int, nargs="+", default=[1, 4, 16])
    ap.add_argument("--write-modes", nargs="+", choices=WRITE_MODES, default=list(WRITE_MODES))
    ap.add_argument("--threads", type=int, nargs="+", default=[1])
    ap.add_argument("--orders", nargs="+", choices=ORDERS, default=["seq"])
    ap.add_argument("--no-cold", action="store_true")
    ap.add_argument("--prefill-step", type=int, default=2048)
    ap.add_argument("--max-write-gb", type=float, default=5.0)
    ap.add_argument("--wired-limit", choices=WIRED_POLICIES, default="max_recommended")
    ap.add_argument("--sampler-hz", type=float, default=10.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", default="paged_restore")
    ap.add_argument("--force", action="store_true")
    return ap.parse_args()


# --- host layout ---------------------------------------------------------------

def host_blocks(cache, block_tokens: int) -> tuple[np.ndarray, dict]:
    """(n_blocks, layers, 2, kv_heads, block_tokens, head_dim) FP16 host copy of the
    cache, block-major so a block's bytes are contiguous."""
    k0 = cache[0].state[0]
    if k0.dtype != mx.float16:
        raise TypeError(f"KV dtype {k0.dtype}: this bench handles FP16 KV only")
    _, heads, n, dim = k0.shape
    if n % block_tokens:
        raise ValueError(f"N={n} is not a multiple of --block-tokens {block_tokens}")
    kv = np.stack([np.stack([np.array(c.state[0][0]), np.array(c.state[1][0])])
                   for c in cache])                               # (L, 2, H, N, D)
    nb = n // block_tokens
    blocks = kv.reshape(len(cache), 2, heads, nb, block_tokens, dim).transpose(3, 0, 1, 2, 4, 5)
    return np.ascontiguousarray(blocks), {"layers": len(cache), "kv_heads": heads,
                                          "head_dim": dim, "n_blocks": nb}


def residency(paths: list[str]) -> float:
    sizes = [os.path.getsize(p) for p in paths]
    return sum(kvio.resident_fraction(p) * s for p, s in zip(paths, sizes)) / sum(sizes)


def assemble(buf: bytearray, shape: dict, block_tokens: int) -> list:
    """Host buffer (block-major) -> one mlx_lm KVCache per layer (contiguous)."""
    L, H, D, nb = shape["layers"], shape["kv_heads"], shape["head_dim"], shape["n_blocks"]
    a = np.frombuffer(buf, dtype=np.float16).reshape(nb, L, 2, H, block_tokens, D)
    a = a.transpose(1, 2, 3, 0, 4, 5).reshape(L, 2, H, nb * block_tokens, D)
    cache = []
    for layer in range(L):
        c = KVCache()
        c.state = (mx.array(np.ascontiguousarray(a[layer, 0]))[None],
                   mx.array(np.ascontiguousarray(a[layer, 1]))[None])
        cache.append(c)
    return cache


# --- rows ------------------------------------------------------------------------

def write_row(p, host, write_mode, budget) -> dict:
    paths = files_of(p)
    pr0 = vmstat.proc_rusage(os.getpid()) or {}
    vm0 = vmstat.vm_stats()
    th0 = vmstat.thermal()
    b0 = validity.snap()
    t0 = now_ns()
    nfiles = write_files(p, host, write_mode, budget)
    t1 = now_ns()
    b1 = validity.snap()
    th1 = vmstat.thermal()
    vm1 = vmstat.vm_stats()
    pr1 = vmstat.proc_rusage(os.getpid()) or {}
    return {"kind": "write", "mode": f"write_{write_mode}", "files": nfiles,
            "bytes": sum(nb for *_, nb in p), "t0_ns": t0, "t_end_ns": t1, "write_ms": ms(t0, t1),
            "diskio_written_delta": (pr1["diskio_byteswritten"] - pr0["diskio_byteswritten"])
            if pr0 and pr1 else None,
            "resident_after_write": residency(paths),
            "free_pages_before": vm0["free_count"], "free_pages_after": vm1["free_count"],
            "compressor_pages_before": vm0["compressor_page_count"],
            "compressor_pages_after": vm1["compressor_page_count"], "prep_ok": True,
            **validity.boundary_fields(b0, b1),
            **{f"{k}_{e}": th[k] for e, th in (("start", th0), ("end", th1)) for k in th}}


def read_row(model, ref, p, shape, block_tokens, threads, order_name, rng) -> dict:
    total = sum(nb for *_, nb in p)
    order = list(range(len(p)))
    if order_name == "shuffled":
        rng.shuffle(order)
    buf = bytearray(total)
    view = memoryview(buf)
    measure.reset_mlx_memory()
    sync()
    th0 = vmstat.thermal()
    b0 = validity.snap()
    t0 = sync()
    read_chunks(p, view, threads, order)
    t_io = now_ns()
    cache = assemble(buf, shape, block_tokens)
    t_kv = sync([c.state for c in cache])
    logits1, t_tok1 = measure._decode(model, cache, ref["tok1"])
    logits2, t_tok2 = measure._decode(model, cache, ref["tok2"])
    b1 = validity.snap()
    th1 = vmstat.thermal()
    return {"kind": "read", "files": len(files_of(p)), "bytes": total, "t0_ns": t0,
            "t_end_ns": t_tok2, "io_ms": ms(t0, t_io), "assemble_ms": ms(t_io, t_kv),
            "kv_ready_ms": ms(t0, t_kv), "decode1_ms": ms(t_kv, t_tok1),
            "decode2_ms": ms(t_tok1, t_tok2), "e2e_first_token_ms": ms(t0, t_tok1),
            "logits1_match": mx.array_equal(logits1, ref["logits1"]).item(),
            "logits2_match": mx.array_equal(logits2, ref["logits2"]).item(),
            **validity.boundary_fields(b0, b1),
            **{f"{k}_{e}": th[k] for e, th in (("start", th0), ("end", th1)) for k in th}}


def main():
    args = parse_args()
    install_sigterm_handler()
    do_cold = not args.no_cold
    pre = gate([args.model], cold=do_cold, force=args.force)
    if do_cold and pre["checks"]["purge_available"]["status"] != "PASS":
        sys.exit("cold reads need passwordless `sudo -n /usr/sbin/purge`; use --no-cold or configure it")
    run_class = pre["run_class"]
    config = load_config(args.model)
    bpt = expected_kv_bytes_per_token(config)
    bad = [n for n in args.n if n % args.block_tokens]
    if bad:
        sys.exit(f"N {bad} not multiples of --block-tokens {args.block_tokens}")
    configs = list(itertools.product(args.layouts, args.blocks_per_chunk))
    est = sum(n * bpt for n in args.n) * len(configs) * len(args.write_modes)
    budget = kvio.WriteBudget(args.max_write_gb)
    budget.check(int(est))
    states = ["paged_warm"] + (["paged_cold"] if do_cold else [])
    read_units = list(itertools.product(states, args.threads, args.orders))

    run = RunDir(args.name, run_class)
    print(f"results -> {run.path}  (planned KV writes {est / 1e9:.2f} GB)")
    rng = random.Random(args.seed)
    meta = {"run_class": run_class, "preflight": pre, "model": args.model,
            "block_tokens": args.block_tokens, "configs": configs,
            "write_modes": args.write_modes, "read_units": read_units, "reps": args.reps,
            "kv_bytes_per_token_expected": bpt, "prefill_step": args.prefill_step,
            "engine_reference": "vllm upstream tiering/fs (one file per chunk, .tmp + "
                                "os.replace, buffered on macOS, os.readv, thread pool)",
            "assembly": "contiguous mlx_lm KVCache per layer stands in for the paged pool"}
    log = CsvLog(run.file("runs.csv"), FIELDS)
    failures = []
    with kvio.KVTempDir() as tmp, Sampler(run.file("samples.csv"), args.sampler_hz):
        meta["wired_limit"] = apply_wired_limit(args.wired_limit)
        t_load0 = now_ns()
        model, _, config, snapshot = load_model(args.model)
        meta["model_load_window_ns"] = [t_load0, now_ns()]
        meta["snapshot"] = str(snapshot)
        try:
            mx.random.seed(args.seed)
            for n in args.n:
                tokens = mx.random.randint(0, config["vocab_size"], (1, n))
                mx.eval(tokens)
                holder = {}

                def grab(cache):
                    t = now_ns()
                    holder["blocks"], holder["shape"] = host_blocks(cache, args.block_tokens)
                    return {"d2h_ms": ms(t, now_ns())}

                ref, info = measure.reference_cache(model, tokens, args.prefill_step,
                                                    before_decode=grab)
                assert info["kv_bytes"] / n == bpt, f"(a) N={n}: {info['kv_bytes'] / n} != {bpt}"
                shape = holder["shape"]
                block_bytes = holder["blocks"][0].nbytes
                host = memoryview(holder["blocks"].reshape(-1).view(np.uint8))
                meta.setdefault("reference", {})[n] = {**shape, "block_bytes": block_bytes,
                                                      "d2h_ms": info["d2h_ms"]}
                print(f"N={n}: (a) ok, {shape['n_blocks']} blocks of {block_bytes} B")
                for layout, bpc in configs:
                    p = plan(tmp, n, layout, bpc, shape["n_blocks"], block_bytes)
                    tag = {"n": n, "layout": layout, "blocks_per_chunk": bpc}
                    for wm in args.write_modes:
                        log.write({**tag, "write_mode": wm, **write_row(p, host, wm, budget)})
                    paths = files_of(p)
                    for path in paths:                      # warmup: untimed warm read
                        with open(path, "rb") as f:
                            f.read()
                    read_row(model, ref, p, shape, args.block_tokens, 1, "seq", rng)
                    for rep in range(args.reps):
                        for state, threads, order in rng.sample(read_units, len(read_units)):
                            row = {**tag, "kind": "read", "state": state, "threads": threads,
                                   "order": order, "rep": rep, "mode": state}
                            if state == "paged_cold":
                                row["purge_rc"], row["purge_ms"] = kvio.purge()
                            else:
                                for path in paths:
                                    with open(path, "rb") as f:
                                        f.read()
                            row["resident_before"] = residency(paths)
                            row.update(read_row(model, ref, p, shape, args.block_tokens,
                                                threads, order, rng))
                            row["prep_ok"] = (row["resident_before"] == 1.0 if state == "paged_warm"
                                              else row["resident_before"] == 0.0
                                              and row.get("purge_rc") == 0)
                            if not (row["logits1_match"] and row["logits2_match"]):
                                failures.append(f"(b) N={n} {layout} c{bpc} {state} t{threads} "
                                                f"{order} rep {rep}: logits differ")
                            log.write(row)
                    for path in paths:
                        os.remove(path)
                    print(f"N={n} {layout} blocks/chunk={bpc}: done")
        finally:
            log.close()
            run.write_json("meta.json", collect(vars(args), **meta))

    rows = validity.validate(log.rows, run.file("samples.csv"), run_class=run_class,
                             sampler_hz=args.sampler_hz)
    vlog = CsvLog(run.file("runs_validated.csv"), FIELDS + validity.VALIDATED_FIELDS + ["valid"])
    for r in rows:
        vlog.write(r)
    vlog.close()
    summary = summarize(rows)
    summary.update(run_class=run_class, failures=failures, write_bytes_total=budget.written,
                   validity_counts={v: sum(r["validity"] == v for r in rows)
                                    for v in ("valid", "invalid", "unknown")},
                   end_state=end_state())
    run.write_json("summary.json", summary)
    md = render_md(summary, args)
    with open(run.file("summary.md"), "w") as f:
        f.write(md)
    print(md)
    if failures:
        print("ASSERTION FAILURES:\n  " + "\n  ".join(failures), file=sys.stderr)
        sys.exit(1)


def summarize(rows):
    """Per configuration: statistics over valid + prep_ok rows."""
    writes, reads = {}, {}
    for r in rows:
        if r["kind"] == "write":
            key = f"{r['n']}|{r['layout']}|{r['blocks_per_chunk']}|{r['write_mode']}"
            writes[key] = {k: r[k] for k in ("n", "layout", "blocks_per_chunk", "write_mode",
                                             "files", "bytes", "write_ms", "diskio_written_delta",
                                             "resident_after_write", "validity")}
    keys = sorted({(r["n"], r["layout"], r["blocks_per_chunk"], r["state"], r["threads"],
                    r["order"]) for r in rows if r["kind"] == "read"})
    for k in keys:
        rs = [r for r in rows if r["kind"] == "read" and (r["n"], r["layout"], r["blocks_per_chunk"],
                                                           r["state"], r["threads"], r["order"]) == k]
        ok = [r for r in rs if r["valid"] and r["prep_ok"]]
        reads["|".join(map(str, k))] = {
            "n": k[0], "layout": k[1], "blocks_per_chunk": k[2], "state": k[3], "threads": k[4],
            "order": k[5], "used": len(ok), "total": len(rs), "files": rs[0]["files"],
            **{m: _stats([r[m] for r in ok]) for m in
               ("io_ms", "assemble_ms", "kv_ready_ms", "e2e_first_token_ms")}}
    return {"writes": writes, "reads": reads}


def render_md(summary, args):
    L = [f"# Phase 1b summary — {args.model}", ""]
    if summary["run_class"] != "formal":
        L += [f"> **RUN CLASS: {summary['run_class'].upper()}.** Exploratory only.", ""]
    vc = summary["validity_counts"]
    L += [f"block_tokens={args.block_tokens}, reps={args.reps}. Rows: {vc['valid']} valid, "
          f"{vc['invalid']} invalid, {vc['unknown']} unknown.", "", "## Writes (one per row)", "",
          "| N | layout | blocks/chunk | write mode | files | MB | write ms | diskio written MB "
          "| resident after |", "|---|---|---|---|---|---|---|---|---|"]
    for w in summary["writes"].values():
        L.append(f"| {w['n']} | {w['layout']} | {w['blocks_per_chunk']} | {w['write_mode']} | "
                 f"{w['files']} | {w['bytes'] / 1e6:.1f} | {_f(w['write_ms'])} | "
                 f"{_f((w['diskio_written_delta'] or 0) / 1e6, 1)} | {_f(w['resident_after_write'], 3)} |")
    L += ["", "## Reads (valid + prep_ok rows)", "",
          "| N | layout | blocks/chunk | state | threads | order | used/total | io ms med "
          "| assemble ms med | kv_ready ms med | e2e ms med [p90] |", "|---" * 11 + "|"]
    for s in summary["reads"].values():
        med = lambda k: _f(s[k]["median"]) if s[k] else "–"
        e2e = s["e2e_first_token_ms"]
        L.append(f"| {s['n']} | {s['layout']} | {s['blocks_per_chunk']} | {s['state']} | "
                 f"{s['threads']} | {s['order']} | {s['used']}/{s['total']} | {med('io_ms')} | "
                 f"{med('assemble_ms')} | {med('kv_ready_ms')} | "
                 f"{_f(e2e['median']) + ' [' + _f(e2e['p90']) + ']' if e2e else '–'} |")
    L += ["", f"KV bytes written: {summary['write_bytes_total']}",
          "Assertions: " + ("all passed" if not summary["failures"] else "; ".join(summary["failures"]))]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
