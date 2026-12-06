"""Phase 3 F4: how much does the macOS memory compressor shrink KV cache pages?

    uv run python -m benchmarks.measurement.kv_compress --model mlx-community/Llama-3.1-8B-Instruct-4bit \
        --data data/wildchat/data/train-00000-of-00014.parquet

Why: if the OS compressor cannot shrink KV, KV the server keeps under pressure leaves
DRAM as full-size swap writes, while the server itself could drop it or write it at
8 bits. mzCache reports zRAM saving 0.2-9.3 % on KV (Android); this checks macOS.

Stage A (this process, MLX): prefill --n tokens of real WildChat text, take the FP16
cache in the vllm fs-tier block layout (benchmarks.measurement.paged_restore.host_blocks), and,
for --kv-bits 8, the same cache quantized (mlx_lm to_quantized, all state arrays). A
random payload of the FP16 size is the incompressible control. The model is freed.

Stage B, offline: every 16 KiB page of each payload through libcompression LZ4, LZFSE
and ZLIB (benchmarks.measurement.harness.pagecomp) -> offline.csv. The kernel's WKdm codecs are not exposed;
these are the proxy.

Stage C, live (--skip-live to omit), per payload in the order given: the payload is
written to a temp file (counted against --max-write-gb, deleted after), a holder
process (benchmarks.measurement.harness.hog --payload, idle, --hold-gib) maps it, tiled; after --settle-s a
second hog climbs a staircase until warning pressure (hog safety limits apply) and
releases. Counters are read before the staircase and --after-s after its release: the
pressure hog's own pages have left the compressor by then, while the holder's idle
pages stay compressed until touched, so the deltas are mostly the holder's:
  live_ratio = delta total_uncompressed_pages_in_compressor / delta compressor_page_count
Also logged: compressions, swapouts (bytes), device writes (benchmarks.measurement.harness.vmstat.disk_io), the
holder's footprint before / after. The deltas are system-wide: background processes
add noise, which is why the random control runs in the same session.

Outputs: offline.csv, live.csv, holder_<payload>.csv, pressure_<payload>.csv,
samples.csv, meta.json, summary.json, summary.md.
"""

import argparse
import os
import sys
import time

import mlx.core as mx
import numpy as np
from mlx.utils import tree_flatten
from mlx_lm.models.cache import make_prompt_cache

from benchmarks.measurement.wildchat_reuse import load_conversations
from benchmarks.measurement.paged_restore import host_blocks
from benchmarks.measurement.harness import hog as hoglib
from benchmarks.measurement.harness import kvio, measure, pagecomp, vmstat
from benchmarks.measurement.harness.meta import collect, end_state
from benchmarks.measurement.harness.model import load_model
from benchmarks.measurement.harness.preflight import gate
from benchmarks.measurement.harness.runner import CsvLog, RunDir, Sampler, install_sigterm_handler

OFFLINE_FIELDS = ["payload", "bytes", "algorithm", "pages", "ratio", "saved_frac",
                  "incompressible_frac", "half_or_better_frac"]
LIVE_FIELDS = ["payload", "hold_gib", "pressure_exit", "pressure_reason", "pressure_max",
               "compressions_delta", "compressor_pages_delta", "uncompressed_pages_delta",
               "live_ratio", "swapout_bytes", "disk_write_bytes", "holder_footprint_before",
               "holder_footprint_after", "seconds"]


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="mlx-community/Llama-3.1-8B-Instruct-4bit")
    ap.add_argument("--data", type=str, nargs="+", required=True, help="WildChat .parquet / .jsonl")
    ap.add_argument("--n", type=int, default=2048, help="prompt tokens (multiple of 16)")
    ap.add_argument("--kv-bits", type=int, nargs="+", default=[16, 8], choices=[16, 8, 4])
    ap.add_argument("--payloads", nargs="+", default=None,
                    help="live order; default: kv_fp16, kv_q<bits>..., random")
    ap.add_argument("--max-pages", type=int, default=None, help="offline: sample this many pages")
    ap.add_argument("--skip-live", action="store_true")
    ap.add_argument("--hold-gib", type=float, default=2.0)
    ap.add_argument("--staircase", type=float, nargs=3, default=[0.5, 5.0, 10.0],
                    metavar=("STEP_GIB", "DWELL_S", "MAX_GIB"))
    ap.add_argument("--stop-after-warn-steps", type=int, default=2)
    ap.add_argument("--settle-s", type=float, default=10.0)
    ap.add_argument("--after-s", type=float, default=5.0)
    ap.add_argument("--between-s", type=float, default=20.0)
    ap.add_argument("--max-write-gb", type=float, default=5.0)
    ap.add_argument("--max-swap-gb", type=float, default=8.0)
    ap.add_argument("--max-swapout-gb", type=float, default=6.0)
    ap.add_argument("--sampler-hz", type=float, default=10.0)
    ap.add_argument("--name", default="phase3_f4")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)
    if args.n % 16:
        ap.error("--n must be a multiple of 16")
    return args


def prompt_ids(tokenizer, paths: list[str], n: int) -> list[int]:
    """First n tokens of WildChat text, conversations concatenated in file order."""
    from pathlib import Path
    ids: list[int] = []
    for conv in load_conversations([Path(p) for p in paths], 2000):
        text = "\n\n".join(m["content"] for m in conv.get("conversation") or [] if m.get("content"))
        ids += tokenizer.encode(text + "\n\n")
        if len(ids) >= n:
            return ids[:n]
    raise SystemExit(f"--data holds fewer than {n} tokens")


def random_payload(size: int) -> bytes:
    """Incompressible control, seeded. numpy, not random.randbytes: that builds one
    size*8-bit int and overflows above 256 MiB."""
    return np.random.default_rng(0).bytes(size)


def state_bytes(cache) -> bytes:
    """Every state array of every layer, in order (quantized: data, scales, biases)."""
    return b"".join(np.array(a).tobytes() for _, a in tree_flatten([c.state for c in cache]))


def build_payloads(args) -> tuple[dict, dict]:
    model, tokenizer, config, _ = load_model(args.model)
    tokens = mx.array([prompt_ids(tokenizer, args.data, args.n)])
    out, info = {}, {}
    for bits in args.kv_bits:
        cache = make_prompt_cache(model)
        measure.prefill(model, tokens, 512, cache, logits="last")
        mx.eval([c.state for c in cache])
        if bits == 16:
            out["kv_fp16"] = host_blocks(cache, 16)[0].tobytes()
        else:
            measure.quantize_cache(cache, bits)
            mx.eval([c.state for c in cache])
            out[f"kv_q{bits}"] = state_bytes(cache)
        del cache
        mx.clear_cache()
    out["random"] = random_payload(len(out.get("kv_fp16") or next(iter(out.values()))))
    info = {name: len(b) for name, b in out.items()}
    del model
    mx.clear_cache()
    return out, info


def snap() -> dict:
    st = vmstat.vm_stats()
    return {"t": time.monotonic(), "compressions": st["compressions"],
            "compressor_pages": st["compressor_page_count"],
            "uncompressed_pages": st["total_uncompressed_pages_in_compressor"],
            "swapouts": st["swapouts"], **vmstat.disk_io()}


def live_row(name, args, before, after, holder_rows, pressure_rows, exit_code) -> dict:
    hold = [r for r in holder_rows if r["state"] == "hold"]
    t_press = pressure_rows[0]["t_ns"] if pressure_rows else None
    pre = [r for r in hold if t_press is None or r["t_ns"] <= t_press]
    fp_before = pre[-1]["footprint"] if pre else None
    d_comp = after["compressor_pages"] - before["compressor_pages"]
    d_unc = after["uncompressed_pages"] - before["uncompressed_pages"]
    last = pressure_rows[-1] if pressure_rows else {}
    return {"payload": name, "hold_gib": args.hold_gib, "pressure_exit": exit_code,
            "pressure_reason": last.get("reason", ""),
            "pressure_max": max((r["pressure_level"] for r in pressure_rows), default=None),
            "compressions_delta": after["compressions"] - before["compressions"],
            "compressor_pages_delta": d_comp, "uncompressed_pages_delta": d_unc,
            "live_ratio": d_unc / d_comp if d_comp > 0 else None,
            "swapout_bytes": (after["swapouts"] - before["swapouts"]) * hoglib.PAGE,
            "disk_write_bytes": after["disk_write_bytes"] - before["disk_write_bytes"],
            "holder_footprint_before": fp_before,
            "holder_footprint_after": hold[-1]["footprint"] if hold else None,
            "seconds": after["t"] - before["t"]}


def run_live(name, data, args, run, tmp, budget, live: CsvLog):
    path = os.path.join(tmp, f"{name}.bin")
    budget.check(len(data))
    with open(path, "wb") as f:
        f.write(data)
    budget.charge(len(data))
    holder_csv, pressure_csv = run.file(f"holder_{name}.csv"), run.file(f"pressure_{name}.csv")
    steps = len(hoglib.staircase_targets(args.staircase[0], args.staircase[2]))
    timeout = steps * (args.staircase[1] + 5) + 60
    try:
        with hoglib.HogProcess(holder_csv, gib=args.hold_gib, payload=path,
                               max_swap_gb=args.max_swap_gb,
                               max_swapout_gb=args.max_swapout_gb) as holder:
            holder.wait_for(("hold",), 120)
            time.sleep(args.settle_s)
            before = snap()
            with hoglib.HogProcess(pressure_csv, staircase=args.staircase,
                                   stop_after_warn_steps=args.stop_after_warn_steps,
                                   max_swap_gb=args.max_swap_gb,
                                   max_swapout_gb=args.max_swapout_gb) as pressure:
                code = pressure.wait_exit(timeout)
            time.sleep(args.after_s)
            after = snap()
            if holder.exit_code() is not None:
                print(f"  holder exited early ({holder.exit_code()}): "
                      f"{(holder.last() or {}).get('reason')}")
    finally:
        os.remove(path)
    row = live_row(name, args, before, after, hoglib.read_rows(holder_csv),
                   hoglib.read_rows(pressure_csv), code)
    live.write(row)
    ratio = "–" if row["live_ratio"] is None else f"{row['live_ratio']:.2f}"
    print(f"  {name}: live ratio {ratio}, compressor +{row['compressor_pages_delta']} pages, "
          f"swapout {row['swapout_bytes'] / 2**20:.0f} MiB, pressure exit {code}")
    return row


def render(args, offline_rows, live_rows) -> str:
    L = [f"# F4 — KV pages and the macOS compressor ({args.model}, N = {args.n})", "",
         "## Offline, per 16 KiB page (libcompression)", "",
         "| payload | algorithm | ratio | saved | incompressible pages | pages ≤ half |",
         "|---|---|---|---|---|---|"]
    for r in offline_rows:
        L.append(f"| {r['payload']} | {r['algorithm']} | {r['ratio']:.3f} | {r['saved_frac']:.1%} | "
                 f"{r['incompressible_frac']:.1%} | {r['half_or_better_frac']:.1%} |")
    if live_rows:
        L += ["", f"## Live, holder {args.hold_gib} GiB under a staircase to warning", "",
              "| payload | live ratio | compressor pages + | swapout MiB | device writes MiB | "
              "holder footprint before → after GiB | pressure max | exit |",
              "|---|---|---|---|---|---|---|---|"]
        g = lambda b: "–" if b is None else f"{b / 2**30:.2f}"
        for r in live_rows:
            ratio = "–" if r["live_ratio"] is None else f"{r['live_ratio']:.2f}"
            L.append(f"| {r['payload']} | {ratio} | {r['compressor_pages_delta']} | "
                     f"{r['swapout_bytes'] / 2**20:.0f} | {r['disk_write_bytes'] / 2**20:.0f} | "
                     f"{g(r['holder_footprint_before'])} → {g(r['holder_footprint_after'])} | "
                     f"{r['pressure_max']} | {r['pressure_exit']} {r['pressure_reason']} |")
        L += ["", "Live deltas are system-wide; compare each KV payload with the random "
                  "control from the same run."]
    return "\n".join(L) + "\n"


def main(argv=None):
    args = parse_args(argv)
    install_sigterm_handler()
    pre = gate([args.model], cold=False, force=args.force)
    run = RunDir(args.name, pre["run_class"])
    print(f"results -> {run.path}")
    meta = {"run_class": pre["run_class"], "preflight": pre, "model": args.model}
    offline = CsvLog(run.file("offline.csv"), OFFLINE_FIELDS)
    live = CsvLog(run.file("live.csv"), LIVE_FIELDS)
    budget = kvio.WriteBudget(args.max_write_gb)
    try:
        with kvio.KVTempDir() as tmp, Sampler(run.file("samples.csv"), args.sampler_hz):
            payloads, sizes = build_payloads(args)
            meta["payload_bytes"] = sizes
            run.write_json("meta.json", collect(vars(args), **meta))
            for name, data in payloads.items():
                for algo in pagecomp.ALGORITHMS:
                    s = pagecomp.page_stats(data, algo, args.max_pages)
                    offline.write({"payload": name, "bytes": len(data), **s})
                print(f"offline {name}: " + ", ".join(
                    f"{r['algorithm']} {r['ratio']:.3f}" for r in offline.rows if r["payload"] == name))
            if not args.skip_live:
                order = args.payloads or list(payloads)
                for i, name in enumerate(order):
                    if i:
                        time.sleep(args.between_s)
                    run_live(name, payloads[name], args, run, tmp, budget, live)
    finally:
        offline.close()
        live.close()
    summary = {"offline": offline.rows, "live": live.rows, "kv_written_bytes": budget.written,
               "end_state": end_state()}
    run.write_json("summary.json", summary)
    text = render(args, offline.rows, live.rows)
    with open(run.file("summary.md"), "w") as f:
        f.write(text)
    print(text)


if __name__ == "__main__":
    sys.exit(main())
