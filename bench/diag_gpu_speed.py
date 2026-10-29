"""Diagnostic: why does GPU speed differ ~20% between boots (and change within a boot)?

    uv run python -m bench.diag_gpu_speed --model mlx-community/Llama-3.1-8B-Instruct-4bit

Start it right after a reboot and leave the Mac alone for --duration-min (default 20).
Every --interval-s (default 10) it runs one probe set on the GPU and logs it with the
minutes since boot:
  prefill_ms_tok   prefill of --n random tokens on a fresh cache, per token (compute-bound)
  decode_ms        median of --decode-steps single-token decode steps (bandwidth-bound)
  matmul_tflops    --mm-size^2 fp16 matmul, 10 in a row (pure compute, no model)
  read_gbs         sum over a --copy-mib fp16 array (read-only memory bandwidth; no
                   output buffer, so no allocation or first-touch cost)
In parallel, separate processes (no MLX): the system sampler (harness.sampler: CPU,
memory, pressure, thermal) and harness.gpu_sampler (per-process GPU time from ioreg,
every --gpu-interval-s), so a change in speed can be matched to another process
starting or stopping GPU work. GPU clocks are not readable without sudo; run
`sudo powermetrics --samplers gpu_power -i 2000 -o <run dir>/powermetrics.txt` yourself
in another tab if you want them (CLAUDE.md rule 1: this script never calls sudo).

Outputs: probes.csv, gpu.csv, samples.csv, meta.json, summary.json / summary.md
(per-minute medians and the other processes' GPU share in that minute).
"""

import argparse
import os
import sys
import time

import mlx.core as mx
from mlx_lm.models.cache import make_prompt_cache

from harness import measure, vmstat
from harness.meta import boot_time, collect, end_state
from harness.model import WIRED_POLICIES, apply_wired_limit, load_model
from harness.preflight import REPO_ROOT, gate
from harness.runner import CsvLog, RunDir, Sampler, install_sigterm_handler
from harness.timing import ms, now_ns, sync

FIELDS = ["t_ns", "wall_start", "wall_end", "probe", "min_since_boot", "prefill_ms_tok", "decode_ms", "matmul_tflops",
          "read_gbs", "thermal_pressure", "thermal_state", "pressure_level"]


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="mlx-community/Llama-3.1-8B-Instruct-4bit")
    ap.add_argument("--duration-min", type=float, default=20.0)
    ap.add_argument("--interval-s", type=float, default=10.0)
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--decode-steps", type=int, default=32)
    ap.add_argument("--mm-size", type=int, default=4096)
    ap.add_argument("--copy-mib", type=int, default=512)
    ap.add_argument("--gpu-interval-s", type=float, default=2.0)
    ap.add_argument("--wired-limit", choices=WIRED_POLICIES, default="max_recommended")
    ap.add_argument("--sampler-hz", type=float, default=2.0)
    ap.add_argument("--name", default="diag_gpu_speed")
    ap.add_argument("--force", action="store_true")
    return ap.parse_args()


def probe(model, tokens, steps, a, x) -> dict:
    cache = make_prompt_cache(model)
    t0 = sync()
    last = measure.prefill(model, tokens, 2048, cache)
    t1 = sync(last)
    tok = mx.argmax(last, axis=-1, keepdims=True)
    dec = []
    for _ in range(steps):
        s = sync()
        out = model(tok, cache=cache)
        tok = mx.argmax(out[:, -1, :], axis=-1, keepdims=True)
        dec.append(ms(s, sync(tok)))
    del cache, out, last
    mx.clear_cache()
    s = sync()
    y = a
    for _ in range(10):
        y = y @ a * 1e-3
    e = sync(y)
    flops = 2 * a.shape[0] ** 3 * 10
    s2 = sync()
    z = mx.sum(x)
    e2 = sync(z)
    dec.sort()
    return {"prefill_ms_tok": ms(t0, t1) / tokens.shape[1], "decode_ms": dec[len(dec) // 2],
            "matmul_tflops": flops / ((e - s) / 1e9) / 1e12,
            "read_gbs": x.nbytes / ((e2 - s2) / 1e9) / 1e9}


def main():
    args = parse_args()
    install_sigterm_handler()
    pre = gate([args.model], cold=False, force=args.force)
    run = RunDir(args.name, pre["run_class"])
    boot = boot_time()
    print(f"results -> {run.path}  (boot {boot}, {(time.time() - boot) / 60:.1f} min ago)")
    meta = {"run_class": pre["run_class"], "preflight": pre, "model": args.model,
            "probe": {k: getattr(args, k.replace('-', '_')) for k in
                      ("n", "decode_steps", "mm_size", "copy_mib", "interval_s")}}
    log = CsvLog(run.file("probes.csv"), FIELDS)
    import subprocess
    gpu = subprocess.Popen([sys.executable, "-m", "harness.gpu_sampler", "--out", run.file("gpu.csv"),
                            "--self-pid", str(os.getpid()), "--interval-s", str(args.gpu_interval_s)],
                           cwd=REPO_ROOT)
    try:
        with Sampler(run.file("samples.csv"), args.sampler_hz):
            meta["wired_limit"] = apply_wired_limit(args.wired_limit)
            model, _, config, _ = load_model(args.model)
            mx.random.seed(0)
            tokens = mx.random.randint(0, config["vocab_size"], (1, args.n))
            a = mx.random.normal((args.mm_size, args.mm_size), dtype=mx.float16)
            x = mx.random.normal((args.copy_mib * 2**20 // 2,), dtype=mx.float16)
            mx.eval(tokens, a, x)
            probe(model, tokens, 4, a, x)                     # warmup, not logged
            run.write_json("meta.json", collect(vars(args), **meta))
            t_end = time.monotonic() + args.duration_min * 60
            k = 0
            while time.monotonic() < t_end:
                t = time.monotonic()
                w0 = time.time()
                r = probe(model, tokens, args.decode_steps, a, x)
                log.write({"t_ns": now_ns(), "wall_start": round(w0, 3), "wall_end": round(time.time(), 3),
                           "probe": k,
                           "min_since_boot": round((time.time() - boot) / 60, 2), **r,
                           **vmstat.thermal(), "pressure_level": vmstat.pressure_level()})
                if k % 6 == 0:
                    print(f"{(time.time() - boot) / 60:5.1f} min since boot: prefill "
                          f"{r['prefill_ms_tok']:.2f} ms/tok, decode {r['decode_ms']:.1f} ms, "
                          f"matmul {r['matmul_tflops']:.2f} TFLOPS, read {r['read_gbs']:.0f} GB/s")
                k += 1
                time.sleep(max(0.0, args.interval_s - (time.monotonic() - t)))
    finally:
        log.close()
        gpu.terminate()
        gpu.wait(timeout=10)
    summary = summarize(log.rows, run.file("gpu.csv"), os.getpid())
    summary["end_state"] = end_state()
    run.write_json("summary.json", summary)
    with open(run.file("summary.md"), "w") as f:
        f.write(render(summary, args))
    print(render(summary, args))


def summarize(rows, gpu_csv, self_pid) -> dict:
    """Per-minute medians of the probes, and per minute the three other processes with
    the most GPU time (share of wall time)."""
    import pandas as pd
    p = pd.DataFrame(rows)
    if p.empty:
        return {"minutes": []}
    p["minute"] = p.min_since_boot.astype(int)
    g = pd.read_csv(gpu_csv)
    g = g[(g.pid >= 0) & (g["self"] == 0)]
    t_to_min = dict(zip(p.t_ns, p.minute))
    import bisect
    ts = sorted(t_to_min)
    g["minute"] = [t_to_min[ts[max(0, bisect.bisect_right(ts, t) - 1)]] for t in g.t_ns]
    out = []
    for minute, q in p.groupby("minute"):
        gm = g[g.minute == minute]
        span = max(1e-9, gm.interval_s.groupby(gm.t_ns).first().sum())
        others = (gm.groupby("name").gpu_ms.sum() / 1e3 / span).sort_values(ascending=False)
        out.append({"minute": int(minute), "probes": len(q),
                    "prefill_ms_tok": round(q.prefill_ms_tok.median(), 2),
                    "decode_ms": round(q.decode_ms.median(), 1),
                    "matmul_tflops": round(q.matmul_tflops.median(), 2),
                    "read_gbs": round(q.read_gbs.median(), 1),
                    "others_gpu_share": round(float(others.sum()), 3),
                    "top_others": {k: round(float(v), 3) for k, v in others.head(3).items()}})
    return {"minutes": out}


def render(summary, args) -> str:
    L = [f"# GPU speed vs time since boot — {args.model}", "",
         "| min since boot | probes | prefill ms/tok | decode ms | matmul TFLOPS | read GB/s | "
         "other processes' GPU share | top other GPU users |", "|---|---|---|---|---|---|---|---|"]
    for m in summary["minutes"]:
        top = ", ".join(f"{k} {v:.0%}" for k, v in m["top_others"].items()) or "–"
        L.append(f"| {m['minute']} | {m['probes']} | {m['prefill_ms_tok']} | {m['decode_ms']} | "
                 f"{m['matmul_tflops']} | {m['read_gbs']} | {m['others_gpu_share']:.0%} | {top} |")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
