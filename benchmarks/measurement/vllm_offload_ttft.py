"""Phase 1c: end-to-end TTFT on vllm-metal's native KV offload (main, no #740 branch). Client only; never imports MLX. The
server is started by you (it runs for minutes, CLAUDE.md rule 2) from the server
environment built from ../vllm-metal (`source ../vllm-metal/.venv-vllm-metal/bin/activate`), e.g. offload on:

    vllm serve mlx-community/Llama-3.1-8B-Instruct-4bit --max-model-len 4096 \
        --kv-offloading-size 1 --kv-offloading-backend native \
        --kv-transfer-config '{"kv_connector": "OffloadingConnector", "kv_role": "kv_both",
          "kv_connector_extra_config": {"secondary_tiers": [{"type": "fs",
          "root_dir": "/tmp/kvprof_store", "max_size_gib": 5}]}}'

and offload off: the same without the three --kv-* options. The fs tier keys (type,
root_dir, max_size_gib) are vllm_metal/v1/kv_offload/fs_tier.py's constructor
arguments; check the server log for "KV store blocks live under" / the host pool size
on first launch, before trusting a run.

    uv run python -m benchmarks.measurement.vllm_offload_ttft --offload on --gpu-flush-tokens G \
        --host-flush-tokens H --server-cmd "<the exact vllm serve line>"

Per rep, with fresh random token prefixes (seeded) so nothing is cached in advance:
  first      prefix A (N tokens, max_tokens=1): computed from scratch (recompute)
  gpu_hit    A again right away: GPU prefix cache
  host       --gpu-flush-tokens of filler prompts (evict A from the GPU cache, not from
             the host pool), then A
  fs         --host-flush-tokens more filler (evict A from the host pool too), then A
             (offload off: both are recompute after eviction)
TTFT = time from sending the streaming /v1/completions request to the first streamed
chunk, client side (perf_counter_ns). Prompts are token-id lists, so no tokenizer is
involved. Around every measured request the server's /metrics is scraped and the
deltas of prefix-cache and kv_offload counters are stored, to confirm where each hit
came from (a 'host' row with no host-pool hit is flagged, not dropped).
G and H come from the server log (GPU KV blocks x block size; host pool bytes / KV
bytes per token). Fillers are max_tokens=1 too.
"""

import argparse
import json
import random
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from benchmarks.measurement.harness.preflight import REPO_ROOT, gate
from benchmarks.measurement.harness.runner import CsvLog, RunDir

METRIC_KEYS = ("prefix_cache", "kv_offload", "external_prefix", "num_preemptions")


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default="mlx-community/Llama-3.1-8B-Instruct-4bit")
    ap.add_argument("--offload", choices=["on", "off"], required=True)
    ap.add_argument("--server-cmd", required=True, help="exact `vllm serve` line, recorded in meta")
    ap.add_argument("--n", type=int, nargs="+", default=[1024, 2048])
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--gpu-flush-tokens", type=int, required=True)
    ap.add_argument("--host-flush-tokens", type=int, required=True)
    ap.add_argument("--filler-tokens", type=int, default=2048, help="tokens per filler prompt")
    ap.add_argument("--vocab", type=int, default=128000, help="token ids drawn from [1000, vocab)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--timeout-s", type=float, default=600.0)
    ap.add_argument("--name", default="vllm_offload_ttft")
    ap.add_argument("--force", action="store_true")
    return ap.parse_args()


def ttft(url, model, tokens, timeout) -> float:
    """ms from request send to the first streamed chunk."""
    body = json.dumps({"model": model, "prompt": tokens, "max_tokens": 1, "stream": True,
                       "temperature": 0}).encode()
    req = urllib.request.Request(f"{url}/v1/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter_ns()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        first = None
        for line in resp:
            if line.startswith(b"data:") and first is None:
                first = time.perf_counter_ns()
        if first is None:
            raise RuntimeError("no streamed chunk")
    return (first - t0) / 1e6


def scrape(url) -> dict:
    return parse_metrics(urllib.request.urlopen(f"{url}/metrics", timeout=30).read().decode())


def parse_metrics(text: str) -> dict:
    """Prometheus text: samples whose names contain METRIC_KEYS, summed over label sets,
    except that a transfer_type label (vllm:kv_offload_*: GPU_to_CPU = stored,
    CPU_to_GPU = restored) stays in the key as name[transfer_type]. *_created
    (timestamps) and *_bucket (histogram buckets) are skipped."""
    import re
    out = {}
    for line in text.splitlines():
        if line.startswith("#") or not any(k in line for k in METRIC_KEYS):
            continue
        name, _, value = line.rpartition(" ")
        key = name.split("{")[0]
        if key.endswith(("_created", "_bucket")):
            continue
        tt = re.search(r'transfer_type="([^"]+)"', name)
        if tt:
            key = f"{key}[{tt.group(1)}]"
        try:
            out[key] = out.get(key, 0.0) + float(value)
        except ValueError:
            pass
    return out


def delta(a: dict, b: dict) -> dict:
    return {k: b.get(k, 0.0) - a.get(k, 0.0) for k in sorted(set(a) | set(b))
            if b.get(k, 0.0) != a.get(k, 0.0)}


def git_sha(path: Path) -> str:
    r = subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"], capture_output=True, text=True)
    return r.stdout.strip() or "unavailable"


def main():
    from benchmarks.measurement.harness.meta import end_state  # imports MLX (versions); keep tests MLX-free
    args = parse_args()
    pre = gate([], cold=False, force=args.force, swap_gating=False)  # server already running
    run = RunDir(f"{args.name}_offload{args.offload}", pre["run_class"])
    print(f"results -> {run.path}")
    rng = random.Random(args.seed)
    fresh = lambda n: [rng.randrange(1000, args.vocab) for _ in range(n)]
    meta = {"run_class": pre["run_class"], "preflight": pre, "args": vars(args),
            "vllm_metal_sha": git_sha(REPO_ROOT.parent / "vllm-metal"),
            "models_endpoint": json.loads(urllib.request.urlopen(f"{args.url}/v1/models",
                                                                 timeout=30).read())}
    run.write_json("meta.json", meta)
    log = CsvLog(run.file("ttft.csv"), ["rep", "n", "scenario", "ttft_ms", "flush_tokens",
                                        "metrics_delta", "flag"])

    def measured(rep, n, scenario, prompt, flush):
        m0 = scrape(args.url)
        ms = ttft(args.url, args.model, prompt, args.timeout_s)
        d = delta(m0, scrape(args.url))
        hit = any("prefix_cache_hits" in k or "external_prefix_cache_hits" in k for k in d)
        flag = "" if scenario == "first" or hit or args.offload == "off" else "no_cache_hit_counted"
        log.write({"rep": rep, "n": n, "scenario": scenario, "ttft_ms": ms, "flush_tokens": flush,
                   "metrics_delta": json.dumps(d), "flag": flag})
        print(f"rep {rep} N={n} {scenario}: {ms:.1f} ms {flag}")

    def flush(total):
        sent = 0
        while sent < total:
            ttft(args.url, args.model, fresh(args.filler_tokens), args.timeout_s)
            sent += args.filler_tokens
        return sent

    try:
        ttft(args.url, args.model, fresh(64), args.timeout_s)          # server warmup
        for rep in range(args.reps):
            for n in rng.sample(args.n, len(args.n)):
                a = fresh(n)
                measured(rep, n, "first", a, 0)
                measured(rep, n, "gpu_hit", a, 0)
                measured(rep, n, "host", a, flush(args.gpu_flush_tokens))
                measured(rep, n, "fs", a, flush(args.host_flush_tokens))
    finally:
        log.close()
    rows = log.rows
    summary = {"run_class": pre["run_class"], "offload": args.offload, "per": {}}
    for n in args.n:
        for sc in ("first", "gpu_hit", "host", "fs"):
            xs = sorted(r["ttft_ms"] for r in rows if r["n"] == n and r["scenario"] == sc)
            summary["per"][f"{n}|{sc}"] = {"count": len(xs), "median_ms": xs[len(xs) // 2] if xs else None,
                                           "flagged": sum(1 for r in rows if r["n"] == n and
                                                          r["scenario"] == sc and r["flag"])}
    summary["end_state"] = end_state()
    run.write_json("summary.json", summary)
    print(json.dumps(summary["per"], indent=1))


if __name__ == "__main__":
    sys.exit(main())
