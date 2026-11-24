"""Compare logical prefix eviction with physical KV release on a private vLLM engine."""

import argparse
import json
import os
import random
import statistics
import subprocess
import time
from pathlib import Path

from Mac_mzcache.mzmac import osmem


MODEL = "mlx-community/Llama-3.1-8B-Instruct-4bit"
REVISION = "90215b22ec18e72f623dde2ea7af4097025160e2"
BLOCK_SIZE = 16
MIB = 2**20


def samples(count, interval):
    rows = []
    for _ in range(count):
        vm, usage = osmem.vm_stats(), osmem.proc_rusage()
        rows.append({
            "t": time.monotonic(),
            "footprint_mib": usage["phys_footprint"] / MIB if usage else None,
            "free_mib": vm["free_count"] * osmem.PAGE / MIB,
            "available_mib": (vm["free_count"] + vm["inactive_count"] +
                              vm["speculative_count"]) * osmem.PAGE / MIB,
            "compressed_mib": vm["compressor_page_count"] * osmem.PAGE / MIB,
            "swapout_mib": vm["swapouts"] * osmem.PAGE / MIB,
            "pressure_level": osmem.pressure_level(),
        })
        time.sleep(interval)
    return rows


def delta(before, after, key):
    left = [row[key] for row in before if row[key] is not None]
    right = [row[key] for row in after if row[key] is not None]
    return statistics.median(right) - statistics.median(left) if left and right else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--revision")
    parser.add_argument("--blocks", type=int, default=128)
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--interval", type=float, default=0.4)
    parser.add_argument("--threshold-mib", type=float, default=64)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if min(args.blocks, args.samples, args.interval, args.threshold_mib) <= 0:
        parser.error("blocks, samples, interval and threshold must be positive")

    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("VLLM_METAL_BACKEND", "mlx")
    os.environ.setdefault("VLLM_MLX_DEVICE", "gpu")
    from vllm import LLM, SamplingParams
    from vllm.platforms import current_platform
    from vllm_metal.platform import MetalPlatform

    if not isinstance(current_platform, MetalPlatform):
        raise RuntimeError("vLLM did not load the Metal platform plugin")

    prompt_len = args.blocks * BLOCK_SIZE + 1
    revision = args.revision or (REVISION if args.model == MODEL else None)
    boot = subprocess.run(["sysctl", "-n", "kern.bootsessionuuid"], capture_output=True, text=True)
    starting_swap = osmem.swap_used(default=None)
    report = {
        "model": args.model, "revision": revision, "pid": os.getpid(),
        "boot": boot.stdout.strip() or None, "starting_swap_bytes": starting_swap,
        "expected_idle_blocks": args.blocks, "block_tokens": BLOCK_SIZE, "phases": {},
    }
    with args.out.open("x", encoding="utf-8") as output:
        try:
            model = LLM(model=args.model, revision=revision, tokenizer_revision=revision,
                        dtype="bfloat16", block_size=BLOCK_SIZE, num_gpu_blocks_override=args.blocks + 4,
                        max_model_len=prompt_len + 1, max_num_seqs=1, enable_prefix_caching=True,
                        enable_sleep_mode=True, max_num_batched_tokens=512,
                        enable_chunked_prefill=True, distributed_executor_backend="uni")
            vocab = len(model.get_tokenizer())
            prompt = random.Random(23).choices(range(1000, vocab - 1000), k=prompt_len)
            sampling = SamplingParams(temperature=0, max_tokens=1, ignore_eos=True)

            def request():
                result = model.generate([{"prompt_token_ids": prompt}], sampling, use_tqdm=False)[0]
                return result.num_cached_tokens, result.outputs[0].token_ids[0]

            phases = report["phases"]
            phases["empty"] = samples(args.samples, args.interval)
            report["seed"] = request()
            report["warm"] = request()
            if report["seed"][0] != 0 or report["warm"][0] != args.blocks * BLOCK_SIZE:
                raise RuntimeError("Expected exact cold and warm token counts before resetting")
            phases["before_reset"] = samples(args.samples, args.interval)
            phases["idle_control"] = samples(args.samples, args.interval)
            if not model.reset_prefix_cache():
                raise RuntimeError("Prefix cache reset did not complete")
            phases["after_reset"] = samples(args.samples, args.interval)
            report["after_reset_request"] = request()
            if report["after_reset_request"] != report["seed"]:
                raise RuntimeError("After reset, expected a cold request with the same greedy token")
            phases["before_sleep"] = samples(args.samples, args.interval)
            model.sleep(level=1)
            try:
                phases["sleeping"] = samples(args.samples, args.interval)
            finally:
                if not model.wake_up():
                    raise RuntimeError("The engine did not fully wake")
            report["after_wake_request"] = request()
            if report["after_wake_request"] != report["seed"]:
                raise RuntimeError("After wake, expected a cold request with the same greedy token")

            def compare(before, after):
                return {key: delta(phases[before], phases[after], key) for key in
                        ("footprint_mib", "free_mib", "available_mib", "compressed_mib", "swapout_mib")}

            report["idle_delta"] = compare("before_reset", "idle_control")
            report["logical_reset_delta"] = compare("idle_control", "after_reset")
            report["whole_cache_release_delta"] = compare("before_sleep", "sleeping")
            idle = report["idle_delta"]["footprint_mib"]
            logical = report["logical_reset_delta"]["footprint_mib"]
            positive = report["whole_cache_release_delta"]["footprint_mib"]
            if (None in (idle, logical, positive) or abs(idle) >= args.threshold_mib
                    or positive > -args.threshold_mib):
                report["result"] = "inconclusive"
            elif logical > -args.threshold_mib:
                report["result"] = "logical_eviction_without_observed_physical_release"
            else:
                report["result"] = "footprint_decrease_observed_repeat_to_confirm"
            print(report["result"], flush=True)
        except BaseException as error:
            report["error"] = str(error)
            raise
        finally:
            json.dump(report, output, indent=2)
            output.write("\n")


if __name__ == "__main__":
    main()
