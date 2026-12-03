"""Phase 3 feasibility F1 / F2: what MLX's memory knobs do to macOS memory.

    # F1: can mx.set_wired_limit be lowered at run time, and does wired memory drop?
    uv run python -m benchmarks.measurement.mlx_memory --experiment f1 --model REPO
    # F2: do pages MLX frees (del / clear_cache / set_cache_limit) return to macOS?
    uv run python -m benchmarks.measurement.mlx_memory --experiment f2 --model REPO [--hog-gib G]

Observation, not latency benchmarking: both experiments poll memory state in-process
(--poll-hz, main thread only, never during MLX work) and run the 10 Hz sampler.

F1. Wired limit max_recommended, load the model, run --warm-steps decode steps. Then for
each fraction in --fractions (of max_recommended, in order): set_wired_limit, poll for
--idle-s with no GPU work (phase 'idle'), run one decode step (timed, phase 'step'),
poll --after-s more (phase 'after_step'). Per poll: system wire_count (pages),
process wired_size and phys_footprint (proc_rusage). Whether Metal residency shows in
the process wired_size is itself unverified; the system counter is the primary one.
f1_steps.csv per fraction: wired before / end of idle / end of after_step, first time
the system wired pages fell by >= --drop-mib below the value at set time (None if
never), decode_ms.

F2. For each size in --sizes-gib: allocate an FP16 array of that size (eval, then
clear_cache and --wait-s so generation temporaries are gone before 'allocated'), then
  variant clear_cache:  del -> poll --wait-s -> mx.clear_cache() -> poll --wait-s
  variant cache_limit0: mx.set_cache_limit(0) -> del -> poll --wait-s (limit restored after)
Per poll: mx active / cache memory, process phys_footprint, system free pages. f2_steps.csv
per (size, variant, step): values at the end of the step and the time until footprint
fell by >= half the array size (None if never). --hog-gib runs everything with the
benchmarks.measurement.harness.hog load generator holding that much memory (design F-2: L0 and L2).
"""

import argparse
import os
import sys
import time

import mlx.core as mx
from mlx_lm.models.cache import make_prompt_cache

from benchmarks.measurement.harness import hog as hoglib
from benchmarks.measurement.harness import vmstat
from benchmarks.measurement.harness.meta import collect, end_state
from benchmarks.measurement.harness.model import apply_wired_limit, load_model
from benchmarks.measurement.harness.preflight import gate
from benchmarks.measurement.harness.runner import CsvLog, RunDir, Sampler, install_sigterm_handler
from benchmarks.measurement.harness.timing import ms, now_ns, sync

POLL_FIELDS = ["t_ns", "experiment", "phase", "label", "wire_pages", "proc_wired",
               "footprint", "free_pages", "mlx_active", "mlx_cache", "pressure_level"]
GIB = 2**30


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--experiment", choices=["f1", "f2"], required=True)
    ap.add_argument("--model", default="mlx-community/Llama-3.2-1B-Instruct-4bit")
    ap.add_argument("--fractions", type=float, nargs="+", default=[0.5, 0.25, 0.0])
    ap.add_argument("--warm-steps", type=int, default=8)
    ap.add_argument("--idle-s", type=float, default=10.0)
    ap.add_argument("--after-s", type=float, default=5.0)
    ap.add_argument("--drop-mib", type=float, default=256.0)
    ap.add_argument("--sizes-gib", type=float, nargs="+", default=[1.0, 2.0, 4.0])
    ap.add_argument("--wait-s", type=float, default=2.0)
    ap.add_argument("--hog-gib", type=float, default=0.0)
    ap.add_argument("--poll-hz", type=float, default=20.0)
    ap.add_argument("--sampler-hz", type=float, default=10.0)
    ap.add_argument("--name", default=None)
    ap.add_argument("--force", action="store_true")
    return ap.parse_args()


class Poller:
    def __init__(self, log: CsvLog, experiment: str, hz: float):
        self.log, self.experiment, self.period = log, experiment, 1.0 / hz

    def snap(self, phase: str, label: str) -> dict:
        vm = vmstat.vm_stats()
        pr = vmstat.proc_rusage(os.getpid()) or {}
        row = {"t_ns": now_ns(), "experiment": self.experiment, "phase": phase, "label": label,
               "wire_pages": vm["wire_count"], "proc_wired": pr.get("wired_size"),
               "footprint": pr.get("phys_footprint"), "free_pages": vm["free_count"],
               "mlx_active": mx.get_active_memory(), "mlx_cache": mx.get_cache_memory(),
               "pressure_level": vmstat.pressure_level()}
        self.log.write(row)
        return row

    def poll(self, seconds: float, phase: str, label: str) -> list[dict]:
        out, end = [], time.monotonic() + seconds
        while True:
            out.append(self.snap(phase, label))
            if time.monotonic() >= end:
                return out
            time.sleep(self.period)


def first_drop(rows: list[dict], key: str, ref: int, drop: float, t_ref: int):
    """Seconds from t_ref until rows[key] <= ref - drop; None if never."""
    for r in rows:
        if r[key] is not None and r[key] <= ref - drop:
            return (r["t_ns"] - t_ref) / 1e9
    return None


def decode_step(model, cache, tok) -> float:
    t0 = sync()
    out = model(tok, cache=cache)
    t1 = sync(out)
    return ms(t0, t1)


def run_f1(args, run, poller, meta):
    page = os.sysconf("SC_PAGESIZE")
    meta["wired_limit"] = apply_wired_limit("max_recommended")
    max_rec = meta["wired_limit"]["limit_bytes"]
    model, *_ = load_model(args.model)
    cache = make_prompt_cache(model)
    tok = mx.zeros((1, 256), dtype=mx.int32)
    sync(model(tok, cache=cache))
    one = mx.zeros((1, 1), dtype=mx.int32)
    warm = [decode_step(model, cache, one) for _ in range(args.warm_steps)]
    meta["warm_decode_ms"] = warm
    poller.poll(2.0, "baseline", "max_recommended")
    steps = CsvLog(run.file("f1_steps.csv"),
                   ["fraction", "limit_bytes", "previous_bytes", "t_set_ns", "wire_pages_before",
                    "wire_pages_end_idle", "wire_pages_end_after", "proc_wired_before",
                    "proc_wired_end_after", "drop_s_idle", "drop_s_after_step", "decode_ms"])
    for frac in args.fractions:
        label = f"{frac:g}"
        before = poller.snap("set", label)
        limit = int(max_rec * frac)
        prev = mx.set_wired_limit(limit)
        t_set = now_ns()
        idle = poller.poll(args.idle_s, "idle", label)
        dms = decode_step(model, cache, one)
        after = poller.poll(args.after_s, "after_step", label)
        drop = args.drop_mib * 2**20 / page
        steps.write({"fraction": frac, "limit_bytes": limit, "previous_bytes": prev,
                     "t_set_ns": t_set, "wire_pages_before": before["wire_pages"],
                     "wire_pages_end_idle": idle[-1]["wire_pages"],
                     "wire_pages_end_after": after[-1]["wire_pages"],
                     "proc_wired_before": before["proc_wired"],
                     "proc_wired_end_after": after[-1]["proc_wired"],
                     "drop_s_idle": first_drop(idle, "wire_pages", before["wire_pages"], drop, t_set),
                     "drop_s_after_step": first_drop(after, "wire_pages", before["wire_pages"],
                                                     drop, t_set),
                     "decode_ms": dms})
        print(f"F1 fraction {label}: wired pages {before['wire_pages']} -> "
              f"{idle[-1]['wire_pages']} (idle) -> {after[-1]['wire_pages']} (after step), "
              f"decode {dms:.1f} ms")
    steps.close()
    return steps.rows


def run_f2(args, run, poller, meta):
    meta["wired_limit"] = apply_wired_limit("max_recommended")
    steps = CsvLog(run.file("f2_steps.csv"),
                   ["size_gib", "variant", "step", "mlx_active", "mlx_cache", "footprint",
                    "free_pages", "footprint_drop_s"])
    default_limit = None
    for size in args.sizes_gib:
        for variant in ("clear_cache", "cache_limit0"):
            label = f"{size:g}GiB_{variant}"
            poller.poll(1.0, "before", label)
            a = mx.random.normal((int(size * GIB) // 2,), dtype=mx.float16)
            mx.eval(a)
            mx.clear_cache()  # drop generation temporaries: 'allocated' holds only the array
            time.sleep(args.wait_s)
            held = poller.snap("allocated", label)
            steps.write({"size_gib": size, "variant": variant, "step": "allocated",
                         **{k: held[k] for k in ("mlx_active", "mlx_cache", "footprint", "free_pages")}})
            half = size * GIB / 2
            if variant == "cache_limit0":
                default_limit = mx.set_cache_limit(0)
            t = now_ns()
            del a
            rows = poller.poll(args.wait_s, "after_del", label)
            steps.write({"size_gib": size, "variant": variant, "step": "del",
                         **{k: rows[-1][k] for k in ("mlx_active", "mlx_cache", "footprint", "free_pages")},
                         "footprint_drop_s": first_drop(rows, "footprint", held["footprint"], half, t)})
            if variant == "clear_cache":
                t = now_ns()
                mx.clear_cache()
                rows = poller.poll(args.wait_s, "after_clear_cache", label)
                steps.write({"size_gib": size, "variant": variant, "step": "clear_cache",
                             **{k: rows[-1][k] for k in ("mlx_active", "mlx_cache", "footprint", "free_pages")},
                             "footprint_drop_s": first_drop(rows, "footprint", held["footprint"], half, t)})
            else:
                mx.set_cache_limit(default_limit)
            mx.clear_cache()
            print(f"F2 {label}: footprint {held['footprint'] / GIB:.2f} -> {rows[-1]['footprint'] / GIB:.2f} GiB")
    steps.close()
    meta["cache_limit_default"] = default_limit
    return steps.rows


def main():
    args = parse_args()
    install_sigterm_handler()
    pre = gate([args.model] if args.experiment == "f1" else [], cold=False, force=args.force,
               swap_gating=args.hog_gib == 0)
    run = RunDir(args.name or f"phase3_{args.experiment}" + (f"_hog{args.hog_gib:g}" if args.hog_gib else ""),
                 pre["run_class"])
    print(f"results -> {run.path}")
    meta = {"run_class": pre["run_class"], "preflight": pre, "experiment": args.experiment,
            "model": args.model if args.experiment == "f1" else None, "hog_gib": args.hog_gib}
    log = CsvLog(run.file("poll.csv"), POLL_FIELDS)
    poller = Poller(log, args.experiment, args.poll_hz)
    hog = None
    try:
        with Sampler(run.file("samples.csv"), args.sampler_hz):
            if args.hog_gib > 0:
                hog = hoglib.HogProcess(run.file("hog.csv"), gib=args.hog_gib)
                hog.__enter__()
                meta["hog_hold_row"] = hog.wait_for(("hold",), timeout_s=args.hog_gib * 3 + 120)
            rows = (run_f1 if args.experiment == "f1" else run_f2)(args, run, poller, meta)
    finally:
        if hog is not None:
            hog.__exit__(None, None, None)
        log.close()
        run.write_json("meta.json", collect(vars(args), **meta))
    run.write_json("summary.json", {"run_class": pre["run_class"], "steps": rows,
                                    "end_state": end_state()})
    print("done")


if __name__ == "__main__":
    sys.exit(main())
