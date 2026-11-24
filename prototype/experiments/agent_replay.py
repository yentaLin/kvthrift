"""Replay an agent workload serially with fixed prompts and forced output tokens.

Keep the recorded dispatch time as a lower bound and, when present, wait at
least the recorded tool duration after the preceding step in the same session.
The background load follows a common wall-clock schedule. B treats upward
pressure events once per episode; C uses its WildChat fit without end notices.
Both arms enforce the same cumulative per-cell write ceiling before file I/O.

Since 2026-11-23 (after the 8B pilot) B and C share a release mechanism by default:
compression and SSD writes run on a background worker (kv.async_io), and one maintenance
pass may hold the main thread for at most --max-pass-ms; what is left is released by the
next pass.  C also protects conversations used in the last --protect-s seconds, and its
controller judges critical cuts like any other (FeedbackController).  --sync-io restores the
earlier mechanism (everything on the main thread, no cap) for comparison with that pilot.
"""

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

from .common import MiB, fitted_survival, shared_profile, wildchat_gaps


ARMS = ("mlx-resident", "mlx-mzcache", "mlx-kvthrift")
FIELDS = (
    "policy", "round", "t", "event", "step_id", "session", "scheduled_s", "lateness_ms",
    "tool_wait_s", "dependency_ready_s", "session_gap_ms",
    "returning", "input_tokens", "output_tokens", "ttft_ms", "request_ms",
    "recomputed_tokens", "restored_cells", "decompressed_cells", "read_mib",
    "dropped_return", "dropped_cols", "released_mib", "release_shortfall_mib",
    "maintain_started_s", "policy_ms", "candidate_ms", "kv_mib", "kv_budget_mib", "kv_written_total_mib",
    "footprint_mib", "footprint_before_mib", "pressure_level", "available_pct", "swap_mib", "swapout_mib_s",
    "compressed_mib", "victim_p99_us", "victim_pageins",
    "pending_wait_ms", "deferred", "protected_mib", "pending_write_mib", "inflight_mib",
)


def load_trace(path):
    data = path.read_bytes()
    trace = json.loads(data)
    if (not isinstance(trace, dict) or trace.get("version") != 1
            or not isinstance(trace.get("model"), str) or not trace["model"]):
        raise ValueError("Trace needs version=1 and a model")
    if trace.get("status", "complete") != "complete":
        raise ValueError("Use a complete agent recording for replay")
    steps = trace.get("steps")
    warm_count = trace.get("warmup_steps")
    if (not isinstance(steps, list) or type(warm_count) is not int
            or not 1 <= warm_count < len(steps)):
        raise ValueError("Trace needs warmup steps followed by measured steps")
    ids = set()
    previous = 0
    for step in steps:
        if not isinstance(step, dict):
            raise ValueError("Trace steps must be objects")
        step_id = step.get("step_id")
        t = step.get("t")
        if (not isinstance(step_id, str) or not step_id or step_id in ids
                or not isinstance(step.get("session"), str) or not step["session"]):
            raise ValueError("Trace step IDs must be unique and sessions must be nonempty")
        if type(t) not in (int, float) or not math.isfinite(t) or t < previous:
            raise ValueError(f"Non-monotonic trace timestamp at {step_id}")
        wait = step.get("tool_wait_s")
        if wait is not None and (type(wait) not in (int, float) or not math.isfinite(wait) or wait < 0):
            raise ValueError(f"{step_id}: tool_wait_s must be finite and nonnegative")
        ids.add(step_id)
        previous = t
        for key in ("prompt_token_ids", "output_token_ids"):
            tokens = step.get(key)
            if not isinstance(tokens, list) or not tokens or any(type(i) is not int or i < 0 for i in tokens):
                raise ValueError(f"{step_id}: {key} must contain nonnegative token IDs")
    return trace, hashlib.sha256(data).hexdigest()


def ready_time(step, session_finished):
    previous = session_finished.get(step["session"])
    wait = step.get("tool_wait_s")
    return max(step["t"], previous + wait) if previous is not None and wait is not None else step["t"]


def dispatch_lateness_ms(start_s, dependency_ready_s):
    return max(0, (start_s - dependency_ready_s) * 1e3)


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def pressure_child(args):
    """Private allocator subprocess. Its memory is released by process exit."""
    import numpy as np

    from mzmac import osmem

    rng = np.random.default_rng(23)
    start = args.origin + args.pressure_start
    end = args.origin + args.pressure_end
    time.sleep(max(0, start - time.monotonic()))
    initial_swapout = osmem.vm_stats()["swapouts"]
    held = []
    allocated = 0
    with args.out.open("x", encoding="utf-8") as out:
        while time.monotonic() < end:
            swapout = (osmem.vm_stats()["swapouts"] - initial_swapout) * osmem.PAGE / MiB
            level = osmem.pressure_level()
            if level not in (1, 2) or swapout > args.max_swapout_mib:
                out.write(json.dumps({"abort": "pressure_or_swapout_limit", "level": level,
                                     "swapout_mib": swapout, "held_mib": allocated}) + "\n")
                raise SystemExit(2)
            if allocated < args.hold_mib:
                step = min(64, args.hold_mib - allocated)
                held.append(rng.integers(0, 256, size=step * MiB, dtype=np.uint8))
                allocated += step
                out.write(json.dumps({"t": time.monotonic() - args.origin, "held_mib": allocated}) + "\n")
                out.flush()
            time.sleep(max(0, min(0.25, end - time.monotonic())))
        out.write(json.dumps({"t": time.monotonic() - args.origin, "held_mib": 0}) + "\n")


def start_victim(out, mib):
    if not mib:
        return None
    process = subprocess.Popen([sys.executable, "-m", "experiments.victim", "--mib", str(mib),
                                "--out", str(out / "victim.csv")], stdout=subprocess.PIPE, text=True)
    try:
        if not process.stdout.readline().startswith("ready "):
            raise RuntimeError("Could not start the background memory probe")
    except BaseException:
        stop(process)
        raise
    return process


def stop(process):
    if process is not None and process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def victim_rows(path, wall_origin):
    if not path.exists():
        return
    with path.open(newline="") as data:
        for row in csv.DictReader(data):
            try:
                yield {"event": "victim", "t": float(row["t"]) - wall_origin,
                       "victim_p99_us": float(row["p99_us"]), "victim_pageins": int(row["pageins"])}
            except (TypeError, ValueError):
                # A terminated process can leave one incomplete CSV line.
                continue


def infer(engine, step, returning):
    ctx = engine.kv.contexts.get(step["session"])
    if returning and ctx is None:
        raise RuntimeError("A returning session lost its context metadata")
    recorded = step["output_token_ids"]
    result = engine.generate_from_prompt(step["session"], step["prompt_token_ids"], max_tokens=len(recorded),
                                         forced_tokens=recorded, stop=False, run_maintenance=False)
    if result.tokens != recorded or result.swapin.reloaded_layers:
        raise RuntimeError("Replay diverged from the trace or reloaded weights")
    return result


def run(args):
    if not all(math.isfinite(value) for value in
               (args.poll_s, args.pressure_start, args.pressure_end, args.settle_s, args.max_write_gb)):
        raise ValueError("Timing arguments must be finite")
    write_limit = int(args.max_write_gb * 1e9)
    if (not math.isfinite(args.max_pass_ms) or args.max_pass_ms <= 0 or args.write_mibps < 0
            or args.protect_s < 0 or not args.max_inflight_mib > 0):
        raise ValueError("Require a positive pass cap and nonnegative write cap and protection")
    if min(args.round, args.budget_mib, write_limit, args.poll_s) <= 0:
        raise ValueError("Round, budget, write allowance and poll interval must be positive")
    if (not 0 <= args.pressure_start < args.pressure_end
            or min(args.hold_mib, args.victim_mib, args.settle_s) < 0 or args.max_swapout_mib <= 0):
        raise ValueError("Invalid pressure schedule")
    if args.scripted and args.hold_mib:
        raise ValueError("Scripted pressure and an external allocator are separate modes")
    trace, fingerprint = load_trace(args.trace)
    from mzmac import MzEngine, osmem
    from mzmac.thrift import FeedbackController, PressureMonitor, ScriptedMonitor, ThriftPolicy, WriteBudget
    from mzmac.thrift.policy import MzFixedStepPolicy

    if args.hold_mib:
        from .exp9_victim_signal import on_ac

        if not on_ac():
            raise RuntimeError("Connect AC power before the allocation test")
        if osmem.pressure_level() != 1:
            raise RuntimeError("Start the allocation test at normal macOS pressure")

    model = trace["model"]
    profile = shared_profile(model)
    if profile is None:
        raise ValueError(f"Run experiments.make_profile for {model} before replay")
    kwargs = {"clock": time.monotonic}
    os_monitor = PressureMonitor(**kwargs)
    decision_monitor = ScriptedMonitor(**kwargs) if args.scripted else os_monitor
    boot = subprocess.run(["sysctl", "-n", "kern.bootsessionuuid"], capture_output=True, text=True)
    meta = {"version": 1, "status": "running", "engine": "mlx", "policy": args.policy,
            "round": args.round, "model": model, "trace_sha256": fingerprint,
            "boot": boot.stdout.strip() or None, "scripted": args.scripted,
            "scripted_level": args.scripted_level if args.scripted else None,
            "hold_mib": args.hold_mib, "victim_mib": args.victim_mib,
            "pressure_start": args.pressure_start, "pressure_end": args.pressure_end, "poll_s": args.poll_s,
            "initial_budget_mib": args.budget_mib, "max_write_bytes": write_limit,
            "max_swapout_mib": args.max_swapout_mib,
            "starting_swap": osmem.swap_used(default=None), "run_started_s": time.monotonic(),
            "async_io": not args.sync_io, "max_pass_ms": None if args.sync_io else args.max_pass_ms,
            "write_mibps": args.write_mibps or None,
            "max_inflight_mib": None if args.sync_io else args.max_inflight_mib,
            "protect_s": args.protect_s if args.policy == "mlx-kvthrift" else None}
    args.out.mkdir(parents=True, exist_ok=False)
    dump(args.out / "meta.json", meta)
    victim = holder = None
    wall_origin = None
    rows = []

    def log(t, event, **values):
        rows.append(dict(policy=args.policy, round=args.round, t=t, event=event, **values))

    with tempfile.TemporaryDirectory(prefix="mzmac_agent_") as store:
        engine = None
        try:
            engine = MzEngine(model, store_dir=store, profile=profile, auto_profile=False,
                              manage_weights=False, compression="q8", **kwargs)
            engine.kv.write_limit_bytes = write_limit
            engine.kv.async_io = not args.sync_io
            engine.kv.write_bps_limit = args.write_mibps * MiB if args.write_mibps else None
            engine.kv.max_inflight_bytes = None if args.sync_io else args.max_inflight_mib * MiB
            max_pass_s = None if args.sync_io else args.max_pass_ms / 1e3
            revision = Path(engine.model_path).name
            if trace.get("revision", revision) != revision:
                raise ValueError("Cached model revision does not match the recorded trace")
            meta["revision"] = revision
            vocab_size = engine.model.args.vocab_size
            if any(token >= vocab_size for step in trace["steps"]
                   for key in ("prompt_token_ids", "output_token_ids") for token in step[key]):
                raise ValueError("Trace contains token IDs outside the model vocabulary")
            warmup_finished = {}
            warm_count = trace["warmup_steps"]
            for step in trace["steps"][:warm_count]:
                session = step["session"]
                infer(engine, step, session in warmup_finished)
                warmup_finished[session] = time.monotonic()
            engine.core.clear_cache()
            meta["start_kv_bytes"] = engine.kv.resident_bytes()
            meta["start_footprint"] = osmem.proc_rusage().get("phys_footprint")
            meta["post_warmup_swap"] = osmem.swap_used(default=None)
            budget = args.budget_mib * MiB
            candidate_ms = 0.0
            if args.policy == "mlx-mzcache":
                engine.policy = MzFixedStepPolicy(monitor=decision_monitor, store_fmt="q8", max_pass_s=max_pass_s)
            elif args.policy == "mlx-kvthrift":
                gaps = (json.loads(args.wildchat_gaps.read_text(encoding="utf-8"))
                        if args.wildchat_gaps else wildchat_gaps())
                fit = gaps["fit"]
                meta["survival_fit"] = {
                    "source": "WildChat",
                    "fit_sha256": hashlib.sha256(json.dumps(fit, sort_keys=True).encode()).hexdigest(),
                }
                engine.policy = ThriftPolicy(budget, monitor=decision_monitor,
                                             controller=FeedbackController(budget),
                                             survival=fitted_survival(fit),
                                             write_budget=WriteBudget(bytes_per_day=write_limit, **kwargs),
                                             use_q8=True, store_fmt="q8", protect_s=args.protect_s or None,
                                             max_pass_s=max_pass_s, **kwargs)
                candidates = engine.policy.candidates

                def timed_candidates(*call_args, **call_kwargs):
                    nonlocal candidate_ms
                    started = time.perf_counter()
                    try:
                        return candidates(*call_args, **call_kwargs)
                    finally:
                        candidate_ms += (time.perf_counter() - started) * 1e3

                engine.policy.candidates = timed_candidates
            if engine.policy is not None:
                engine.policy.attach(engine)

            victim = start_victim(args.out, args.victim_mib)
            origin = time.monotonic() + 0.5
            wall_origin = time.time() + (origin - time.monotonic())
            meta["unix_origin_s"] = wall_origin
            if args.hold_mib:
                holder = subprocess.Popen([
                    sys.executable, "-m", "experiments.agent_replay", "pressure-child",
                    "--origin", str(origin), "--pressure-start", str(args.pressure_start),
                    "--pressure-end", str(args.pressure_end), "--hold-mib", str(args.hold_mib),
                    "--max-swapout-mib", str(args.max_swapout_mib), "--out", str(args.out / "holder.jsonl"),
                ])

            def maintain():
                nonlocal candidate_ms
                elapsed = time.monotonic() - origin
                if holder is not None and holder.poll() not in (None, 0):
                    raise RuntimeError("External pressure test reached a guard or failed")
                if victim is not None and victim.poll() is not None:
                    raise RuntimeError("Background memory probe stopped prematurely")
                if args.scripted:
                    level = args.scripted_level if args.pressure_start <= elapsed < args.pressure_end else 1
                    decision_monitor.set(level=level)
                policy = engine.policy
                prior_logs = len(policy.log) if policy else 0
                candidate_ms = 0.0
                before = osmem.proc_rusage().get("phys_footprint")
                started = time.perf_counter()
                stats = engine.maintain()
                policy_ms = (time.perf_counter() - started) * 1e3 if policy else 0
                sig = os_monitor.sample() if args.scripted or not policy else policy.last_signal
                vm = osmem.vm_stats()
                after = osmem.proc_rusage().get("phys_footprint")
                swap = osmem.swap_used(default=None)
                current_budget = getattr(getattr(policy, "controller", None), "budget", budget)
                last_log = policy.log[-1] if policy and len(policy.log) > prior_logs else {}
                log(max(0, time.monotonic() - origin), "maintain", maintain_started_s=max(0, elapsed), policy_ms=policy_ms,
                    candidate_ms=candidate_ms if args.policy == "mlx-kvthrift" else None,
                    released_mib=(stats.freed_bytes if stats else 0) / MiB,
                    release_shortfall_mib=max(0, last_log.get("need", 0) - last_log.get("freed", 0)) / MiB,
                    dropped_cols=stats.dropped_cols if stats else 0,
                    deferred=last_log.get("deferred", 0), protected_mib=last_log.get("protected", 0) / MiB,
                    pending_write_mib=engine.kv.pending_write_bytes / MiB,
                    inflight_mib=engine.kv.inflight_bytes / MiB,
                    kv_mib=engine.kv.resident_bytes() / MiB, kv_budget_mib=current_budget / MiB,
                    kv_written_total_mib=engine.kv.written_bytes / MiB,
                    footprint_mib=None if after is None else after / MiB,
                    footprint_before_mib=None if before is None else before / MiB,
                    pressure_level=sig.level if sig.level in (1, 2, 4) else None, available_pct=sig.avail_frac * 100,
                    swap_mib=None if swap is None else swap / MiB, swapout_mib_s=sig.swapout_bps / MiB,
                    compressed_mib=vm["compressor_page_count"] * osmem.PAGE / MiB)

            def wait_until(t):
                while time.monotonic() < origin + t:
                    time.sleep(max(0, min(args.poll_s, origin + t - time.monotonic())))
                    maintain()

            wait_until(0)
            session_finished = {session: finished - origin for session, finished in warmup_finished.items()}
            for step in trace["steps"][warm_count:]:
                session = step["session"]
                ready = ready_time(step, session_finished)
                wait_until(ready)
                previous = session_finished.get(session)
                returning = previous is not None
                started = time.monotonic()
                result = infer(engine, step, returning)
                finished = time.monotonic()
                session_finished[session] = finished - origin
                resume = result.swapin
                t = started - origin
                log(t, "request", step_id=step["step_id"], session=step["session"], scheduled_s=step["t"],
                    lateness_ms=dispatch_lateness_ms(t, ready), tool_wait_s=step.get("tool_wait_s"),
                    dependency_ready_s=ready, session_gap_ms=(t - previous) * 1e3 if returning else None,
                    returning=int(returning),
                    input_tokens=len(step["prompt_token_ids"]), output_tokens=len(result.tokens),
                    ttft_ms=result.ttft_s * 1e3, request_ms=(finished - started) * 1e3,
                    recomputed_tokens=resume.recomputed_tokens, restored_cells=resume.restored_cells,
                    decompressed_cells=resume.decompressed_cells, read_mib=resume.read_bytes / MiB,
                    pending_wait_ms=resume.extra.get("pending_wait_s", 0) * 1e3,
                    dropped_return=int(returning and resume.recomputed_tokens > 0))
                maintain()
            wait_until(max(args.pressure_end, time.monotonic() - origin) + args.settle_s)
            # Background writes still queued count only once they are on the SSD; a failed one
            # fails the run instead of passing as complete.
            drain_ms = engine.kv.drain() * 1e3
            log(max(0, time.monotonic() - origin), "final", policy_ms=drain_ms,
                kv_mib=engine.kv.resident_bytes() / MiB, kv_written_total_mib=engine.kv.written_bytes / MiB,
                pending_write_mib=engine.kv.pending_write_bytes / MiB, inflight_mib=engine.kv.inflight_bytes / MiB)
            meta["final_drain_ms"] = drain_ms
            meta["status"] = "complete"
        except BaseException as error:
            meta["status"] = "failed"
            meta["error"] = str(error)
            raise
        finally:
            stop(holder)
            stop(victim)
            holder_log = args.out / "holder.jsonl"
            if holder_log.exists():
                with holder_log.open(encoding="utf-8") as file:
                    meta["holder_peak_mib"] = max((json.loads(line)["held_mib"] for line in file), default=0)
            if engine is not None:
                engine.close()
            meta["run_finished_s"] = time.monotonic()
            if wall_origin is not None:
                for event in victim_rows(args.out / "victim.csv", wall_origin):
                    t = event.pop("t")
                    kind = event.pop("event")
                    if t >= 0:
                        log(t, kind, **event)
            rows.sort(key=lambda row: row["t"])
            with (args.out / "events.csv").open("w", newline="", encoding="utf-8") as csv_file:
                writer = csv.DictWriter(csv_file, fieldnames=FIELDS)
                writer.writeheader()
                writer.writerows(rows)
            dump(args.out / "meta.json", meta)
    print(args.out / "events.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    replay = subparsers.add_parser("run")
    replay.add_argument("--trace", required=True, type=Path)
    replay.add_argument("--policy", choices=ARMS, required=True)
    replay.add_argument("--round", type=int, required=True)
    replay.add_argument("--out", type=Path, required=True)
    replay.add_argument("--budget-mib", type=int, default=4096)
    replay.add_argument("--max-write-gb", type=float, default=5)
    replay.add_argument("--wildchat-gaps", type=Path, help="Existing WildChat gap-fit JSON for C")
    replay.add_argument("--sync-io", action="store_true",
                        help="Compress and write on the main thread without a time cap (the 11-23 pilot)")
    replay.add_argument("--max-pass-ms", type=float, default=50,
                        help="Main-thread time cap of one maintenance pass (B and C)")
    replay.add_argument("--write-mibps", type=float, default=0, help="Background write rate cap, 0 = none")
    replay.add_argument("--max-inflight-mib", type=float, default=256,
                        help="Cap on numpy copies held by background jobs; past it a pass stops early")
    replay.add_argument("--protect-s", type=float, default=10,
                        help="C: protect conversations used in the last N seconds, 0 = off")
    replay.add_argument("--victim-mib", type=int, default=512)
    replay.add_argument("--poll-s", type=float, default=1)
    replay.add_argument("--settle-s", type=float, default=3)
    replay.add_argument("--scripted", action="store_true", help="Inject logical pressure for a smoke test")
    replay.add_argument("--scripted-level", choices=(2, 4), type=int, default=2)
    child = subparsers.add_parser("pressure-child")
    child.add_argument("--origin", type=float, required=True)
    child.add_argument("--out", type=Path, required=True)
    for subparser in (replay, child):
        subparser.add_argument("--pressure-start", type=float, default=5)
        subparser.add_argument("--pressure-end", type=float, default=40)
        subparser.add_argument("--hold-mib", type=int, default=0)
        subparser.add_argument("--max-swapout-mib", type=int, default=768)
    args = parser.parse_args()
    if args.command == "run":
        run(args)
    else:
        pressure_child(args)


if __name__ == "__main__":
    main()
