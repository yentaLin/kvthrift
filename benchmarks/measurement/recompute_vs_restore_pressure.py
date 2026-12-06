"""Controlled memory pressure: recompute vs restore with a load generator holding memory. One invocation = one pressure level x one wired limit.

Calibration (no timed rows; finds the hog sizes for L1 / L2):
    uv run python -m benchmarks.measurement.recompute_vs_restore_pressure --model REPO --calibrate 0.5 5 12
Measurement:
    uv run python -m benchmarks.measurement.recompute_vs_restore_pressure --model REPO \
        --level-label L1 --hog-gib 5.5 --n 256 1024 2048 --reps 5

Pressure source: benchmarks.measurement.harness.hog, a separate non-MLX process holding --hog-gib of
incompressible anonymous memory (idle by default), with its own safety limits
(--max-swap-gb, --max-swapout-gb, critical pressure, battery, parent exit). The hog
size is the controlled variable; pressure level, swap and compression are observed
per row, never set.

Flow (measurement):
  1. Reference pass per N before the hog starts (assertion (a), fixed continuation,
     KV file written once; restore_natural gets its own F_NOCACHE copy).
  2. Hog ramps to --hog-gib and holds; then wait until settled: one pressure level and
     swapout rate < --settle-max-swapout-mib-s over --settle-window-s, at most
     --settle-max-s (meta.settle). Not settled -> every row is `unknown`.
  3. Warmup per N under the condition, then --reps reps. Unlike Phase 1, the rep loop
     is outermost: each rep runs every (N, mode) unit in a random order from
     random.Random(--seed), plus one restore_natural block at a random position.
Modes (condition label):
  recompute        prefill from an empty cache                         (recompute)
  warm             read the KV file, then restore; residency recorded,
                   not required (pressure may evict it)                (warm_page_cache)
  cold             sudo -n purge, residency 0 required, restore        (cold_after_global_purge)
  restore_natural  block: read every N's natural copy, sleep
                   --natural-hold-s once, untimed GPU wake (measure.gpu_wake:
                   throwaway-cache prefill, no file access) so the post-idle
                   first-use penalty stays outside timing, then restore each
                   N; no purge inside the block; age_s, residency, wake_ms
                   and wake_pid_pageins recorded                          (restore_after_hold)
recompute_postpurge is not run. Timing is benchmarks.measurement.harness.measure, unchanged.

Validity (benchmarks.measurement.harness.validity, run_kind = pressure): swap-ins and pressure != 1 are
covariates, not violations. Invalid: battery, hog not holding its target, cold purge /
residency failure. Unknown: coverage gaps, hog not bracketing, level not settled.
Assertions (a), (b), (d) as in Phase 1; (c) (cold > warm) is not asserted, because under
pressure warm may legitimately lose its page cache.

Preflight: swap gates only --hog-gib 0 (L0) runs. Calibration and L1/L2 inherit swap
from earlier runs (calibration since 2026-10-25), recorded in meta.pre_load_state (calibration) / meta.start_state.
"""

import argparse
import os
import random
import sys
import time

import mlx.core as mx
from mlx_lm.models.cache import make_prompt_cache

from benchmarks.measurement.recompute_vs_restore import _f, _stats, quantile
from benchmarks.measurement.harness import hog as hoglib
from benchmarks.measurement.harness import kvio, measure, validity, vmstat
from benchmarks.measurement.harness.meta import collect, end_state
from benchmarks.measurement.harness.model import (WIRED_POLICIES, apply_wired_limit, expected_kv_bytes_per_token,
                           load_config, load_model)
from benchmarks.measurement.harness.preflight import gate
from benchmarks.measurement.harness.runner import CsvLog, RunDir, Sampler, install_sigterm_handler
from benchmarks.measurement.harness.timing import now_ns

CONDITION = {"recompute": "recompute", "warm": "warm_page_cache",
             "cold": "cold_after_global_purge", "restore_natural": "restore_after_hold"}
NATURAL = "restore_natural"
FIELDS = (["level_label", "hog_gib", "n", "rep", "order_in_rep", "mode", "condition",
           "t0_ns", "t_end_ns", *measure.TIMING_FIELDS, "purge_rc", "purge_ms",
           "resident_before", "resident_after", "age_s", "wake_ms", "wake_pid_pageins",
           "prep_ok", "logits1_match",
           "logits2_match", "file_bytes", "mlx_peak_bytes", "mlx_cache_bytes_before",
           *measure.FAULT_FIELDS, *measure.CACHE_FIELDS, *measure.THERMAL_FIELDS,
           "pid_footprint_before", "pid_footprint_after", "pid_pageins_delta",
           *validity.BOUNDARY_FIELDS])
SUMMARY_METRICS = ["e2e_first_token_ms", "kv_ready_ms", "decode1_ms", "decode2_ms"]
COVARIATES = ["swapins_delta", "swapouts_delta", "pageins_delta", "decompressions_delta",
              "compressions_delta", "pid_pageins_delta", "resident_before"]


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="mlx-community/Llama-3.2-1B-Instruct-4bit")
    ap.add_argument("--calibrate", type=float, nargs=3, metavar=("STEP_GIB", "DWELL_S", "MAX_GIB"),
                    help="calibration staircase instead of measurement")
    ap.add_argument("--stop-after-warn-steps", type=int, default=2)
    ap.add_argument("--level-label", default="L0")
    ap.add_argument("--hog-gib", type=float, default=0.0)
    ap.add_argument("--hog-from-calibration", action="store_true",
                    help="take --hog-gib from the newest calibration run with the same "
                         "--wired-limit: its suggested <level-label> (L1 / L2); L0 -> 0")
    ap.add_argument("--hog-mode", choices=["idle", "active"], default="idle")
    ap.add_argument("--touch-mib-s", type=float, default=0.0)
    ap.add_argument("--ramp-gib-s", type=float, default=1.0)
    ap.add_argument("--max-swap-gb", type=float, default=8.0)
    ap.add_argument("--max-swapout-gb", type=float, default=10.0)
    ap.add_argument("--allow-critical", action="store_true")
    ap.add_argument("--wired-limit", choices=WIRED_POLICIES, default="max_recommended")
    ap.add_argument("--n", type=int, nargs="+", default=[256, 1024, 2048])
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--prefill-step", type=int, default=2048)
    ap.add_argument("--max-write-gb", type=float, default=5.0)
    ap.add_argument("--no-cold", action="store_true", help="skip cold (no sudo needed)")
    ap.add_argument("--no-natural", action="store_true", help="skip restore_natural")
    ap.add_argument("--natural-hold-s", type=float, default=30.0)
    ap.add_argument("--settle-window-s", type=float, default=5.0)
    ap.add_argument("--settle-max-s", type=float, default=60.0)
    ap.add_argument("--settle-max-swapout-mib-s", type=float, default=1.0)
    ap.add_argument("--sampler-hz", type=float, default=10.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", default="pressure")
    ap.add_argument("--force", action="store_true")
    return ap.parse_args()


def hog_kwargs(args, **kw) -> dict:
    return dict(mode=args.hog_mode, touch_mib_s=args.touch_mib_s, ramp_gib_s=args.ramp_gib_s,
                max_swap_gb=args.max_swap_gb, max_swapout_gb=args.max_swapout_gb,
                allow_critical=args.allow_critical,
                stop_after_warn_steps=args.stop_after_warn_steps, **kw)


def system_state() -> dict:
    vm = vmstat.vm_stats()
    return {"swap": vmstat.swap_usage(), "pressure_level": vmstat.pressure_level(),
            "compressor_pages": vm["compressor_page_count"], "swapouts": vm["swapouts"],
            "wired_pages": vm["wire_count"], **vmstat.thermal()}


def wait_settled(args, hog: "hoglib.HogProcess | None") -> dict:
    """Poll pressure and swapouts every 0.5 s until settled or --settle-max-s."""
    obs, t_start = [], time.monotonic()
    while True:
        t = time.monotonic() - t_start
        obs.append((t, vmstat.pressure_level(), vmstat.vm_stats()["swapouts"]))
        if hog is not None and hog.exit_code() is not None:
            raise RuntimeError(f"hog exited during settle: {hog.last()}")
        if validity.settle_status(obs, window_s=args.settle_window_s,
                                  max_swapout_mib_s=args.settle_max_swapout_mib_s,
                                  page_size=kvio.PAGE_SIZE):
            return {"settled": True, "wait_s": t, "pressure_level": obs[-1][1]}
        if t > args.settle_max_s:
            return {"settled": False, "wait_s": t, "pressure_level": obs[-1][1]}
        time.sleep(0.5)


def calibrate(args, pre, run_class):
    """Staircase with the model loaded and idle; per-step summary + suggested L1 / L2."""
    run = RunDir(f"{args.name}_calibration", run_class)
    print(f"results -> {run.path}")
    meta = {"run_class": run_class, "run_kind": "pressure_calibration", "preflight": pre,
            "model": args.model, "staircase": args.calibrate}
    with Sampler(run.file("samples.csv"), args.sampler_hz):
        meta["pre_load_state"] = system_state()   # swap / compressor left by earlier runs
        meta["wired_limit"] = apply_wired_limit(args.wired_limit)
        t_load0 = now_ns()
        load_model(args.model)
        meta["model_load_window_ns"] = [t_load0, now_ns()]
        meta["start_state"] = system_state()
        run.write_json("meta.json", collect(vars(args), **meta))
        step, dwell, max_gib = args.calibrate
        n_steps = int(max_gib / step + 1e-9)
        with hoglib.HogProcess(run.file("hog.csv"), **hog_kwargs(args, staircase=args.calibrate)) as h:
            rc = h.wait_exit(timeout_s=n_steps * (dwell + step / args.ramp_gib_s + 5) + 60)
    rows = hoglib.read_rows(run.file("hog.csv"))
    steps = calibration_steps(rows, meta["start_state"]["compressor_pages"], kvio.PAGE_SIZE)
    log = CsvLog(run.file("calibration.csv"), list(steps[0].keys()) if steps else ["target_gib"])
    for s in steps:
        log.write(s)
    log.close()
    suggestion = suggest_levels(steps, args.settle_max_swapout_mib_s)
    summary = {"run_class": run_class, "hog_exit_code": rc,
               "hog_final": rows[-1] if rows else None, "steps": steps,
               "suggested": suggestion, "end_state": end_state()}
    run.write_json("summary.json", summary)
    md = ["# Pressure calibration — " + args.model, "",
          f"wired_limit={args.wired_limit}, staircase step {step} GiB, dwell {dwell} s, "
          f"max {max_gib} GiB; hog exit {rc} ({rows[-1]['reason'] if rows else '?'})", "",
          "| hog GiB | pressure min/max | compressor growth MiB | swapout MiB/s | "
          "compression ratio |", "|---|---|---|---|---|"]
    md += [f"| {s['target_gib']:.2f} | {s['pressure_min']}/{s['pressure_max']} | "
           f"{s['compressor_growth_mib']:.0f} | {s['swapout_mib_s']:.2f} | "
           f"{_f(s['compression_ratio'])} |" for s in steps]
    md += ["", f"Suggested: L1 = {suggestion['L1_gib']} GiB, L2 = {suggestion['L2_gib']} GiB "
           f"({suggestion['rule']})"]
    with open(run.file("summary.md"), "w") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md))


def calibration_steps(rows: list[dict], compressor0: int, page: int) -> list[dict]:
    """Aggregate hog.csv 'step' rows per target size."""
    out = []
    for target in sorted({r["target_bytes"] for r in rows if r["state"] == "step"}):
        rs = [r for r in rows if r["state"] == "step" and r["target_bytes"] == target]
        dt = (rs[-1]["t_ns"] - rs[0]["t_ns"]) / 1e9
        swapout = rs[-1]["swapouts_since_start_bytes"] - rs[0]["swapouts_since_start_bytes"]
        cp = rs[-1]["compressor_pages"]
        out.append({
            "target_gib": target / 2**30, "samples": len(rs),
            "pressure_min": min(r["pressure_level"] for r in rs),
            "pressure_max": max(r["pressure_level"] for r in rs),
            "compressor_growth_mib": (cp - compressor0) * page / 2**20,
            "swapout_mib_s": swapout / 2**20 / dt if dt > 0 else 0.0,
            "swap_used_mib": rs[-1]["swap_used"] / 2**20,
            "compression_ratio": (rs[-1]["uncompressed_in_compressor_pages"] / cp) if cp else None,
            "hog_footprint_mib": rs[-1]["footprint"] / 2**20,
        })
    return out


def suggest_levels(steps: list[dict], max_swapout_mib_s: float) -> dict:
    """L1: largest step held at pressure 1 with swapout below the settle limit and the
    compressor grown by >= 256 MiB. L2: smallest step held entirely at pressure 2."""
    l1 = [s["target_gib"] for s in steps if s["pressure_max"] == 1
          and s["swapout_mib_s"] < max_swapout_mib_s and s["compressor_growth_mib"] >= 256]
    l2 = [s["target_gib"] for s in steps if s["pressure_min"] == 2 and s["pressure_max"] == 2]
    return {"L1_gib": max(l1) if l1 else None, "L2_gib": min(l2) if l2 else None,
            "rule": "L1 = largest step at pressure 1, swapout below the settle limit, "
                    "compressor +256 MiB; L2 = smallest step held at pressure 2"}


def latest_calibration(wired_limit: str) -> tuple[str, dict]:
    """(run dir name, summary['suggested']) of the newest calibration run whose
    meta.wired_limit.policy is wired_limit."""
    from benchmarks.measurement.harness.preflight import REPO_ROOT
    import json
    runs = sorted((REPO_ROOT / "results" / "measurement").glob("*_pressure_calibration*"), reverse=True)
    for r in runs:
        try:
            meta = json.loads((r / "meta.json").read_text())
            summary = json.loads((r / "summary.json").read_text())
        except (OSError, ValueError):
            continue
        if (meta.get("wired_limit") or {}).get("policy") == wired_limit:
            return r.name, summary["suggested"]
    sys.exit(f"no calibration run with --wired-limit {wired_limit} in results/")


def main():
    args = parse_args()
    if args.hog_from_calibration and not args.calibrate:
        if args.level_label == "L0":
            args.hog_gib, args.hog_gib_source = 0.0, "L0"
        else:
            name, sug = latest_calibration(args.wired_limit)
            gib = sug.get(f"{args.level_label}_gib")
            if gib is None:
                sys.exit(f"{name} suggests no {args.level_label} (suggested: {sug}); "
                         "pass --hog-gib explicitly")
            args.hog_gib, args.hog_gib_source = float(gib), name
        print(f"--hog-from-calibration: {args.level_label} = {args.hog_gib} GiB "
              f"({args.hog_gib_source})")
    install_sigterm_handler()
    do_cold = not args.no_cold and not args.calibrate
    swap_gating = not args.calibrate and args.hog_gib == 0
    pre = gate([args.model], cold=do_cold, force=args.force, swap_gating=swap_gating)
    if do_cold and pre["checks"]["purge_available"]["status"] != "PASS":
        sys.exit("cold mode needs passwordless `sudo -n /usr/sbin/purge`; rerun with --no-cold "
                 "or configure it (see bench/recompute_vs_restore.py).")
    run_class = pre["run_class"]
    if args.calibrate:
        return calibrate(args, pre, run_class)

    config = load_config(args.model)
    bpt_expected = expected_kv_bytes_per_token(config)
    copies = 1 if args.no_natural else 2
    est = {n: n * bpt_expected + (1 << 20) for n in args.n}
    budget = kvio.WriteBudget(args.max_write_gb)
    budget.check(copies * sum(est.values()))

    modes = ["recompute", "warm"] + (["cold"] if do_cold else [])
    units_per_rep = [(n, m) for n in args.n for m in modes] + ([] if args.no_natural else [NATURAL])
    rng = random.Random(args.seed)
    orders = [rng.sample(units_per_rep, len(units_per_rep)) for _ in range(args.reps)]
    natural_n_orders = [rng.sample(args.n, len(args.n)) for _ in range(args.reps)]

    run = RunDir(f"{args.name}_{args.level_label}_wired{args.wired_limit}", run_class)
    print(f"results -> {run.path}")
    meta = {
        "run_class": run_class, "run_kind": "pressure", "preflight": pre, "model": args.model,
        "level_label": args.level_label, "hog_gib": args.hog_gib,
        "hog": hog_kwargs(args), "kv_bytes_per_token_expected": bpt_expected,
        "prefill_step": args.prefill_step, "warmup": args.warmup, "reps": args.reps,
        "modes": modes + ([] if args.no_natural else [NATURAL]),
        "conditions": CONDITION, "unit_orders": orders, "natural_n_orders": natural_n_orders,
        "natural_hold_s": None if args.no_natural else args.natural_hold_s,
        "loop_order": "rep outer; (N, mode) units shuffled per rep",
        "purge_cmd": kvio.PURGE_CMD if do_cold else None,
        "timing_points": "benchmarks.measurement.harness.measure docstring (t0, t_ret, t_kv, t_tok1, t_tok2)",
        "logits_policy": "as Phase 1: lm_head logits for all N positions in prefill",
        "start_state": system_state(),
    }
    log = CsvLog(run.file("runs.csv"), FIELDS)
    failures: list[str] = []
    refs, natural_paths = {}, {}
    hog = None

    with kvio.KVTempDir() as tmp, Sampler(run.file("samples.csv"), args.sampler_hz):
        meta["kv_tmp_dir"] = tmp
        meta["wired_limit"] = apply_wired_limit(args.wired_limit)
        t_load0 = now_ns()
        model, _, config, snapshot = load_model(args.model)
        meta["model_load_window_ns"] = [t_load0, now_ns()]
        meta["snapshot"] = str(snapshot)
        probe = make_prompt_cache(model)
        meta["kvcache"] = {"class": type(probe[0]).__name__,
                           "step": getattr(type(probe[0]), "step", None), "layers": len(probe)}
        del probe
        try:
            mx.random.seed(args.seed)
            for n in args.n:
                tokens = mx.random.randint(0, config["vocab_size"], (1, n))
                mx.eval(tokens)
                ref, info = measure.make_reference(model, tokens, args.prefill_step,
                                                   measure.kv_path(tmp, n), budget, est[n])
                bpt = info["kv_bytes_per_token_measured"]
                assert bpt == bpt_expected, (
                    f"(a) N={n}: measured {bpt} B/token != config {bpt_expected} B/token")
                refs[n] = ref
                if not args.no_natural:
                    natural_paths[n] = os.path.join(tmp, f"kv_natural_n{n}.safetensors")
                    kvio.copy_uncached(ref["path"], natural_paths[n], budget)
                meta.setdefault("reference", {})[n] = info
                print(f"N={n}: (a) ok, {bpt:.0f} B/token {info['kv_dtype']}")

            if args.hog_gib > 0:
                hog = hoglib.HogProcess(run.file("hog.csv"), **hog_kwargs(args, gib=args.hog_gib))
                hog.__enter__()
                meta["hog_hold_row"] = hog.wait_for(
                    ("hold",), timeout_s=args.hog_gib / args.ramp_gib_s * 3 + 120)
            meta["settle"] = wait_settled(args, hog)
            meta["settled_state"] = system_state()
            print(f"level {args.level_label} ({args.hog_gib} GiB): settle {meta['settle']}")
            run.write_json("meta.json", collect(vars(args), **meta))

            for n in args.n:
                for _ in range(args.warmup):
                    measure.timed(model, "recompute", refs[n], args.prefill_step)
                    measure.warm_read(refs[n]["path"])
                    measure.timed(model, "warm", refs[n], args.prefill_step)

            for rep in range(args.reps):
                pos = 0
                for unit in orders[rep]:
                    if hog is not None and hog.exit_code() is not None:
                        raise RuntimeError(f"hog exited mid-run: {hog.last()}")
                    if unit == NATURAL:
                        prepped = {}
                        for n in natural_n_orders[rep]:
                            measure.warm_read(natural_paths[n])
                            prepped[n] = time.monotonic()
                        time.sleep(args.natural_hold_s)
                        wake = measure.gpu_wake(model)
                        for n in natural_n_orders[rep]:
                            row = one_row(args, model, refs[n], n, rep, pos, NATURAL,
                                          path=natural_paths[n], age_s=time.monotonic() - prepped[n])
                            row.update(wake)
                            check_row(row, meta, failures)
                            log.write(row)
                            pos += 1
                        continue
                    n, mode = unit
                    row = one_row(args, model, refs[n], n, rep, pos, mode)
                    check_row(row, meta, failures)
                    log.write(row)
                    pos += 1
                print(f"rep {rep + 1}/{args.reps} done")
        except (RuntimeError, TimeoutError) as e:
            failures.append(f"aborted: {e}")
            print(f"ABORTED: {e}", file=sys.stderr)
        finally:
            log.close()
            if hog is not None:
                hog.__exit__(None, None, None)

    hog_rows = hoglib.read_rows(run.file("hog.csv")) if args.hog_gib > 0 else None
    target = hoglib._page_align(int(args.hog_gib * 2**30)) if args.hog_gib > 0 else 0
    rows = validity.validate(log.rows, run.file("samples.csv"), run_class=run_class,
                             sampler_hz=args.sampler_hz, require_pressure_normal=False,
                             allow_swapin=True, hog_rows=hog_rows, hog_target_bytes=target,
                             settled=meta.get("settle", {}).get("settled", False))
    vlog = CsvLog(run.file("runs_validated.csv"), FIELDS + validity.VALIDATED_FIELDS + ["valid"])
    for r in rows:
        vlog.write(r)
    vlog.close()
    if "settle" not in meta:  # aborted before meta.json was written
        run.write_json("meta.json", collect(vars(args), **meta))

    summary = summarize(rows, args.n, meta["modes"])
    summary.update(run_class=run_class, level_label=args.level_label, hog_gib=args.hog_gib,
                   wired_limit=args.wired_limit, settle=meta.get("settle"),
                   validity_counts={v: sum(r["validity"] == v for r in rows)
                                    for v in ("valid", "invalid", "unknown")},
                   hog_final=hog_rows[-1] if hog_rows else None, failures=failures,
                   write_bytes_total=budget.written, end_state=end_state())
    reasons = {}
    for r in rows:
        for reason in filter(None, r["invalid_reasons"].split(";")):
            reasons[reason.split("=")[0]] = reasons.get(reason.split("=")[0], 0) + 1
    summary["invalid_reason_counts"] = reasons
    run.write_json("summary.json", summary)
    md = render_md(summary, args, meta["modes"])
    with open(run.file("summary.md"), "w") as f:
        f.write(md)
    print(md)
    if failures:
        print("FAILURES:\n  " + "\n  ".join(failures), file=sys.stderr)
        sys.exit(1)


def one_row(args, model, ref, n, rep, pos, mode, path=None, age_s=None) -> dict:
    row = {"level_label": args.level_label, "hog_gib": args.hog_gib, "n": n, "rep": rep,
           "order_in_rep": pos, "mode": mode, "condition": CONDITION[mode],
           "file_bytes": ref["file_bytes"], "age_s": age_s}
    if path is not None:
        ref = {**ref, "path": path}
    if mode == "cold":
        row["purge_rc"], row["purge_ms"] = kvio.purge()
    if mode == "warm":
        measure.warm_read(ref["path"])
    if mode != "recompute":
        row["resident_before"] = kvio.resident_fraction(ref["path"])
    pr0 = vmstat.proc_rusage(os.getpid()) or {}
    row.update(measure.timed(model, mode, ref, args.prefill_step))
    pr1 = vmstat.proc_rusage(os.getpid()) or {}
    row["pid_footprint_before"] = pr0.get("phys_footprint")
    row["pid_footprint_after"] = pr1.get("phys_footprint")
    row["pid_pageins_delta"] = (pr1["pageins"] - pr0["pageins"]) if pr0 and pr1 else None
    if mode != "recompute":
        row["resident_after"] = kvio.resident_fraction(ref["path"])
    # warm / natural residency is a covariate under pressure; only cold keeps its rule
    row["prep_ok"] = (row.get("resident_before") == 0.0 and row.get("purge_rc") == 0
                      if mode == "cold" else True)
    return row


def check_row(row, meta, failures):
    tag = f"N={row['n']} rep={row['rep']} {row['mode']}"
    if not (row["logits1_match"] and row["logits2_match"]):
        failures.append(f"(b) {tag}: logits differ from reference")
    if row["kv_capacity_end"] is not None:
        step = meta["kvcache"]["step"]
        want = row["kv_capacity_ready"] + (step if row["decode1_expands_cache"] else 0)
        if row["kv_capacity_end"] != want:
            failures.append(f"(d) {tag}: kv_capacity_end {row['kv_capacity_end']} != {want}")


def summarize(rows, ns, modes):
    """Per (N, mode): statistics over valid + prep_ok rows; covariate medians over the
    same rows; median e2e ratio recompute / each restore mode."""
    per_n = {}
    for n in ns:
        per_n[n] = {}
        for mode in modes:
            rs = [r for r in rows if r["n"] == n and r["mode"] == mode]
            ok = [r for r in rs if r["valid"] and r["prep_ok"]]
            per_n[n][mode] = {
                "condition": CONDITION[mode], "used": len(ok), "total": len(rs),
                **{m: _stats([r[m] for r in ok]) for m in SUMMARY_METRICS},
                "covariates_median": {c: quantile([r[c] for r in ok if r.get(c) is not None], 0.5)
                                      for c in COVARIATES},
                "pressure_max_seen": max((r["pressure_max"] for r in rs
                                          if r["pressure_max"] is not None), default=None),
            }
        rec = per_n[n].get("recompute", {}).get("e2e_first_token_ms")
        per_n[n]["recompute_over_restore_e2e"] = {
            m: (rec["median"] / per_n[n][m]["e2e_first_token_ms"]["median"])
            if rec and per_n[n][m]["e2e_first_token_ms"] else None
            for m in modes if m != "recompute"}
    return {"per_n": per_n}


def render_md(summary, args, modes):
    lines = [f"# Pressure run — {args.model}", ""]
    if summary["run_class"] != "formal":
        lines += [f"> **RUN CLASS: {summary['run_class'].upper()}.** Exploratory only; "
                  "exclude from all conclusions.", ""]
    vc, st = summary["validity_counts"], summary.get("settle") or {}
    lines += [f"level {args.level_label}: hog {args.hog_gib} GiB ({args.hog_mode}), "
              f"wired_limit={args.wired_limit}, settled={st.get('settled')} "
              f"after {_f(st.get('wait_s'), 1)} s at pressure {st.get('pressure_level')}", "",
              f"Rows: {vc['valid']} valid, {vc['invalid']} invalid, {vc['unknown']} unknown. "
              f"Reasons: {summary['invalid_reason_counts'] or 'none'}", "",
              "Swap-ins and pressure are covariates here, not validity rules. Statistics over "
              "valid + prep_ok rows.", "",
              "| N | condition | used/total | e2e ms med [p90] | kv_ready ms med | decode1 ms med "
              "| resident_before med | swapins med | pid pageins med | pressure max |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for n, per in summary["per_n"].items():
        for mode in modes:
            s, cov = per[mode], per[mode]["covariates_median"]
            mp = lambda k: (f"{s[k]['median']:.2f} [{s[k]['p90']:.2f}]" if s[k] else "–")
            med = lambda k: _f(s[k]["median"]) if s[k] else "–"
            lines.append(f"| {n} | {s['condition']} | {s['used']}/{s['total']} | "
                         f"{mp('e2e_first_token_ms')} | {med('kv_ready_ms')} | {med('decode1_ms')} | "
                         f"{_f(cov['resident_before'], 3)} | {_f(cov['swapins_delta'], 0)} | "
                         f"{_f(cov['pid_pageins_delta'], 0)} | {s['pressure_max_seen']} |")
    lines += ["", "## recompute / restore (median e2e)", "", "| N | " + " | ".join(
        m for m in modes if m != "recompute") + " |", "|---|" + "---|" * (len(modes) - 1)]
    for n, per in summary["per_n"].items():
        lines.append(f"| {n} | " + " | ".join(_f(per["recompute_over_restore_e2e"][m])
                                              for m in modes if m != "recompute") + " |")
    lines += ["", f"KV bytes written: {summary['write_bytes_total']}",
              "Failures: " + ("none" if not summary["failures"] else "; ".join(summary["failures"]))]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
