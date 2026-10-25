"""Diagnostic: why is the first decode step slower after a cold restore?

    uv run python -m bench.diag_cold_decode --n 256 --reps 3 [--no-cold] [--force]

Not part of the cost model. Same harness, preflight gate and validity rules as Phase 1.

Modes per rep, interleaved in this order (warm_idle last so it can match the purge):
  recompute   prefill N tokens from an empty cache
  warm        untimed warming read of the KV file (resident_before must be 1.0), restore
  cold        sudo -n purge, verify residency == 0, restore
  warm_idle   warming read, then sleep for this rep's cold purge_ms (or --idle-ms with
              --no-cold), restore. Isolates "device idle for purge-length" from "purge".

Timing, continuation inputs and fault counters: harness.measure (shared with Phase 1).
resident_after (untimed, after t_tok2) shows whether the read went through the
page cache.

A one-time probe (untimed) runs lsof on this process while a restored cache is lazy
and after it is evaluated, to see whether MLX holds the KV file open or mmapped.
"""

import argparse
import os
import statistics
import subprocess
import sys
import time

import mlx.core as mx
from mlx_lm.models.cache import load_prompt_cache

from harness import kvio, measure, validity
from harness.meta import collect, end_state
from harness.model import expected_kv_bytes_per_token, load_model
from harness.preflight import gate
from harness.runner import CsvLog, RunDir, Sampler, install_sigterm_handler

FIELDS = (["n", "rep", "mode", "t0_ns", "t_end_ns", "idle_ms", *measure.TIMING_FIELDS,
           "purge_rc", "purge_ms", "resident_before", "resident_after", "prep_ok",
           "logits1_match", "logits2_match", "mlx_peak_bytes", "mlx_cache_bytes_before",
           *measure.FAULT_FIELDS, *measure.CACHE_FIELDS, *measure.THERMAL_FIELDS,
           *validity.BOUNDARY_FIELDS])
SUMMARY_COLS = ["load_returned_ms", "kv_eval_ms", "kv_ready_ms", "decode1_ms", "decode2_ms",
                "e2e_first_token_ms", "kv_eval_majflt", "decode1_majflt", "decode1_minflt"]


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="mlx-community/Llama-3.2-1B-Instruct-4bit")
    ap.add_argument("--n", type=int, nargs="+", default=[256])
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--prefill-step", type=int, default=2048)
    ap.add_argument("--idle-ms", type=float, default=600.0,
                    help="warm_idle sleep when --no-cold (with cold: this rep's purge_ms)")
    ap.add_argument("--max-write-gb", type=float, default=5.0)
    ap.add_argument("--no-cold", action="store_true")
    ap.add_argument("--sampler-hz", type=float, default=10.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", default="diag_cold_decode")
    ap.add_argument("--force", action="store_true")
    return ap.parse_args()


def lsof_entries(path: str) -> list[str]:
    """lsof lines (fd + type) for `path` in this process; fd 'txt' = memory-mapped."""
    real = os.path.realpath(path)
    out = subprocess.run(["lsof", "-p", str(os.getpid()), "-Ffn"], capture_output=True,
                         text=True).stdout.splitlines()
    hits, fd = [], None
    for line in out:
        if line.startswith("f"):
            fd = line[1:]
        elif line.startswith("n") and os.path.realpath(line[1:]) == real:
            hits.append(fd)
    return hits


def probe_mapping(path: str) -> dict:
    c = load_prompt_cache(path)
    lazy = lsof_entries(path)
    mx.eval([x.state for x in c])
    evaluated = lsof_entries(path)
    del c
    return {"lazy_after_load": lazy, "after_eval": evaluated, "after_del": lsof_entries(path),
            "note": "fd number = open descriptor, 'txt' = memory-mapped, [] = not held"}


def main():
    args = parse_args()
    install_sigterm_handler()
    do_cold = not args.no_cold
    pre = gate([args.model], cold=do_cold, force=args.force)
    if do_cold and pre["checks"]["purge_available"]["status"] != "PASS":
        sys.exit("cold mode needs passwordless `sudo -n /usr/sbin/purge`; rerun with --no-cold")
    run_class = pre["run_class"]

    model, _, config, snapshot = load_model(args.model)
    bpt = expected_kv_bytes_per_token(config)
    budget = kvio.WriteBudget(args.max_write_gb)
    budget.check(sum(n * bpt + (1 << 20) for n in args.n))

    run = RunDir(args.name, run_class)
    print(f"results -> {run.path}")
    modes = ["recompute", "warm"] + (["cold"] if do_cold else []) + ["warm_idle"]
    log = CsvLog(run.file("runs.csv"), FIELDS)
    failures, refs = [], {}
    meta_extra = {"run_class": run_class, "preflight": pre, "model": args.model,
                  "snapshot": str(snapshot), "kv_bytes_per_token_expected": bpt,
                  "modes_order_per_rep": modes, "mlx_load_impl": (
                      f"mlx {mx.__version__} include/mlx/io/load.h: mx.load -> lazy Load primitive over "
                      "ParallelFileReader (fd + pread, 32 MiB batches, thread pool); libmlx "
                      "also imports mmap, so the runtime probe below is the evidence")}

    with kvio.KVTempDir() as tmp, Sampler(run.file("samples.csv"), args.sampler_hz):
        try:
            mx.random.seed(args.seed)
            for n in args.n:
                tokens = mx.random.randint(0, config["vocab_size"], (1, n))
                refs[n], info = measure.make_reference(model, tokens, args.prefill_step,
                                                       measure.kv_path(tmp, n), budget,
                                                       n * bpt + (1 << 20))
                assert info["kv_bytes_per_token_measured"] == bpt, "(a) KV bytes/token mismatch"
                meta_extra.setdefault("reference", {})[n] = info
            meta_extra["mapping_probe"] = probe_mapping(refs[args.n[0]]["path"])
            print("mapping probe:", meta_extra["mapping_probe"])
            run.write_json("meta.json", collect(vars(args), **meta_extra))

            for n in args.n:
                r = refs[n]
                for _ in range(args.warmup):
                    measure.timed(model, "recompute", r, args.prefill_step)
                    measure.warm_read(r["path"])
                    measure.timed(model, "warm", r, args.prefill_step)
                for rep in range(args.reps):
                    cold_purge_ms = None
                    for mode in modes:
                        row = {"n": n, "rep": rep, "mode": mode}
                        if mode == "cold":
                            row["purge_rc"], row["purge_ms"] = kvio.purge()
                            cold_purge_ms = row["purge_ms"]
                        if mode in ("warm", "warm_idle"):
                            measure.warm_read(r["path"])
                        if mode == "warm_idle":
                            row["idle_ms"] = cold_purge_ms if cold_purge_ms else args.idle_ms
                            time.sleep(row["idle_ms"] / 1e3)
                        if mode != "recompute":
                            row["resident_before"] = kvio.resident_fraction(r["path"])
                        row.update(measure.timed(model, mode, r, args.prefill_step))
                        if mode != "recompute":
                            row["resident_after"] = kvio.resident_fraction(r["path"])
                        row["prep_ok"] = {"recompute": True,
                                          "warm": row.get("resident_before") == 1.0,
                                          "warm_idle": row.get("resident_before") == 1.0,
                                          "cold": row.get("resident_before") == 0.0
                                          and row.get("purge_rc") == 0}[mode]
                        if not (row["logits1_match"] and row["logits2_match"]):
                            failures.append(f"(b) N={n} rep={rep} {mode}: logits differ")
                        log.write(row)
                    print(f"N={n} rep {rep + 1}/{args.reps} done")
        finally:
            log.close()

    rows = validity.validate(log.rows, run.file("samples.csv"), run_class=run_class,
                             sampler_hz=args.sampler_hz)
    vlog = CsvLog(run.file("runs_validated.csv"), FIELDS + validity.VALIDATED_FIELDS + ["valid"])
    for row in rows:
        vlog.write(row)
    vlog.close()

    summary = {"run_class": run_class, "failures": failures, "per_n": {},
               "validity_counts": {v: sum(r["validity"] == v for r in rows)
                                   for v in ("valid", "invalid", "unknown")},
               "end_state": end_state(), "write_bytes_total": budget.written}
    lines = [f"# Cold-decode diagnostic — {args.model}", ""]
    if run_class != "formal":
        lines += [f"> **RUN CLASS: {run_class.upper()}.** Diagnostic only; exclude from conclusions.", ""]
    lines += [f"Rows: {summary['validity_counts']}. Medians over rows with validity == valid "
              "and prep_ok (count shown). Fault counts are this process only.", "",
              "| N | mode | used/total | " + " | ".join(SUMMARY_COLS) + " |",
              "|---|---|---|" + "---|" * len(SUMMARY_COLS)]
    for n in args.n:
        summary["per_n"][n] = {}
        for mode in modes:
            rs = [x for x in rows if x["n"] == n and x["mode"] == mode]
            ok = [x for x in rs if x["valid"] and x["prep_ok"]]
            med = {c: (statistics.median(x[c] for x in ok) if ok and ok[0].get(c) is not None
                       else None) for c in SUMMARY_COLS}
            summary["per_n"][n][mode] = {"used": len(ok), "total": len(rs), **med}
            cells = " | ".join("–" if v is None else f"{v:.2f}" for v in med.values())
            lines.append(f"| {n} | {mode} | {len(ok)}/{len(rs)} | {cells} |")
    lines += ["", f"Mapping probe: {meta_extra['mapping_probe']}",
              "Assertions: " + ("all passed" if not failures else "; ".join(failures))]
    run.write_json("summary.json", summary)
    with open(run.file("summary.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    if failures:
        sys.exit(1)


if __name__ == "__main__":
    main()
