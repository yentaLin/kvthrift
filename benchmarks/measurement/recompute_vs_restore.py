"""Phase 1: recompute (prefill) vs SSD restore of a contiguous mlx_lm KV cache.

    uv run python -m benchmarks.measurement.recompute_vs_restore \
        --model mlx-community/Llama-3.2-1B-Instruct-4bit --n 256 1024 --reps 5

Modes per rep (condition label in parentheses). By default (--mode-order shuffled) each
(N, rep) runs them in its own random order, drawn up front from random.Random(--seed)
and recorded in meta.mode_orders and per row as order_in_rep; this keeps a fixed
neighbour (e.g. warm always right after a multi-second recompute) and thermal drift from
biasing one mode. --mode-order fixed keeps the listed order. N are processed in
command-line order.
  recompute            prefill N tokens from an empty cache            (recompute)
  warm                 restore; KV file verified fully in page cache   (warm_page_cache)
  cold                 sudo -n purge, verify residency == 0, restore   (cold_after_global_purge)
  recompute_postpurge  sudo -n purge, then prefill               (recompute_after_global_purge)
--wired-limit (default max_recommended, as vllm-metal sets it) is applied with
mx.set_wired_limit before the model loads and recorded in meta.wired_limit. Runs before
2026-10-25 (r3 included) never set it, i.e. the MLX default 0.
Extra modes (--extra-modes, appended to every rep and shuffled with the others):
  recompute_last  prefill with lm_head on the last position only (measure.prefill
                  logits='last'), the logits work a serving engine does   (recompute_last_logits)
  raw_warm        plain pread of the KV file, page cache warm, no
                  safetensors / MLX (measure.raw_read)                     (raw_read_warm)
  raw_cold        same after sudo -n purge, residency 0 required          (raw_read_cold)
--kv-bits 8|4 quantizes the KV cache (mlx_lm to_quantized, group 64): the reference,
the KV file and every recompute (inside timing) use the quantized cache; (a) checks the
quantized bytes/token; meta.reference[N].quant_accuracy compares with FP16 (untimed).
--long-n / --long-reps: N >= long-n use long-reps reps (design R1: 3 reps from 4096).
Partial hits (--partial-fracs P..., --partial-states cold|warm):
mode partial<100P>_<state> restores the first k = round(P*N/BLOCK)*BLOCK tokens from their
own k-token KV file and prefills the other N - k (measure.timed_partial); (b) compares
with a partial reference made the same way (measure.make_partial_reference). N where k
would be 0 or N get no partial rows. FP16 KV only.
`purge` drops the whole unified buffer cache, not just the KV file, so "cold" means
cold-after-global-purge: other file-backed pages are evicted too.

Timing (benchmarks.measurement.harness.measure): fixed continuation tok1/tok2 from the reference pass in every
mode. Per row: load_returned_ms, kv_eval_ms, kv_ready_ms (t0 -> KV materialized),
decode1_ms, decode2_ms, e2e_first_token_ms (t0 -> first new token on host).
Summaries are median / p90 over per-row values; components are never summed.

Assertions:
  (a) cache.state bytes / N == KV bytes/token from config.json (before any timing)
  (b) decode1 and decode2 logits after every mode are bitwise equal to the reference
  (c) per N, median cold kv_ready_ms > median warm kv_ready_ms (rows used in summaries)
  (d) measured kv_capacity_end matches the KVCache growth rule (benchmarks.measurement.harness.measure)
(b) and (c) are checked after all CSVs are written; failures exit with status 1.

Preflight (benchmarks.measurement.harness.preflight) gates the start; --force runs anyway, labelled
run_class=forced (results dir suffix _FORCED), excluded from conclusions.

--swapin-rule record (2026-10-26, for 8B): swap-ins inside a timed
region are recorded (swapins_delta) instead of invalidating the row, as in the pressure
runs, because loading an 8B model on 16 GB pushes other processes to swap and they page
back during long recompute windows. Pressure != 1, battery and the cold rules still
invalidate. Default strict keeps the original rule.

Validity (benchmarks.measurement.harness.validity): runs.csv is written live (raw). After the sampler stops,
runs_validated.csv adds validity = valid|invalid|unknown per row. prep_ok is separate:
warm rows need resident_before == 1.0, cold rows purge rc 0 and residency 0.
Summaries use only rows with validity == valid and prep_ok. Analysis must read
runs_validated.csv.
"""

import argparse
import os
import random
import sys

import mlx.core as mx
from mlx_lm.models.cache import make_prompt_cache

from benchmarks.measurement.harness import kvio, measure, validity
from benchmarks.measurement.harness.meta import collect, end_state
from benchmarks.measurement.harness.model import (WIRED_POLICIES, apply_wired_limit, expected_kv_bytes_per_token,
                           load_config, load_model)
from benchmarks.measurement.harness.preflight import gate
from benchmarks.measurement.harness.runner import CsvLog, RunDir, Sampler, install_sigterm_handler
from benchmarks.measurement.harness.timing import now_ns

CONDITION = {"recompute": "recompute", "warm": "warm_page_cache",
             "cold": "cold_after_global_purge",
             "recompute_postpurge": "recompute_after_global_purge",
             "recompute_last": "recompute_last_logits", "raw_warm": "raw_read_warm",
             "raw_cold": "raw_read_cold"}
EXTRA_MODES = ("recompute_last", "raw_warm", "raw_cold")
PURGED = ("cold", "recompute_postpurge", "raw_cold")
FILE_MODES = ("warm", "cold", "raw_warm", "raw_cold")
PARTIAL_BLOCK = 16  # tokens; vllm-metal block size, so k is a whole number of blocks


def partial_k(n: int, frac: float) -> int:
    return round(frac * n / PARTIAL_BLOCK) * PARTIAL_BLOCK


def partial_mode(frac: float, state: str) -> str:
    return f"partial{round(frac * 100)}_{state}"
FIELDS = (["n", "rep", "order_in_rep", "mode", "condition", "t0_ns", "t_end_ns",
           *measure.TIMING_FIELDS,
           "purge_rc", "purge_ms", "resident_before", "resident_after", "prep_ok",
           "logits1_match", "logits2_match", "file_bytes", "mlx_peak_bytes",
           "mlx_cache_bytes_before", *measure.FAULT_FIELDS, *measure.CACHE_FIELDS,
           *measure.THERMAL_FIELDS, *measure.RAW_FIELDS, *measure.PARTIAL_FIELDS,
           *validity.BOUNDARY_FIELDS])
SUMMARY_METRICS = ["kv_ready_ms", "e2e_first_token_ms", "decode1_ms", "decode2_ms",
                   "load_returned_ms", "kv_eval_ms", "raw_read_ms", "partial_restore_ms",
                   "partial_prefill_ms"]


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="mlx-community/Llama-3.2-1B-Instruct-4bit")
    ap.add_argument("--n", type=int, nargs="+", default=[256, 1024])
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--warmup", type=int, default=1,
                    help="untimed recompute and warm restore per N")
    ap.add_argument("--prefill-step", type=int, default=2048)
    ap.add_argument("--max-write-gb", type=float, default=5.0)
    ap.add_argument("--no-cold", action="store_true",
                    help="skip cold and recompute_postpurge (no sudo needed)")
    ap.add_argument("--sampler-hz", type=float, default=10.0)
    ap.add_argument("--seed", type=int, default=0,
                    help="prompt tokens (mx.random) and mode order (random.Random)")
    ap.add_argument("--mode-order", choices=["shuffled", "fixed"], default="shuffled",
                    help="per-rep mode order (default: shuffled per N and rep)")
    ap.add_argument("--extra-modes", nargs="*", choices=EXTRA_MODES, default=[])
    ap.add_argument("--kv-bits", type=int, choices=[16, 8, 4], default=16)
    ap.add_argument("--partial-fracs", type=float, nargs="*", default=[],
                    help="partial-hit fractions of N restored from SSD (e.g. 0.25 0.5 0.75)")
    ap.add_argument("--partial-states", nargs="+", choices=["cold", "warm"], default=["cold"])
    ap.add_argument("--long-n", type=int, default=4096, help="N from which --long-reps apply")
    ap.add_argument("--long-reps", type=int, default=3)
    ap.add_argument("--swapin-rule", choices=["strict", "record"], default="strict",
                    help="strict: a swap-in in a timed region invalidates the row; "
                         "record: kept as a covariate (8B on 16 GB)")
    ap.add_argument("--wired-limit", choices=WIRED_POLICIES, default="max_recommended",
                    help="mx.set_wired_limit policy (max_recommended = vllm-metal's setting)")
    ap.add_argument("--name", default="recompute_vs_restore")
    ap.add_argument("--force", action="store_true",
                    help="run even if preflight fails; labelled run_class=forced")
    return ap.parse_args()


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

    config = load_config(args.model)
    bpt_expected = expected_kv_bytes_per_token(config, args.kv_bits, measure.KV_GROUP_SIZE)
    est = {n: int(n * bpt_expected) + (1 << 20) for n in args.n}
    reps_for = {n: args.long_reps if n >= args.long_n else args.reps for n in args.n}
    if "raw_cold" in args.extra_modes and not do_cold:
        sys.exit("raw_cold needs purge; drop --no-cold or remove raw_cold")
    if args.partial_fracs and args.kv_bits != 16:
        sys.exit("--partial-fracs supports FP16 KV only")
    if "cold" in args.partial_states and args.partial_fracs and not do_cold:
        sys.exit("partial cold rows need purge; drop --no-cold or use --partial-states warm")
    partials = {partial_mode(f, s): (f, s) for f in args.partial_fracs for s in args.partial_states}
    for m, (f, s) in partials.items():
        CONDITION[m] = f"partial_{round(f * 100)}pct_{s}"
    for n in args.n:
        est[n] += sum(partial_k(n, f) * int(bpt_expected) + (1 << 20) for f in args.partial_fracs)
    budget = kvio.WriteBudget(args.max_write_gb)
    budget.check(sum(est.values()))  # fail before doing anything

    run = RunDir(args.name, run_class)
    print(f"results -> {run.path}")
    modes = (["recompute", "warm"] + (["cold", "recompute_postpurge"] if do_cold else [])
             + list(args.extra_modes) + list(partials))

    def modes_for(n):
        return [m for m in modes if m not in partials or 0 < partial_k(n, partials[m][0]) < n]

    order_rng = random.Random(args.seed)
    mode_orders = {n: [order_rng.sample(modes_for(n), len(modes_for(n)))
                       if args.mode_order == "shuffled" else modes_for(n)
                       for _ in range(reps_for[n])] for n in args.n}
    log = CsvLog(run.file("runs.csv"), FIELDS)
    failures: list[str] = []
    refs = {}
    meta_extra = {
        "run_class": run_class, "preflight": pre,
        "model": args.model,
        "config": {k: config.get(k) for k in ("num_hidden_layers", "num_key_value_heads",
                                               "num_attention_heads", "hidden_size", "head_dim",
                                               "torch_dtype", "vocab_size", "quantization")},
        "kv_bytes_per_token_expected": bpt_expected,
        "sampler_covers_model_load": True,
        "prefill_step": args.prefill_step, "warmup": args.warmup, "reps": args.reps,
        "reps_per_n": reps_for, "kv_bits": args.kv_bits, "kv_group_size": measure.KV_GROUP_SIZE,
        "modes": modes, "mode_order": args.mode_order, "mode_orders": mode_orders,
        "conditions": {m: CONDITION[m] for m in modes},
        "purge_cmd": kvio.PURGE_CMD if do_cold else None,
        "timing_points": "benchmarks.measurement.harness.measure docstring (t0, t_ret, t_kv, t_tok1, t_tok2)",
        "n_order": args.n,
        "swapin_rule": args.swapin_rule,
        "logits_policy": ("prefill runs the model on all N positions, so lm_head logits are "
                          "computed for every position (mlx_lm model __call__); the last "
                          "position is sliced. Cost model describes this implementation."),
    }

    with kvio.KVTempDir() as tmp, Sampler(run.file("samples.csv"), args.sampler_hz):
        meta_extra["kv_tmp_dir"] = tmp
        # Sampler is already running, so swap/pressure during the model load is observed.
        meta_extra["wired_limit"] = apply_wired_limit(args.wired_limit)
        t_load0 = now_ns()
        model, _, config, snapshot = load_model(args.model)
        meta_extra["model_load_window_ns"] = [t_load0, now_ns()]
        meta_extra["snapshot"] = str(snapshot)
        probe = make_prompt_cache(model)
        meta_extra["kvcache"] = {"class": type(probe[0]).__name__,
                                 "step": getattr(type(probe[0]), "step", None),
                                 "layers": len(probe)}
        del probe
        try:
            # Reference pass per N: assertion (a), fixed continuation, write KV file once.
            mx.random.seed(args.seed)
            for n in args.n:
                tokens = mx.random.randint(0, config["vocab_size"], (1, n))
                mx.eval(tokens)
                ref, info = measure.make_reference(model, tokens, args.prefill_step,
                                                   measure.kv_path(tmp, n), budget, est[n],
                                                   kv_bits=args.kv_bits)
                if args.kv_bits != 16:
                    info["quant_accuracy"] = measure.quant_accuracy(
                        model, tokens, args.prefill_step, args.kv_bits)
                bpt = info["kv_bytes_per_token_measured"]
                assert bpt == bpt_expected, (
                    f"(a) N={n}: measured {bpt} B/token != config {bpt_expected} B/token")
                ref["partials"] = {}
                for f in args.partial_fracs:
                    k = partial_k(n, f)
                    if not 0 < k < n:
                        continue
                    part, pinfo = measure.make_partial_reference(
                        model, ref, k, args.prefill_step,
                        os.path.join(tmp, f"kv_n{n}_k{k}.safetensors"), budget,
                        int(k * bpt_expected) + (1 << 20))
                    ref["partials"][f] = part
                    info.setdefault("partial", {})[f] = pinfo
                refs[n] = ref
                meta_extra.setdefault("reference", {})[n] = info
                print(f"N={n}: (a) ok, {bpt:.0f} B/token {info['kv_dtype']}, "
                      f"file {info['file_bytes']} B, write {info['write_ms_nocache_fullfsync']:.1f} ms")
            run.write_json("meta.json", collect(vars(args), **meta_extra))

            for n in args.n:
                r = refs[n]
                for _ in range(args.warmup):
                    measure.timed(model, "recompute", r, args.prefill_step)
                    measure.warm_read(r["path"])
                    measure.timed(model, "warm", r, args.prefill_step)

                for rep in range(reps_for[n]):
                    for pos, mode in enumerate(mode_orders[n][rep]):
                        row = {"n": n, "rep": rep, "order_in_rep": pos, "mode": mode,
                               "condition": CONDITION[mode],
                               "file_bytes": r["file_bytes"]}
                        if mode in partials:
                            frac, state = partials[mode]
                            part = r["partials"][frac]
                            row["file_bytes"] = part["file_bytes"]
                            if state == "cold":
                                row["purge_rc"], row["purge_ms"] = kvio.purge()
                            else:
                                measure.warm_read(part["path"])
                            row["resident_before"] = kvio.resident_fraction(part["path"])
                            row.update(measure.timed_partial(model, r, part, args.prefill_step))
                            row["resident_after"] = kvio.resident_fraction(part["path"])
                            row["prep_ok"] = (row["resident_before"] == 1.0 if state == "warm" else
                                              row["resident_before"] == 0.0 and row.get("purge_rc") == 0)
                            if not (row["logits1_match"] and row["logits2_match"]):
                                failures.append(f"(b) N={n} rep={rep} {mode}: logits differ from "
                                                "the partial reference")
                            log.write(row)
                            continue
                        if mode in PURGED:
                            row["purge_rc"], row["purge_ms"] = kvio.purge()
                        if mode in ("warm", "raw_warm"):
                            measure.warm_read(r["path"])
                        if mode in FILE_MODES:
                            row["resident_before"] = kvio.resident_fraction(r["path"])
                        if mode.startswith("raw_"):
                            row.update(measure.raw_read(r["path"]))
                        else:
                            row.update(measure.timed(
                                model, mode, r, args.prefill_step,
                                logits="last" if mode == "recompute_last" else "all"))
                        if mode in FILE_MODES:
                            row["resident_after"] = kvio.resident_fraction(r["path"])
                        row["prep_ok"] = {
                            "warm": row.get("resident_before") == 1.0,
                            "raw_warm": row.get("resident_before") == 1.0,
                            "cold": row.get("resident_before") == 0.0 and row.get("purge_rc") == 0,
                            "raw_cold": row.get("resident_before") == 0.0 and row.get("purge_rc") == 0,
                            "recompute_postpurge": row.get("purge_rc") == 0,
                        }.get(mode, True)
                        if mode.startswith("raw_"):
                            log.write(row)
                            continue
                        if not (row["logits1_match"] and row["logits2_match"]):
                            failures.append(f"(b) N={n} rep={rep} {mode}: logits differ from reference")
                        if row["kv_capacity_end"] is not None:
                            step = meta_extra["kvcache"]["step"]
                            want = row["kv_capacity_ready"] + (step if row["decode1_expands_cache"] else 0)
                            if row["kv_capacity_end"] != want:
                                failures.append(f"(d) N={n} rep={rep} {mode}: kv_capacity_end "
                                                f"{row['kv_capacity_end']} != expected {want}")
                        log.write(row)
                    print(f"N={n} rep {rep + 1}/{reps_for[n]} done")
        finally:
            log.close()

    rows = validity.validate(log.rows, run.file("samples.csv"), run_class=run_class,
                             sampler_hz=args.sampler_hz,
                             allow_swapin=args.swapin_rule == "record")
    vlog = CsvLog(run.file("runs_validated.csv"),
                  FIELDS + validity.VALIDATED_FIELDS + ["valid"])
    for row in rows:
        vlog.write(row)
    vlog.close()

    summary = summarize(rows, args.n, modes)
    summary["run_class"] = run_class
    summary["validity_counts"] = {v: sum(r["validity"] == v for r in rows)
                                  for v in ("valid", "invalid", "unknown")}
    summary["prep_failed"] = sum(not r["prep_ok"] for r in rows)
    reasons = {}
    for r in rows:
        for reason in filter(None, r["invalid_reasons"].split(";")):
            key = reason.split("=")[0]
            reasons[key] = reasons.get(key, 0) + 1
    summary["invalid_reason_counts"] = reasons
    # Thermal is recorded, not a validity rule: count rows that started or ended above nominal.
    summary["thermal_nonnominal_rows"] = sum(
        any((r.get(f) or 0) > 0 for f in measure.THERMAL_FIELDS) for r in rows)
    summary["thermal_max"] = {f: max((r[f] for r in rows if r.get(f) is not None), default=None)
                              for f in measure.THERMAL_FIELDS}
    summary["end_state"] = end_state()
    if do_cold:
        for n in args.n:
            s = summary["per_n"][n]
            if s["cold"]["used"] == 0:
                failures.append(f"(c) N={n}: no usable cold rep (valid + prep_ok)")
            elif s["warm"]["used"] == 0:
                failures.append(f"(c) N={n}: no usable warm rep to compare against")
            elif s["cold"]["kv_ready_ms"]["median"] <= s["warm"]["kv_ready_ms"]["median"]:
                failures.append(f"(c) N={n}: cold median {s['cold']['kv_ready_ms']['median']:.2f} ms "
                                f"<= warm median {s['warm']['kv_ready_ms']['median']:.2f} ms")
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


def quantile(xs, q):
    """Linear interpolation between order statistics (numpy's default method)."""
    xs = sorted(xs)
    if not xs:
        return None
    pos = (len(xs) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)


def _stats(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return None
    return {"median": quantile(xs, 0.5), "p90": quantile(xs, 0.9), "min": min(xs),
            "max": max(xs), "count": len(xs)}


def summarize(rows, ns, modes):
    """Statistics of per-row metrics over rows with validity == valid and prep_ok."""
    per_n = {}
    for n in ns:
        per_n[n] = {}
        for mode in modes:
            rs = [r for r in rows if r["n"] == n and r["mode"] == mode]
            ok = [r for r in rs if r["valid"] and r["prep_ok"]]
            per_n[n][mode] = {
                "condition": CONDITION[mode], "used": len(ok), "total": len(rs),
                "not_valid": sum(not r["valid"] for r in rs),
                "prep_failed": sum(not r["prep_ok"] for r in rs),
                **{m: _stats([r.get(m) for r in ok]) for m in SUMMARY_METRICS},
                "e2e_first_token_ms_median_all_rows": quantile(
                    [r["e2e_first_token_ms"] for r in rs
                     if r.get("e2e_first_token_ms") is not None], 0.5),
            }
            if mode in ("warm", "cold") and rs:
                res = [r["resident_before"] for r in rs]
                per_n[n][mode]["resident_before_min"] = min(res)
                per_n[n][mode]["resident_before_max"] = max(res)
        if "recompute_postpurge" in modes:
            eff = {}
            for m in ("kv_ready_ms", "e2e_first_token_ms"):
                a, b = per_n[n]["recompute"][m], per_n[n]["recompute_postpurge"][m]
                eff[m] = {"recompute_median": a and a["median"],
                          "postpurge_median": b and b["median"],
                          "ratio": b["median"] / a["median"] if a and b else None}
            per_n[n]["purge_effect_on_recompute"] = eff
    return {"per_n": per_n}


def _f(x, d=2):
    return "–" if x is None else f"{x:.{d}f}"


def _mp(s):
    return "–" if s is None else f"{s['median']:.2f} [{s['p90']:.2f}]"


def render_md(summary, args, modes):
    lines = [f"# Phase 1 summary — {args.model}", ""]
    if summary["run_class"] != "formal":
        lines += [f"> **RUN CLASS: {summary['run_class'].upper()}.** Preflight failed and the run "
                  "was forced. Exploratory only; exclude from all conclusions.", ""]
    vc = summary["validity_counts"]
    if args.swapin_rule == "record":
        lines += ["> Swap-in rule: **record** — swap-ins in timed regions are covariates "
                  "(swapins_delta), not violations.", ""]
    lines += [f"prefill_step={args.prefill_step}, reps={args.reps}, warmup={args.warmup}", "",
              f"Rows: {vc['valid']} valid, {vc['invalid']} invalid, {vc['unknown']} unknown; "
              f"{summary['prep_failed']} failed prep. Reasons: "
              f"{summary['invalid_reason_counts'] or 'none'}", "",
              "Statistics are over per-row values (valid + prep_ok rows); columns are not additive.", "",
              "| N | condition | used/total | kv_ready ms med [p90] | e2e first token ms med [p90] "
              "| decode1 ms med | decode2 ms med | load_ret ms med | kv_eval ms med "
              "| raw read ms med | e2e med, all rows (not for conclusions) |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
    for n, per in summary["per_n"].items():
        for mode in modes:
            s = per[mode]
            med = lambda m: _f(s[m]["median"]) if s[m] else "–"
            lines.append(f"| {n} | {s['condition']} | {s['used']}/{s['total']} | "
                         f"{_mp(s['kv_ready_ms'])} | {_mp(s['e2e_first_token_ms'])} | "
                         f"{med('decode1_ms')} | {med('decode2_ms')} | {med('load_returned_ms')} | "
                         f"{med('kv_eval_ms')} | {med('raw_read_ms')} | "
                         f"{_f(s['e2e_first_token_ms_median_all_rows'])} |")
    if "recompute_postpurge" in modes:
        lines += ["", "## Global purge effect on recompute", "",
                  "| N | metric | recompute median ms | after global purge median ms | ratio |",
                  "|---|---|---|---|---|"]
        for n, per in summary["per_n"].items():
            for m, e in per["purge_effect_on_recompute"].items():
                lines.append(f"| {n} | {m} | {_f(e['recompute_median'])} | "
                             f"{_f(e['postpurge_median'])} | {_f(e['ratio'], 3)} |")
    lines += ["", f"Mode order: {args.mode_order} per rep (meta.mode_orders). Thermal (recorded, "
              f"not a validity rule): {summary['thermal_nonnominal_rows']} rows above nominal at "
              f"start or end; max {summary['thermal_max']}"]
    lines += ["", f"KV bytes written: {summary['write_bytes_total']}",
              "Assertions: " + ("all passed" if not summary["failures"] else
                                "; ".join(summary["failures"]))]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
