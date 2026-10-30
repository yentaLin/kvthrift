"""Phase 2 (H1): does an LLM's (wired) memory push another app into compression / swap?
Design: docs/D1_remaining_design.md section 4.

    uv run python -m bench.phase2_h1_victim --model REPO --wired-limit max_recommended \
        --victim-gib 4 --touch-mib-s 64

Victim: harness.hog in active mode, a separate non-MLX process holding --victim-gib of
incompressible memory and rewriting --touch-mib-s of it round-robin, timing every page
touch (hog.csv: touch_p50/p99/max_us per tick, its own footprint and pageins).
LLM: this process. Phases, marked in phases.csv (perf_counter_ns, same clock as hog.csv
and samples.csv):
  idle       victim alone, --idle-s
  load       mx.set_wired_limit(--wired-limit), model load
  infer      repeated prefill of --n random tokens + --decode-steps decode steps, until
             --infer-s has passed; each iteration logged in llm.csv (prefill_ms,
             decode_ms_median, process pageins / footprint)
  unloaded   model and cache freed, mx.clear_cache(), wired limit 0, --after-s
summary per phase: victim per-tick touch p99 (median and p90 over ticks) and max, victim
footprint (min / last), victim pageins delta, system swapouts / compressions delta,
pressure max. H1 criterion (fixed in the design, evaluated here, reported, not
asserted): infer-phase median touch p99 >= 2 x idle-phase, and victim footprint lost
>= 10 % of --victim-gib (a proxy: phys_footprint drops only for swapped pages, not
compressed ones).
"""

import argparse
import os
import sys
import time

import mlx.core as mx
from mlx_lm.models.cache import make_prompt_cache

from bench.phase1_recompute_vs_restore import quantile
from harness import hog as hoglib
from harness import measure, vmstat
from harness.meta import collect, end_state
from harness.model import WIRED_POLICIES, apply_wired_limit, load_model
from harness.preflight import gate
from harness.runner import CsvLog, RunDir, Sampler, install_sigterm_handler
from harness.timing import ms, now_ns, sync

PHASES = ["idle", "load", "infer", "unloaded"]
GIB = 2**30


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="mlx-community/Llama-3.2-1B-Instruct-4bit")
    ap.add_argument("--wired-limit", choices=WIRED_POLICIES, default="max_recommended")
    ap.add_argument("--victim-gib", type=float, default=4.0)
    ap.add_argument("--touch-mib-s", type=float, default=64.0)
    ap.add_argument("--n", type=int, default=2048)
    ap.add_argument("--decode-steps", type=int, default=16)
    ap.add_argument("--idle-s", type=float, default=20.0)
    ap.add_argument("--infer-s", type=float, default=60.0)
    ap.add_argument("--after-s", type=float, default=20.0)
    ap.add_argument("--prefill-step", type=int, default=2048)
    ap.add_argument("--max-swap-gb", type=float, default=8.0)
    ap.add_argument("--max-swapout-gb", type=float, default=10.0)
    ap.add_argument("--sampler-hz", type=float, default=10.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", default="h1")
    ap.add_argument("--force", action="store_true")
    return ap.parse_args()


def mark(log: CsvLog, phase: str, edge: str):
    vm = vmstat.vm_stats()
    log.write({"t_ns": now_ns(), "phase": phase, "edge": edge, "swapouts": vm["swapouts"],
               "compressions": vm["compressions"], "pressure_level": vmstat.pressure_level(),
               "disk_write_bytes": vmstat.disk_io()["disk_write_bytes"]})


def phase_summary(hog_rows, marks, victim_bytes) -> dict:
    out = {}
    for ph in PHASES:
        start = next((m for m in marks if m["phase"] == ph and m["edge"] == "start"), None)
        end = next((m for m in marks if m["phase"] == ph and m["edge"] == "end"), None)
        if not start or not end:
            out[ph] = None
            continue
        rs = [h for h in hog_rows if start["t_ns"] <= h["t_ns"] <= end["t_ns"]]
        p99 = [h["touch_p99_us"] for h in rs if h.get("touch_p99_us") is not None]
        fp = [h["footprint"] for h in rs if h.get("footprint", -1) >= 0]
        pi = [h["pid_pageins"] for h in rs if h.get("pid_pageins", -1) >= 0]
        out[ph] = {
            "seconds": (end["t_ns"] - start["t_ns"]) / 1e9, "victim_ticks": len(rs),
            "touch_p99_us_median": quantile(p99, 0.5), "touch_p99_us_p90": quantile(p99, 0.9),
            "touch_max_us": max((h["touch_max_us"] for h in rs if h.get("touch_max_us") is not None),
                                default=None),
            "victim_footprint_min_gib": min(fp) / GIB if fp else None,
            "victim_footprint_last_gib": fp[-1] / GIB if fp else None,
            "victim_pageins_delta": pi[-1] - pi[0] if len(pi) > 1 else None,
            "system_swapouts_delta_pages": end["swapouts"] - start["swapouts"],
            "system_compressions_delta_pages": end["compressions"] - start["compressions"],
            "system_disk_write_bytes": end["disk_write_bytes"] - start["disk_write_bytes"],
            "pressure_max": max((h["pressure_level"] for h in rs), default=None),
        }
    idle, infer = out.get("idle"), out.get("infer")
    crit = {"rule": "infer touch p99 (median over ticks) >= 2 x idle, and victim footprint "
                    "lost >= 10 % of victim size (proxy)"}
    if idle and infer and idle["touch_p99_us_median"] and infer["touch_p99_us_median"]:
        ratio = infer["touch_p99_us_median"] / idle["touch_p99_us_median"]
        lost = ((idle["victim_footprint_last_gib"] or 0) - (infer["victim_footprint_min_gib"] or 0))
        crit.update(p99_ratio=ratio, footprint_lost_gib=lost,
                    footprint_lost_frac=lost * GIB / victim_bytes,
                    holds=ratio >= 2 and lost * GIB >= 0.1 * victim_bytes)
    out["h1_criterion"] = crit
    return out


def main():
    args = parse_args()
    install_sigterm_handler()
    pre = gate([args.model], cold=False, force=args.force)
    run = RunDir(f"{args.name}_wired{args.wired_limit}_v{args.victim_gib:g}", pre["run_class"])
    print(f"results -> {run.path}")
    meta = {"run_class": pre["run_class"], "preflight": pre, "model": args.model,
            "victim": {"gib": args.victim_gib, "touch_mib_s": args.touch_mib_s, "mode": "active"}}
    marks = CsvLog(run.file("phases.csv"), ["t_ns", "phase", "edge", "swapouts", "compressions",
                                            "pressure_level", "disk_write_bytes"])
    llm = CsvLog(run.file("llm.csv"), ["t_ns", "iteration", "prefill_ms", "decode_ms_median",
                                       "pid_pageins", "footprint"])
    try:
        with Sampler(run.file("samples.csv"), args.sampler_hz), hoglib.HogProcess(
                run.file("hog.csv"), gib=args.victim_gib, mode="active",
                touch_mib_s=args.touch_mib_s, max_swap_gb=args.max_swap_gb,
                max_swapout_gb=args.max_swapout_gb) as victim:
            meta["victim_hold_row"] = victim.wait_for(("hold",), timeout_s=args.victim_gib * 3 + 120)
            mark(marks, "idle", "start")
            time.sleep(args.idle_s)
            mark(marks, "idle", "end")

            mark(marks, "load", "start")
            meta["wired_limit"] = apply_wired_limit(args.wired_limit)
            model, _, config, snapshot = load_model(args.model)
            meta["snapshot"] = str(snapshot)
            mark(marks, "load", "end")

            mx.random.seed(args.seed)
            tokens = mx.random.randint(0, config["vocab_size"], (1, args.n))
            mark(marks, "infer", "start")
            t_end, it = time.monotonic() + args.infer_s, 0
            while time.monotonic() < t_end:
                if victim.exit_code() is not None:
                    raise RuntimeError(f"victim exited: {victim.last()}")
                cache = make_prompt_cache(model)
                t0 = sync()
                last = measure.prefill(model, tokens, args.prefill_step, cache)
                t1 = sync(last)
                tok = mx.argmax(last, axis=-1, keepdims=True)
                dec = []
                for _ in range(args.decode_steps):
                    a = sync()
                    out = model(tok, cache=cache)
                    tok = mx.argmax(out[:, -1, :], axis=-1, keepdims=True)
                    dec.append(ms(a, sync(tok)))
                pr = vmstat.proc_rusage(os.getpid()) or {}
                llm.write({"t_ns": now_ns(), "iteration": it, "prefill_ms": ms(t0, t1),
                           "decode_ms_median": quantile(dec, 0.5), "pid_pageins": pr.get("pageins"),
                           "footprint": pr.get("phys_footprint")})
                del cache, last, out
                mx.clear_cache()
                it += 1
            mark(marks, "infer", "end")

            mark(marks, "unloaded", "start")
            del model
            mx.clear_cache()
            mx.set_wired_limit(0)
            time.sleep(args.after_s)
            mark(marks, "unloaded", "end")
    finally:
        marks.close()
        llm.close()
        run.write_json("meta.json", collect(vars(args), **meta))
    summary = phase_summary(hoglib.read_rows(run.file("hog.csv")), marks.rows,
                            args.victim_gib * GIB)
    summary.update(run_class=pre["run_class"], wired_limit=args.wired_limit,
                   llm_iterations=len(llm.rows), end_state=end_state())
    run.write_json("summary.json", summary)
    lines = [f"# H1 — {args.model}, wired {args.wired_limit}, victim {args.victim_gib} GiB "
             f"@ {args.touch_mib_s} MiB/s", "",
             "| phase | s | touch p99 us (median / p90 over ticks) | touch max us | victim "
             "footprint min GiB | swapouts | compressions | disk writes MiB | pressure max |",
             "|---|---|---|---|---|---|---|---|---|"]
    f = lambda x, d=1: "–" if x is None else f"{x:.{d}f}"
    for ph in PHASES:
        s = summary[ph]
        if s:
            lines.append(f"| {ph} | {f(s['seconds'])} | {f(s['touch_p99_us_median'])} / "
                         f"{f(s['touch_p99_us_p90'])} | {f(s['touch_max_us'])} | "
                         f"{f(s['victim_footprint_min_gib'], 2)} | {s['system_swapouts_delta_pages']} | "
                         f"{s['system_compressions_delta_pages']} | "
                         f"{f(s['system_disk_write_bytes'] / 2**20, 0)} | {s['pressure_max']} |")
    lines += ["", f"H1 criterion: {summary['h1_criterion']}"]
    with open(run.file("summary.md"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    sys.exit(main())
