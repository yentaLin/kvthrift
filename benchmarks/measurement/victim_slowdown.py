"""Phase 2 (H1): does an LLM's (wired) memory push another app into compression / swap?

    uv run python -m benchmarks.measurement.victim_slowdown --model REPO --wired-limit max_recommended \
        --victim-gib 4 --touch-mib-s 64

Victim: benchmarks.measurement.harness.hog in active mode, a separate non-MLX process holding --victim-gib of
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
summary per phase: victim per-tick touch p50 / p99 (median and p90 over ticks) and max,
victim compressed bytes (its own task_vm_info, max over the phase), victim footprint
(min / last), victim pageins delta, system swapouts / compressions / decompressions,
device writes, pressure max.
H1 criterion (design section 4.2, evaluated here, reported, not asserted): infer-phase
median touch p99 >= 2 x idle-phase, AND the victim lost >= 10 % of --victim-gib from
resident memory during infer: compressed (max compressed_bytes in infer minus its value
at the end of idle) plus swapped (footprint lost; footprint counts compressed pages, so
only swap lowers it). Revised 2026-10-30: the first version used footprint alone, which
cannot see compression; runs without compressed_bytes (before this change) report
holds = None (not evaluable) with the supplementary evidence: touch p50 ratio and the
system decompression rate in infer vs idle.
"""

import argparse
import os
import sys
import time

import mlx.core as mx
from mlx_lm.models.cache import make_prompt_cache

from benchmarks.measurement.recompute_vs_restore import quantile
from benchmarks.measurement.harness import hog as hoglib
from benchmarks.measurement.harness import measure, vmstat
from benchmarks.measurement.harness.meta import collect, end_state
from benchmarks.measurement.harness.model import WIRED_POLICIES, apply_wired_limit, load_model
from benchmarks.measurement.harness.preflight import gate
from benchmarks.measurement.harness.runner import CsvLog, RunDir, Sampler, install_sigterm_handler
from benchmarks.measurement.harness.timing import ms, now_ns, sync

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
    ap.add_argument("--reanalyze", metavar="RUN_DIR",
                    help="recompute an existing run's summary with the current criterion; no MLX work")
    return ap.parse_args()


def mark(log: CsvLog, phase: str, edge: str):
    vm = vmstat.vm_stats()
    log.write({"t_ns": now_ns(), "phase": phase, "edge": edge, "swapouts": vm["swapouts"],
               "compressions": vm["compressions"], "decompressions": vm["decompressions"],
               "pressure_level": vmstat.pressure_level(),
               "disk_write_bytes": vmstat.disk_io()["disk_write_bytes"]})


def _num(x):
    return None if x in (None, "", -1) else x


def _counter_delta(start: dict, end: dict, key: str, samples, t0: int, t1: int):
    """From the phase marks; for runs whose marks lack the counter, from samples.csv."""
    if _num(start.get(key)) is not None and _num(end.get(key)) is not None:
        return end[key] - start[key]
    if samples is None:
        return None
    rs = [r for r in samples if t0 <= r["t_ns"] <= t1 and r.get(key) is not None]
    return rs[-1][key] - rs[0][key] if len(rs) > 1 else None


def phase_summary(hog_rows, marks, victim_bytes, samples=None) -> dict:
    out = {}
    for ph in PHASES:
        start = next((m for m in marks if m["phase"] == ph and m["edge"] == "start"), None)
        end = next((m for m in marks if m["phase"] == ph and m["edge"] == "end"), None)
        if not start or not end:
            out[ph] = None
            continue
        rs = [h for h in hog_rows if start["t_ns"] <= h["t_ns"] <= end["t_ns"]]
        p50 = [h["touch_p50_us"] for h in rs if _num(h.get("touch_p50_us")) is not None]
        p99 = [h["touch_p99_us"] for h in rs if _num(h.get("touch_p99_us")) is not None]
        fp = [h["footprint"] for h in rs if _num(h.get("footprint")) is not None]
        pi = [h["pid_pageins"] for h in rs if _num(h.get("pid_pageins")) is not None]
        comp = [h["compressed_bytes"] for h in rs if _num(h.get("compressed_bytes")) is not None]
        secs = (end["t_ns"] - start["t_ns"]) / 1e9
        dec = _counter_delta(start, end, "decompressions", samples, start["t_ns"], end["t_ns"])
        dw = _counter_delta(start, end, "disk_write_bytes", samples, start["t_ns"], end["t_ns"])
        out[ph] = {
            "seconds": secs, "victim_ticks": len(rs),
            "touch_p50_us_median": quantile(p50, 0.5),
            "touch_p99_us_median": quantile(p99, 0.5), "touch_p99_us_p90": quantile(p99, 0.9),
            "touch_max_us": max((h["touch_max_us"] for h in rs
                                 if _num(h.get("touch_max_us")) is not None), default=None),
            "victim_compressed_max_gib": max(comp) / GIB if comp else None,
            "victim_compressed_last_gib": comp[-1] / GIB if comp else None,
            "victim_footprint_min_gib": min(fp) / GIB if fp else None,
            "victim_footprint_last_gib": fp[-1] / GIB if fp else None,
            "victim_pageins_delta": pi[-1] - pi[0] if len(pi) > 1 else None,
            "system_swapouts_delta_pages": end["swapouts"] - start["swapouts"],
            "system_compressions_delta_pages": end["compressions"] - start["compressions"],
            "system_decompressions_per_s": dec / secs if dec is not None and secs > 0 else None,
            "system_disk_write_bytes": dw,
            "pressure_max": max((h["pressure_level"] for h in rs), default=None),
        }
    out["h1_criterion"] = h1_criterion(out, victim_bytes)
    return out


def _ratio(a, b):
    return a / b if a is not None and b else None


def h1_criterion(out: dict, victim_bytes: float) -> dict:
    idle, infer, after = out.get("idle"), out.get("infer"), out.get("unloaded")
    crit = {"rule": "infer touch p99 (median over ticks) >= 2 x idle, and victim evicted "
                    "(compressed + swapped) during infer >= 10 % of victim size"}
    if not (idle and infer):
        crit["holds"] = None
        return crit
    p99 = _ratio(infer["touch_p99_us_median"], idle["touch_p99_us_median"])
    swapped = max(0.0, (idle["victim_footprint_last_gib"] or 0) - (infer["victim_footprint_min_gib"] or 0))
    crit.update(p99_ratio=p99, swapped_gib=swapped,
                p50_ratio=_ratio(infer["touch_p50_us_median"], idle["touch_p50_us_median"]),
                p50_ratio_unloaded=_ratio(after and after["touch_p50_us_median"],
                                          idle["touch_p50_us_median"]),
                decompression_rate_ratio=_ratio(infer["system_decompressions_per_s"],
                                                idle["system_decompressions_per_s"]))
    if infer["victim_compressed_max_gib"] is None or idle["victim_compressed_last_gib"] is None:
        crit.update(evicted_gib=None, evicted_frac=None, holds=None,
                    note="victim compressed bytes not recorded (run predates 2026-10-30): "
                         "eviction not measured, criterion not evaluable")
        return crit
    compressed = max(0.0, infer["victim_compressed_max_gib"] - idle["victim_compressed_last_gib"])
    evicted = compressed + swapped
    crit.update(compressed_gib=compressed, evicted_gib=evicted,
                evicted_frac=evicted * GIB / victim_bytes,
                holds=bool(p99 is not None and p99 >= 2 and evicted * GIB >= 0.1 * victim_bytes))
    return crit


def render(summary: dict, title: str) -> str:
    lines = [title, "",
             "| phase | s | touch p50 us | touch p99 us (median / p90) | touch max us | victim "
             "compressed max GiB | victim footprint min GiB | swapouts | decompressions/s | "
             "disk writes MiB | pressure max |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    f = lambda x, d=1: "–" if x is None else f"{x:.{d}f}"
    for ph in PHASES:
        s = summary.get(ph)
        if s:
            dw = s.get("system_disk_write_bytes")
            lines.append(f"| {ph} | {f(s['seconds'])} | {f(s.get('touch_p50_us_median'), 2)} | "
                         f"{f(s['touch_p99_us_median'])} / {f(s['touch_p99_us_p90'])} | "
                         f"{f(s['touch_max_us'])} | {f(s.get('victim_compressed_max_gib'), 2)} | "
                         f"{f(s['victim_footprint_min_gib'], 2)} | {s['system_swapouts_delta_pages']} | "
                         f"{f(s.get('system_decompressions_per_s'), 0)} | "
                         f"{f(None if dw is None else dw / 2**20, 0)} | {s['pressure_max']} |")
    lines += ["", f"H1 criterion: {summary['h1_criterion']}"]
    return "\n".join(lines) + "\n"


def _csv_rows(path) -> list[dict]:
    """Any CSV as dicts, numbers parsed where they parse, empty cells as None."""
    import csv

    def conv(v):
        if v == "":
            return None
        try:
            return int(v)
        except ValueError:
            try:
                return float(v)
            except ValueError:
                return v
    with open(path) as f:
        return [{k: conv(v) for k, v in r.items()} for r in csv.DictReader(f)]


def reanalyze(run_dir: str) -> dict:
    """Recompute summary.json / summary.md of an existing run with the current criterion
    (no MLX work). The old summary is kept as summary_v1.json / .md."""
    import json
    from pathlib import Path
    d = Path(run_dir)
    meta = json.loads((d / "meta.json").read_text())
    a = meta["args"]
    marks = _csv_rows(d / "phases.csv")
    samples = _csv_rows(d / "samples.csv")
    for name in ("summary.json", "summary.md"):
        old, keep = d / name, d / name.replace("summary", "summary_v1")
        if old.exists() and not keep.exists():
            old.rename(keep)
    summary = phase_summary(hoglib.read_rows(str(d / "hog.csv")), marks,
                            a["victim_gib"] * GIB, samples)
    summary.update(run_class=meta.get("run_class"), wired_limit=a["wired_limit"],
                   llm_iterations=sum(1 for _ in open(d / "llm.csv")) - 1, reanalyzed=True)
    (d / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    text = render(summary, f"# H1 — {a['model']}, wired {a['wired_limit']}, victim "
                           f"{a['victim_gib']} GiB @ {a['touch_mib_s']} MiB/s (reanalyzed)")
    (d / "summary.md").write_text(text)
    return summary


def main():
    args = parse_args()
    if args.reanalyze:
        print(open(os.path.join(args.reanalyze, "summary.md")).read()
              if reanalyze(args.reanalyze) else "")
        return 0
    install_sigterm_handler()
    pre = gate([args.model], cold=False, force=args.force)
    run = RunDir(f"{args.name}_wired{args.wired_limit}_v{args.victim_gib:g}", pre["run_class"])
    print(f"results -> {run.path}")
    meta = {"run_class": pre["run_class"], "preflight": pre, "model": args.model,
            "victim": {"gib": args.victim_gib, "touch_mib_s": args.touch_mib_s, "mode": "active"}}
    marks = CsvLog(run.file("phases.csv"), ["t_ns", "phase", "edge", "swapouts", "compressions",
                                            "decompressions", "pressure_level", "disk_write_bytes"])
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
                            args.victim_gib * GIB, hoglib.read_rows(run.file("samples.csv")))
    summary.update(run_class=pre["run_class"], wired_limit=args.wired_limit,
                   llm_iterations=len(llm.rows), end_state=end_state())
    run.write_json("summary.json", summary)
    text = render(summary, f"# H1 — {args.model}, wired {args.wired_limit}, victim "
                           f"{args.victim_gib} GiB @ {args.touch_mib_s} MiB/s")
    with open(run.file("summary.md"), "w") as fh:
        fh.write(text)
    print(text)


if __name__ == "__main__":
    sys.exit(main())
