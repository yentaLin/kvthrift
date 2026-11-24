"""Validate paired MLX runs and report background slowdown, release, and return costs."""

import argparse
import csv
import json
from pathlib import Path
from statistics import median

from .agent_replay import ARMS, dump
from .common import MiB


def read_run(path):
    meta = json.loads((path / "meta.json").read_text(encoding="utf-8"))
    if meta["status"] != "complete":
        raise ValueError(f"Run did not complete: {path}")
    with (path / "events.csv").open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    requests = {row["step_id"]: row for row in rows if row["event"] == "request"}
    if not requests or len(requests) != sum(row["event"] == "request" for row in rows):
        raise ValueError(f"Missing or duplicate request records: {path}")
    return meta, rows, requests


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def quantile(values, proportion):
    from math import ceil

    return sorted(values)[ceil(len(values) * proportion) - 1] if values else None


def summarize(meta, rows, requests):
    start, end = meta["pressure_start"], meta["pressure_end"]
    victims = [row for row in rows if row["event"] == "victim"]
    # Exclude a one-second window after pressure starts so it does not straddle the baseline.
    before = [float(row["victim_p99_us"]) for row in victims if float(row["t"]) < start]
    during = [float(row["victim_p99_us"]) for row in victims if start + 1 <= float(row["t"]) < end]
    maintaining = [row for row in rows if row["event"] == "maintain"]
    if not maintaining:
        raise ValueError("Missing maintenance events")
    returns = [row for row in requests.values() if row["returning"] == "1"]
    release = [row for row in maintaining if float(row["released_mib"]) > 0]
    physical = [float(row["footprint_before_mib"]) - float(row["footprint_mib"]) for row in release
                if row["footprint_before_mib"] and row["footprint_mib"]]
    baseline = median(before) if before else None
    return {
        "round": meta["round"], "policy": meta["policy"], "boot": meta["boot"],
        "start_footprint_mib": meta["start_footprint"] / MiB if meta["start_footprint"] is not None else None,
        "start_swap_mib": meta["starting_swap"] / MiB if meta["starting_swap"] is not None else None,
        "post_warmup_swap_mib": meta["post_warmup_swap"] / MiB if meta["post_warmup_swap"] is not None else None,
        "holder_peak_mib": meta.get("holder_peak_mib"),
        "background_baseline_windows": len(before), "background_pressure_windows": len(during),
        "background_baseline_p99_median_us": baseline,
        "background_pressure_p99_median_us": median(during) if during else None,
        "background_slowdown": median(during) / baseline if baseline and during else None,
        "background_pageins_delta": (int(victims[-1]["victim_pageins"]) - int(victims[0]["victim_pageins"]))
        if len(victims) >= 2 else None,
        "released_kv_mib": sum(float(row["released_mib"]) for row in release),
        "max_release_footprint_drop_mib": max(physical) if physical else None,
        "shortfall_peak_mib": max(float(row["release_shortfall_mib"]) for row in maintaining),
        "kv_written_mib": float(maintaining[-1]["kv_written_total_mib"]),
        "restored_cells": sum(int(row["restored_cells"]) for row in requests.values()),
        "decompressed_cells": sum(int(row["decompressed_cells"]) for row in requests.values()),
        "returns": len(returns), "dropped_returns": sum(int(row["dropped_return"]) for row in returns),
        "recomputed_tokens": sum(int(row["recomputed_tokens"]) for row in returns),
        "return_p95_ms": quantile([float(row["ttft_ms"]) for row in returns], .95),
        "max_dispatch_lateness_ms": max(float(row["lateness_ms"]) for row in requests.values()),
        "total_policy_ms": sum(float(row["policy_ms"]) for row in maintaining),
        "total_candidate_ms": sum(float(row["candidate_ms"]) for row in maintaining if row["candidate_ms"])
        if any(row["candidate_ms"] for row in maintaining) else None,
    }


def plot(path, rows):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (writes, release) = plt.subplots(2, 1, sharex=True, figsize=(7, 6), layout="constrained")
    for policy, label, marker in zip(ARMS, ("A0 · Resident", "B · mzCache", "C · KVThrift"), ("o", "s", "^")):
        group = [row for row in rows if row["policy"] == policy and row["background_slowdown"] is not None]
        if not group:
            continue
        x = [row["background_slowdown"] for row in group]
        writes.scatter(x, [row["kv_written_mib"] for row in group], label=label, marker=marker, alpha=.75)
        measured = [row for row in group if row["max_release_footprint_drop_mib"] is not None]
        release.scatter([row["background_slowdown"] for row in measured],
                        [row["max_release_footprint_drop_mib"] for row in measured], marker=marker, alpha=.75)
    for axis in (writes, release):
        axis.axvline(1, color="0.55", linestyle=":", linewidth=1)
        axis.grid(alpha=.15)
    writes.legend(frameon=False)
    writes.set_ylabel("KV file payload written (MiB)")
    release.set_ylabel("Footprint drop at release (MiB, maximum)")
    release.set_xlabel("Background slowdown (pressure / baseline window p99, median)")
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--start-footprint-tolerance-mib", type=float, default=128)
    ap.add_argument("--formal", action="store_true", help="Require real pressure and a fresh boot per paired round")
    args = ap.parse_args()
    if args.start_footprint_tolerance_mib < 0:
        ap.error("Starting footprint tolerance must be nonnegative")
    groups = {}
    for path in args.runs:
        run = read_run(path)
        meta = run[0]
        grouped = groups.setdefault(meta["round"], {})
        if meta["policy"] not in ARMS or meta["policy"] in grouped:
            raise ValueError(f"Unexpected or duplicate policy in round {meta['round']}")
        grouped[meta["policy"]] = run
    seen_boots = set()
    paired = []
    summary = []
    checks = {}
    keys = ("model", "revision", "engine", "trace_sha256", "scripted", "scripted_level", "hold_mib", "victim_mib",
            "pressure_start", "pressure_end", "poll_s", "initial_budget_mib", "max_write_mib",
            "max_swapout_mib", "start_kv_bytes", "boot")
    for round_id, grouped in sorted(groups.items()):
        if set(grouped) != set(ARMS):
            raise ValueError(f"Round {round_id} needs all three MLX policies")
        reference, _, reference_requests = grouped[ARMS[0]]
        footprints = [grouped[policy][0]["start_footprint"] for policy in ARMS]
        if any(value is None for value in footprints) or max(footprints) - min(footprints) > args.start_footprint_tolerance_mib * MiB:
            raise ValueError(f"Round {round_id} does not meet the starting footprint tolerance")
        if args.formal:
            boot = reference["boot"]
            if (not boot or boot in seen_boots or reference["scripted"] or not reference["hold_mib"]
                    or not reference["victim_mib"]):
                raise ValueError(f"Round {round_id} needs real pressure and a distinct boot")
            seen_boots.add(boot)
        results = {}
        for policy in ARMS:
            meta, events, requests = grouped[policy]
            if any(meta[key] != reference[key] for key in keys) or set(requests) != set(reference_requests):
                raise ValueError(f"Round {round_id} contains different conditions or trace steps")
            for step_id, request in requests.items():
                baseline = reference_requests[step_id]
                if any(request[field] != baseline[field] for field in
                       ("session", "scheduled_s", "input_tokens", "output_tokens", "returning")):
                    raise ValueError(f"Nonmatching step {step_id} in round {round_id}")
            results[policy] = summarize(meta, events, requests)
        for control, treatment in ((ARMS[0], ARMS[1]), (ARMS[0], ARMS[2]), (ARMS[1], ARMS[2])):
            for step_id, before in grouped[control][2].items():
                after = grouped[treatment][2][step_id]
                paired.append({
                    "round": round_id, "step_id": step_id, "session": before["session"],
                    "returning": before["returning"], "scheduled_s": before["scheduled_s"],
                    "control": control, "treatment": treatment, "control_ttft_ms": before["ttft_ms"],
                    "treatment_ttft_ms": after["ttft_ms"],
                    "delta_ttft_ms": float(after["ttft_ms"]) - float(before["ttft_ms"]),
                    "delta_request_ms": float(after["request_ms"]) - float(before["request_ms"]),
                    "control_recomputed_tokens": before["recomputed_tokens"],
                    "treatment_recomputed_tokens": after["recomputed_tokens"],
                })
        checks[round_id] = {
            "start_footprint_spread_mib": (max(footprints) - min(footprints)) / MiB,
            "scripted": reference["scripted"],
            "release_observed": any(row["released_kv_mib"] > 0 for row in results.values()),
            "ssd_restore_observed": any(row["restored_cells"] > 0 for row in results.values()),
            "recompute_observed": any(row["dropped_returns"] > 0 for row in results.values()),
            "background_measured": all(row["background_slowdown"] is not None for row in results.values()),
            "holder_reached_target": bool(reference["hold_mib"]) and all(
                row["holder_peak_mib"] == reference["hold_mib"] for row in results.values()),
        }
        if args.formal:
            if any(grouped[policy][0][field] is None for policy in ARMS
                   for field in ("starting_swap", "post_warmup_swap")):
                raise ValueError(f"Round {round_id} is missing starting swap measurements")
            check = checks[round_id]
            if not check["holder_reached_target"]:
                raise ValueError(f"Round {round_id} did not reach the configured external load in every arm")
            if not (check["release_observed"] and check["ssd_restore_observed"] and check["background_measured"]):
                raise ValueError(f"Round {round_id} did not exercise release, restore and background measurement")
        summary.extend(results.values())
    args.out.mkdir(parents=True, exist_ok=False)
    write_csv(args.out / "paired_steps.csv", paired)
    write_csv(args.out / "rounds.csv", summary)
    dump(args.out / "checks.json", checks)
    if any(row["background_slowdown"] is not None for row in summary):
        plot(args.out / "background_tradeoff.png", summary)
    print(args.out)


if __name__ == "__main__":
    main()
