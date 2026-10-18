"""Per-row validity of timed regions. Never imports MLX.

Two sources, combined after the run:
  1. Boundary snapshots taken in-process right before t0 and right after the last
     timing point (`snap()` / `boundary_fields()`): Mach swapins/swapouts/pageins/
     decompressions deltas and the pressure level at both ends. The counters are
     system-wide and cumulative, so the delta covers the whole timed region.
  2. The out-of-process sampler (samples.csv): timestamped pressure level and power
     source. A row is covered only if there is a sample at or before t0, a sample at
     or after t_end, and no gap between consecutive samples larger than max_gap_ms.
     Sampling can still miss a transient shorter than the sample period, so this is
     evidence, not proof.

Each row gets validity = valid | invalid | unknown and invalid_reasons:
  invalid  a rule was observed to be broken (swap-in, pressure != 1, battery,
           cold file resident, purge failed)
  unknown  no rule observed broken, but coverage is missing (no boundary counters,
           sampler gap, power source unknown). Never treated as valid.
"""

import bisect
import csv

from harness import vmstat
from harness.preflight import PRESSURE_NORMAL

BOUNDARY_FIELDS = ["swapins_delta", "swapouts_delta", "pageins_delta",
                   "decompressions_delta", "pressure_start", "pressure_end"]
VALIDATED_FIELDS = ["run_class", "validity", "invalid_reasons", "pressure_max",
                    "sampler_n_in_window", "sampler_max_gap_ms", "on_ac_min"]
_COUNTERS = ("swapins", "swapouts", "pageins", "decompressions")


def snap() -> dict:
    """~10 us; take it outside the timed region, adjacent to its boundaries."""
    vm = vmstat.vm_stats()
    return {**{k: vm[k] for k in _COUNTERS}, "pressure": vmstat.pressure_level()}


def boundary_fields(before: dict, after: dict) -> dict:
    out = {f"{k}_delta": after[k] - before[k] for k in _COUNTERS}
    out["pressure_start"], out["pressure_end"] = before["pressure"], after["pressure"]
    return out


def load_samples(path: str) -> list[dict]:
    with open(path, newline="") as f:
        rows = [{k: int(v) for k, v in r.items() if k in ("t_ns", "pressure_level", "on_ac")}
                for r in csv.DictReader(f)]
    return sorted(rows, key=lambda r: r["t_ns"])


def _int(v):
    return None if v in (None, "") else int(v)


def validate_row(row: dict, samples: list[dict], sample_ts: list[int], *, max_gap_ms: float,
                 require_pressure_normal: bool = True) -> dict:
    invalid, unknown = [], []

    # 1. boundary counters
    sin = _int(row.get("swapins_delta"))
    if sin is None:
        unknown.append("no_boundary_counters")
    elif sin > 0:
        invalid.append(f"swapin={sin}")
    boundary_p = [p for p in (_int(row.get("pressure_start")), _int(row.get("pressure_end")))
                  if p is not None]

    # 2. sampler coverage over [t0, t_end], bracketed by one sample on each side
    t0, t1 = _int(row.get("t0_ns")), _int(row.get("t_end_ns"))
    in_window, max_gap_ms_seen = [], None
    if t0 is None or t1 is None:
        unknown.append("no_timestamps")
    else:
        lo = bisect.bisect_right(sample_ts, t0) - 1   # last sample <= t0
        hi = bisect.bisect_left(sample_ts, t1)        # first sample >= t1
        if lo < 0 or hi >= len(samples):
            unknown.append("sampler_not_bracketing")
        else:
            in_window = samples[lo:hi + 1]
            ts = [s["t_ns"] for s in in_window]
            max_gap_ms_seen = max(b - a for a, b in zip(ts, ts[1:])) / 1e6 if len(ts) > 1 else 0.0
            if max_gap_ms_seen > max_gap_ms:
                unknown.append(f"sampler_gap={max_gap_ms_seen:.0f}ms")

    pressures = boundary_p + [s["pressure_level"] for s in in_window]
    pressure_max = max(pressures) if pressures else None
    if require_pressure_normal:
        bad = sorted({p for p in pressures if p != PRESSURE_NORMAL})
        if bad:
            invalid.append(f"pressure={'/'.join(map(str, bad))}")

    acs = [s["on_ac"] for s in in_window]
    on_ac_min = min(acs) if acs else None
    if 0 in acs:
        invalid.append("battery")
    elif -1 in acs:
        unknown.append("power_unknown")

    # 3. cold reads only: purge succeeded and the target file had zero residency
    if row.get("mode") == "cold":
        if _int(row.get("purge_rc")) not in (0,):
            invalid.append(f"purge_rc={row.get('purge_rc')}")
        res = row.get("resident_before")
        if res in (None, ""):
            unknown.append("no_residency")
        elif float(res) != 0.0:
            invalid.append(f"cold_resident={float(res):.4f}")

    validity = "invalid" if invalid else "unknown" if unknown else "valid"
    return {"validity": validity, "invalid_reasons": ";".join(invalid + unknown),
            "pressure_max": pressure_max, "sampler_n_in_window": len(in_window),
            "sampler_max_gap_ms": max_gap_ms_seen, "on_ac_min": on_ac_min}


def validate(rows: list[dict], samples_path: str, *, run_class: str, sampler_hz: float,
             require_pressure_normal: bool = True) -> list[dict]:
    """Return copies of rows with VALIDATED_FIELDS added and `valid` = (validity == 'valid').
    Rows are never dropped. Allowed sampler gap: 3 sample periods."""
    samples = load_samples(samples_path)
    ts = [s["t_ns"] for s in samples]
    max_gap_ms = 3 * 1000.0 / sampler_hz
    out = []
    for r in rows:
        v = validate_row(r, samples, ts, max_gap_ms=max_gap_ms,
                         require_pressure_normal=require_pressure_normal)
        out.append({**r, "run_class": run_class, **v, "valid": v["validity"] == "valid"})
    return out
