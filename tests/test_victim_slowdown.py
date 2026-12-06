"""Self-tests for the H1 summary and criterion (bench/victim_slowdown) and the victim's
own compressed-bytes reading. Synthetic rows, < 1 s.

    uv run python -m tests.test_victim_slowdown
"""

import os
import tempfile

from benchmarks.measurement.harness import hog, vmstat
from benchmarks.measurement.victim_slowdown import GIB, _csv_rows, h1_criterion, phase_summary

S = 10**9


def _marks(**counters):
    out, t = [], 0
    for ph, secs in (("idle", 20), ("load", 2), ("infer", 70), ("unloaded", 20)):
        for edge, dt in (("start", 0), ("end", secs)):
            t += dt * S
            row = {"t_ns": t, "phase": ph, "edge": edge, "swapouts": 0, "compressions": 0,
                   "pressure_level": 1, "disk_write_bytes": 0}
            row.update({k: v(t) for k, v in counters.items()})
            out.append(row)
    return out


def _hog(compressed: bool, infer_comp_gib: float, infer_p99: float = 20.0):
    rows = []
    for t in range(0, 112 * S, S // 2):
        infer = 22 * S <= t <= 92 * S
        rows.append({"t_ns": t, "state": "hold", "footprint": 4 * GIB, "pid_pageins": 0,
                     "pressure_level": 2 if infer else 1,
                     "compressed_bytes": int((infer_comp_gib if infer else 0.0) * GIB) if compressed else -1,
                     "touch_p50_us": 10.0 if infer else 1.0,
                     "touch_p99_us": infer_p99 if infer else 2.0, "touch_max_us": 100.0})
    return rows


def test_criterion_holds():
    dec = {"decompressions": lambda t: t // S * (400 if t > 22 * S else 100)}
    s = phase_summary(_hog(True, 1.0), _marks(**dec), 4 * GIB)
    c = s["h1_criterion"]
    assert c["p99_ratio"] == 10 and c["p50_ratio"] == 10 and c["compressed_gib"] == 1.0, c
    assert abs(c["evicted_frac"] - 0.25) < 1e-9 and c["holds"] is True, c
    assert s["infer"]["victim_compressed_max_gib"] == 1.0
    assert s["idle"]["system_decompressions_per_s"] == 100


def test_criterion_fails_and_unknown():
    c = phase_summary(_hog(True, 0.2), _marks(), 4 * GIB)["h1_criterion"]
    assert c["holds"] is False and abs(c["evicted_frac"] - 0.05) < 1e-9, c   # 0.2 GiB < 10 %
    c = phase_summary(_hog(True, 1.0, infer_p99=3.0), _marks(), 4 * GIB)["h1_criterion"]
    assert c["holds"] is False and c["p99_ratio"] == 1.5, c                  # latency too small
    c = phase_summary(_hog(False, 1.0), _marks(), 4 * GIB)["h1_criterion"]
    assert c["holds"] is None and c["evicted_gib"] is None and "not evaluable" in c["note"], c
    assert h1_criterion({}, 4 * GIB)["holds"] is None


def test_decompressions_from_samples():
    marks = _marks()                                          # old runs: no counter in marks
    samples = [{"t_ns": t, "decompressions": t // S * 50} for t in range(0, 112 * S, S)]
    s = phase_summary(_hog(False, 0.0), marks, 4 * GIB, samples)
    assert abs(s["infer"]["system_decompressions_per_s"] - 50) < 2, s["infer"]


def test_task_vm_self_and_hog_column(tmp):
    tv = vmstat.task_vm_self()
    assert tv and tv["phys_footprint"] > 0 and tv["compressed"] >= 0, tv
    path = os.path.join(tmp, "h.csv")
    with open(path, "w") as f:
        f.write("a,b,c\n1,x,\n2.5,y,3\n")
    assert _csv_rows(path) == [{"a": 1, "b": "x", "c": None}, {"a": 2.5, "b": "y", "c": 3}]
    assert "compressed_bytes" in hog.FIELDS and "internal_bytes" in hog.FIELDS


if __name__ == "__main__":
    test_criterion_holds()
    test_criterion_fails_and_unknown()
    test_decompressions_from_samples()
    with tempfile.TemporaryDirectory() as d:
        test_task_vm_self_and_hog_column(d)
    print("tests/test_victim_slowdown.py: all passed")
