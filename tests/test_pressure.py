"""Self-tests for the pressure experiment: hog safety rules, staircase, small
allocations, settle detection and pressure validity. No MLX, no large allocations, < 1 s.

    uv run python -m tests.test_pressure
"""

import csv
import os
import struct
import tempfile

from benchmarks.measurement.harness import hog, validity

MS = 1_000_000
GB = 10**9


def _obs(**kw):
    base = {"pressure_level": 1, "critical_for_s": 0.0, "swap_used": 0, "swapouts_bytes": 0,
            "on_ac": 1, "parent_alive": True}
    return {**base, **kw}


def test_safety():
    lim = hog.Limits(max_swap_bytes=8 * GB, max_swapout_bytes=10 * GB)
    assert hog.safety_reason(_obs(), lim) is None
    assert hog.safety_reason(_obs(parent_alive=False), lim) == "parent"
    assert hog.safety_reason(_obs(on_ac=0), lim) == "battery"
    assert hog.safety_reason(_obs(on_ac=-1), lim) is None              # unknown is not battery
    assert hog.safety_reason(_obs(pressure_level=4, critical_for_s=1.0), lim) is None  # grace
    assert hog.safety_reason(_obs(pressure_level=4, critical_for_s=2.5), lim) == "critical"
    allow = hog.Limits(8 * GB, 10 * GB, allow_critical=True)
    assert hog.safety_reason(_obs(pressure_level=4, critical_for_s=9.0), allow) is None
    assert hog.safety_reason(_obs(swap_used=9 * GB), lim) == "swap_used"
    assert hog.safety_reason(_obs(swapouts_bytes=11 * GB), lim) == "swapout"
    assert hog.safety_reason(_obs(pressure_level=2), lim) is None       # warn is the point


def test_staircase():
    t = hog.staircase_targets(0.5, 2.0)
    assert [x / 2**30 for x in t] == [0.5, 1.0, 1.5, 2.0], t
    assert all(x % hog.PAGE == 0 for x in t)
    assert len(hog.staircase_targets(0.3, 1.0)) == 3                # never above max


def test_memory():
    m = hog.Memory()
    m.add_chunk(3 * hog.PAGE + 1)                    # rounds up to 4 pages
    m.add_chunk(2 * hog.PAGE)
    assert m.allocated == 6 * hog.PAGE
    stamps = {struct.unpack("<II", mm[off:off + 8]) for mm in m.maps
              for off in range(0, len(mm), hog.PAGE)}
    assert len(stamps) == 6, stamps                  # every page unique
    assert m.maps[0][100:200] != bytes(100)          # random content, not zeros
    before = m.maps[1][hog.PAGE + 8]
    m.touch(6 * hog.PAGE)                            # one full round
    assert m.maps[1][hog.PAGE + 8] == (before + 1) & 0xFF
    assert m.touched == 6 * hog.PAGE
    lt = m.last_touch
    assert lt["touch_pages"] == 6 and lt["touch_p50_us"] <= lt["touch_p99_us"] <= lt["touch_max_us"]
    m.release()
    assert m.allocated == 0 and not m.maps


def test_read_rows(tmp):
    path = os.path.join(tmp, "hog.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["t_ns", "state", "touch_ms", "touch_pages", "reason"])
        w.writeheader()
        w.writerow({"t_ns": 5, "state": "hold", "touch_ms": "1.5", "touch_pages": "", "reason": ""})
    r = hog.read_rows(path)[0]
    assert r == {"t_ns": 5, "state": "hold", "touch_ms": 1.5, "touch_pages": None, "reason": ""}, r


def test_settle():
    page = 16384
    flat = [(t * 0.5, 2, 1000) for t in range(12)]               # 5.5 s, level 2, no swapout
    assert validity.settle_status(flat, window_s=5, max_swapout_mib_s=1, page_size=page)
    assert not validity.settle_status(flat[:6], window_s=5, max_swapout_mib_s=1, page_size=page)
    mixed = flat[:-1] + [(5.5, 1, 1000)]                          # level changed
    assert not validity.settle_status(mixed, window_s=5, max_swapout_mib_s=1, page_size=page)
    swapping = [(t * 0.5, 2, 1000 + t * 64) for t in range(12)]  # 64 pages / 0.5 s = 2 MiB/s
    assert not validity.settle_status(swapping, window_s=5, max_swapout_mib_s=1, page_size=page)
    assert validity.settle_status(swapping, window_s=5, max_swapout_mib_s=4, page_size=page)


def _samples(path, ts_ms, pressure=2):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["t_ns", "pressure_level", "on_ac"])
        w.writeheader()
        for t in ts_ms:
            w.writerow({"t_ns": t * MS, "pressure_level": pressure, "on_ac": 1})


def _hog(ts_ms, target, state=None, alloc=None):
    return [{"t_ns": t * MS, "state": (state or {}).get(i, "hold"),
             "allocated_bytes": (alloc or {}).get(i, target)} for i, t in enumerate(ts_ms)]


def _row(t0=150, t1=180, sin=5, **kw):
    return {"mode": "warm", "t0_ns": t0 * MS, "t_end_ns": t1 * MS, "swapins_delta": sin,
            "pressure_start": 2, "pressure_end": 2, **kw}


def test_pressure_validity(tmp):
    path = os.path.join(tmp, "s.csv")
    _samples(path, range(0, 1001, 100))
    target = 4 * 2**30
    kw = dict(run_class="formal", sampler_hz=10, require_pressure_normal=False, allow_swapin=True,
              hog_target_bytes=target)
    hog_rows = _hog(range(0, 1001, 100), target, state={5: "ramp"}, alloc={8: target // 2})
    cases = [
        (_row(), "valid", ""),                                         # swap-ins + pressure 2 ok
        (_row(t0=450, t1=480), "invalid", "hog_not_holding"),          # bracketing ramp sample
        (_row(t0=750, t1=780), "invalid", "hog_not_holding"),          # allocation below target
        (_row(t0=990, t1=1200), "unknown", "hog_not_bracketing"),
        (_row(mode="cold", resident_before=0.5, purge_rc=0), "invalid", "cold_resident"),
    ]
    out = validity.validate([c[0] for c in cases], path, hog_rows=hog_rows, **kw)
    for (row, want, reason), got in zip(cases, out):
        assert got["validity"] == want, (row, got)
        assert reason in got["invalid_reasons"], (row, got)
    got = validity.validate([_row()], path, hog_rows=hog_rows, settled=False, **kw)[0]
    assert got["validity"] == "unknown" and "unsettled" in got["invalid_reasons"], got
    got = validity.validate([_row()], path, hog_rows=None, settled=False, **kw)[0]   # L0
    assert got["validity"] == "unknown" and "unsettled" in got["invalid_reasons"], got
    got = validity.validate([_row()], path, hog_rows=None, **kw)[0]
    assert got["validity"] == "valid", got
    # the idle-baseline defaults are unchanged: swap-in still invalid
    got = validity.validate([_row()], path, run_class="formal", sampler_hz=10,
                            require_pressure_normal=False)[0]
    assert got["validity"] == "invalid" and "swapin=5" in got["invalid_reasons"], got


if __name__ == "__main__":
    test_safety()
    test_staircase()
    test_memory()
    test_settle()
    with tempfile.TemporaryDirectory() as tmp:
        test_pressure_validity(tmp)
        test_read_rows(tmp)
    print("tests/test_pressure.py: all passed")
