"""Self-tests for SSD write accounting and the F4 compressor experiment's pure parts:
disk counters, the sampler's new columns, hog --payload pages, libcompression page
stats, benchmarks.measurement.writes, and F4's live_row. No MLX, no large allocations, < 2 s.

    uv run python -m tests.test_writes
"""

import os
import random
import struct
import subprocess
import sys
import tempfile
import time

import pandas as pd

from benchmarks.measurement.harness import hog, pagecomp, vmstat
from benchmarks.measurement import writes

PAGE = hog.PAGE


def test_disk_io():
    d = vmstat.disk_io()
    assert set(d) == {"disk_read_bytes", "disk_write_bytes"}
    assert d["disk_write_bytes"] > 0 and d["disk_read_bytes"] > 0, d


def test_sampler_columns(tmp):
    out = os.path.join(tmp, "s.csv")
    p = subprocess.Popen([sys.executable, "-m", "benchmarks.measurement.harness.sampler", "--pid", str(os.getpid()),
                          "--out", out, "--hz", "20"])
    time.sleep(0.6)
    p.terminate()
    p.wait(timeout=5)
    s = pd.read_csv(out)
    for col in ("disk_write_bytes", "disk_read_bytes", "pid_diskio_written"):
        assert col in s and (s[col] >= 0).all(), col
    assert len(s) >= 3


def test_payload_memory():
    payload = bytes(range(256)) * (PAGE // 256) * 3          # 3 pages, repeating pattern
    m = hog.Memory(payload)
    m.add_chunk(5 * PAGE)                                     # tiles past the payload's end
    buf = m.maps[0]
    for page in range(5):
        stamp = struct.unpack("<II", buf[page * PAGE:page * PAGE + 8])
        assert stamp == (0, page), stamp
        src = (page % 3) * PAGE
        assert buf[page * PAGE + 8:(page + 1) * PAGE] == payload[src + 8:src + PAGE]
    m.release()
    r = hog.Memory()                                          # default stays random
    r.add_chunk(PAGE)
    assert len(set(r.maps[0][8:PAGE])) > 200
    r.release()


def test_pagecomp():
    zeros = bytes(4 * PAGE)
    rnd = random.Random(1).randbytes(4 * PAGE)
    for algo in pagecomp.ALGORITHMS:
        z, r = pagecomp.page_stats(zeros, algo), pagecomp.page_stats(rnd, algo)
        assert z["pages"] == 4 and z["ratio"] > 20 and z["incompressible_frac"] == 0, (algo, z)
        assert r["incompressible_frac"] == 1 and abs(r["ratio"] - 1) < 1e-9, (algo, r)
    half = (bytes(PAGE // 2) + random.Random(2).randbytes(PAGE // 2)) * 2
    h = pagecomp.page_stats(half, "lz4")
    assert 1.8 < h["ratio"] < 2.1, h
    assert pagecomp.page_stats(bytes(10 * PAGE), "lz4", max_pages=5)["pages"] == 5
    try:
        pagecomp.page_stats(b"x" * 100, "lz4")
        raise AssertionError("short payload accepted")
    except ValueError:
        pass


def test_accounting():
    s = pd.DataFrame({"t_ns": [0, 1_000_000_000, 2_000_000_000],
                      "disk_write_bytes": [100, 100 + 10 * PAGE, 100 + 50 * PAGE],
                      "pid_diskio_written": [0, 5 * PAGE, 20 * PAGE],
                      "swapouts": [7, 10, 27]})
    a = writes.accounting(s)
    assert a["seconds"] == 2.0 and a["device_write_bytes"] == 50 * PAGE
    assert a["pid_write_bytes"] == 20 * PAGE and a["swapout_bytes"] == 20 * PAGE
    assert a["other_write_bytes"] == 10 * PAGE
    w = writes.accounting(s, t0_ns=1_000_000_000)
    assert w["device_write_bytes"] == 40 * PAGE and w["other_write_bytes"] == (40 - 15 - 17) * PAGE
    old = s.drop(columns=["disk_write_bytes", "pid_diskio_written"])  # pre-2026-10-30 runs
    o = writes.accounting(old)
    assert o["device_write_bytes"] is None and o["other_write_bytes"] is None
    assert o["swapout_bytes"] == 20 * PAGE
    assert "–" in writes.md_lines(o)[2]


def test_f4_live_row():
    from argparse import Namespace
    try:
        from benchmarks.measurement.kv_compress import live_row
    except ImportError as e:                                  # MLX missing: skip, say so
        print(f"  skip test_f4_live_row ({e})")
        return
    before = {"t": 0.0, "compressions": 10, "compressor_pages": 100, "uncompressed_pages": 200,
              "swapouts": 5, "disk_write_bytes": 1000}
    after = {"t": 30.0, "compressions": 1010, "compressor_pages": 600, "uncompressed_pages": 1200,
             "swapouts": 15, "disk_write_bytes": 1000 + 10 * PAGE}
    holder = [{"t_ns": 1, "state": "ramp", "footprint": 1},
              {"t_ns": 5, "state": "hold", "footprint": 2 * 2**30},
              {"t_ns": 50, "state": "hold", "footprint": 2**30}]
    pressure = [{"t_ns": 10, "pressure_level": 1, "reason": ""},
                {"t_ns": 40, "pressure_level": 2, "reason": ""}]
    r = live_row("kv_fp16", Namespace(hold_gib=2.0), before, after, holder, pressure, 0)
    assert r["live_ratio"] == 2.0 and r["compressions_delta"] == 1000
    assert r["swapout_bytes"] == 10 * PAGE and r["disk_write_bytes"] == 10 * PAGE
    assert r["holder_footprint_before"] == 2 * 2**30 and r["holder_footprint_after"] == 2**30
    assert r["pressure_max"] == 2 and r["seconds"] == 30.0
    from benchmarks.measurement.kv_compress import random_payload
    big = random_payload(2**28 + PAGE)                       # the 8B FP16 size overflowed randbytes
    assert len(big) == 2**28 + PAGE and big == random_payload(2**28 + PAGE)
    assert pagecomp.page_stats(big, "lz4", max_pages=8)["incompressible_frac"] == 1
    flat = dict(after, compressor_pages=100)
    assert live_row("x", Namespace(hold_gib=1.0), before, flat, holder, pressure, 3)["live_ratio"] is None


if __name__ == "__main__":
    test_disk_io()
    test_payload_memory()
    test_pagecomp()
    test_accounting()
    test_f4_live_row()
    with tempfile.TemporaryDirectory() as d:
        test_sampler_columns(d)
    print("tests/test_writes.py: all passed")
