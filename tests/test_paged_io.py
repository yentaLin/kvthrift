"""Self-tests for benchmarks.measurement.harness.paged_io (Phase 1b chunk files). No MLX, a few KiB of temp
files, < 1 s.

    uv run python -m tests.test_paged_io
"""

import os
import random
import tempfile

from benchmarks.measurement.harness import paged_io


class _Budget:
    def __init__(self, limit):
        self.limit, self.written = limit, 0

    def check(self, nbytes):
        assert self.written + nbytes <= self.limit, "budget exceeded"

    def charge(self, nbytes):
        self.written += nbytes
        self.check(0)


def test_roundtrip(tmp):
    block, n_blocks = 96, 7                       # 7 blocks: last chunk is partial
    data = bytes(random.Random(1).randrange(256) for _ in range(block * n_blocks))
    for layout in ("single", "per_chunk"):
        for bpc in (1, 3, 16):
            for mode in ("buffered", "nocache_fsync"):
                p = paged_io.plan(tmp, 112, layout, bpc, n_blocks, block)
                assert sum(nb for *_, nb in p) == len(data)
                assert len(p) == -(-n_blocks // bpc)
                budget = _Budget(10**6)
                nfiles = paged_io.write_files(p, memoryview(data), mode, budget)
                assert budget.written == len(data)
                assert nfiles == (1 if layout == "single" else len(p))
                assert not any(f.endswith(".tmp") for _, _, fs in os.walk(tmp) for f in fs)
                for threads, order in ((1, list(range(len(p)))), (4, list(reversed(range(len(p)))))):
                    buf = bytearray(len(data))
                    paged_io.read_chunks(p, memoryview(buf), threads, order)
                    assert bytes(buf) == data, (layout, bpc, mode, threads)
    try:
        paged_io.write_files(p, memoryview(data), "buffered", _Budget(10))
        raise AssertionError("budget not enforced")
    except AssertionError as e:
        assert "budget exceeded" in str(e)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        test_roundtrip(tmp)
    print("tests/test_paged_io.py: all passed")
