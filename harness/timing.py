"""Timing helpers.

All timestamps are time.perf_counter_ns(). On macOS this is mach_absolute_time, a
system-wide monotonic clock, so timestamps from the sampler process line up with
timestamps in runs.csv.
"""

import time

import mlx.core as mx

now_ns = time.perf_counter_ns


def sync(*arrays) -> int:
    """Materialize `arrays` (if any), wait for the GPU, then return a timestamp."""
    if arrays:
        mx.eval(*arrays)
    mx.synchronize()
    return now_ns()


def ms(t0: int, t1: int) -> float:
    return (t1 - t0) / 1e6
