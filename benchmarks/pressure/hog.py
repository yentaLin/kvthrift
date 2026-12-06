"""Incompressible memory pressure for experiment 1a: fill --mib of memory with random bits, then
hold it idle until SIGTERM.

stress-ng's patterns turned out to compress on this machine (2026-11-27): with lfsr32 the macOS
compressor held 12.0 GB in 4.2 GB (2.8x; zero-one 3.5-5.2x), so 11.4 GB of "pressure" never forced
a swap-out and never slowed the victim.  Raw PCG64 output has no structure for the compressor to
use, so the system has to swap instead.  This is also closer to an LLM's KV cache: FP16
activations barely compress losslessly.

Like a `stress-ng --vm-hang 0` instance it writes its memory once and then uses no CPU.  Each
process seeds its generator from its pid, so two instances never hold the same pages.

    python -m benchmarks.pressure.hog --mib 256

Prints "ready <pid>" once the memory is written.  Exits on SIGTERM / SIGINT, or after --timeout
seconds (default 180, like the stress-ng instances) so a crashed run cannot leave it behind.
"""

import argparse
import os
import signal
import sys
import time

import numpy as np

CHUNK_WORDS = 2**21              # 16 MiB of uint64 per step: bounded temporary memory


def fill_random(buf: np.ndarray, seed: int):
    words = buf.view(np.uint64)
    gen = np.random.PCG64(seed)
    for i in range(0, len(words), CHUNK_WORDS):
        k = min(CHUNK_WORDS, len(words) - i)
        words[i:i + k] = gen.random_raw(k)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mib", type=int, default=256)
    ap.add_argument("--timeout", type=float, default=180.0,
                    help="exit on its own after this many seconds, in case nobody stops it")
    a = ap.parse_args()
    start = time.monotonic()
    stop = False

    def on_signal(*_):
        nonlocal stop
        stop = True

    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)
    buf = np.empty(a.mib * 2**20, dtype=np.uint8)
    fill_random(buf, seed=os.getpid())
    print("ready", os.getpid(), flush=True)
    while not stop and time.monotonic() - start < a.timeout:
        time.sleep(0.2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
