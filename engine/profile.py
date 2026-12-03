"""One-time device profile.  Port of mzcache_profile.{h,cpp} and examples/mz_device_profile.

mzCache measures decompression, KV-read and weight-read throughput once per device and
derives its two scheduling constants from them:

    decomp_load_ratio = D / (D + R_kv)                      share of chunks to compress
    per_layer_balance = weight_layer_bytes / R_weight * D   chunks decompressed per weight-layer read

KVThrift (midterm section 3.1) needs more from the same profile: SSD write throughput and
the recompute cost model  c(start, n) = alpha*n + beta*n*(start + n/2)  (equation 6 with a
block that starts at token `start`), fitted from timed suffix recomputations.
"""

import json
import os
import time
from dataclasses import asdict, dataclass

import numpy as np


@dataclass
class DeviceProfile:
    model: str = ""
    alpha: float = 4e-3          # s per token (projections + MLP)
    beta: float = 1e-7           # s per token pair (attention)
    read_bps: float = 1.5e9      # KV file read, F_NOCACHE
    write_bps: float = 1.0e9     # KV file write, F_NOCACHE
    decomp_bps: float = 1.0e9    # FP16 bytes produced per second by q8 decompression
    comp_bps: float = 0.5e9
    weight_read_bps: float = 1.5e9
    # Fraction of the raw read time that actually delays the first token.  Restoration overlaps
    # with prefill, so this is < 1; experiments/restore_vs_recompute.py measures it.  1.0 = no overlap credit.
    restore_stall_frac: float = 1.0
    restore_fixed_s: float = 0.0   # per-request overhead of a restore (enqueue, assembly)
    measured: bool = False
    measured_at: float = 0.0

    # --- cost model (seconds) ---
    def recompute_s(self, start: int, n: int) -> float:
        return self.alpha * n + self.beta * n * (start + n / 2)

    def restore_s(self, nbytes: int) -> float:
        return self.restore_stall_frac * nbytes / self.read_bps

    def weight_restore_s(self, nbytes: int) -> float:
        return self.restore_stall_frac * nbytes / self.weight_read_bps

    def write_s(self, nbytes: int) -> float:
        return nbytes / self.write_bps

    # --- mzCache scheduling constants ---
    def decomp_load_ratio(self) -> float:
        return self.decomp_bps / (self.decomp_bps + self.read_bps)

    def per_layer_balance(self, weight_layer_bytes: int, cell_bytes: int) -> int:
        d_chunks = self.decomp_bps / max(1, cell_bytes)
        return int(round(weight_layer_bytes / self.weight_read_bps * d_chunks))


def profile_path(store_dir: str, model: str) -> str:
    return os.path.join(store_dir, f"kvthrift_device_profile_{model.replace('/', '_')}.json")


def load_profile(path: str):
    if not os.path.exists(path):
        return None
    with open(path) as f:
        d = json.load(f)
    return DeviceProfile(**{k: v for k, v in d.items() if k in DeviceProfile.__dataclass_fields__})


def save_profile(path: str, p: DeviceProfile):
    with open(path, "w") as f:
        json.dump(asdict(p), f, indent=2)


def fit_alpha_beta(obs):
    """Least squares for t = alpha*n + beta*n*(start + n/2) over (start, n, seconds) rows."""
    A = np.array([[n, n * (s + n / 2)] for s, n, _ in obs], dtype=np.float64)
    y = np.array([t for *_, t in obs], dtype=np.float64)
    (a, b), *_ = np.linalg.lstsq(A, y, rcond=None)
    if b < 0 or a < 0:           # too little curvature in the data: fall back to a linear fit
        a, b = float(y.sum() / A[:, 0].sum()), 0.0
    return float(a), float(b)


def run_device_profile(model, model_name: str, kv_heads: int, head_dim: int, n_layers: int,
                       store_dir: str, weight_file: str = None, starts=(0, 256, 768, 1536),
                       seg: int = 256, io_mib: int = 128, reps: int = 2, verbose: bool = True):
    """Measure everything DeviceProfile holds.  Writes io_mib MiB to store_dir and deletes it."""
    import mlx.core as mx
    from mlx_lm.models.cache import make_prompt_cache

    from . import kernels
    from .kv_state import _open, pread_full, pwrite_full
    say = print if verbose else (lambda *a, **k: None)
    p = DeviceProfile(model=model_name)
    vocab = model.args.vocab_size

    # 1. recompute cost: time a `seg`-token suffix behind prefixes of different lengths
    mx.random.seed(0)
    toks = mx.random.randint(0, vocab, (1, max(starts) + seg))
    mx.eval(toks)
    cache = make_prompt_cache(model)
    mx.eval(model(toks[:, :seg], cache=cache))        # warm-up (kernel compilation)
    obs = []
    for _ in range(reps):
        cache, pos = make_prompt_cache(model), 0
        for s in starts:
            if s > pos:
                mx.eval(model(toks[:, pos:s], cache=cache))
                mx.eval([(c.keys, c.values) for c in cache])
            t0 = time.perf_counter()
            mx.eval(model(toks[:, s:s + seg], cache=cache))
            mx.eval([(c.keys, c.values) for c in cache])
            obs.append((s, seg, time.perf_counter() - t0))
            pos = s + seg
    del cache
    mx.clear_cache()
    p.alpha, p.beta = fit_alpha_beta(obs)
    say(f"recompute: alpha={p.alpha * 1e3:.3f} ms/token  beta={p.beta * 1e9:.2f} ns/token-pair  "
        f"({seg} tokens behind 0 / {max(starts)}: {p.recompute_s(0, seg):.3f} / {p.recompute_s(max(starts), seg):.3f} s)")

    # 2. SSD write / read with cell-sized extents, page cache bypassed
    cell = 2 * kv_heads * 256 * head_dim * 2
    n_ext = max(1, io_mib * 2**20 // cell)
    data = np.random.default_rng(0).integers(0, 255, cell, dtype=np.uint8)
    path = os.path.join(store_dir, "profile_io.tmp")
    fd = _open(path, True, True)
    t0 = time.perf_counter()
    for i in range(n_ext):
        pwrite_full(fd, data, i * cell)
    os.fsync(fd)
    p.write_bps = n_ext * cell / (time.perf_counter() - t0)
    t0 = time.perf_counter()
    for i in range(n_ext):
        pread_full(fd, cell, i * cell)
    p.read_bps = n_ext * cell / (time.perf_counter() - t0)
    os.close(fd)
    os.remove(path)
    say(f"SSD: write {p.write_bps / 1e9:.2f} GB/s  read {p.read_bps / 1e9:.2f} GB/s  ({n_ext * cell / 2**20:.0f} MiB, F_NOCACHE)")

    # 3. q8 compression / decompression throughput (FP16 bytes per second)
    x = np.random.default_rng(1).normal(0, 0.3, (kv_heads, 256, head_dim)).astype(np.float16)
    n_it = 20
    t0 = time.perf_counter()
    for _ in range(n_it):
        q = kernels.q8_compress(x, x)
    p.comp_bps = n_it * cell / (time.perf_counter() - t0)
    t0 = time.perf_counter()
    for _ in range(n_it):
        kernels.q8_decompress(q)
    p.decomp_bps = n_it * cell / (time.perf_counter() - t0)
    say(f"q8: compress {p.comp_bps / 1e9:.2f} GB/s  decompress {p.decomp_bps / 1e9:.2f} GB/s (one thread)")

    # 4. weight read throughput from the checkpoint
    if weight_file and os.path.exists(weight_file):
        size = min(os.path.getsize(weight_file), 256 * 2**20)
        fd = _open(weight_file, False, True)
        t0 = time.perf_counter()
        pread_full(fd, size, 0)
        p.weight_read_bps = size / (time.perf_counter() - t0)
        os.close(fd)
        say(f"weights: read {p.weight_read_bps / 1e9:.2f} GB/s")

    p.measured, p.measured_at = True, time.time()
    say(f"decomp_load_ratio = D/(D+R_kv) = {p.decomp_load_ratio():.3f}")
    return p
