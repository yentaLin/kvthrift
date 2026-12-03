"""Compression kernels.  Port of mzcache/kernels/{compress,decompress}.cpp (FLEXGEN_8BIT).

mzCache quantizes each KV chunk to 8 bits with per-channel min/max on pinned CPU cores.
Here the same scheme runs in numpy (which releases the GIL on large arrays) so that
decompression can run on worker threads while MLX prefills on the GPU.

Lossless general-purpose compression is deliberately not offered: the midterm measured
0.1-7.3% savings on FP16 KV pages (Table 1), matching mzCache's 0.2-9.3%.
"""

import numpy as np

from .types import QChunk


def q8_compress_one(x: np.ndarray):
    """x: [kv_heads, n, head_dim] FP16 -> (codes uint8, min FP16 [H,1,D], max FP16 [H,1,D])."""
    xf = x.astype(np.float32)
    mn = xf.min(axis=1, keepdims=True).astype(np.float16)
    mx_ = xf.max(axis=1, keepdims=True).astype(np.float16)
    lo = mn.astype(np.float32)
    span = mx_.astype(np.float32) - lo
    span[span == 0] = 1.0
    q = np.rint((xf - lo) * (255.0 / span)).clip(0, 255).astype(np.uint8)
    return q, mn, mx_


def q8_decompress_one(q: np.ndarray, mn: np.ndarray, mx_: np.ndarray) -> np.ndarray:
    lo = mn.astype(np.float32)
    span = mx_.astype(np.float32) - lo
    return (q.astype(np.float32) * (span / 255.0) + lo).astype(np.float16)


def q8_compress(k: np.ndarray, v: np.ndarray) -> QChunk:
    return QChunk(*q8_compress_one(k), *q8_compress_one(v))


def q8_decompress(q: QChunk):
    return q8_decompress_one(q.kq, q.kmin, q.kmax), q8_decompress_one(q.vq, q.vmin, q.vmax)


def q8_nbytes(heads: int, n: int, dim: int) -> int:
    """Bytes of one compressed cell (K and V): codes + min/max."""
    return 2 * (heads * n * dim + 2 * heads * dim * 2)


def q8_pack(q: QChunk) -> bytes:
    return b"".join(np.ascontiguousarray(a).tobytes()
                    for a in (q.kq, q.kmin, q.kmax, q.vq, q.vmin, q.vmax))


def q8_unpack(buf, heads: int, n: int, dim: int) -> QChunk:
    a = np.frombuffer(buf, dtype=np.uint8)
    nq, nm = heads * n * dim, heads * dim * 2
    out, off = [], 0
    for _ in range(2):
        q = a[off:off + nq].reshape(heads, n, dim); off += nq
        mn = a[off:off + nm].view(np.float16).reshape(heads, 1, dim); off += nm
        mx_ = a[off:off + nm].view(np.float16).reshape(heads, 1, dim); off += nm
        out += [q, mn, mx_]
    return QChunk(*out)
