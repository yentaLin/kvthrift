"""Page-by-page compressibility with Apple's libcompression (ctypes). Never imports MLX.

The macOS VM compressor works on single 16 KiB pages with WKdm-family codecs, which
are not exposed to user space. LZ4 and LZFSE (and ZLIB, for an upper bound) on the same
16 KiB pages are the closest offline proxy; the live measurement in
bench/phase3_f4_kv_compress reads the kernel's own counters.

ratio = original bytes / stored bytes, where a page that does not shrink is stored
whole (compression_encode_buffer returns 0 when the output does not fit in a page).
"""

import ctypes

PAGE = 16384
ALGORITHMS = {"lz4": 0x100, "lzfse": 0x801, "zlib": 0x205}

_lib = ctypes.CDLL("/usr/lib/libcompression.dylib")
_lib.compression_encode_buffer.restype = ctypes.c_size_t
_lib.compression_encode_buffer.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p,
                                           ctypes.c_size_t, ctypes.c_void_p, ctypes.c_int]


def compressed_size(page: bytes, algorithm: str) -> int:
    """Bytes the page compresses to, or len(page) if it does not shrink."""
    dst = ctypes.create_string_buffer(len(page))
    n = _lib.compression_encode_buffer(dst, len(page), page, len(page), None,
                                       ALGORITHMS[algorithm])
    return n if 0 < n < len(page) else len(page)


def page_stats(data: bytes, algorithm: str, max_pages: int | None = None) -> dict:
    """Compress every whole page of data (or an evenly spaced max_pages of them)."""
    n_pages = len(data) // PAGE
    if n_pages == 0:
        raise ValueError("payload shorter than one page")
    stride = max(1, n_pages // max_pages) if max_pages else 1
    idx = range(0, n_pages, stride)
    sizes = [compressed_size(data[i * PAGE:(i + 1) * PAGE], algorithm) for i in idx]
    stored = sum(sizes)
    return {"algorithm": algorithm, "pages": len(sizes),
            "ratio": len(sizes) * PAGE / stored,
            "saved_frac": 1 - stored / (len(sizes) * PAGE),
            "incompressible_frac": sum(s == PAGE for s in sizes) / len(sizes),
            "half_or_better_frac": sum(s <= PAGE // 2 for s in sizes) / len(sizes)}
