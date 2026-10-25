"""Chunk-file I/O for the Phase 1b paged restore (bench/phase1b_paged_restore). Never
imports MLX: read_chunks runs on I/O threads (CLAUDE.md rule 4), and the self-tests run
without a GPU. Layout and write path follow vllm's fs tier; see the bench docstring.
"""

import fcntl
import os
from concurrent.futures import ThreadPoolExecutor


def plan(tmp: str, n: int, layout: str, bpc: int, n_blocks: int, block_bytes: int):
    """[(path, file_offset, buffer_offset, nbytes)] per chunk, in block order."""
    out = []
    for j, b0 in enumerate(range(0, n_blocks, bpc)):
        nbytes = min(bpc, n_blocks - b0) * block_bytes
        if layout == "single":
            out.append((os.path.join(tmp, f"n{n}_single_c{bpc}.bin"), b0 * block_bytes,
                        b0 * block_bytes, nbytes))
        else:
            out.append((os.path.join(tmp, f"n{n}_c{bpc}", f"{j:05d}.bin"), 0,
                        b0 * block_bytes, nbytes))
    return out


def files_of(p) -> list[str]:
    return list(dict.fromkeys(path for path, *_ in p))


def write_files(p, host: memoryview, write_mode: str, budget) -> int:
    """Write every chunk; returns the number of files. Single layout: one file."""
    by_file = {}
    for path, foff, boff, nbytes in p:
        by_file.setdefault(path, []).append((foff, boff, nbytes))
    total = sum(nb for *_, nb in p)
    budget.check(total)
    for path, parts in by_file.items():
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = path + ".tmp"
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
        try:
            if write_mode == "nocache_fsync":
                fcntl.fcntl(fd, fcntl.F_NOCACHE, 1)
            for foff, boff, nbytes in parts:
                done = 0
                while done < nbytes:
                    done += os.pwrite(fd, host[boff + done:boff + nbytes], foff + done)
            if write_mode == "nocache_fsync":
                fcntl.fcntl(fd, fcntl.F_FULLFSYNC)
        finally:
            os.close(fd)
        os.replace(tmp, path)
    budget.charge(total)
    return len(by_file)


def read_chunks(p, buf: memoryview, threads: int, order: list[int]):
    """I/O only (no MLX): preadv every chunk into its slot of buf."""
    def one(i):
        path, foff, boff, nbytes = p[i]
        fd = os.open(path, os.O_RDONLY)
        try:
            done = 0
            while done < nbytes:
                got = os.preadv(fd, [buf[boff + done:boff + nbytes]], foff + done)
                if got <= 0:
                    raise OSError(f"short read {path} at {foff + done}")
                done += got
        finally:
            os.close(fd)
    if threads == 1:
        for i in order:
            one(i)
    else:
        with ThreadPoolExecutor(threads) as ex:
            list(ex.map(one, order))
