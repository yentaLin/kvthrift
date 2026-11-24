"""Prepare held-out WildChat timing and token counts without loading MLX."""

import hashlib
import random
from dataclasses import dataclass
from pathlib import Path

from .common import fitted_survival

HORIZON_S = 1800


@dataclass(frozen=True)
class Session:
    times: tuple[float, ...]
    tokens: tuple[int, ...]
    observed_until: float


def assistant_times(turns):
    values = [t["timestamp"].timestamp() for t in turns if t["role"] == "assistant" and t["timestamp"]]
    return values if all(a < b for a, b in zip(values, values[1:])) else []


def load_trace(path: Path, tokenizer_path: Path, *, pool_size: int, max_tokens: int, seed: int):
    import pyarrow.parquet as pq
    from tokenizers import Tokenizer

    parquet = pq.ParquetFile(path)
    batches = lambda: parquet.iter_batches(batch_size=512, columns=["conversation_hash", "conversation"])
    # Use the last observed assistant timestamp as an administrative boundary for this shard.
    end = max(
        times[-1]
        for batch in batches()
        for turns in batch.column("conversation").to_pylist()
        if (times := assistant_times(turns))
    )
    fit = {"gaps": [], "n_ended": 0}
    rng = random.Random(seed)
    candidates, seen = [], set()
    for batch in batches():
        for key, turns in zip(batch.column("conversation_hash").to_pylist(),
                              batch.column("conversation").to_pylist()):
            if key is None or key in seen:
                continue
            seen.add(key)
            times = assistant_times(turns)
            if not times:
                continue
            if hashlib.sha256(key.encode()).digest()[0] % 2 == 0:
                fit["gaps"].extend(b - a for a, b in zip(times, times[1:]))
                fit["n_ended"] += end - times[-1] >= HORIZON_S
            else:
                # Bound retained text during loading. Only lengths and relative times leave this function.
                candidates.append((rng.random(), key))
    keys = {key: rank for rank, (_, key) in enumerate(sorted(candidates)[:pool_size * 3])}
    tok = Tokenizer.from_file(str(tokenizer_path))
    pool = {}
    for batch in batches():
        for key, turns in zip(batch.column("conversation_hash").to_pylist(),
                              batch.column("conversation").to_pylist()):
            if key not in keys or key in pool:
                continue
            times = assistant_times(turns)
            if not times:
                continue
            n = 1
            counts = []
            for turn in turns:
                if turn["role"] == "assistant" and turn["timestamp"]:
                    counts.append(n)
                n += max(1, len(tok.encode(
                    turn["role"] + ": " + (turn["content"] or "") + "\n", add_special_tokens=False
                ).ids))
            if not counts or counts[-1] > max_tokens or any(a >= b for a, b in zip(counts, counts[1:])):
                continue
            start = times[0]
            pool[key] = Session(tuple(t - start for t in times), tuple(counts), end - start)
    sessions = [pool[key] for key in sorted(pool, key=keys.__getitem__)[:pool_size]]
    if not sessions or not fit["gaps"]:
        raise ValueError("WildChat trace has no usable fit/evaluation split")
    return fitted_survival(fit, HORIZON_S), sessions
