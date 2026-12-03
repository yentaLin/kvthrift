"""engine: the mzCache architecture on Apple Silicon (MLX), plus the KVThrift policy."""

from .types import KVState, SwapinStats, SwapStats

__all__ = ["MacKVEngine", "SimClock", "GenResult", "KVState", "SwapStats", "SwapinStats"]


def __getattr__(name):
    if name in ("MacKVEngine", "SimClock", "GenResult"):
        from . import engine
        return getattr(engine, name)
    raise AttributeError(name)
