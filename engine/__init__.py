"""engine: the mzCache architecture on Apple Silicon (MLX), plus the KVThrift policy."""

from .types import KVState, SwapinStats, SwapStats

__all__ = ["MzEngine", "SimClock", "GenResult", "KVState", "SwapStats", "SwapinStats"]


def __getattr__(name):
    if name in ("MzEngine", "SimClock", "GenResult"):
        from . import engine
        return getattr(engine, name)
    raise AttributeError(name)
