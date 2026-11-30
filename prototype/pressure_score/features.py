"""Features for experiment 1a (design section 3), computed from the sampler's raw rows.

Every feature at time t uses only rows at or before t.  Stale rows (host_statistics64 returned
the previous reading) carry no new counter values: rates are computed between fresh rows only,
over the real time between them, and stale rows take the last fresh value.

Feature names are <signal>__<variant>.  `GROUPS` maps each signal to its features so the
analysis can add or drop a whole signal at once (design 5.2 A, B).

    rates (pages/s)   swapout, swapin, compress, decompress, pagein: __rate, __ma1, __ma3
    levels            avail = (free + inactive) / total, free, compressor (share of total),
                      comp_ratio (uncompressed pages held / compressor pages), swap_used (GiB)
                      each with __now, __d1, __d3 (change over the last 1 s and 3 s)
    level             level__now (1, 2, 4)

Two versions of the current hand-written score are added for comparison (not as model inputs):
    old_score_orig    mzmac.thrift.pressure.pressure_score with avail = (free + inactive +
                      speculative) / total, as the code was before 2026-11-27
    old_score_fixed   the same score with avail = (free + inactive) / total
Both use rates averaged over the last 1 s, as PressureMonitor polls once a second.
"""

import numpy as np
import pandas as pd

from mzmac.thrift.pressure import pressure_score

RATE_COUNTERS = {"swapout": "swapouts", "swapin": "swapins", "compress": "compressions",
                 "decompress": "decompressions", "pagein": "pageins"}
LEVEL_SIGNALS = ("avail", "free", "compressor", "comp_ratio", "swap_used")
GROUPS = {**{s: [f"{s}__rate", f"{s}__ma1", f"{s}__ma3"] for s in RATE_COUNTERS},
          **{s: [f"{s}__now", f"{s}__d1", f"{s}__d3"] for s in LEVEL_SIGNALS},
          "level": ["level__now"]}
FEATURES = [f for g in GROUPS.values() for f in g]
RATE_FEATURES = [f for s in RATE_COUNTERS for f in GROUPS[s]]
# Hand-chosen normalisers of the current score (pressure.py), in the units used here.
HAND_VALUES = {"swapout__ma1": ("8 MiB/s", 8 * 2**20 / 16384), "compress__ma1": ("20000 pages/s", 20000.0),
               "decompress__ma1": ("8000 pages/s", 8000.0), "avail__now": ("avail 0.08", 0.08)}


def _trailing_mean(t: np.ndarray, x: np.ndarray, window_s: float) -> np.ndarray:
    """Mean of x over rows with time in (t - window_s, t], NaNs ignored."""
    s = pd.Series(x, index=pd.to_datetime(t, unit="s"))
    return s.rolling(f"{int(round(window_s * 1000))}ms", min_periods=1).mean().to_numpy()


def _value_ago(t: np.ndarray, x: np.ndarray, ago_s: float) -> np.ndarray:
    """x at the last row at or before t - ago_s (NaN if there is none)."""
    j = np.searchsorted(t, t - ago_s, side="right") - 1
    out = np.full(len(t), np.nan)
    ok = j >= 0
    out[ok] = x[j[ok]]
    return out


def compute(signals: pd.DataFrame) -> pd.DataFrame:
    """One row per sampler row; columns t plus FEATURES plus the two old scores."""
    s = signals.sort_values("t_mono").reset_index(drop=True)
    t = s["t_mono"].to_numpy(float)
    fresh = s["stale"].to_numpy(int) == 0
    total = s["total_pages"].to_numpy(float)
    page = float(s["page_size"].iloc[0])
    out = pd.DataFrame({"t": t, "stale": (~fresh).astype(int)})

    tf = t[fresh]
    for name, col in RATE_COUNTERS.items():
        c = s[col].to_numpy(float)[fresh]
        r = np.full(len(tf), np.nan)
        r[1:] = np.diff(c) / np.maximum(np.diff(tf), 1e-3)
        rate = pd.Series(np.nan, index=range(len(t)))
        rate[np.flatnonzero(fresh)] = r
        rate = rate.ffill().to_numpy()
        out[f"{name}__rate"] = rate
        out[f"{name}__ma1"] = _trailing_mean(t, rate, 1.0)
        out[f"{name}__ma3"] = _trailing_mean(t, rate, 3.0)

    comp = s["compressor_page_count"].to_numpy(float)
    held = s["total_uncompressed_pages_in_compressor"].to_numpy(float)
    levels = {
        "avail": (s["free_count"] + s["inactive_count"]).to_numpy(float) / total,
        "free": s["free_count"].to_numpy(float) / total,
        "compressor": comp / total,
        "comp_ratio": np.where(comp > 0, held / np.maximum(comp, 1), np.nan),
        "swap_used": s["swap_used_bytes"].to_numpy(float) / 2**30,
    }
    for name, x in levels.items():
        x = pd.Series(np.where(fresh, x, np.nan)).ffill().to_numpy()
        out[f"{name}__now"] = x
        out[f"{name}__d1"] = x - _value_ago(t, x, 1.0)
        out[f"{name}__d3"] = x - _value_ago(t, x, 3.0)
    out["level__now"] = s["level"].to_numpy(float)

    avail_orig = (s["free_count"] + s["inactive_count"] + s["speculative_count"]).to_numpy(float) / total
    for label, avail in (("old_score_orig", avail_orig), ("old_score_fixed", levels["avail"])):
        out[label] = [pressure_score(int(lv), so * page, cp, av, decompress_pps=dc)
                      for lv, so, cp, av, dc in zip(out["level__now"], np.nan_to_num(out["swapout__ma1"]),
                                                    np.nan_to_num(out["compress__ma1"]), avail,
                                                    np.nan_to_num(out["decompress__ma1"]))]
    return out
