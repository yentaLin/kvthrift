"""Ground truth for experiment 1a (design section 4): when does the victim start to slow down?

On a time grid t (the sampler's rows):

    p99_1s(t)   p99 of every victim touch in (t - 1 s, t]          about 400 touches
    base        median p99_1s over the baseline phase (first second skipped)
    slow(t)     p99_1s(t) > k * base
                A window with fewer than `min_touches` touches also counts as slow: the victim
                touches ~400 pages a second, so a thin window means it was stuck (a touch that
                takes 2 s is recorded only when it ends).
    calm(t)     no slow grid point in [t - calm_s, t]
    onset       a slow grid point with no slow grid point in [t - calm_s, t)
    Y_T(t)      for calm t: 1 if an onset falls in (t, t + T]; 0 if none does and the victim was
                observed through t + T; NaN when not calm or the future was not observed

`--harm abs` replaces the relative test with an absolute one: p99_1s(t) > abs_us (default 1 ms).
The 2026-11-27 calibration runs showed why: the victim's quiet p99 moves with the CPU clock
(about 12 µs idle, 0.6 µs under a CPU load), decompressing its pages costs about 50 µs (4-5x the
quiet p99, harmless), and swapping costs 1.4 ms and more.  k = 5 flagged decompression-level
slowdowns in runs where no window ever exceeded 1 ms.

The alternative definition `--harm slowfrac` replaces the p99 test with: the share of touches
slower than 100 µs in (t - 1 s, t] exceeds `slow_frac`.
"""

import numpy as np
import pandas as pd

SLOW_US = 100.0


def window_stats(t_grid: np.ndarray, t_touch: np.ndarray, lat_us: np.ndarray, window_s: float = 1.0):
    """p99, share of slow touches and touch count over (t - window_s, t] for every grid time."""
    order = np.argsort(t_touch)
    t_touch, lat_us = t_touch[order], lat_us[order]
    lo = np.searchsorted(t_touch, t_grid - window_s, side="right")
    hi = np.searchsorted(t_touch, t_grid, side="right")
    p99 = np.full(len(t_grid), np.nan)
    frac = np.full(len(t_grid), np.nan)
    n = hi - lo
    for i, (a, b) in enumerate(zip(lo, hi)):
        if b > a:
            x = lat_us[a:b]
            p99[i] = np.quantile(x, 0.99)
            frac[i] = float((x > SLOW_US).mean())
    return p99, frac, n


def seconds_to_next(t_grid: np.ndarray, events: np.ndarray) -> np.ndarray:
    """For every grid time, seconds until the first event strictly after it (inf if none)."""
    events = np.sort(np.asarray(events, float))
    out = np.full(len(t_grid), np.inf)
    if len(events):
        j = np.searchsorted(events, t_grid, side="right")
        has = j < len(events)
        out[has] = events[j[has]] - t_grid[has]
    return out


def label_run(t_grid, t_touch, lat_us, baseline: tuple, *, k: float = 5.0, harm: str = "p99", abs_us: float = 1000.0,
              slow_frac: float = 0.05, calm_s: float = 3.0, horizons=(1.0, 3.0, 5.0, 10.0),
              min_touches: int = 100, window_s: float = 1.0, t_end: float = None) -> tuple:
    """Returns (frame indexed like t_grid, list of onset times, base p99).

    baseline = (start, end) of the baseline phase on the same clock as t_grid.  Grid points
    outside the victim's recording (before its first touch + window_s, after its last touch)
    get slow = calm = NaN.  t_end cuts the recording short: a run with a safety stop is only
    observed up to the stop (SIGKILL hands the memory back at once, so what follows is not the
    pressure the shape asked for), and windows reaching past it are unknown."""
    t_grid = np.asarray(t_grid, dtype=float)
    p99, frac, n = window_stats(t_grid, np.asarray(t_touch, float), np.asarray(lat_us, float), window_s)
    covered = (t_grid >= np.min(t_touch) + window_s) & (t_grid <= np.max(t_touch))
    if t_end is not None:
        covered &= t_grid <= t_end
    b0, b1 = baseline
    in_base = covered & (t_grid >= b0 + 1.0) & (t_grid <= b1) & (n >= min_touches)
    if not in_base.any():
        raise ValueError("no baseline grid point with enough touches")
    base = float(np.median(p99[in_base]))
    if harm == "p99":
        slow = p99 > k * base
    elif harm == "abs":
        slow = p99 > abs_us
    elif harm == "slowfrac":
        slow = frac > slow_frac
    else:
        raise ValueError(f"unknown harm definition {harm!r}")
    slow = slow | (n < min_touches)
    slow = np.where(covered, slow, False)

    # calm / onset need the past calm_s seconds: walk the slow times once
    slow_t = t_grid[slow & covered]
    j_prev = np.searchsorted(slow_t, t_grid - calm_s, side="left")      # first slow time >= t - calm_s
    j_now = np.searchsorted(slow_t, t_grid, side="right")               # slow times <= t
    j_before = np.searchsorted(slow_t, t_grid, side="left")             # slow times <  t
    calm = (j_now - j_prev) == 0
    onset = slow & ((j_before - j_prev) == 0)
    calm_ok = covered & (t_grid >= np.min(t_touch) + window_s + calm_s)
    onset_t = t_grid[onset & calm_ok]

    df = pd.DataFrame({"t": t_grid, "p99_1s": p99, "slowfrac_1s": frac, "n_touch_1s": n,
                       "slow": np.where(covered, slow.astype(float), np.nan),
                       "calm": np.where(calm_ok, calm.astype(float), np.nan),
                       "onset": (onset & calm_ok).astype(int)})
    to_onset = seconds_to_next(t_grid, onset_t)
    # How far ahead the victim was watched.  Past its last touch nothing is known: "no onset
    # within T" is only a fact when the whole (t, t+T] was observed.
    observed_s = np.where(covered, t_grid[covered].max() - t_grid, 0.0) if covered.any() else np.zeros(len(t_grid))
    for T in horizons:
        y = np.where(to_onset <= T, 1.0, np.where(observed_s >= T, 0.0, np.nan))
        df[f"y_{T:g}"] = np.where(df["calm"] == 1, y, np.nan)
    df["to_onset"] = to_onset                       # for lead times and far negatives; inf if none
    df["observed_s"] = observed_s                   # far negatives need observed_s >= far_s
    return df, list(onset_t), base
