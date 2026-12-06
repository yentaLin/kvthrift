"""Fit and check the reuse term of the return prediction on WildChat.  No model needed.

1. pi0(R): fraction of replies that are the last of their conversation, by reuse count
   R = turn index - 1.  Fit floor and reuse_k in
   pi0(R) = floor + (pi0(0) - floor) * reuse_k / (reuse_k + R)  on half of the conversations.
2. On the other half, at several idle ages, compare the prediction with and without the
   reuse term: discrimination (AUC), calibration, and what share of the returners is lost
   if the half with the lowest predicted probability is released.

The eviction term (E) cannot be checked here: WildChat has no evictions.  Use
a probation experiment for that (since removed).
"""

import numpy as np

from policy import SurvivalModel

from .common import write_csv
from .return_features import auc, load

H = 1800.0
AGES = [60, 300, 1200, 3600]


def main():
    E = load()
    conv, turn, gap = E[:, 0], E[:, 1], E[:, 8]
    reuse = turn - 1
    fit = conv % 2 == 0
    ended = np.isinf(gap)

    # 1. pi0 by reuse count, and the fit
    rows, xs, ys, ws = [], [], [], []
    for r in range(0, 12):
        sel = fit & ((reuse == r) if r < 11 else (reuse >= 11))
        if sel.sum() < 200:
            continue
        rows.append({"reuse": r, "n": int(sel.sum()), "pi0": float(ended[sel].mean())})
        xs.append(r); ys.append(ended[sel].mean()); ws.append(sel.sum())
    xs, ys, ws = np.array(xs), np.array(ys), np.array(ws, dtype=float)
    pi0_first = ys[0]
    best = (np.inf, 0.0, 0.0)
    for fl in np.linspace(0.0, 0.4, 81):
        for kk in np.linspace(0.1, 20, 400):
            e = (ws * (fl + (pi0_first - fl) * kk / (kk + xs) - ys) ** 2).sum()
            if e < best[0]:
                best = (e, float(fl), float(kk))
    _, floor, k = best
    for r in rows:
        r["fitted"] = floor + (pi0_first - floor) * k / (k + r["reuse"])
    print("pi0 by reuse count (fit half):  " + "  ".join(f"R={r['reuse']}: {r['pi0']:.3f} (fit {r['fitted']:.3f})" for r in rows))
    print(f"fitted reuse_k = {k:.2f}, pi0_floor = {floor:.3f}, pi0_first = {pi0_first:.3f}   (pooled pi0: {ended[fit].mean():.3f})")
    write_csv("return_history_pi0_by_reuse.csv", rows)

    # 2. held-out comparison.  The reuse-aware model starts from pi0 at R=0, as fitted.
    gaps_fit = np.sort(gap[fit & ~ended])
    def model(reuse_k, pi0):
        m = SurvivalModel(horizon_s=H, min_samples=1, reuse_k=reuse_k, pi0_first=pi0_first, pi0_floor=floor)
        m.gaps = list(gaps_fit)
        n = len(m.gaps)
        m.n_ended = int(round(pi0 * n / (1 - pi0)))      # so that m.pi0() == pi0
        return m
    base, hist = model(None, ended[fit].mean()), model(k, ended[fit].mean())
    out = []
    for a in AGES:
        sel = (~fit) & (gap > a)
        y = (gap[sel] <= a + H).astype(float)
        rr = reuse[sel].astype(int)
        cache = {r: hist.p_return(a, reuse=int(r)) for r in np.unique(rr)}
        p_hist = np.array([cache[r] for r in rr])
        p_base = np.full(len(y), base.p_return(a))
        half = len(y) // 2
        lost = y[np.argsort(p_hist, kind="mergesort")[:half]].sum() / y.sum()
        cal = lambda p: float(abs(p.mean() - y.mean()))
        # calibration within reuse groups: is the adjustment the right size?
        grp = np.minimum(rr, 8)
        cal_g = float(sum(abs(p_hist[grp == g].mean() - y[grp == g].mean()) * (grp == g).sum() for g in np.unique(grp)) / len(y))
        cal_g0 = float(sum(abs(p_base[grp == g].mean() - y[grp == g].mean()) * (grp == g).sum() for g in np.unique(grp)) / len(y))
        res = {"age_s": a, "n": int(len(y)), "base_rate": float(y.mean()), "auc_base": 0.5, "auc_reuse": float(auc(p_hist, y)),
               "mean_err_base": cal(p_base), "mean_err_reuse": cal(p_hist),
               "group_err_base": cal_g0, "group_err_reuse": cal_g, "returners_lost_low_half": float(lost)}
        out.append(res)
        print(f"idle {a:>5}s: return rate {y.mean():.3f} | AUC {res['auc_reuse']:.3f} (0.5 without) | "
              f"error within reuse groups {cal_g0:.3f} -> {cal_g:.3f} | release the low half: lose {lost * 100:.0f}% of returners (50% without)")
    write_csv("return_history_eval.csv", out)


if __name__ == "__main__":
    main()
