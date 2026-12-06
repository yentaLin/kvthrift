"""Which signals tell a returning conversation from one that is over?  WildChat only, no model.

Every assistant reply is one event.  At a probe age a, look at the events whose conversation is
still silent, and ask how well a feature separates those that return within 30 minutes from
those that do not.  Idle time alone cannot separate them at a fixed age (everyone has the same
age), so its AUC there is 0.5 by construction; that is the baseline the features must beat.

Features available at decision time: turn index, length of the last reply, length of the last
user message, total characters so far, hour of day (UTC), language is English.
A table model (turn bucket x reply-length bucket) is fitted on half of the conversations and
scored on the other half.  The last column answers the policy question directly: if the half
with the lowest predicted probability is dropped, what share of the returners is lost?
"""

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq

from .common import WILDCHAT, write_csv

H = 1800.0
AGES = [60, 300, 1200, 3600]
TURN_EDGES = [1, 2, 3, 5, 9, 10**6]


def auc(score, y):
    order = np.argsort(score, kind="mergesort")
    r = np.empty(len(score))
    r[order] = np.arange(1, len(score) + 1)
    s, yy = score[order], y[order]                    # average ranks over ties
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        r[order[i:j + 1]] = (i + j + 2) / 2
        i = j + 1
    n1 = y.sum()
    n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n0 * n1) if n0 and n1 else float("nan")


def load():
    t = pq.read_table(WILDCHAT, columns=["conversation"])
    conv = t["conversation"].combine_chunks()
    flat = conv.flatten()
    parent = pc.list_parent_indices(conv).to_numpy()
    ts = pc.struct_field(flat, "timestamp").cast("int64").to_numpy(zero_copy_only=False).astype("float64") / 1e6
    role = np.array(pc.equal(pc.struct_field(flat, "role"), "assistant").to_numpy(zero_copy_only=False))
    ln = pc.utf8_length(pc.struct_field(flat, "content")).to_numpy(zero_copy_only=False).astype("float64")
    eng = np.array(pc.equal(pc.struct_field(flat, "language"), "English").to_numpy(zero_copy_only=False))
    ev, prev_c, turn, total, last_user, pending = [], -1, 0, 0.0, 0.0, None
    for c, isa, x, n, e in zip(parent, role, ts, ln, eng):
        if c != prev_c:
            if pending is not None:
                ev.append(pending + [np.inf])
            prev_c, turn, total, pending = c, 0, 0.0, None
        total += n
        if not isa:
            last_user = n
            continue
        if np.isnan(x):
            continue
        if pending is not None:
            ev.append(pending + [max(0.0, x - pending[-1])])
        turn += 1
        pending = [c, turn, n, last_user, total, (x % 86400) // 3600, float(e), x]
    if pending is not None:
        ev.append(pending + [np.inf])
    return np.array(ev)                               # conv, turn, reply_len, user_len, total, hour, english, t, gap


def main():
    E = load()
    conv, turn, reply, user, total, hour, english, gap = E[:, 0], E[:, 1], E[:, 2], E[:, 3], E[:, 4], E[:, 5], E[:, 6], E[:, 8]
    fit = conv % 2 == 0
    print(f"{len(E)} replies, {int(np.isinf(gap).sum())} of them the last of their conversation")
    rows, summary = [], []
    tb = np.digitize(turn, TURN_EDGES[1:])            # 0: turn 1, 1: turn 2, 2: 3-4, 3: 5-8, 4: 9+
    labels = ["1", "2", "3-4", "5-8", "9+"]
    for a in AGES:
        alive = gap > a
        y = (gap <= a + H).astype(float)
        m_fit, m_ev = alive & fit, alive & ~fit
        base = y[m_ev].mean()
        for b, lab in enumerate(labels):
            sel = m_ev & (tb == b)
            rows.append({"age_s": a, "turn_bucket": lab, "n": int(sel.sum()), "return_rate": float(y[sel].mean()) if sel.any() else 0.0})
        edges = np.quantile(reply[m_fit], [1 / 3, 2 / 3])
        rb = np.digitize(reply, edges)
        table = np.full((5, 3), y[m_fit].mean())
        for i in range(5):
            for j in range(3):
                s = m_fit & (tb == i) & (rb == j)
                if s.sum() >= 30:
                    table[i, j] = y[s].mean()
        pred = table[tb[m_ev], rb[m_ev]]
        yy = y[m_ev]
        k = len(yy) // 2
        low = np.argsort(pred, kind="mergesort")[:k]  # the half we would drop
        lost = yy[low].sum() / yy.sum()
        res = {"age_s": a, "n": int(m_ev.sum()), "base_rate": float(base), "auc_idle_only": 0.5,
               "auc_turn": float(auc(turn[m_ev], yy)), "auc_reply_len": float(auc(reply[m_ev], yy)),
               "auc_user_len": float(auc(user[m_ev], yy)), "auc_total_len": float(auc(total[m_ev], yy)),
               "auc_table_model": float(auc(pred, yy)), "returners_lost_if_drop_half_random": 0.5,
               "returners_lost_if_drop_half_model": float(lost)}
        summary.append(res)
        print(f"idle {a:>5}s: base return rate {base:.3f} | AUC turn {res['auc_turn']:.3f}, reply len {res['auc_reply_len']:.3f}, "
              f"user len {res['auc_user_len']:.3f}, total len {res['auc_total_len']:.3f}, table model {res['auc_table_model']:.3f} | "
              f"drop the low half: lose {lost * 100:.0f}% of returners (50% without features)")
        print("   return rate by turn index: " + "  ".join(f"{l}: {r['return_rate']:.3f} (n={r['n']})" for l, r in zip(labels, rows[-5:])))
    write_csv("return_features_by_turn.csv", rows)
    write_csv("return_features_summary.csv", summary)


if __name__ == "__main__":
    main()
