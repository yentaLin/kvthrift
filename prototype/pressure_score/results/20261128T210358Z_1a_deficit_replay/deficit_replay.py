"""Offline replay of the MiB-deficit release rule on the 1a real runs (8B serving WildChat).

    cd prototype && ../.venv/bin/python <this file> <out_dir>

At the start of every engine turn (a safe point: no request running, buffers handed back):
    available = (avail - FLOOR) in MiB, read from the sampler row just before the turn
    need      = KV of the turn's new tokens (the engine knows them before it prefills; taken from
                the turn's measured KV growth) + TRANSIENT (prefill/decode buffers, fixed by hand)
    deficit   = need + RESERVE - available
    release   = min(deficit, idle KV) when deficit > 0, oldest-used conversations first
A released conversation is recomputed on its next turn: its released KV comes back and its
tokens are counted as recompute cost.  The counterfactual avail is the measured avail plus the
KV that is released at that moment.  ttx (time until avail reaches FLOOR at the last 3 s rate)
is only counted as a "watch" signal.  What this cannot show: swap, other programs' latency,
the engine slowing down (all need the 1b paired runs).
"""
import glob
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

out = sys.argv[1]
os.makedirs(out, exist_ok=True)
FLOOR_FRAC, RESERVES, TRANSIENTS, T0 = 0.10, [512, 1024], [256, 512], 10.0
KV_TOKEN_MIB = 128 / 1024          # Llama-3.1-8B fp16 KV: 128 KiB per token


def load(d):
    m = json.load(open(os.path.join(d, "meta.json")))
    sig = pd.read_csv(os.path.join(d, "signals.csv"))
    sig["avail_mib"] = (sig["free_count"] + sig["inactive_count"]) * sig["page_size"] / 2**20
    ph = pd.read_csv(os.path.join(d, "phases.csv")).set_index("phase")["t_mono"]
    L = pd.read_csv(os.path.join(d, "llm.csv"))
    L["start"] = L["t_mono"] - L["total_s"]
    L["kv_growth"] = L["kv_resident_mib"].diff().fillna(L["kv_resident_mib"]).clip(lower=0)
    end = m.get("abort_t_mono") or ph.get("recovery")
    return m, sig[(sig["t_mono"] >= ph["pressure"]) & (sig["t_mono"] <= end)].reset_index(drop=True), L, ph


def replay(sig, L, total, reserve, transient):
    floor = FLOOR_FRAC * total
    t, av = sig["t_mono"].to_numpy(), sig["avail_mib"].to_numpy()
    conv_kv, last_used, released = {}, {}, {}
    events, cum = [], np.zeros(len(t))
    recompute_tok = 0
    for _, r in L.iterrows():
        k = np.searchsorted(t, r["start"], side="right") - 1
        if k < 0:
            continue
        c = r["conv"]
        back = released.pop(c, 0.0)                      # its released KV is rebuilt on this turn
        recompute_tok += back / KV_TOKEN_MIB
        cum[k:] -= back
        avail_now = av[k] + cum[k]
        need = r["kv_growth"] + transient
        deficit = need + reserve - (avail_now - floor)
        freed = 0.0
        if deficit > 0:
            idle = sorted((x for x in conv_kv if x != c and conv_kv[x] - released.get(x, 0) > 0), key=lambda x: last_used[x])
            for x in idle:
                if freed >= deficit:
                    break
                take = min(conv_kv[x] - released.get(x, 0), deficit - freed)
                released[x] = released.get(x, 0) + take
                freed += take
            cum[k:] += freed
        events.append({"t": r["start"], "conv": c, "avail_before": avail_now, "need": need, "deficit": deficit,
                       "freed": freed, "short": max(0.0, deficit - freed)})
        conv_kv[c] = conv_kv.get(c, 0.0) + r["kv_growth"] + back
        last_used[c] = r["t_mono"]
    return pd.DataFrame(events), av + cum, recompute_tok


def ttx_watch(sig, total):
    av = sig["avail_mib"].to_numpy() / total
    t = sig["t_mono"].to_numpy()
    d3 = av - np.interp(t - 3.0, t, av, left=np.nan)
    rate = np.maximum(0, -d3 / 3)
    with np.errstate(divide="ignore", invalid="ignore"):
        ttx = np.where(rate > 0, np.maximum(av - FLOOR_FRAC, 0) / rate, np.inf)
    return ttx <= T0


rows, figdata = [], []
for d in sorted(glob.glob(os.path.join("pressure_score", "results", "real", "*_r1"))):
    m, sig, L, ph = load(d)
    total = m["machine"]["total_mib"]
    floor = FLOOR_FRAC * total
    dt = float(np.median(np.diff(sig["t_mono"])))
    watch = ttx_watch(sig, total)
    seed = os.path.basename(d).split("_s")[1].split("_")[0]
    for reserve in RESERVES:
        for transient in TRANSIENTS:
            ev, sim, rec = replay(sig, L, total, reserve, transient)
            below0 = sig["avail_mib"].to_numpy() < floor + reserve
            below1 = sim < floor + reserve
            rows.append({"seed": seed, "reserve_mib": reserve, "transient_mib": transient, "turns": len(ev),
                         "turns_with_deficit": int((ev["deficit"] > 0).sum()), "released_mib": round(ev["freed"].sum()),
                         "shortfall_mib": round(ev["short"].sum()), "recompute_tokens": int(rec),
                         "kv_at_end_mib": round(L["kv_resident_mib"].iloc[-1]),
                         "s_below_reserve_measured": round(below0.sum() * dt, 1), "s_below_reserve_replayed": round(below1.sum() * dt, 1),
                         "min_avail_measured_mib": round(sig["avail_mib"].min()), "min_avail_replayed_mib": round(sim.min()),
                         "watch_share": round(float(watch.mean()), 3), "window_s": round(len(sig) * dt, 1)})
            if reserve == 1024 and transient == 512:
                ev.to_csv(os.path.join(out, f"events_seed{seed}.csv"), index=False)
                figdata.append((seed, sig, sim, ev, floor, reserve, watch))
tab = pd.DataFrame(rows)
tab.to_csv(os.path.join(out, "deficit_replay.csv"), index=False)
json.dump({"name": os.path.basename(out), "what": "offline replay of the MiB-deficit rule on the real runs",
           "floor_frac": FLOOR_FRAC, "reserves_mib": RESERVES, "transients_mib": TRANSIENTS, "t0_s": T0,
           "kv_mib_per_token": KV_TOKEN_MIB}, open(os.path.join(out, "meta.json"), "w"), indent=2)

fig, axes = plt.subplots(1, len(figdata), figsize=(18, 4.6), dpi=150, sharey=True)
for ax, (seed, sig, sim, ev, floor, reserve, watch) in zip(axes, figdata):
    t0 = sig["t_mono"].iloc[0]
    x = sig["t_mono"] - t0
    ax.fill_between(x, 0, 1, where=watch, transform=ax.get_xaxis_transform(), color="#D9822B", alpha=0.10, lw=0, step="mid")
    ax.plot(x, sig["avail_mib"] / 1024, color="#9AA3AE", lw=1.1, label="avail, measured (no release)")
    ax.plot(x, sim / 1024, color="#2B63C9", lw=1.4, label="avail, replayed with the deficit rule")
    ax.axhline((floor + reserve) / 1024, color="#B03A2E", ls="--", lw=1, label="floor + reserve")
    ax.axhline(floor / 1024, color="#555555", ls=":", lw=1, label="floor (10% of RAM)")
    rel = ev[ev["freed"] > 0]
    ax.scatter(rel["t"] - t0, np.full(len(rel), 0.15), marker="v", color="#1B2430", s=28, label="release at a turn start")
    ax.set_title(f"real run, WildChat seed {seed}: released {ev['freed'].sum():.0f} MiB in {len(rel)} of {len(ev)} turns",
                 fontsize=9, loc="left")
    ax.set_xlabel("seconds since the pressure window started")
    ax.grid(color="#E3E0D8", lw=0.6)
axes[0].set_ylabel("available memory (GiB)")
axes[0].legend(fontsize=7, loc="upper right")
fig.suptitle("Offline replay of the MiB-deficit rule (reserve 1 GiB, transient 512 MiB); "
             "orange shading: ttx watch (floor within 10 s at the last 3 s rate)", fontsize=10, x=0.01, ha="left")
fig.tight_layout()
fig.savefig(os.path.join(out, "fig_deficit_replay.png"))
pd.set_option("display.width", 250)
print(tab.to_string(index=False))
