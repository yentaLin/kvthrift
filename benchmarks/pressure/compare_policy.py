"""Paired comparison of release policies on real-workload runs.

    python -m benchmarks.pressure.compare_policy [results/runs/pressure/policy]

Reads every run_real run under the path.  Runs with the same seed, rep and setting (other app,
think time) form a group, one run per policy (none, deficit, watermark, ttx, ...).  Inside a group
each policy is compared with "none", and "ttx" also with "watermark" (the 1b question: does
starting one batch early help?).  Each run is cut at its safety stop (or at the end of the
pressure window); a comparison uses the seconds both runs lasted ("common window"), because the
run without a rule may stop earlier.

Writes results/reports/<UTC>_1a_policy_compare/ with
    runs.csv     one row per run (whole window)
    paired.csv   one row per comparison and metric: a, b, a - b (common window)
    fig_policy.png   avail, victim returns and the other app's touches over time, one column per group
    meta.json
Metrics: seconds with avail below floor + reserve and below the floor alone, lowest avail, swap
written (sampler's swap-out counter), victim returns (idle-then-return victim: p99 and slowest
touch of each return, returns with p99 > 1 ms, also after the other app opened), 1a harm onsets,
LLM turns, time to first token and time spent waiting for think time, KV released and written to
the SSD, KV read back, restore stalls; with checks.csv (batch controller): early and watermark
releases, checks with cannot_keep_up, and the release sums from the checks; with app.csv (other
app): its touch rounds with p99 > 1 ms, its worst p99, slow touches, memory held.
"""

import argparse
import glob
import hashlib
import json
import os
import time

import numpy as np
import pandas as pd

from . import dataset

HERE = os.path.dirname(os.path.abspath(__file__))
from benchmarks.paths import PROFILES, REPORTS, RUNS
COLORS = {"none": "#9AA3AE", "deficit": "#2B63C9", "watermark": "#2B63C9", "ttx": "#E07B39", "dynamic": "#E07B39"}
SHOW = ["s_below_reserve", "s_below_floor", "min_avail_mib", "swap_written_mib", "slow_returns_p99_over_1ms",
        "slow_returns_after_app", "s_below_reserve_after_app", "swap_written_after_app_mib", "return_slow_touches", "return_max_us", "harm_onsets", "app_rounds_p99_over_1ms", "app_p99_max_us",
        "llm_turns", "failed_requests", "ttft_median_s", "ttft_user_median_s", "ttft_user_p95_s", "tpot_median_ms",
        "tpot_p95_ms", "e2e_median_s", "e2e_p95_s", "turns_per_min", "output_tok_per_s", "new_prompt_tok_per_s",
        "goodput_turns_per_min", "slo_attainment", "goodput_abs_turns_per_min", "slo_abs_attainment",
        "turns_restored", "ttft_user_restored_median_s", "ttft_user_resident_median_s", "early_releases", "watermark_releases", "cannot_keep_up_checks",
        "extra_batches_asked", "extra_released_mib", "checks_with_rate", "checks_with_shortfall", "reread_within_30s_mib",
        "kv_released_mib", "ssd_written_mib", "release_s", "release_s_turn", "restore_stall_s", "recomputed_tokens",
        "max_pressure_level", "mz_events", "mz_first_event_s"]


# Serving SLOs.  Relative, as Mooncake sets them (multiples of an uncontended reference),
# with an engine-independent reference so both engines are judged by the same bar:
#   TTFT_ref = alpha * n_new + base     alpha = the model's prefill time per token (device profile),
#   n_new = this turn's prompt minus the previous turn's prompt of the same conversation (the part no
#   engine can have cached; the whole prompt on a conversation's first turn)
#   a turn is good when ttft_user <= k_ttft * TTFT_ref and TPOT <= tpot_ms
# plus the absolute SLO of the D1 vllm-metal runs (TTFT <= 2 s, TPOT <= 200 ms) for reference.
SLO = {"k_ttft": 2.0, "base_s": 0.5, "tpot_ms": 160.0, "abs_ttft_s": 2.0, "abs_tpot_ms": 200.0}
# k_ttft 2 and 160 ms: 2x the uncontended reference (59 turns of the two none runs before the app opens:
# ttft_user / TTFT_ref median 1.13, p90 1.61; TPOT median 78 ms, p95 94 ms)


def model_alpha(model: str) -> float:
    path = os.path.join(PROFILES, f"device_profile_{model.split('/')[-1]}.json")
    try:
        return float(json.load(open(path))["alpha"])
    except (OSError, KeyError, ValueError):
        return np.nan


def run_frames(d):
    meta = json.load(open(os.path.join(d, "meta.json")))
    s = meta["settings"]
    sig = pd.read_csv(os.path.join(d, "signals.csv"))
    page, total = sig["page_size"].iloc[0], sig["total_pages"].iloc[0] * sig["page_size"].iloc[0] / 2**20
    sig["avail_mib"] = (sig["free_count"] + sig["inactive_count"]) * page / 2**20
    sig["swapout_mib"] = (sig["swapouts"] - sig["swapouts"].iloc[0]) * page / 2**20
    ph = pd.read_csv(os.path.join(d, "phases.csv")).set_index("phase")["t_mono"]
    t0 = ph["pressure"]                                   # no pressure phase: the run is broken (main skips it)
    t1 = meta.get("abort_t_mono") or ph.get("recovery") or ph.get("end") or float(sig["t_mono"].iloc[-1])
    meta["t_app"] = ph.get("app")
    meta["t_recovery"], meta["t_end"] = ph.get("recovery"), ph.get("end")
    lp = os.path.join(d, "llm.csv")
    llm = pd.read_csv(lp) if os.path.getsize(lp) > 0 else pd.DataFrame(columns=["t_mono", "ttft_s"])
    rp = os.path.join(d, "returns.csv")
    ret = pd.read_csv(rp) if os.path.exists(rp) else pd.DataFrame(columns=["t_mono", "p99_us", "max_us", "duration_s"])
    try:
        rows, info = dataset.load_run(d, harm="abs", abs_us=1000.0)
        onsets = rows.loc[rows["onset"] == 1, "t"].to_numpy()
    except Exception:                                     # a broken run still reports what it can
        onsets = np.array([])
    return meta, s, sig, llm, ret, onsets, t0, t1, total


WORKLOAD_KEYS = ["model", "active", "max_conv_tokens", "think", "think_s", "think_scale", "think_min_s", "think_max_s",
                 "think_draw", "app", "app_mib", "app_rate_mibps", "app_start_s", "app_episodes", "app_close", "app_hold_s", "app_off_s",
                 "victim", "victim_mib", "victim_data", "cold_mib", "cold_every_s", "baseline_s", "window_s",
                 "recovery_s", "max_swapout_mib", "max_write_gb", "clear_cache", "return_convs", "return_tokens", "return_delay_s", "return_build_s",
                 "workload", "agents", "agent_min_steps", "agent_max_steps", "agent_max_tokens", "tool_delay_scale", "gen_cap"]
DEFAULTS = {"workload": "wildchat", "think_draw": "sequence", "app_episodes": 1, "app_close": False, "return_convs": 0, "return_build_s": 0.0, "clear_cache": True, "engine": "engine", "max_write_gb": 5.0}   # runs older than these options


def workload(s) -> tuple:
    """Everything that defines what the machine is asked to do, minus the policy: runs pair only when
    all of it matches (two models, or two victims, never land in one group)."""
    w = {k: s.get(k, DEFAULTS.get(k)) for k in WORKLOAD_KEYS}
    if w["workload"] != "swe-agent":
        for k in ("agents", "agent_min_steps", "agent_max_steps", "agent_max_tokens", "tool_delay_scale", "gen_cap"):
            w[k] = None
    if not w["return_convs"]:
        w["return_tokens"] = w["return_delay_s"] = w["return_build_s"] = None
    if (w["app_episodes"] or 1) <= 1:         # off only means something when the app opens more than once,
        w["app_off_s"] = None                 # hold only then or when the single episode closes (--app-close)
        if not w["app_close"]:
            w["app_hold_s"] = None
    return tuple(w.items())


def policy_label(s) -> str:
    """The policy plus whatever of its own parameters differs from the default, e.g.
    dynamic[tiers,weights,protect 5 s,T 0.25/token]; vllm-metal[kv 16384 tok]."""
    p = s.get("policy", "none")
    extra = []
    if p in ("none", "mzcache", "vllm-metal"):      # our controller's own options do not apply to these
        s = {k: v for k, v in s.items() if k not in ("tiers", "allow_weights", "protect_s", "transient_per_token_mib",
                                                     "victim_order", "admission")}
    if s.get("tiers"):
        extra.append("tiers")
    if s.get("allow_weights"):
        extra.append("weights")
    if s.get("protect_s"):
        extra.append(f"protect {s['protect_s']:g} s")
    if s.get("victim_order", "lru") != "lru":
        extra.append(f"order {s['victim_order']}")
    if s.get("admission", "always") != "always":
        extra.append(f"admission {s['admission']}")
    if s.get("transient_per_token_mib"):
        extra.append(f"T {s['transient_per_token_mib']:g}/token")
    if s.get("release_to_volatile"):
        extra.append("volatile")
    if s.get("avail_signal", "free_inactive") != "free_inactive":
        extra.append(f"signal {s['avail_signal']}")
    if s.get("return_history"):
        extra.append("history")
    if s.get("fixed_kv_mib"):
        extra.append(f"fixed KV {s['fixed_kv_mib']:g} MiB")
    if s.get("write_budget_gb"):
        extra.append(f"write budget {s['write_budget_gb']:g} GB")
    if s.get("compression", "none") != "none":
        extra.append(f"compression {s['compression']}")
    for k, d in (("reserve_mib", 1024.0), ("floor_frac", 0.10), ("transient_mib", 512.0), ("batch_mib", 192.0)):
        if p not in ("none", "vllm-metal", "mzcache") and k in s and s[k] != d:
            extra.append(f"{k} {s[k]:g}")
    if p == "vllm-metal" and s.get("vllm_kv_tokens") is not None:
        extra.append(f"kv {s['vllm_kv_tokens']} tok" if s["vllm_kv_tokens"] else "kv default")
    return p + (f"[{','.join(extra)}]" if extra else "")


def setting(s):
    app = s.get("app", "none")
    tag = "app " + (f"{app} {s.get('app_mib')} MiB" + (f" at {s.get('app_rate_mibps'):g} MiB/s" if app == "ramp" else "")
                    if app != "none" else "none")
    tag = s.get("model", "").split("/")[-1].replace("-Instruct-4bit", "") + ", " + tag
    # only the non-default draw is named: the setting text must read the same for the same workload
    tag += f", think {s.get('think', 'none')}" + (" (per-turn draw)" if s.get("think_draw") == "per-turn" else "")
    if s.get("app_episodes", 1) > 1:
        tag += f", {s['app_episodes']} episodes"
    elif s.get("app_close"):
        tag += f", closes after {s.get('app_hold_s'):g} s"
    if s.get("return_convs"):
        tag += f", {s['return_convs']} returns of {s.get('return_tokens')} tok"
    if s.get("active", 4) != 6:
        tag += f", active {s.get('active', 4)}"
    return tag


def metrics(d, upto_s=None):
    meta, s, sig, llm, ret, onsets, t0, t1, total = run_frames(d)
    end = t1 if upto_s is None else min(t1, t0 + upto_s)
    floor = s.get("floor_frac", 0.10) * total
    reserve = s.get("reserve_mib", 1024.0)
    w = sig[(sig["t_mono"] >= t0) & (sig["t_mono"] <= end)]
    dt = float(np.median(np.diff(sig["t_mono"])))
    r = ret[(ret["t_mono"] >= t0) & (ret["t_mono"] <= end)]
    if len(llm) and "conv" in llm and "prompt_tokens" in llm:
        llm = llm.sort_values("t_mono")
        llm["n_new_est"] = (llm["prompt_tokens"] - llm.groupby("conv")["prompt_tokens"].shift(1)).fillna(llm["prompt_tokens"])
    l_all = llm[(llm["t_mono"] >= t0) & (llm["t_mono"] <= end)]
    failed = (l_all["error"].fillna("").astype(str) != "") if "error" in l_all else pd.Series(False, index=l_all.index)
    l = l_all[~failed]                         # a failed request (vllm client error) is not a completed turn
    if "role" in l:                            # directed returns are reported by timeline.py
        l = l[l["role"].fillna("chat") == "chat"]
    get = lambda c: l[c].sum() if c in l else np.nan
    # Latency with the same boundaries for both engines: from the turn's start in the replay loop
    # (t_start: before any pre-turn release by our controller, or before the HTTP request) to its end
    # (t_mono: after the last token).  user TTFT = that, minus the decode part after the first token.
    if len(l):
        e2e = l["t_mono"] - l["t_start"]
        decode = l["total_s"] - l["ttft_s"]
        ttft_user = e2e - decode
        n1 = (l["new_tokens"] - 1).clip(lower=1)
        tpot = l["tpot_s"] if "tpot_s" in l else decode / n1   # first to last token, both engines
    else:
        e2e = ttft_user = tpot = pd.Series(dtype=float)
    out = {
        "run": os.path.basename(d), "policy": policy_label(s), "seed": s.get("seed"), "rep": s.get("rep"),
        "setting": setting(s), "workload": hashlib.sha1(repr(workload(s)).encode()).hexdigest()[:12], "valid": bool(meta.get("valid", True)), "victim": s.get("victim", "active"), "safety_stop": meta.get("abort_reason") or "",
        "engine_exit": meta.get("engine_exit") or "",   # e.g. the --max-write-gb cap stops the engine
        "window_s": round(end - t0, 1),
        "s_below_reserve": round(float((w["avail_mib"] < floor + reserve).sum() * dt), 1),
        "s_below_floor": round(float((w["avail_mib"] < floor).sum() * dt), 1),
        "min_avail_mib": round(float(w["avail_mib"].min()), 0),
        "swap_written_mib": round(float(w["swapout_mib"].max() - sig.loc[sig["t_mono"] <= t0, "swapout_mib"].max()), 0),
        "returns": len(r), "return_p99_median_us": round(float(r["p99_us"].median()), 1) if len(r) else np.nan,
        "return_max_us": round(float(r["max_us"].max()), 1) if len(r) else np.nan,
        "slow_returns_p99_over_1ms": int((r["p99_us"] > 1000).sum()),
        "return_slow_touches": int(r["n_slow"].sum()) if "n_slow" in r else 0,
        "harm_onsets": int(((onsets >= t0) & (onsets <= end)).sum()),
        "llm_turns": len(l), "failed_requests": int(failed.sum()),
        # ttft_s as each engine logs it (ours: inside the engine; vllm: at the client) - not comparable across engines
        "ttft_median_s": round(float(l["ttft_s"].median()), 2) if len(l) else np.nan,
        "ttft_p95_s": round(float(l["ttft_s"].quantile(0.95)), 2) if len(l) else np.nan,
        # comparable across engines (see above)
        "ttft_user_median_s": round(float(ttft_user.median()), 2) if len(l) else np.nan,
        "ttft_user_p95_s": round(float(ttft_user.quantile(0.95)), 2) if len(l) else np.nan,
        "tpot_median_ms": round(float(tpot.median() * 1e3), 1) if len(l) else np.nan,
        "tpot_p95_ms": round(float(tpot.quantile(0.95) * 1e3), 1) if len(l) else np.nan,
        "e2e_median_s": round(float(e2e.median()), 2) if len(l) else np.nan,
        "e2e_p95_s": round(float(e2e.quantile(0.95)), 2) if len(l) else np.nan,
        "prompt_tokens_served": int(l["prompt_tokens"].sum()) if len(l) else 0,
        **serving(l, ttft_user, tpot, e2e, end - t0, s),
        "llm_wait_s": round(float(l["wait_s"].sum()), 1) if "wait_s" in l else 0.0,
        "max_pressure_level": int(w["level"].max()) if len(w) else 0,
        "kv_released_mib": round(float(get("freed_mib")), 0), "ssd_written_mib": round(float(get("written_mib")), 0),
        "release_s": round(float(get("release_s")), 2), "kv_read_back_mib": round(float(get("restore_read_mib")), 0),
        "restore_stall_s": round(float(get("stall_s")), 2), "recomputed_tokens": int(get("recomputed_tokens")) if np.isfinite(get("recomputed_tokens")) else 0,
        "turns_with_deficit": int((l["deficit_mib"] > 0).sum()) if "deficit_mib" in l else 0,
    }
    cp = os.path.join(d, "checks.csv")
    if os.path.exists(cp):                    # batch controller: releases also happen at idle checks
        ck = pd.read_csv(cp)
        ck = ck[(ck["t_mono"] >= t0) & (ck["t_mono"] <= end)]
        out.update(checks=len(ck), idle_checks=int((ck["kind"] == "idle").sum()),
                   early_releases=int((ck["reason"] == "early").sum()),
                   watermark_releases=int((ck["reason"] == "below").sum()),
                   cannot_keep_up_checks=int(ck["cannot_keep_up"].astype(str).eq("True").sum()),
                   kv_released_mib=round(float(ck["freed_mib"].sum()), 0),
                   ssd_written_mib=round(float(ck["written_mib"].sum()), 0),
                   release_s=round(float(ck["release_s"].sum()), 2),
                   # synchronous release time is not inside ttft_s: at turn checks (watermark: before the turn,
                   # mzcache: after it) it delays the LLM, at idle checks it does not
                   release_s_turn=round(float(ck.loc[ck["kind"].isin(["turn", "turn_end"]), "release_s"].sum()), 2),
                   release_s_idle=round(float(ck.loc[ck["kind"].isin(["idle", "hold"]), "release_s"].sum()), 2))
        if "mz_event" in ck:
            ev = ck[pd.to_numeric(ck["mz_event"], errors="coerce").fillna(0) > 0]
            out.update(mz_events=len(ev), mz_levels=",".join(str(int(x)) for x in ev["pressure_level"]),
                       mz_first_event_s=round(float(ev["t_mono"].iloc[0] - t0), 1) if len(ev) else np.nan,
                       mz_last_event_s=round(float(ev["t_mono"].iloc[-1] - t0), 1) if len(ev) else np.nan)
    ap_ = os.path.join(d, "app.csv")
    if os.path.exists(ap_) and os.path.getsize(ap_) > 0:      # an app opened just before a stop wrote nothing
        app = pd.read_csv(ap_)
        app = app[(app["t_mono"] >= t0) & (app["t_mono"] <= end)]
        out.update(app_rounds=len(app), app_p99_max_us=round(float(app["p99_us"].max()), 1) if len(app) else np.nan,
                   app_rounds_p99_over_1ms=int((app["p99_us"] > 1000).sum()),
                   app_slow_touches=int(app["n_slow"].sum()),
                   app_held_mib=int(app["held_mib"].max()) if len(app) else 0)
    if upto_s is None and meta.get("t_recovery") is not None and meta.get("t_end") is not None:
        # after the engine has exited: does the victim still pay for pages it lost during the window?
        rr = ret[(ret["t_mono"] >= meta["t_recovery"]) & (ret["t_mono"] <= meta["t_end"])]
        out.update(recovery_returns=len(rr), recovery_returns_p99_over_1ms=int((rr["p99_us"] > 1000).sum()),
                   recovery_return_slow_touches=int(rr["n_slow"].sum()) if "n_slow" in rr else 0)
    if "since_release_s" in l:            # KV read back soon after we released it: the thrash the protection targets
        soon = l["since_release_s"].notna() & (l["since_release_s"] <= 30)
        out.update(reread_within_30s_mib=round(float(l.loc[soon, "restore_read_mib"].sum()), 0),
                   turns_reread_within_30s=int((soon & (l["restore_read_mib"] > 0)).sum()))
    if os.path.exists(cp):
        out.update(extra_batches_asked=int(ck["extra_batches"].sum()) if "extra_batches" in ck else 0,
                   extra_released_mib=round(float(ck["extra_released_mib"].sum()), 0) if "extra_released_mib" in ck else 0.0,
                   checks_with_shortfall=int((ck["shortfall_mib"] > 0).sum()) if "shortfall_mib" in ck else 0,
                   checks_with_rate=int((ck["r_mibps"] > 0).sum()))
    if meta.get("t_app") is not None:
        ta = meta["t_app"]
        out.update(swap_written_after_app_mib=round(float(w.loc[w["t_mono"] >= ta, "swapout_mib"].max()
                                                           - w.loc[w["t_mono"] >= ta, "swapout_mib"].min()), 0)
                   if (w["t_mono"] >= ta).any() else 0.0,
                   slow_returns_after_app=int((r.loc[r["t_mono"] >= ta, "p99_us"] > 1000).sum()),
                   s_below_reserve_after_app=round(float((w.loc[w["t_mono"] >= ta, "avail_mib"] < floor + reserve).sum() * dt), 1))
    return out


def serving(l, ttft_user, tpot, e2e, window_s: float, s: dict) -> dict:
    """Throughput, goodput (SLO above) and the time to first token of turns whose KV had to come back."""
    if not len(l) or window_s <= 0:
        return {}
    minutes = window_s / 60.0
    ref = model_alpha(s.get("model", "")) * l["n_new_est"] + SLO["base_s"] if "n_new_est" in l else pd.Series(np.nan, index=l.index)
    good = (ttft_user <= SLO["k_ttft"] * ref) & (tpot * 1e3 <= SLO["tpot_ms"])
    good_abs = (ttft_user <= SLO["abs_ttft_s"]) & (tpot * 1e3 <= SLO["abs_tpot_ms"])
    out = {"turns_per_min": round(len(l) / minutes, 2),
           "output_tok_per_s": round(float(l["new_tokens"].sum()) / window_s, 2),
           "new_prompt_tok_per_s": round(float(l["n_new_est"].sum()) / window_s, 1) if "n_new_est" in l else np.nan,
           "goodput_turns_per_min": round(float(good.sum()) / minutes, 2) if ref.notna().any() else np.nan,
           "slo_attainment": round(float(good.mean()), 3) if ref.notna().any() else np.nan,
           "goodput_abs_turns_per_min": round(float(good_abs.sum()) / minutes, 2),
           "slo_abs_attainment": round(float(good_abs.mean()), 3)}
    if "restore_read_mib" in l:              # our engine: did this turn read released KV back from the SSD?
        back = l["restore_read_mib"].fillna(0) > 0
        out.update(turns_restored=int(back.sum()),
                   ttft_user_restored_median_s=round(float(ttft_user[back].median()), 2) if back.any() else np.nan,
                   ttft_user_resident_median_s=round(float(ttft_user[~back].median()), 2) if (~back).any() else np.nan)
    return out


def episodes(d):
    """One row per episode of a repeated app (app_events.csv): from its start until the next start
    (or the end of the window), the same measures as the whole-run metrics."""
    ep = os.path.join(d, "app_events.csv")
    if not os.path.exists(ep) or os.path.getsize(ep) == 0:
        return []
    meta, s, sig, llm, ret, onsets, t0, t1, total = run_frames(d)
    ev = pd.read_csv(ep)
    starts = ev[ev["event"] == "start"].sort_values("t_mono")
    if len(starts) < 2:
        return []
    floor = s.get("floor_frac", 0.10) * total
    reserve = s.get("reserve_mib", 1024.0)
    dt = float(np.median(np.diff(sig["t_mono"])))
    ck = pd.read_csv(os.path.join(d, "checks.csv")) if os.path.exists(os.path.join(d, "checks.csv")) else None
    ap_ = os.path.join(d, "app.csv")
    app = pd.read_csv(ap_) if os.path.exists(ap_) and os.path.getsize(ap_) > 0 else None
    # every episode lasts grow + hold + off; the last one has no next start to end it, so it gets that
    # length too, and an episode the run did not live through (safety stop, engine exit) is incomplete
    grow = s.get("app_mib", 0) / s["app_rate_mibps"] if s.get("app") == "ramp" and s.get("app_rate_mibps") else 0.0
    length = grow + s.get("app_hold_s", 0.0) + s.get("app_off_s", 0.0)
    rows = []
    st = list(starts["t_mono"])
    for k, a in enumerate(st):
        if a >= t1:
            break
        end = st[k + 1] if k + 1 < len(st) else a + length
        b = min(end, t1)
        # complete = the run lived through the episode AND the app really did it: it filled up
        # ("full") and closed again ("free") before the run ended
        e = ev[ev["episode"] == k].set_index("event")["t_mono"]
        t_full, t_free = e.get("full"), e.get("free")
        complete = bool(t1 >= end - 1.0 and t_full is not None and t_free is not None and t_free <= t1)
        t_close = min(t_free, b) if t_free is not None else b       # the app is open from a to t_close
        w = sig[(sig["t_mono"] >= a) & (sig["t_mono"] < b)]
        r = ret[(ret["t_mono"] >= a) & (ret["t_mono"] < b)]
        row = {"run": os.path.basename(d), "policy": s.get("policy", "none"), "seed": s.get("seed"), "rep": s.get("rep"),
               "setting": setting(s), "episode": k, "complete": complete,
               "app_filled": t_full is not None, "app_closed": t_free is not None,
               "open_s": round(t_close - a, 1),
               "valid": bool(meta.get("valid", True)),
               "s_below_reserve": round(float((w["avail_mib"] < floor + reserve).sum() * dt), 2),
               "min_avail_mib": round(float(w["avail_mib"].min()), 0) if len(w) else np.nan,
               "swap_written_mib": round(float(w["swapout_mib"].max() - w["swapout_mib"].min()), 0) if len(w) else np.nan,
               "return_slow_touches": int(r["n_slow"].sum()) if "n_slow" in r else 0}
        if ck is not None:
            c = ck[(ck["t_mono"] >= a) & (ck["t_mono"] < b)]
            row.update(extra_batches_asked=int(c["extra_batches"].sum()) if "extra_batches" in c else 0,
                       extra_released_mib=round(float(c["extra_released_mib"].sum()), 0) if "extra_released_mib" in c else 0.0,
                       checks=len(c),
                       # the mechanism threshold counts only checks while the app is open (start to free)
                       checks_open=int((c["t_mono"] < t_close).sum()),
                       checks_open_with_rate=int(((c["t_mono"] < t_close) & (c["r_mibps"] > 0)).sum()),
                       kv_released_mib=round(float(c["freed_mib"].sum()), 0),
                       ssd_written_mib=round(float(c["written_mib"].sum()), 0))
        if app is not None:
            x = app[(app["t_mono"] >= a) & (app["t_mono"] < b)]
            row.update(app_p99_max_us=round(float(x["p99_us"].max()), 1) if len(x) else np.nan,
                       app_slow_touches=int(x["n_slow"].sum()))
        rows.append(row)
    return rows


def figure(out, groups):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if not groups:
        return
    n = len(groups)
    fig, axes = plt.subplots(3, n, figsize=(6 * n, 8.5), dpi=150, squeeze=False,
                             gridspec_kw={"height_ratios": [1.3, 1, 1]})
    for j, (key, runs) in enumerate(groups):
        a0, a1, a2 = axes[:, j]
        for pol, d in sorted(runs.items()):
            meta, s, sig, llm, ret, onsets, t0, t1, total = run_frames(d)
            c = COLORS.get(pol, "#5B8C5A")
            w = sig[(sig["t_mono"] >= t0) & (sig["t_mono"] <= t1)]
            a0.plot(w["t_mono"] - t0, w["avail_mib"] / 1024, color=c, lw=1.0, label=f"policy {pol}")
            r = ret[(ret["t_mono"] >= t0) & (ret["t_mono"] <= t1)]
            a1.semilogy(r["t_mono"] - t0, r["p99_us"] / 1000, "o-", color=c, ms=3, lw=0.8, label=f"policy {pol}")
            ap_ = os.path.join(d, "app.csv")
            if os.path.exists(ap_) and os.path.getsize(ap_) > 0:      # an app opened just before a stop wrote nothing
                app = pd.read_csv(ap_)
                app = app[app["t_mono"] <= t1]
                a2.semilogy(app["t_mono"] - t0, app["p99_us"] / 1000, "-", color=c, lw=0.8, label=f"policy {pol}")
            if meta.get("t_app") is not None:
                for ax in (a0, a1, a2):
                    ax.axvline(meta["t_app"] - t0, color="#6B6B6B", ls=":", lw=1)
            floor = s.get("floor_frac", 0.10) * total
            a0.axhline((floor + s.get("reserve_mib", 1024)) / 1024, color="#B03A2E", ls="--", lw=1)
        for ax in (a1, a2):
            ax.axhline(1.0, color="#B03A2E", ls="--", lw=1)
        seed, rep, sett = key
        a0.set_title(f"WildChat seed {seed}, rep {rep}; {sett}", fontsize=9, loc="left")
        a0.set_ylabel("available memory (GiB)")
        a1.set_ylabel("victim return p99 (ms)")
        a2.set_ylabel("other app touch p99 (ms)")
        a2.set_xlabel("seconds since the pressure window started")
        for ax in (a0, a1, a2):
            ax.grid(color="#E3E0D8", lw=0.6)
            if ax.get_legend_handles_labels()[0]:
                ax.legend(fontsize=7)
    fig.suptitle("Release policies, paired runs (dashed: floor + reserve above, 1 ms harm line below; "
                 "dotted: the other app opens)", fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_policy.png"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="*", default=[os.path.join(RUNS, "pressure", "policy")])
    ap.add_argument("--out-root", default=str(REPORTS))
    ap.add_argument("--slo-k-ttft", type=float, default=SLO["k_ttft"])
    ap.add_argument("--slo-base-s", type=float, default=SLO["base_s"])
    ap.add_argument("--slo-tpot-ms", type=float, default=SLO["tpot_ms"])
    a = ap.parse_args()
    SLO.update(k_ttft=a.slo_k_ttft, base_s=a.slo_base_s, tpot_ms=a.slo_tpot_ms)
    dirs = sorted({os.path.dirname(m) for p in a.paths for m in glob.glob(os.path.join(p, "**", "llm.csv"), recursive=True)})
    if not dirs:
        raise SystemExit("no real-workload runs found")
    good, broken = [], []
    for d in dirs:                            # one broken run (no pressure phase, empty files) must not sink the report
        try:
            good.append((d, metrics(d)))
        except Exception as e:
            broken.append((os.path.basename(d), f"{type(e).__name__}: {e}"))
    if broken:
        print("skipped (cannot read):")
        for name, why in broken:
            print(f"  {name}: {why}")
    if not good:
        raise SystemExit("no readable real-workload runs")
    dirs = [d for d, _ in good]
    whole = pd.DataFrame([m for _, m in good])
    groups, skipped, duplicates, names = {}, [], [], {}
    for d, row in zip(dirs, whole.itertuples()):
        if not row.valid:                     # e.g. swap in use at the start: reported in runs.csv, never paired
            skipped.append(os.path.basename(d))
            continue
        key = (row.seed, row.rep, row.workload)   # pairing is decided by the workload, never by the display text
        g = groups.setdefault(key, {})
        names.setdefault(row.workload, row.setting)
        if row.policy in g:                   # same policy twice in one group: keep the first, report the rest
            duplicates.append(os.path.basename(d))
            continue
        g[row.policy] = d
    # two workloads whose text reads the same must stay two groups: the hash tells them apart
    clash = {n for n in names.values() if sum(v == n for v in names.values()) > 1}
    groups = {(seed, rep, names[w] + (f" [{w}]" if names[w] in clash else "")): v for (seed, rep, w), v in groups.items()}
    groups = sorted(groups.items())
    paired = []
    for (seed, rep, sett), runs in groups:
        comps = [(p, "none") for p in sorted(runs) if p != "none" and "none" in runs]
        # every other policy also against the watermark rule: ttx and dynamic (does the trend help?),
        # mzcache
        comps += [(p, "watermark") for p in sorted(runs) if p not in ("none", "watermark") and "watermark" in runs]
        for pa, pb in comps:
            common = min(metrics(runs[p])["window_s"] for p in (pa, pb))
            ma, mb = metrics(runs[pa], upto_s=common), metrics(runs[pb], upto_s=common)
            for k, vb in mb.items():
                va = ma.get(k)
                num = lambda v: isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool)
                if num(vb) and num(va) and k not in ("seed", "rep"):
                    paired.append({"seed": seed, "rep": rep, "setting": sett, "a": pa, "b": pb, "common_window_s": common,
                                   "metric": k, "a_value": va, "b_value": vb, "a_minus_b": va - vb})
    out = os.path.join(a.out_root, time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + "_1a_policy_compare")
    os.makedirs(out)
    whole.to_csv(os.path.join(out, "runs.csv"), index=False)
    pd.DataFrame(paired).to_csv(os.path.join(out, "paired.csv"), index=False)
    if skipped:
        print("not paired (valid: false):", ", ".join(skipped))
    if duplicates:
        print("not paired (same policy, seed and workload as an earlier run):", ", ".join(duplicates))
    json.dump({"experiment": "1a_policy_compare", "paths": a.paths, "runs": [os.path.basename(d) for d in dirs],
               "not_paired_invalid": skipped, "not_paired_duplicate": duplicates, "slo": SLO, "skipped_unreadable": [list(b) for b in broken],
               "groups": [[str(x) for x in k] + [sorted(v)] for k, v in groups]},
              open(os.path.join(out, "meta.json"), "w"), indent=2)
    figure(out, groups)
    ep_rows = []
    for d in dirs:
        if os.path.basename(d) in skipped:
            continue
        try:
            ep_rows += episodes(d)
        except Exception as e:
            print(f"episodes skipped for {os.path.basename(d)}: {type(e).__name__}: {e}")
    eps = pd.DataFrame(ep_rows)
    if len(eps):
        eps.to_csv(os.path.join(out, "episodes.csv"), index=False)
        # per-episode pairs: same seed, rep, setting and episode number, dynamic or ttx against watermark
        ep_pairs = []
        for (seed, rep, sett), runs in groups:
            for pa in ("dynamic", "ttx"):
                if pa in runs and "watermark" in runs:
                    A = eps[eps["run"] == os.path.basename(runs[pa])].set_index("episode")
                    B = eps[eps["run"] == os.path.basename(runs["watermark"])].set_index("episode")
                    for k in sorted(set(A.index) & set(B.index)):
                        if not (A.at[k, "complete"] and B.at[k, "complete"]):
                            continue
                        for m in ("s_below_reserve", "swap_written_mib", "return_slow_touches", "app_slow_touches",
                                  "extra_released_mib", "kv_released_mib", "ssd_written_mib"):
                            if m in A and m in B:
                                ep_pairs.append({"seed": seed, "rep": rep, "setting": sett, "a": pa, "b": "watermark",
                                                 "episode": k, "metric": m, "a_value": A.at[k, m], "b_value": B.at[k, m],
                                                 "a_minus_b": A.at[k, m] - B.at[k, m]})
        if ep_pairs:
            ep = pd.DataFrame(ep_pairs)
            ep.to_csv(os.path.join(out, "episode_pairs.csv"), index=False)
            summ = ep.groupby(["setting", "a", "b", "metric"])["a_minus_b"].agg(
                episodes="size", mean="mean", median="median", a_lower=lambda x: int((x < 0).sum()),
                a_higher=lambda x: int((x > 0).sum())).reset_index()
            summ.to_csv(os.path.join(out, "episode_summary.csv"), index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 60):
        print(whole.drop(columns=["run"]).to_string(index=False))
        if paired:
            p = pd.DataFrame(paired)
            print(p[p["metric"].isin(SHOW)].drop(columns=["common_window_s"]).to_string(index=False))
        if os.path.exists(os.path.join(out, "episode_summary.csv")):
            print(pd.read_csv(os.path.join(out, "episode_summary.csv")).to_string(index=False))
    print(f"written: {out}")


if __name__ == "__main__":
    main()
