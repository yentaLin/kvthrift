"""Mechanism test: does the dynamic reserve keep avail above the line better than the watermark rule,
in ONE short run?  (real.md 7.11; a direction check before any formal round)

    python -m pressure_score.mech_test                     8B, about 6 minutes: you launch it

No WildChat replay and no think time: those add noise but are not what the question is about.
    1. load the model; prefill --contexts conversations of random tokens up to --kv-mib of KV (not timed)
    2. the other app (app_load.py) opens --episodes times: ramp to --app-mib at --app-rate-mibps,
       hold --hold-s, close, stay closed --off-s
    3. the engine stays idle and the batch controller checks every --check-s (llm_load.BatchController,
       the same code as the real runs).  The rule switches per episode in ABBA order:
       watermark, dynamic, dynamic, watermark (repeated for more episodes)
    4. while the app is closed (--restore-delay-s after it freed its memory), every conversation is
       used once (1 token), which brings released KV back from the SSD: each episode starts with the
       same KV in memory

Per episode (episodes.csv): seconds below F + R while the app is open and in the 3 s after it
closes (the restore, which comes later, is not part of the episode), lowest avail, swap written, checks with a measured rate, KV released and the part the trend
added (extra_released_mib), SSD written, restore time.  summary.csv: dynamic minus watermark per
ABBA block.  Safety: stops when more than --max-swapout-mib was swapped out since the start, at
critical pressure, or when the sampler is silent for 2 s.  --max-write-gb caps SSD writes; the KV
store is in the run folder and deleted at the end.

Output: results/<UTC>_1b_mech_<model>/ (meta.json, signals.csv, checks.csv, app.csv,
app_events.csv, restores.csv, episodes.csv, summary.csv).
"""

import argparse
import csv
import json
import os
import random
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PROTOTYPE = os.path.dirname(HERE)
MiB = 2**20
ABBA = ("watermark", "dynamic", "dynamic", "watermark")


def episode_of(path: str) -> tuple:
    """(episode index, app open?, time of the last event) from app_load's events file;
    (-1, False, None) before the app starts."""
    try:
        with open(path) as f:
            rows = list(csv.DictReader(f))
    except FileNotFoundError:
        return -1, False, None
    if not rows:
        return -1, False, None
    last = rows[-1]
    return int(last["episode"]), last["event"] in ("start", "full"), float(last["t_mono"])


def analyse(run: str, s: dict) -> tuple:
    import numpy as np
    import pandas as pd
    sig = pd.read_csv(os.path.join(run, "signals.csv"))
    page = sig["page_size"].iloc[0]
    total = sig["total_pages"].iloc[0] * page / MiB
    sig["A"] = (sig["free_count"] + sig["inactive_count"]) * page / MiB
    sig["so"] = (sig["swapouts"] - sig["swapouts"].iloc[0]) * page / MiB
    line = s["floor_frac"] * total + s["reserve_mib"]
    dt = float(np.median(np.diff(sig["t_mono"])))
    ev = pd.read_csv(os.path.join(run, "app_events.csv"))
    ck = pd.read_csv(os.path.join(run, "checks.csv"))
    meta = json.load(open(os.path.join(run, "meta.json")))
    t_stop = meta.get("abort_t_mono") or meta.get("t_end")
    rows = []
    for k, g in ev.groupby("episode"):
        e = g.set_index("event")["t_mono"]
        a, full, free = e.get("start"), e.get("full"), e.get("free")
        if a is None:
            continue
        b = (free if free is not None else t_stop) + 3.0           # the app's open time plus 3 s (the restore comes later)
        complete = full is not None and free is not None and t_stop is not None and t_stop >= b
        w = sig[(sig["t_mono"] >= a) & (sig["t_mono"] < b)]
        c = ck[(ck["t_mono"] >= a) & (ck["t_mono"] < b)]
        rows.append({"episode": int(k), "mode": ABBA[int(k) % 4], "complete": bool(complete),
                     "s_below_line": round(float((w["A"] < line).sum() * dt), 2),
                     "min_avail_mib": round(float(w["A"].min()), 0) if len(w) else np.nan,
                     "swap_written_mib": round(float(w["so"].max() - w["so"].min()), 0) if len(w) else np.nan,
                     "checks": len(c), "checks_with_rate": int((c["r_mibps"] > 0).sum()),
                     "kv_released_mib": round(float(c["freed_mib"].sum()), 0),
                     "extra_asked_batches": int(c["extra_batches"].sum()),
                     "extra_released_mib": round(float(c["extra_released_mib"].sum()), 0),
                     "ssd_written_mib": round(float(c["written_mib"].sum()), 0),
                     "first_release_after_s": round(float(c.loc[c["freed_mib"] > 0, "t_mono"].min() - a), 2)
                     if (c["freed_mib"] > 0).any() else np.nan,
                     "first_below_after_s": round(float(w.loc[w["A"] < line, "t_mono"].min() - a), 2)
                     if (w["A"] < line).any() else np.nan})
    ep = pd.DataFrame(rows)
    ep.to_csv(os.path.join(run, "episodes.csv"), index=False)
    summ = []
    for blk in range(len(ep) // 4):
        x = ep[(ep["episode"] >= 4 * blk) & (ep["episode"] < 4 * blk + 4) & ep["complete"]]
        if len(x) < 4:
            continue
        dyn, wm = x[x["mode"] == "dynamic"], x[x["mode"] == "watermark"]
        for m in ("s_below_line", "min_avail_mib", "swap_written_mib", "kv_released_mib", "extra_released_mib",
                  "ssd_written_mib"):
            summ.append({"block": blk, "metric": m, "dynamic_mean": dyn[m].mean(), "watermark_mean": wm[m].mean(),
                         "dynamic_minus_watermark": dyn[m].mean() - wm[m].mean()})
    sm = pd.DataFrame(summ)
    sm.to_csv(os.path.join(run, "summary.csv"), index=False)
    return ep, sm


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="mlx-community/Llama-3.1-8B-Instruct-4bit")
    ap.add_argument("--contexts", type=int, default=6)
    ap.add_argument("--kv-mib", type=float, default=1536.0, help="KV to build before the app opens")
    ap.add_argument("--app-mib", type=int, default=2560,
                    help="more than the room above the line after the KV is built (~1.8 GiB on 8B), less than room + KV")
    ap.add_argument("--app-rate-mibps", type=float, default=100.0)
    ap.add_argument("--episodes", type=int, default=4)
    ap.add_argument("--hold-s", type=float, default=15.0)
    ap.add_argument("--off-s", type=float, default=25.0)
    ap.add_argument("--restore-delay-s", type=float, default=5.0,
                    help="seconds after the app closes before the conversations come back (its memory must be free first)")
    ap.add_argument("--settle-s", type=float, default=20.0, help="idle checks before the app first opens")
    ap.add_argument("--check-s", type=float, default=1.0)
    ap.add_argument("--batch-mib", type=float, default=192.0)
    ap.add_argument("--reclaim-mibps", type=float, default=600.0)
    ap.add_argument("--r-floor-mibps", type=float, default=50.0)
    ap.add_argument("--reserve-mib", type=float, default=1024.0)
    ap.add_argument("--transient-mib", type=float, default=512.0)
    ap.add_argument("--floor-frac", type=float, default=0.10)
    ap.add_argument("--max-swapout-mib", type=float, default=1024.0)
    ap.add_argument("--max-write-gb", type=float, default=5.0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out-root", default=os.path.join(HERE, "results"))
    ap.add_argument("--allow-battery", action="store_true")
    a = ap.parse_args()

    from mzmac import osmem
    from .llm_load import BatchController
    from .run_control import SamplerTail, git, machine_state, on_ac, stop_child, wait_ready
    if not a.allow_battery and not on_ac():
        raise SystemExit("not on AC power (use --allow-battery for a smoke test)")
    tag = a.model.split("/")[-1].replace("-Instruct-4bit", "")
    run = os.path.join(a.out_root, time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + f"_1b_mech_{tag}")
    os.makedirs(run)
    store = os.path.join(run, "kv_store")
    meta = {"experiment": "1b_mech", "settings": vars(a), "abba": ABBA, "commit": git("rev-parse", "HEAD"),
            "dirty": bool(git("status", "--porcelain")), "start_state": machine_state(),
            "machine": {"total_mib": osmem.total_memory() / MiB, "page_size": osmem.PAGE}}
    meta["valid"] = meta["start_state"]["swap_used_mib"] <= 1024
    print(f"run: {run}", flush=True)
    if not meta["valid"]:
        print(f"warning: swap in use at start {meta['start_state']['swap_used_mib']:.0f} MiB > 1 GiB (valid: false)")
    env = {**os.environ, "PYTHONPATH": PROTOTYPE}
    sig_path = os.path.join(run, "signals.csv")
    sampler = subprocess.Popen([sys.executable, "-m", "pressure_score.sampler", "--out", sig_path],
                               cwd=PROTOTYPE, env=env, stdout=subprocess.PIPE, text=True)
    app = None
    restores = []
    try:
        wait_ready(sampler, "sampler")
        from mzmac.engine import MzEngine
        from mzmac.profile import load_profile
        prof = load_profile(os.path.join(PROTOTYPE, "results", f"device_profile_{a.model.split('/')[-1]}.json"))
        eng = MzEngine(a.model, store_dir=store, profile=prof, auto_profile=prof is None)
        eng.kv.write_limit_bytes = int(a.max_write_gb * 1e9)
        rng = random.Random(a.seed)
        per_ctx = int(a.kv_mib * MiB / eng.kv.token_bytes / a.contexts)
        t = time.monotonic()
        for i in range(a.contexts):
            eng.generate_from_prompt(f"c{i}", [rng.randrange(1000, 30000) for _ in range(per_ctx)], max_tokens=1)
            eng.core.clear_cache()
        meta.update(prefill_s=time.monotonic() - t, kv_mib=eng.kv.resident_bytes() / MiB, after_load_state=machine_state())
        print(f"  KV built: {meta['kv_mib']:.0f} MiB in {meta['prefill_s']:.0f} s", flush=True)

        ctrl = BatchController(eng, sig_path, "watermark", os.path.join(run, "checks.csv"), protect_s=0.0,
                               floor_frac=a.floor_frac, reserve_mib=a.reserve_mib, transient_mib=a.transient_mib,
                               batch_mib=a.batch_mib, reclaim_mibps=a.reclaim_mibps, r_floor_mibps=a.r_floor_mibps)
        tail = SamplerTail(sig_path)
        tail.poll()
        events = os.path.join(run, "app_events.csv")
        t_app = time.monotonic() + a.settle_s
        grow = a.app_mib / a.app_rate_mibps
        t_end = t_app + a.episodes * (grow + a.hold_s + a.off_s) + 5.0
        restored_for = -1
        reason = None
        while time.monotonic() < t_end:
            if app is None and time.monotonic() >= t_app:
                app = subprocess.Popen([sys.executable, "-m", "pressure_score.app_load", "--shape", "ramp",
                                        "--mib", str(a.app_mib), "--rate-mibps", str(a.app_rate_mibps),
                                        "--episodes", str(a.episodes), "--hold-s", str(a.hold_s), "--off-s", str(a.off_s),
                                        "--timeout", str(t_end - t_app + 30), "--out", os.path.join(run, "app.csv")],
                                       cwd=PROTOTYPE, env=env, stdout=subprocess.PIPE, text=True)
                wait_ready(app, "app")
            k, is_open, t_ev = episode_of(events)
            mode = ABBA[max(k, 0) % 4]
            if ctrl.rule is not None:
                ctrl.rule.mode = mode
            ctrl.policy_name = mode
            if k >= 0 and not is_open and restored_for < k and time.monotonic() - t_ev >= a.restore_delay_s:
                # the app is closed: every conversation comes back once, so the next episode starts with
                # the same KV in memory (released KV is read back from the SSD)
                t0 = time.monotonic()
                read = stall = 0.0
                for cid, c in list(eng.kv.contexts.items()):
                    r = eng.generate_from_prompt(cid, list(c.tokens) + [rng.randrange(1000, 30000)], max_tokens=1)
                    read += r.swapin.read_bytes / MiB
                    stall += r.swapin.stall_s
                eng.core.clear_cache()
                restores.append({"after_episode": k, "t_mono": t0, "restore_s": time.monotonic() - t0,
                                 "read_mib": read, "stall_s": stall, "kv_mib": eng.kv.resident_bytes() / MiB})
                restored_for = k
            ctrl.check("idle", None, 0, a.check_s)
            tail.poll()
            if osmem.pressure_level() >= 4:
                reason = "critical pressure level"
            elif tail.swapped_out_mib() > a.max_swapout_mib:
                reason = f"swapped out {tail.swapped_out_mib():.0f} MiB > {a.max_swapout_mib:.0f} MiB"
            elif tail.silent_s() > 2.0:
                reason = "sampler silent"
            if reason:
                meta.update(abort_reason=reason, abort_t_mono=time.monotonic())
                print(f"  safety stop: {reason}", flush=True)
                break
            time.sleep(a.check_s)
        meta["t_end"] = time.monotonic()
    finally:
        stop_child(app, timeout_s=5.0)
        stop_child(sampler)
        if os.path.isdir(store):
            meta["kv_store_bytes"] = sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(store) for f in fs)
            shutil.rmtree(store, ignore_errors=True)
        with open(os.path.join(run, "restores.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["after_episode", "t_mono", "restore_s", "read_mib", "stall_s", "kv_mib"])
            w.writeheader()
            w.writerows(restores)
        meta["end_state"] = machine_state()
        with open(os.path.join(run, "meta.json"), "w") as f:
            json.dump(meta, f, indent=2)
    import pandas as pd
    ep, sm = analyse(run, meta["settings"])
    with pd.option_context("display.width", 220, "display.max_columns", 30):
        print(ep.to_string(index=False))
        if len(sm):
            print(sm.round(1).to_string(index=False))
    print(f"done: {run}")


if __name__ == "__main__":
    main()
