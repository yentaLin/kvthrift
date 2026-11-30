"""When does RAM come back after a batch release?  (1b, controller design: batch size Q, reclaim speed u)

    python -m pressure_score.release_timing                       8B, about 90 s: you launch it
    python -m pressure_score.release_timing --model mlx-community/Llama-3.2-1B-Instruct-4bit \\
        --batch-mib 48 --allow-battery                            plumbing only (1B is not a cost model)

Steps (all MLX work on this process's main thread; the 1a sampler runs as its own process):
    1. load the model; prefill --contexts conversations of --tokens random tokens each (KV stays RAW)
    2. settle --settle-s
    3. --batches batch releases of --batch-mib, alternating two modes, --settle-s apart.  The KV is
       not refilled between batches, so --batches is capped at floor(KV built / --batch-mib) (the
       default 4 x 1536 tokens of 8B is 768 MiB: 4 batches of 192 MiB, two per mode); the cap is
       printed and kept in meta.json (batches_run):
         batch   one ThriftPolicy.release(need = Q): blocks are written to the SSD one by one and
                 MLX's buffer cache is cleared once, at the end (what DeficitRule does today)
         block   the same Q as a loop of release(need = one column), each followed by clear_cache
       victims: least recently used conversation first, admission "always" (written to the SSD)
    4. restore: one released conversation runs again (1 new token); swap-in read and stall time

Every call is timed on the engine side (events.csv: t_start, t_end, freed, written).  avail =
(free + inactive) * page comes from the sampler (signals.csv, every 0.25 s).  The analysis
(timing.csv) gives per batch: whether it got the full --batch-mib (full_batch), avail just before,
the rise at the end of the call and 2 s later, the engine-side release speed (freed / call time),
how long after the call started avail first rose by half and by 90 % of what was freed, and
whether the call and the half-way point fit in one controller check interval (--check-s, 1 s).
The sampler reads every 0.25 s, so these times are known to about 0.25 s; quiet_avail_range_mib
is how much avail moved with nothing happening, for scale.

--max-write-gb caps SSD writes (default 5); the KV store is in the run folder and deleted at the end.
Output: results/<UTC>_1b_release_timing_<model>/ (meta.json, signals.csv, events.csv, timing.csv).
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


def analyse(run: str) -> list:
    import numpy as np
    import pandas as pd
    sig = pd.read_csv(os.path.join(run, "signals.csv"))
    sig["A"] = (sig["free_count"] + sig["inactive_count"]) * sig["page_size"] / MiB
    ev = pd.read_csv(os.path.join(run, "events.csv"))
    st = json.load(open(os.path.join(run, "meta.json")))["settings"]
    q, check_s = st["batch_mib"], st.get("check_s", 1.0)
    t, A = sig["t_mono"].to_numpy(), sig["A"].to_numpy()
    # avail noise with nothing happening: the settle period after the last prefill
    pf = ev[ev["kind"] == "prefill"]["t_end"].max()
    r0 = ev[ev["kind"] == "release"]["t_start"].min()
    quiet = A[(t > pf + 0.5) & (t < r0)]
    noise = float(np.ptp(quiet)) if len(quiet) > 1 else np.nan
    rows = []
    for b, g in ev[ev["kind"] == "release"].groupby("batch"):
        t0, t1 = g["t_start"].min(), g["t_end"].max()
        freed, written = g["freed_mib"].sum(), g["written_mib"].sum()
        i0 = max(0, np.searchsorted(t, t0) - 1)
        before = A[i0]
        at = lambda x: A[min(len(A) - 1, np.searchsorted(t, x))]
        half = np.where((t >= t0) & (A >= before + freed / 2))[0]
        most = np.where((t >= t0) & (A >= before + freed * 0.9))[0]
        half_s = t[half[0]] - t0 if len(half) else np.nan
        rows.append({"batch": b, "mode": g["mode"].iat[0], "calls": len(g), "freed_mib": round(freed, 1),
                     "full_batch": bool(freed >= 0.99 * q),
                     "written_mib": round(written, 1), "call_s": round(t1 - t0, 3),
                     "engine_mibps": round(freed / max(t1 - t0, 1e-9), 1),
                     "avail_before_mib": round(before, 0),
                     "min_avail_during_mib": round(float(A[(t >= t0) & (t <= t1 + 0.3)].min()) if ((t >= t0) & (t <= t1 + 0.3)).any() else np.nan, 0),
                     "rise_at_end_mib": round(at(t1 + 0.3) - before, 0),
                     "rise_2s_mib": round(at(t1 + 2.0) - before, 0),
                     "half_back_after_s": round(half_s, 2),
                     "most_back_after_s": round(t[most[0]] - t0, 2) if len(most) else np.nan,
                     "call_within_check": bool(t1 - t0 <= check_s),
                     "half_back_within_check": bool(half_s <= check_s) if np.isfinite(half_s) else None,   # None: never half back
                     "quiet_avail_range_mib": round(noise, 0)})
    pd.DataFrame(rows).to_csv(os.path.join(run, "timing.csv"), index=False)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="mlx-community/Llama-3.1-8B-Instruct-4bit")
    ap.add_argument("--contexts", type=int, default=4)
    ap.add_argument("--tokens", type=int, default=1536)
    ap.add_argument("--batch-mib", type=float, default=192.0)
    ap.add_argument("--batches", type=int, default=4)
    ap.add_argument("--check-s", type=float, default=1.0, help="controller check interval the batch should fit in")
    ap.add_argument("--settle-s", type=float, default=3.0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--max-write-gb", type=float, default=5.0)
    ap.add_argument("--out-root", default=os.path.join(HERE, "results"))
    ap.add_argument("--allow-battery", action="store_true")
    a = ap.parse_args()

    from mzmac import osmem
    from .run_control import git, machine_state, on_ac, stop_child, wait_ready
    if not a.allow_battery and not on_ac():
        raise SystemExit("not on AC power (use --allow-battery for a smoke test)")
    tag = a.model.split("/")[-1].replace("-Instruct-4bit", "")
    run = os.path.join(a.out_root, time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + f"_1b_release_timing_{tag}")
    os.makedirs(run)
    store = os.path.join(run, "kv_store")
    meta = {"experiment": "1b_release_timing", "settings": vars(a), "commit": git("rev-parse", "HEAD"),
            "dirty": bool(git("status", "--porcelain")), "start_state": machine_state(),
            "machine": {"total_mib": osmem.total_memory() / MiB, "page_size": osmem.PAGE}}
    print(f"run: {run}", flush=True)
    env = {**os.environ, "PYTHONPATH": PROTOTYPE}
    sampler = subprocess.Popen([sys.executable, "-m", "pressure_score.sampler", "--out", os.path.join(run, "signals.csv")],
                               cwd=PROTOTYPE, env=env, stdout=subprocess.PIPE, text=True)
    events = []
    try:
        wait_ready(sampler, "sampler")
        from mzmac.engine import MzEngine
        from mzmac.profile import load_profile
        from mzmac.thrift.policy import ThriftPolicy
        t = time.monotonic()
        prof = load_profile(os.path.join(PROTOTYPE, "results", f"device_profile_{a.model.split('/')[-1]}.json"))
        eng = MzEngine(a.model, store_dir=store, profile=prof, auto_profile=prof is None)
        eng.kv.write_limit_bytes = int(a.max_write_gb * 1e9)
        events.append({"kind": "load", "t_start": t, "t_end": time.monotonic()})
        rng = random.Random(a.seed)
        vocab = min(30000, len(eng.tokenizer.vocab) if hasattr(eng.tokenizer, "vocab") else 30000)
        for i in range(a.contexts):
            toks = [rng.randrange(1000, vocab) for _ in range(a.tokens)]
            t = time.monotonic()
            eng.generate_from_prompt(f"c{i}", toks, max_tokens=1)
            events.append({"kind": "prefill", "ctx": f"c{i}", "t_start": t, "t_end": time.monotonic()})
        eng.core.clear_cache()
        meta["kv_resident_mib"] = eng.kv.resident_bytes() / MiB
        meta["token_bytes"] = eng.kv.token_bytes
        time.sleep(a.settle_s)
        fit = int(meta["kv_resident_mib"] // a.batch_mib)
        meta["batches_run"] = min(a.batches, fit)
        if a.batches > fit:
            print(f"  only {meta['kv_resident_mib']:.0f} MiB of KV: {fit} full batches of {a.batch_mib:.0f} MiB, "
                  f"not {a.batches} (raise --contexts or --tokens for more)", flush=True)
        pol = ThriftPolicy(0, budget="fixed", admission="always", victim_order="lru")
        pol.attach(eng)
        col_mib = 256 * eng.kv.token_bytes / MiB
        for b in range(meta["batches_run"]):
            mode = "batch" if b % 2 == 0 else "block"
            q = int(a.batch_mib * MiB)
            freed = 0
            while freed < q:
                need = q - freed if mode == "batch" else min(q - freed, int(col_mib * MiB))
                t = time.monotonic()
                st = pol.release(eng, need, time.time())          # ends with clear_cache
                events.append({"kind": "release", "batch": b, "mode": mode, "t_start": t, "t_end": time.monotonic(),
                               "freed_mib": st.freed_bytes / MiB, "written_mib": st.written_bytes / MiB,
                               "pass_s": st.pass_s})
                if st.freed_bytes <= 0:
                    break                                       # nothing left to release
                freed += st.freed_bytes
                if mode == "batch":
                    break
            print(f"  batch {b} ({mode}): freed {freed / MiB:.0f} MiB", flush=True)
            time.sleep(a.settle_s)
        # restore: the least recently used conversation (released first) runs again
        ctx = min(eng.kv.contexts.values(), key=lambda c: c.last_used)
        t = time.monotonic()
        r = eng.generate_from_prompt(ctx.ctx_id, list(ctx.tokens) + [rng.randrange(1000, vocab)], max_tokens=1)
        events.append({"kind": "restore", "ctx": ctx.ctx_id, "t_start": t, "t_end": time.monotonic(),
                       "read_mib": r.swapin.read_bytes / MiB, "stall_s": r.swapin.stall_s,
                       "recomputed_tokens": r.swapin.recomputed_tokens})
        time.sleep(a.settle_s)
    finally:
        stop_child(sampler)
        if os.path.isdir(store):
            meta["kv_store_bytes"] = sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(store) for f in fs)
            shutil.rmtree(store, ignore_errors=True)
        fields = ["kind", "batch", "mode", "ctx", "t_start", "t_end", "freed_mib", "written_mib", "pass_s",
                  "read_mib", "stall_s", "recomputed_tokens"]
        with open(os.path.join(run, "events.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(events)
        meta["end_state"] = machine_state()
        with open(os.path.join(run, "meta.json"), "w") as f:
            json.dump(meta, f, indent=2)
    rows = analyse(run)
    for r in rows:
        print("  ", {k: (round(float(v), 3) if hasattr(v, "__float__") and not isinstance(v, str) else v) for k, v in r.items()})
    for e in events:
        if e["kind"] == "restore":
            print("   restore:", {k: round(v, 3) if isinstance(v, float) else v for k, v in e.items()})
    print(f"done: {run}")


if __name__ == "__main__":
    main()
