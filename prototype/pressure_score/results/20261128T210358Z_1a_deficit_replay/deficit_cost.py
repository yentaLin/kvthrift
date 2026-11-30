"""Cost of the MiB-deficit rule's releases when the released KV goes to the SSD instead of being
dropped (1a real runs, offline).  Same replay as deficit_replay.py; only the cost model differs.

    cd prototype && ../.venv/bin/python <this file> <deficit_replay_dir>

Speeds come from the measured 8B device profile (results/device_profile_Llama-3.1-8B-Instruct-4bit.json):
    drop      a returning conversation is recomputed: alpha s per token (the profile's linear term;
              the quadratic term is left out, so this is a lower bound)
    ssd       released KV is written once (a later release of KV that already has a copy writes
              nothing, as ThriftPolicy's "clean copies first"), and read back at read_bps on return
Writes are counted against the 5 GB per-run write budget of the harness rules.
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from deficit_replay import FLOOR_FRAC, KV_TOKEN_MIB, load  # noqa: E402  (reuses the replay's loader)

src = sys.argv[1]
prof = json.load(open(os.path.join("results", "device_profile_Llama-3.1-8B-Instruct-4bit.json")))
ALPHA, READ, WRITE = prof["alpha"], prof["read_bps"] / 2**20, prof["write_bps"] / 2**20   # s/token, MiB/s
import glob
rows = []
for d in sorted(glob.glob(os.path.join("pressure_score", "results", "real", "*_r1"))):
    m, sig, L, ph = load(d)
    total = m["machine"]["total_mib"]
    floor = FLOOR_FRAC * total
    t, av = sig["t_mono"].to_numpy(), sig["avail_mib"].to_numpy()
    seed = os.path.basename(d).split("_s")[1].split("_")[0]
    for reserve, transient in [(512, 512), (1024, 512)]:
        conv_kv, last_used, released, stored = {}, {}, {}, {}
        cum = np.zeros(len(t))
        back_mib, written, n_rel = 0.0, 0.0, 0
        for _, r in L.iterrows():
            k = np.searchsorted(t, r["start"], side="right") - 1
            if k < 0:
                continue
            c = r["conv"]
            back = released.pop(c, 0.0)
            back_mib += back
            cum[k:] -= back
            deficit = r["kv_growth"] + transient + reserve - (av[k] + cum[k] - floor)
            freed = 0.0
            if deficit > 0:
                for x in sorted((x for x in conv_kv if x != c and conv_kv[x] - released.get(x, 0) > 0), key=lambda x: last_used[x]):
                    if freed >= deficit:
                        break
                    take = min(conv_kv[x] - released.get(x, 0), deficit - freed)
                    released[x] = released.get(x, 0) + take
                    new = max(0.0, released[x] - stored.get(x, 0.0))      # only KV without an SSD copy is written
                    stored[x] = max(stored.get(x, 0.0), released[x])
                    written += new
                    freed += take
                cum[k:] += freed
                n_rel += freed > 0
            conv_kv[c] = conv_kv.get(c, 0.0) + r["kv_growth"] + back
            last_used[c] = r["t_mono"]
        tokens = back_mib / KV_TOKEN_MIB
        engine_s = float(L["total_s"].sum())
        rows.append({"seed": seed, "reserve_mib": reserve, "transient_mib": transient, "releases": n_rel,
                     "returned_mib": round(back_mib), "drop: recompute_s (lower bound)": round(tokens * ALPHA, 1),
                     "ssd: restore_s": round(back_mib / READ, 2), "ssd: written_mib": round(written),
                     "ssd: write_s": round(written / WRITE, 2), "engine_busy_s": round(engine_s, 1)})
tab = pd.DataFrame(rows)
tab.to_csv(os.path.join(src, "deficit_cost_drop_vs_ssd.csv"), index=False)
pd.set_option("display.width", 250)
print(tab.to_string(index=False))
print(f"profile: alpha {ALPHA * 1000:.2f} ms/token, read {READ:.0f} MiB/s, write {WRITE:.0f} MiB/s")
