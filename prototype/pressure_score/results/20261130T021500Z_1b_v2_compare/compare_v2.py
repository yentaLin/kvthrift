"""New controller (dynamic + tiers + weights + protect 5 s + T by length) vs the formal round's runs,
same seed, common window.  Writes whole.csv, paired.csv, controller.csv next to this script."""
import glob, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))
from pressure_score.compare_policy import metrics

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "..")
new = sorted(glob.glob(os.path.join(R, "policy_1b_v2", "*")))
old = {(p, s): glob.glob(os.path.join(R, "policy_1b", f"*_{p}_s{s}_*3072at50*"))[0]
       for p in ("none", "watermark", "mzcache") for s in (1, 2)}
KEYS = ["window_s", "s_below_reserve_after_app", "swap_written_after_app_mib", "swap_written_mib", "return_slow_touches",
        "app_p99_max_us", "llm_turns", "ttft_median_s", "kv_released_mib", "ssd_written_mib", "release_s_turn",
        "release_s_idle", "kv_read_back_mib", "reread_within_30s_mib", "recovery_return_slow_touches"]
whole, paired = [], []
for d in new + list(old.values()):
    m = metrics(d)
    whole.append({"run": os.path.basename(d), "policy": "new" if d in new else m["policy"], "seed": m["seed"],
                  "stop": m["safety_stop"] or m["engine_exit"][:60], **{k: m.get(k) for k in KEYS}})
for d in new:
    seed = metrics(d)["seed"]
    for p in ("watermark", "none", "mzcache"):
        o = old[(p, seed)]
        common = min(metrics(d)["window_s"], metrics(o)["window_s"])
        a, b = metrics(d, upto_s=common), metrics(o, upto_s=common)
        for k in KEYS[1:]:
            paired.append({"seed": seed, "vs": p, "common_s": common, "metric": k, "new": a.get(k), "other": b.get(k)})
ctl = []
for d in new:
    c = pd.read_csv(os.path.join(d, "checks.csv"))
    ctl.append({"run": os.path.basename(d), "checks": len(c), "level_counts": c["level"].value_counts().sort_index().to_dict(),
                "kv_released_mib": round(c.freed_mib.sum()), "ssd_written_mib": round(c.written_mib.sum()),
                "weights_unloaded_mib": round(c.weights_unloaded_mib.sum()), "weights_deferred_mib": round(c.weights_deferred_mib.sum()),
                "weights_reloaded_mib": round(c.weights_reloaded_mib.sum()), "blocked_checks": int(c.weights_blocked.astype(str).eq("True").sum()),
                "resumed_without_room": int(c.resumed_without_room.max()), "checks_with_shortfall": int((c.shortfall_mib > 0).sum()),
                "extra_released_mib": round(c.extra_released_mib.sum()), "checks_with_rate": int((c.r_mibps > 0).sum()),
                "transient_max_mib": round(c.transient_mib.max())})
pd.DataFrame(whole).to_csv(os.path.join(HERE, "whole.csv"), index=False)
pd.DataFrame(paired).to_csv(os.path.join(HERE, "paired.csv"), index=False)
pd.DataFrame(ctl).to_csv(os.path.join(HERE, "controller.csv"), index=False)
with pd.option_context("display.width", 250, "display.max_columns", 30, "display.max_colwidth", 70):
    print(pd.DataFrame(whole).drop(columns=["run"]).to_string(index=False))
    p = pd.DataFrame(paired)
    print(p.pivot_table(index=["metric"], columns=["seed", "vs"], values=["new", "other"]).round(1).to_string())
    print(pd.DataFrame(ctl).drop(columns=["run"]).to_string(index=False))
