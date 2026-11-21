"""Does delaying the re-write of recomputed columns help?  (probation)

Also tests the history terms (value+history): a conversation that came back after being
released gets a higher return probability the next time (E), and one with more turns is less
likely to have ended (R).

Five conversations idle for 20 s .. 8 h.  Pressure 1 (release 75%), everyone returns,
pressure 2 (release 75%), everyone returns again.  With probation, a column that was dropped
and recomputed may not be written at pressure 2; the price is that it may be dropped again.

    python -m experiments.exp5_probation [--reps 3]
"""

import argparse
import random
import shutil
import tempfile

from mzmac import MzEngine, SimClock
from mzmac.thrift import ScriptedMonitor, ThriftPolicy, WriteBudget

from .common import shared_profile, MiB, env_note, fitted_survival, wildchat_gaps, write_csv

IDLE = [("c0", 8 * 3600), ("c1", 3600), ("c2", 900), ("c3", 120), ("c4", 20)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mlx-community/Llama-3.2-1B-Instruct-4bit")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--tokens", type=int, default=1024)
    a = ap.parse_args()
    g = wildchat_gaps()
    surv, surv_hist = fitted_survival(g["fit"]), fitted_survival(g["fit"], history=True)
    tmp = tempfile.mkdtemp(prefix="mzmac_exp5_")
    clock = SimClock(1e6)
    eng = MzEngine(a.model, store_dir=tmp, prefill_step=512, clock=clock, profile=shared_profile(a.model))
    kv, note, vocab, rows = eng.kv, env_note(), eng.model.args.vocab_size, []
    for rep in range(a.reps):
        rng = random.Random(rep)
        prompts = {c: [rng.randrange(1000, vocab - 1000) for _ in range(a.tokens)] for c, _ in IDLE}
        follow = [rng.randrange(1000, vocab - 1000) for _ in range(16)]
        for name, kw in (("value", {}), ("value+probation", {"probation": True}),
                         ("value+history", {"history": True}),
                         ("lru+write", {"victim_order": "lru", "admission": "always"})):
            use = surv_hist if kw.pop("history", False) else surv
            pol = ThriftPolicy(0, monitor=ScriptedMonitor(clock), survival=use, write_budget=WriteBudget(clock=clock),
                               budget="fixed", clock=clock, **kw)
            kv.on_write = pol.write_budget.charge
            for c, toks in prompts.items():
                eng.generate(c, toks, max_tokens=1, stop=False)
            row = {"rep": rep, "policy": name, **note}
            for phase in (1, 2):
                clock.advance(8 * 3600)
                for c, idle in IDLE:
                    kv.contexts[c].last_used = clock() - idle
                w0 = kv.written_bytes
                st = pol.release(eng, int(0.75 * kv.resident_bytes()), clock())
                row[f"written{phase}_mib"] = (kv.written_bytes - w0) / MiB
                row[f"dropped{phase}"] = st.dropped_cols
                t = [eng.generate(c, follow, max_tokens=1, stop=False).ttft_s * 1e3 for c, _ in IDLE]
                row[f"ttft{phase}_mean_ms"], row[f"ttft{phase}_max_ms"] = sum(t) / len(t), max(t)
            rows.append(row)
            print({k: (round(v, 1) if isinstance(v, float) else v) for k, v in row.items() if k not in note}, flush=True)
            for c in list(kv.contexts):
                eng.close_context(c)
            eng.pool.wait_idle_all()
            kv.on_write = None
    write_csv("exp5_probation.csv", rows)
    eng.close()
    shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
