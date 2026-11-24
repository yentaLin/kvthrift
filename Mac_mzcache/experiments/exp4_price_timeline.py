"""What gets released, and in which order, as pressure persists: budget policy versus price policy.

Four conversations (idle 2 h, 20 min, 2 min, 10 s) and the model weights.  The pressure score
is scripted: calm, then 0.8 for a while, then calm.  One maintain() every 10 simulated
seconds.  Recorded per step: resident KV, loaded weights, bytes written.  At the end every
conversation returns and its time to first token is measured.

  budget   ThriftPolicy, adaptive budget, KV only            (section 3.2 as in the midterm)
  price    PricePolicy, memory price theta, KV and weights   (thrift/price.py)

    python -m experiments.exp4_price_timeline
"""

import random
import shutil
import tempfile

from mzmac import MzEngine, SimClock
from mzmac.thrift import BudgetController, PricePolicy, ScriptedMonitor, ThriftPolicy, WriteBudget

from .common import shared_profile, MiB, env_note, fitted_survival, wildchat_gaps, write_csv

IDLE = [("c0", 2 * 3600), ("c1", 1200), ("c2", 120), ("c3", 10)]
TRACE = [0.0] * 6 + [0.8] * 14 + [0.0] * 16


def main():
    model = "mlx-community/Llama-3.2-1B-Instruct-4bit"
    g = wildchat_gaps()
    tmp = tempfile.mkdtemp(prefix="mzmac_exp4_")
    clock = SimClock(1e6)
    eng = MzEngine(model, store_dir=tmp, prefill_step=512, clock=clock, manage_weights=True, profile=shared_profile(model))
    kv, w, note = eng.kv, eng.weights, env_note()
    vocab, rng = eng.model.args.vocab_size, random.Random(0)
    prompts = {c: [rng.randrange(1000, vocab - 1000) for _ in range(1024)] for c, _ in IDLE}
    follow = [rng.randrange(1000, vocab - 1000) for _ in range(16)]
    rows, ret = [], []
    for name in ("budget", "price"):
        mon = ScriptedMonitor(clock)
        surv = fitted_survival(g["fit"])
        for c, toks in prompts.items():
            eng.generate(c, toks, max_tokens=1, stop=False)
        full = kv.full_bytes()
        if name == "budget":
            pol = ThriftPolicy(full, monitor=mon, controller=BudgetController(full, persist=2, cut=0.25),
                               survival=surv, write_budget=WriteBudget(clock=clock), clock=clock)
        else:
            pol = PricePolicy(monitor=mon, survival=surv, write_budget=WriteBudget(clock=clock), clock=clock)
            pol.observe_request(clock())
        eng.policy = pol
        pol.attach(eng)
        clock.advance(2 * 3600)
        for c, idle in IDLE:
            kv.contexts[c].last_used = clock() - idle
        if name == "price":
            pol._last_request = clock() - 10
        w0 = kv.written_bytes
        for step, score in enumerate(TRACE):
            mon.set(score=score)
            eng.maintain()
            loaded = sum(b for b, u in zip(w.layer_bytes, w.unloaded) if not u)
            rows.append({"policy": name, "step": step, "t_s": step * 10, "score": score,
                         "kv_resident_mib": kv.resident_bytes() / MiB, "weights_loaded_mib": loaded / MiB,
                         "written_mib": (kv.written_bytes - w0) / MiB,
                         "theta": getattr(getattr(pol, "price", None), "theta", 0.0),
                         "budget_mib": pol.controller.budget / MiB if name == "budget" else 0.0, **note})
            clock.advance(10)
        eng.policy = None
        for c, _ in reversed(IDLE):
            r = eng.generate(c, follow, max_tokens=1, stop=False)
            ret.append({"policy": name, "ctx": c, "ttft_ms": r.ttft_s * 1e3, "restored_cells": r.swapin.restored_cells,
                        "recomputed_tokens": r.swapin.recomputed_tokens, "reloaded_layers": r.swapin.reloaded_layers})
        low = min(rows[-len(TRACE):], key=lambda x: x["kv_resident_mib"] + x["weights_loaded_mib"])
        print(f"{name}: lowest resident KV {low['kv_resident_mib']:.0f} MiB + weights {low['weights_loaded_mib']:.0f} MiB, "
              f"written {rows[-1]['written_mib']:.0f} MiB; return TTFT ms " +
              " ".join(f"{x['ctx']}:{x['ttft_ms']:.0f}" for x in ret[-len(IDLE):]), flush=True)
        for c in list(kv.contexts):
            eng.close_context(c)
        eng.pool.wait_idle_all()
        kv.on_write = None
    write_csv("exp4_price_timeline.csv", rows)
    write_csv("exp4_price_return.csv", ret)
    eng.close()
    shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
