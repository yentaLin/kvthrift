"""Several conversations under scripted memory pressure: KVThrift versus its ablations and
the mzCache-style baseline, on the same trace.

    python examples/demo_multictx.py [--model REPO] [--ctx-tokens 1024]

Trace (simulated clock, scripted pressure signal, so the run is repeatable):
  1. open N conversations; two of them share a system prompt;
  2. they go idle for different times (seconds to hours);
  3. pressure rises for a while (the budget is cut), then subsides;
  4. the conversations return in order of recency; TTFT and SSD writes are recorded;
  5. pressure rises again (second eviction: SSD copies kept by KVThrift make it free).
Not a benchmark: one run, synthetic text, pressure is injected rather than real.
"""

import argparse
import os
import shutil
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

from engine import MacKVEngine, SimClock
from policy import BudgetController, MzFixedStepPolicy, ScriptedMonitor, SurvivalModel, ThriftPolicy, WriteBudget

MiB = 2**20
ap = argparse.ArgumentParser()
ap.add_argument("--model", default="mlx-community/Llama-3.2-1B-Instruct-4bit")
ap.add_argument("--ctx-tokens", type=int, default=1024)
ap.add_argument("--max-tokens", type=int, default=16)
a = ap.parse_args()

IDLE = [("c0", 8 * 3600), ("c1", 3600), ("c2", 900), ("c3", 120), ("c4", 20)]   # idle before pressure


def make_policy(name, clock, mon, budget_bytes):
    if name == "mz-fixed-step":
        return MzFixedStepPolicy(monitor=mon)
    kw = {"thrift": {}, "lru+write-through": {"victim_order": "lru", "admission": "always"},
          "discard-only": {"admission": "never"}}[name]
    return ThriftPolicy(budget_bytes, monitor=mon, clock=clock,
                        controller=BudgetController(budget_bytes, persist=2, cut=0.5),
                        survival=SurvivalModel(horizon_s=1800), write_budget=WriteBudget(clock=clock), **kw)


def run(name, eng, clock, mon, prompts, followup):
    kv = eng.kv
    for cid in list(kv.contexts):
        eng.close_context(cid)
    eng.pool.wait_idle_all()                             # closing a conversation unlinks its files
    eng.policy, kv.on_write = None, None
    mon.set(score=0.0, level=1)
    w0 = kv.written_bytes
    last = {}
    for cid, _ in IDLE:                                  # 1. open
        eng.generate(cid, prompts[cid], max_tokens=a.max_tokens, stop=False)
        last[cid] = clock()
    full = kv.full_bytes()
    eng.policy = make_policy(name, clock, mon, full)
    eng.policy.attach(eng)
    clock.advance(max(i for _, i in IDLE))               # 2. idle
    for cid, idle in IDLE:
        kv.contexts[cid].last_used = clock() - idle
    mon.set(level=2)                                     # 3. pressure
    for _ in range(4):
        eng.maintain()
        clock.advance(5)
    after_p1 = kv.resident_bytes()
    w1 = kv.written_bytes - w0
    mon.set(score=0.0, level=1)
    ttft = {}
    for cid, _ in reversed(IDLE):                        # 4. return, most recent first
        r = eng.generate(cid, followup, max_tokens=a.max_tokens, stop=False)
        ttft[cid] = (r.ttft_s, r.swapin.restored_cells, r.swapin.recomputed_tokens)
        clock.advance(10)
    mon.set(level=2)                                     # 5. second pressure episode
    for _ in range(4):
        eng.maintain()
        clock.advance(5)
    w2 = kv.written_bytes - w0 - w1
    mon.set(score=0.0, level=1)
    return {"full": full, "after_p1": after_p1, "w1": w1, "w2": w2, "ttft": ttft, "after_p2": kv.resident_bytes()}


tmp = tempfile.mkdtemp(prefix="kvthrift_demo_")
clock = SimClock(1e6)
mon = ScriptedMonitor(clock)
eng = MacKVEngine(a.model, store_dir=tmp, clock=clock, verbose=True)
tok = eng.tokenizer
system = tok.encode("You are a helpful assistant. " + " ".join(f"Rule {i}: answer briefly and cite rule {i}." for i in range(60)))[:300]
prompts = {}
for cid, _ in IDLE:
    body = tok.encode(" ".join(f"[{cid}] note {i}: value {i * 13 % 97}." for i in range(400)), add_special_tokens=False)
    head = system if cid in ("c1", "c3") else []           # c1 and c3 share a 300-token prefix
    prompts[cid] = (head + body)[:a.ctx_tokens]
followup = tok.encode(" Summarize the notes above in one sentence.", add_special_tokens=False)

eng.generate("warm", prompts["c0"][:64], max_tokens=2, stop=False)
eng.close_context("warm")
results = {n: run(n, eng, clock, mon, prompts, followup) for n in ("thrift", "lru+write-through", "discard-only", "mz-fixed-step")}

print(f"\n{len(IDLE)} conversations x {a.ctx_tokens} tokens, full KV {results['thrift']['full'] / MiB:.0f} MiB, model {a.model}")
print(f"{'policy':20s} {'resident after P1':>18s} {'written P1':>11s} {'written P2':>11s}   TTFT ms on return (restored cells / recomputed tokens)")
for n, r in results.items():
    t = "  ".join(f"{c}:{v[0] * 1e3:5.0f} ({v[1]}/{v[2]})" for c, v in sorted(r["ttft"].items()))
    print(f"{n:20s} {r['after_p1'] / MiB:14.1f} MiB {r['w1'] / MiB:7.1f} MiB {r['w2'] / MiB:7.1f} MiB   {t}")
eng.close()
shutil.rmtree(tmp, ignore_errors=True)
