"""Policies at an equal release target, across how many conversations really come back.

K conversations are open.  Each one's fate is drawn from held-out WildChat data: with
probability pi0 it has ended; otherwise its next message arrives after a gap G drawn from the
held-out gaps.  At the moment of pressure a continuing conversation has been idle for
U(0,1) * min(G, 4 h) and an ended one for U(0, 4 h).  Every policy must release the same
number of bytes.  Then the conversations whose message falls within the next 30 minutes
return, and their time to first token is measured.

The survival model is fitted on the *other* half of WildChat and never sees pi0, so the sweep
over pi0 also shows what happens when the workload differs from the one the model was fitted on.

  value        KVThrift: order by loss per byte, write if V > 0
  value+cap    same, at most 0.5 s of recompute per conversation
  lru+write    recency order, everything written          (mzCache-style, no admission)
  discard      KVThrift order, nothing written
  oracle       knows who returns

    python -m benchmarks.sim.policy_compare [--seeds 3] [--k 8] [--tokens 768]
"""

import argparse
import random
import shutil
import tempfile

from engine import MacKVEngine, SimClock
from policy import ScriptedMonitor, ThriftPolicy, WriteBudget

from .common import shared_profile, MiB, env_note, fitted_survival, wildchat_gaps, write_csv

H, CAP = 1800.0, 4 * 3600.0


class Hint(ThriftPolicy):
    """The application tells the engine which conversations are over (window closed, task done).
    Those get p = 0; for the rest the 'already ended' term q_c of equation 3 is no longer needed."""
    ended = set()

    def p_ctx(self, ctx, now):
        if ctx.ctx_id in self.ended:
            return 0.0
        a = max(0.0, now - ctx.last_used)
        s = self.survival.S(a)
        return (s - self.survival.S(a + self.survival.horizon_s)) / s if s > 0 else 0.0


class Oracle(ThriftPolicy):
    returns = {}

    def p_ctx(self, ctx, now):
        return 1.0 if self.returns.get(ctx.ctx_id) else 0.0


def make_policy(name, clock, surv, returns, ended=()):
    if name.endswith("+q8"):
        pol = make_policy(name[:-3], clock, surv, returns, ended)
        pol.store_fmt = "q8"
        return pol
    if name == "value+hint":
        h = Hint(max_idle_kv_bytes=0, monitor=ScriptedMonitor(clock), survival=surv,
                 write_budget=WriteBudget(clock=clock), budget="fixed", clock=clock)
        h.ended = set(ended)
        return h
    kw = dict(max_idle_kv_bytes=0, monitor=ScriptedMonitor(clock), survival=surv,
              write_budget=WriteBudget(clock=clock), budget="fixed", clock=clock)
    if name == "value":
        return ThriftPolicy(**kw)
    if name == "value+cap":
        return ThriftPolicy(max_recompute_s=0.5, **kw)
    if name == "lru+write":
        return ThriftPolicy(victim_order="lru", admission="always", **kw)
    if name == "discard":
        return ThriftPolicy(admission="never", **kw)
    o = Oracle(**kw)
    o.returns = returns
    return o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mlx-community/Llama-3.2-1B-Instruct-4bit")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--tokens", type=int, default=768)
    ap.add_argument("--release", type=float, default=0.6)
    ap.add_argument("--pi0", type=float, nargs="+", default=[0.0, 0.25, 0.5, 0.75, 1.0])
    ap.add_argument("--policies", nargs="+", default=["value", "value+cap", "lru+write", "discard", "oracle"])
    ap.add_argument("--out", default="policy_compare.csv")
    a = ap.parse_args()
    g = wildchat_gaps()
    surv = fitted_survival(g["fit"], H)
    eval_gaps = g["eval"]["gaps"]
    tmp = tempfile.mkdtemp(prefix="kvthrift_policy_compare_")
    clock = SimClock(1e6)
    eng = MacKVEngine(a.model, store_dir=tmp, prefill_step=512, clock=clock, profile=shared_profile(a.model))
    kv = eng.kv
    note = env_note()
    vocab = eng.model.args.vocab_size
    rows = []
    for seed in range(a.seeds):
        for pi0 in a.pi0:
            rng = random.Random(1000 * seed + int(pi0 * 100))
            prompts = {f"c{i}": [rng.randrange(1000, vocab - 1000) for _ in range(a.tokens)] for i in range(a.k)}
            follow = [rng.randrange(1000, vocab - 1000) for _ in range(16)]
            age, returns, ended = {}, {}, set()
            for cid in prompts:
                if rng.random() < pi0:
                    age[cid], returns[cid] = rng.random() * CAP, False
                    ended.add(cid)
                else:
                    G = rng.choice(eval_gaps)
                    age[cid] = rng.random() * min(G, CAP)
                    returns[cid] = (G - age[cid]) <= H
            for name in a.policies:
                for cid, toks in prompts.items():
                    eng.generate(cid, toks, max_tokens=1, stop=False)
                clock.advance(CAP)
                for cid in prompts:
                    kv.contexts[cid].last_used = clock() - age[cid]
                pol = make_policy(name, clock, surv, returns, ended)
                kv.on_write = pol.write_budget.charge
                w0, need = kv.written_bytes, int(a.release * kv.resident_bytes())
                st = pol.release(eng, need, clock())
                ttft = []
                for cid in prompts:
                    if returns[cid]:
                        ttft.append(eng.generate(cid, follow, max_tokens=1, stop=False).ttft_s * 1e3)
                rows.append({"seed": seed, "pi0": pi0, "policy": name, "k": a.k, "n_return": len(ttft),
                             "released_mib": st.freed_bytes / MiB, "written_mib": (kv.written_bytes - w0) / MiB,
                             "dropped_cols": st.dropped_cols, "ttft_sum_ms": sum(ttft),
                             "ttft_mean_ms": sum(ttft) / len(ttft) if ttft else 0.0,
                             "ttft_max_ms": max(ttft) if ttft else 0.0, **note})
                for cid in list(kv.contexts):
                    eng.close_context(cid)
                eng.pool.wait_idle_all()
                kv.on_write = None
            r = {x["policy"]: x for x in rows[-len(a.policies):]}
            print(f"seed {seed} pi0 {pi0}: return {rows[-1]['n_return']}/{a.k} | " + "  ".join(
                f"{n}: {x['written_mib']:.0f} MiB, mean {x['ttft_mean_ms']:.0f} ms, max {x['ttft_max_ms']:.0f} ms" for n, x in r.items()), flush=True)
    write_csv(a.out, rows)
    eng.close()
    shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
