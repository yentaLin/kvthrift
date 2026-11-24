"""Does the feedback controller stop when releasing does not help?

Closed loop with a scripted signal (no real pressure is created): three conversations sit
idle for 15 minutes, then the engine idles for 60 one-second checks under three situations:

  stable     warning level, nothing flowing        (the machine is tight but settled)
  ours       the flow falls as we release           (our memory was the problem)
  not ours   the flow stays high whatever we do     (another program is the problem)

Compared: the old BudgetController (fixed cut while the score is high) and the new
FeedbackController with reversible-first release.

    python -m experiments.exp10_feedback
"""

import random
import shutil
import tempfile

from mzmac import KVState, MzEngine, SimClock
from mzmac.thrift import BudgetController, FeedbackController, ScriptedMonitor, ThriftPolicy, WriteBudget

from .common import MiB, fitted_survival, shared_profile, wildchat_gaps, write_csv

M = "mlx-community/Llama-3.2-1B-Instruct-4bit"


def main():
    g = wildchat_gaps()["fit"]
    tmp = tempfile.mkdtemp(prefix="mzmac_exp10_")
    clock = SimClock(1e6)
    eng = MzEngine(M, store_dir=tmp, clock=clock, profile=shared_profile(M))
    kv, rng, V = eng.kv, random.Random(0), eng.model.args.vocab_size
    prompts = [[rng.randrange(1000, V - 1000) for _ in range(1024)] for _ in range(3)]
    follow = [rng.randrange(1000, V - 1000) for _ in range(16)]
    rows, timeline = [], []
    for situation in ("stable", "ours", "not ours"):
        for name in ("fixed cut (old)", "feedback (new)"):
            eng.policy, kv.on_write = None, None
            for i, p in enumerate(prompts):
                eng.generate(f"c{i}", p, max_tokens=1, stop=False)
            full = kv.full_bytes()
            clock.advance(900)
            mon = ScriptedMonitor(clock)
            if situation == "stable":
                mon.set(score=0.5, level=2, flow=0.0)
            elif situation == "not ours":
                mon.set(score=0.8, level=2, flow=0.8)
            else:                                       # flow proportional to what we still hold
                def follow_resident(m, full=full):
                    f = 0.8 * kv.resident_bytes() / full
                    m.next_flow, m.next_score = f, (0.7 if f >= 0.3 else 0.5)
                mon.next_level, mon.on_sample = 2, follow_resident
            ctl = (BudgetController(full, persist=2, cut=0.25) if name.startswith("fixed")
                   else FeedbackController(full, persist=2, cut=0.25, observe=3, backoff=5, give_up_after=3))
            # flow 0.8 -> 0.6 after releasing a quarter is a 25% drop; the controller asks for half of the share released
            pol = ThriftPolicy(full, monitor=mon, controller=ctl, survival=fitted_survival(g),
                               write_budget=WriteBudget(clock=clock), clock=clock)
            eng.policy = pol
            pol.attach(eng)
            w0 = kv.written_bytes
            for step in range(60):
                eng.idle(1, 1.0)
                timeline.append({"situation": situation, "controller": name, "step": step,
                                 "resident_mib": kv.resident_bytes() / MiB, "written_mib": (kv.written_bytes - w0) / MiB,
                                 "flow": pol.last_signal.flow, "score": pol.last_signal.score})
            states = [e.state for c in kv.columns.values() for e in c.entries]
            eng.policy = None
            ttft = [eng.generate(f"c{i}", follow, max_tokens=1, stop=False).ttft_s * 1e3 for i in range(3)]
            rows.append({"situation": situation, "controller": name, "full_mib": full / MiB,
                         "resident_after_mib": timeline[-1]["resident_mib"], "written_mib": timeline[-1]["written_mib"],
                         "cells_compressed": sum(s == KVState.COMPRESSED for s in states),
                         "cells_on_ssd": sum(s == KVState.STORED for s in states),
                         "cells_dropped": sum(s == KVState.DROPPED for s in states),
                         "releases": sum(r["freed"] > 0 for r in pol.log),
                         "return_ttft_mean_ms": sum(ttft) / 3, "return_ttft_max_ms": max(ttft),
                         "gave_up": getattr(ctl, "gave_up", ""), "effective": getattr(ctl, "n_effective", ""),
                         "ineffective": getattr(ctl, "n_ineffective", "")})
            r = rows[-1]
            print(f"{situation:9s} {name:16s} resident {r['full_mib']:.0f} -> {r['resident_after_mib']:5.1f} MiB  written {r['written_mib']:5.1f} MiB  "
                  f"cells C/S/D {r['cells_compressed']}/{r['cells_on_ssd']}/{r['cells_dropped']}  releases {r['releases']}  "
                  f"return TTFT mean {r['return_ttft_mean_ms']:.0f} max {r['return_ttft_max_ms']:.0f} ms  "
                  + (f"effective {r['effective']} ineffective {r['ineffective']} gave_up {r['gave_up']}" if name.startswith("feedback") else ""), flush=True)
            for c in list(kv.contexts):
                eng.close_context(c)
            eng.pool.wait_idle_all()
    write_csv("exp10_feedback.csv", rows)
    write_csv("exp10_feedback_timeline.csv", timeline)
    eng.close()
    shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
