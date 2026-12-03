"""Policy simulator: thousands of trials without loading a model.

The real experiments (policy_compare) run each configuration once per seed, which is too few
to say how often a conclusion would flip.  This script replays the *decision logic* on
synthetic state and prices the outcome with costs measured on this machine:

  decisions   the same rule as thrift/policy.py: per 256-token column, p from the survival
              model, V = p (c - r) - W, store if V > 0, release in order of loss per byte.
  outcome     writes = bytes of the stored columns; a returning conversation's time to first
              token = base + (measured extra per restored MiB) + (measured recompute time of
              its dropped columns).  Both constants come from results/restore_vs_recompute_1b.csv.

It is a model of the system, not a measurement.  `--validate` replays the exact random
draws of the real policy_compare runs and compares, so the fidelity of the model is itself reported.

    python -m benchmarks.sim.policy_sim --validate
    python -m benchmarks.sim.policy_sim --robustness [--trials 2000]
"""

import argparse
import csv
import math
import os
import random

import numpy as np

from engine.profile import DeviceProfile, fit_alpha_beta
from policy import SurvivalModel

from .common import HISTORY, MiB, RESULTS, fitted_survival, shared_profile, wildchat_gaps, write_csv

H, CAP, LAMBDA0 = 1800.0, 4 * 3600.0, 4.0 / 2**30
POLICIES = ["lru+write", "lru+write+q8", "value", "value+q8", "value+hint", "value+hint+q8", "discard", "oracle"]


# --------------------------------------------------------------------------- measured costs

def measured_costs():
    """Base TTFT, extra ms per restored MiB, and true recompute alpha/beta, from restore_vs_recompute (1B)."""
    rows = list(csv.DictReader(open(os.path.join(RESULTS, "restore_vs_recompute_1b.csv"))))
    med = lambda mode, n: float(np.median([float(r["ttft_ms"]) for r in rows if r["mode"] == mode and int(float(r["n"])) == n]))
    ns = sorted({int(float(r["n"])) for r in rows})
    base = float(np.mean([med("resident", n) for n in ns])) / 1e3
    mib = np.array([n * 32 / 1024 for n in ns])                       # 32 KiB of KV per token (1B)
    extra = np.array([med("stored", n) - med("resident", n) for n in ns]) / 1e3
    per_mib = max(0.0, float((mib * extra).sum() / (mib * mib).sum()))
    a, b = fit_alpha_beta([(0, n, med("dropped", n) / 1e3 - base) for n in ns])
    return {"base_s": base, "restore_s_per_mib": per_mib, "alpha": a, "beta": b}


MODELS = {  # geometry and true costs.  8B: recompute from the midterm (2,048 tokens in 8.8 s); the rest assumed.
    "1b": dict(token_bytes=32 * 1024, measured=True),
    "8b": dict(token_bytes=128 * 1024, measured=False, alpha=8.8 / 2048, beta=0.0, base_s=0.25),
}


def model_costs(name):
    m = dict(MODELS[name])
    c = measured_costs()
    for k, v in c.items():
        m.setdefault(k, v)
    return m


# --------------------------------------------------------------------------- gap distributions

class Gaps:
    """A workload: inter-turn gaps and the fraction of turns that end the conversation."""

    def __init__(self, name, sample, pi0):
        self.name, self.sample, self.pi0 = name, sample, pi0


def workloads():
    g = wildchat_gaps()
    ev = g["eval"]["gaps"]
    pi0_wc = g["eval"]["n_ended"] / (g["eval"]["n_ended"] + len(ev))
    ln = lambda med, sig: (lambda rng: rng.lognormvariate(math.log(med), sig))
    return {
        "wildchat": Gaps("wildchat", lambda rng: rng.choice(ev), pi0_wc),
        # an agent loop: tool calls return within seconds, few turns end the task
        "agent": Gaps("agent", ln(6.0, 1.0), 0.05),
        # slow, bimodal users: quick follow-ups or hours later
        "bimodal": Gaps("bimodal", lambda rng: (ln(45.0, 0.8) if rng.random() < 0.6 else ln(5400.0, 0.7))(rng), 0.25),
    }


def survival_for(w: Gaps, n=20000, seed=7, history=False):
    """A survival model fitted on a fresh sample of workload w (the 'matched' case)."""
    rng = random.Random(seed)
    m = SurvivalModel(horizon_s=H, min_samples=1, **(HISTORY if history else {}))
    m.gaps = sorted(w.sample(rng) for _ in range(n))
    m.n_ended = int(round(w.pi0 * n / (1 - w.pi0)))
    return m


# --------------------------------------------------------------------------- one trial

def decide(policy, convs, surv, prof, token_bytes, release_frac, fates):
    """Returns {conv index: [(start, n, action)]} for the columns that get released."""
    q8 = policy.endswith("+q8")
    name = policy[:-3] if q8 else policy
    cands = []
    total = sum(n for n, _ in convs) * token_bytes
    for ci, (n_tok, age) in enumerate(convs):
        returns, ended = fates[ci]
        if name == "oracle":
            p = 1.0 if returns else 0.0
        elif name == "value+hint":
            s = surv.S(age)
            p = 0.0 if ended else ((s - surv.S(age + H)) / s if s > 0 else 0.0)
        else:
            p = surv.p_return(age)
        for start in range(0, n_tok, 256):
            n = min(256, n_tok - start)
            nbytes = n * token_bytes
            c = prof.recompute_s(start, n)
            r = prof.restore_s(nbytes)
            wbytes = nbytes * 0.508 if q8 else nbytes
            W = prof.write_s(wbytes) + LAMBDA0 * wbytes
            if name.startswith("lru"):
                store = True
            elif name == "discard":
                store = False
            else:
                store = p * (c - r) - W > 0
            loss = (p * r + W) if store else p * c
            key = (-age, -start) if name.startswith("lru") else (loss / nbytes, -start)
            cands.append((key, ci, start, n, nbytes, wbytes, "store" if store else "drop"))
    cands.sort(key=lambda x: x[0])
    need, freed, out = release_frac * total, 0.0, {}
    for _, ci, start, n, nbytes, wbytes, action in cands:
        if freed >= need:
            break
        freed += nbytes
        out.setdefault(ci, []).append((start, n, wbytes, action))
    return out


def outcome(released, convs, fates, cost, token_bytes):
    written = sum(w for cols in released.values() for _, _, w, a in cols if a == "store")
    ttft = []
    for ci, (n_tok, _) in enumerate(convs):
        if not fates[ci][0]:
            continue
        t = cost["base_s"]
        for start, n, _, action in released.get(ci, []):
            if action == "store":
                t += cost["restore_s_per_mib"] * n * token_bytes / MiB
            else:
                t += cost["alpha"] * n + cost["beta"] * n * (start + n / 2)
        ttft.append(t)
    return written, ttft


def draw_fates(rng, k, w: Gaps, pi0=None):
    """Same law as policy_compare: returns ([(returns, ended)], [age])."""
    pi0 = w.pi0 if pi0 is None else pi0
    fates, ages = [], []
    for _ in range(k):
        if rng.random() < pi0:
            ages.append(rng.random() * CAP)
            fates.append((False, True))
        else:
            G = w.sample(rng)
            a = rng.random() * min(G, CAP)
            ages.append(a)
            fates.append(((G - a) <= H, False))
    return fates, ages


# --------------------------------------------------------------------------- validation

def validate():
    """Replay the random draws of the real policy_compare runs and compare per configuration."""
    g = wildchat_gaps()
    surv = fitted_survival(g["fit"], H)
    eval_gaps = g["eval"]["gaps"]
    w = Gaps("wildchat", lambda rng: rng.choice(eval_gaps), 0.0)
    prof = shared_profile("mlx-community/Llama-3.2-1B-Instruct-4bit") or DeviceProfile()
    cost = model_costs("1b")
    real = {}
    for f in ("policy_compare.csv", "policy_compare_b.csv"):
        for r in csv.DictReader(open(os.path.join(RESULTS, f))):
            real[(int(float(r["seed"])), float(r["pi0"]), r["policy"])] = r
    rows = []
    for (seed, pi0, pol), r in sorted(real.items()):
        if pol not in POLICIES:
            continue
        k = int(float(r["k"]))
        rng = random.Random(1000 * seed + int(pi0 * 100))
        for _ in range(k * 768 + 16):                 # the prompt and follow-up tokens drawn by policy_compare
            rng.randrange(1000, 128256 - 1000)
        fates, ages = draw_fates(rng, k, w, pi0)
        convs = [(768 + 1, a) for a in ages]          # 768 prompt tokens + 1 generated
        rel = decide(pol, convs, surv, prof, 32 * 1024, 0.6, fates)
        written, ttft = outcome(rel, convs, fates, cost, 32 * 1024)
        rows.append({"seed": seed, "pi0": pi0, "policy": pol, "n_return_real": int(float(r["n_return"])), "n_return_sim": len(ttft),
                     "written_real": float(r["written_mib"]), "written_sim": written / MiB,
                     "ttft_real": float(r["ttft_mean_ms"]), "ttft_sim": 1e3 * float(np.mean(ttft)) if ttft else 0.0})
    write_csv("sim_validation.csv", rows)
    assert all(r["n_return_real"] == r["n_return_sim"] for r in rows), "fates do not match the real runs"
    print(f"fates reproduced exactly in all {len(rows)} configurations")
    print(f"{'policy':16s} {'writes real':>11s} {'sim':>8s} | {'mean TTFT real':>14s} {'sim':>7s} | configs within 20% writes / 30 ms")
    for pol in POLICIES:
        rs = [r for r in rows if r["policy"] == pol]
        if not rs:
            continue
        ret = [r for r in rs if r["n_return_real"] > 0]
        wr, ws = sum(r["written_real"] for r in rs), sum(r["written_sim"] for r in rs)
        tr = sum(r["ttft_real"] * r["n_return_real"] for r in ret) / sum(r["n_return_real"] for r in ret)
        ts = sum(r["ttft_sim"] * r["n_return_real"] for r in ret) / sum(r["n_return_real"] for r in ret)
        okw = sum(abs(r["written_sim"] - r["written_real"]) <= 0.2 * max(r["written_real"], 8) for r in rs)
        okt = sum(abs(r["ttft_sim"] - r["ttft_real"]) <= 30 for r in ret)
        print(f"{pol:16s} {wr:9.0f} MiB {ws:6.0f} | {tr:11.0f} ms {ts:5.0f} | {okw}/{len(rs)}  {okt}/{len(ret)}")


# --------------------------------------------------------------------------- robustness

def run_scenario(tag, trials, w_true, surv, prof, cost, token_bytes, k=8, tokens=769, release=0.6, prof_noise=0.0, seed=0):
    rng = random.Random(seed)
    acc = {p: {"w": [], "t": [], "tmean": []} for p in POLICIES}
    for _ in range(trials):
        fates, ages = draw_fates(rng, k, w_true)
        convs = [(tokens, a) for a in ages]
        believed = prof
        if prof_noise > 0:                            # the policy's cost model is off by a random factor
            f = lambda: math.exp(rng.gauss(0, prof_noise))
            believed = DeviceProfile(alpha=prof.alpha * f(), beta=prof.beta * f(), read_bps=prof.read_bps * f(), write_bps=prof.write_bps * f())
        for p in POLICIES:
            written, ttft = outcome(decide(p, convs, surv, believed, token_bytes, release, fates), convs, fates, cost, token_bytes)
            acc[p]["w"].append(written / MiB)
            acc[p]["t"] += ttft
            acc[p]["tmean"].append(float(np.mean(ttft)) if ttft else np.nan)
    rows = []
    ref_w, ref_t = np.array(acc["lru+write"]["w"]), np.array(acc["lru+write"]["tmean"])
    slow = 2 * cost["base_s"] + 0.2                   # "noticeably slow": 0.2 s over twice the resident TTFT
    for p in POLICIES:
        wv, t, tm = np.array(acc[p]["w"]), np.array(acc[p]["t"]), np.array(acc[p]["tmean"])
        ok = ~np.isnan(tm) & ~np.isnan(ref_t)
        boot = np.random.default_rng(1).integers(0, len(wv), (400, len(wv)))
        ratio = wv[boot].sum(axis=1) / np.maximum(ref_w[boot].sum(axis=1), 1e-9)
        rows.append({
            "scenario": tag, "policy": p, "trials": trials,
            "writes_mib": float(wv.mean()), "writes_vs_all": float(wv.sum() / max(ref_w.sum(), 1e-9)),
            "writes_ratio_lo": float(np.quantile(ratio, 0.025)), "writes_ratio_hi": float(np.quantile(ratio, 0.975)),
            "ttft_mean_ms": 1e3 * float(t.mean()) if len(t) else 0.0, "ttft_p95_ms": 1e3 * float(np.quantile(t, 0.95)) if len(t) else 0.0,
            "p_slow_return": float((t > slow).mean()) if len(t) else 0.0,
            # share of trials in which the policy wrote less AND its mean TTFT stayed within 20 ms of write-everything
            "p_better_both": float(((wv[ok] < ref_w[ok]) & (tm[ok] <= ref_t[ok] + 0.020)).mean()) if ok.any() else 0.0,
            # share of trials in which it was more than 0.2 s slower on average
            "p_clearly_slower": float((tm[ok] > ref_t[ok] + 0.2).mean()) if ok.any() else 0.0,
        })
    return rows


def robustness(trials):
    W = workloads()
    prof1 = shared_profile("mlx-community/Llama-3.2-1B-Instruct-4bit") or DeviceProfile()
    cost1, cost8 = model_costs("1b"), model_costs("8b")
    prof8 = DeviceProfile(alpha=cost8["alpha"], beta=cost8["beta"], read_bps=prof1.read_bps, write_bps=prof1.write_bps)
    s_wc = fitted_survival(wildchat_gaps()["fit"], H)
    tb1, tb8 = 32 * 1024, 128 * 1024
    S = [  # tag, true workload, survival model, profile, true costs, token bytes, extra kwargs
        ("1B wildchat (as measured)", W["wildchat"], s_wc, prof1, cost1, tb1, {}),
        ("1B wildchat, 32 conversations", W["wildchat"], s_wc, prof1, cost1, tb1, {"k": 32}),
        ("1B wildchat, 3,072-token conversations", W["wildchat"], s_wc, prof1, cost1, tb1, {"tokens": 3073}),
        ("1B wildchat, release 30%", W["wildchat"], s_wc, prof1, cost1, tb1, {"release": 0.3}),
        ("1B wildchat, release 90%", W["wildchat"], s_wc, prof1, cost1, tb1, {"release": 0.9}),
        ("1B wildchat, cost model off by ~1.6x", W["wildchat"], s_wc, prof1, cost1, tb1, {"prof_noise": 0.5}),
        ("1B agent, model fitted on agent", W["agent"], survival_for(W["agent"]), prof1, cost1, tb1, {}),
        ("1B agent, model fitted on wildchat", W["agent"], s_wc, prof1, cost1, tb1, {}),
        ("1B bimodal, model fitted on bimodal", W["bimodal"], survival_for(W["bimodal"]), prof1, cost1, tb1, {}),
        ("1B bimodal, model fitted on wildchat", W["bimodal"], s_wc, prof1, cost1, tb1, {}),
        ("8B wildchat (costs partly assumed)", W["wildchat"], s_wc, prof8, cost8, tb8, {}),
        ("8B wildchat, 3,072-token conversations", W["wildchat"], s_wc, prof8, cost8, tb8, {"tokens": 3073}),
    ]
    rows = []
    for i, (tag, w, surv, prof, cost, tb, kw) in enumerate(S):
        rows += run_scenario(tag, trials, w, surv, prof, cost, tb, seed=100 + i, **kw)
        r = {x["policy"]: x for x in rows[-len(POLICIES):]}
        print(f"\n{tag}   (write-everything: {r['lru+write']['writes_mib']:.0f} MiB, mean TTFT {r['lru+write']['ttft_mean_ms']:.0f} ms)")
        for p in ("lru+write+q8", "value", "value+q8", "value+hint+q8", "discard", "oracle"):
            x = r[p]
            print(f"  {p:14s} writes {x['writes_vs_all'] * 100:5.1f}% [{x['writes_ratio_lo'] * 100:.0f}-{x['writes_ratio_hi'] * 100:.0f}]  "
                  f"TTFT mean {x['ttft_mean_ms']:6.0f} p95 {x['ttft_p95_ms']:6.0f} ms  slow returns {x['p_slow_return'] * 100:4.1f}%  "
                  f"better on both {x['p_better_both'] * 100:4.0f}%  clearly slower {x['p_clearly_slower'] * 100:4.0f}%")
    write_csv("sim_robustness.csv", rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--robustness", action="store_true")
    ap.add_argument("--trials", type=int, default=2000)
    a = ap.parse_args()
    c = measured_costs()
    print(f"measured on 1B: base TTFT {c['base_s'] * 1e3:.0f} ms, +{c['restore_s_per_mib'] * 1e3:.2f} ms per restored MiB, "
          f"recompute {c['alpha'] * 1e3:.2f} ms/token + {c['beta'] * 1e9:.0f} ns/token-pair")
    if a.validate:
        validate()
    if a.robustness:
        robustness(a.trials)
