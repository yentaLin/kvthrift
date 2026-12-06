"""Replay WildChat timing with synthetic concurrency, pressure events and end notices.

The CPU backend uses the production release policy, but models layer bytes and TTFT.
The optional MLX backend measures the same requests using deterministic synthetic tokens
of the trace-derived lengths. Both backends model serial, session-private requests.
"""

import argparse
from bisect import bisect_right
import csv
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
from itertools import product
import json
from pathlib import Path
import random
import tempfile
from types import SimpleNamespace

from engine.profile import load_profile
from policy.policy import ThriftPolicy
from policy.write_budget import WriteBudget
from engine.types import ChunkEntry, KVState, SwapStats, TOKENS_PER_CHUNK

from .common import MiB, PROFILES, RESULTS, WILDCHAT
from .wildchat_replay_trace import HORIZON_S, load_trace
from .policy_sim import measured_costs

MODEL = "mlx-community/Llama-3.2-1B-Instruct-4bit"
VARIANTS = ("q8-all", "hint-q8-all", "hint-q8-value", "hint-q8-value-ranked")
NOTICE_DELAY_S = 30
LAYERS, HEADS, DIM = 16, 8, 64


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


class ReplayPolicy(ThriftPolicy):
    def __init__(self, variant, survival, clock, write_budget):
        super().__init__(0, survival=survival, clock=clock, budget="fixed", store_fmt="q8",
                         admission="value" if "value" in variant else "always",
                         victim_order="value" if variant.endswith("-ranked") else "lru",
                         write_budget=write_budget)
        self.notified = set()

    def p_ctx(self, ctx, now):
        return 0.0 if ctx.ctx_id in self.notified else super().p_ctx(ctx, now)

    def admit(self, col, value):
        return not col.refs <= self.notified and super().admit(col, value)

    def candidate_key(self, candidate):
        return (not candidate.col.refs <= self.notified, *super().candidate_key(candidate))


@dataclass
class Column:
    start: int
    n: int
    refs: set
    entries: list = field(default_factory=lambda: [ChunkEntry() for _ in range(LAYERS)])
    probation: bool = False

    @property
    def dropped(self):
        return self.entries[0].state == KVState.DROPPED


class SimBackend:
    """Per-layer state and session-private column sealing used by the MLX prototype."""

    n_layers = LAYERS

    def __init__(self, profile, costs):
        self.kv = self.core = self
        self.profile, self.costs = profile, costs
        self.contexts, self.columns, self.on_write = {}, {}, None

    @staticmethod
    def cell_bytes(n):
        return 2 * HEADS * n * DIM * 2

    @staticmethod
    def q8_bytes(n):
        return 2 * HEADS * (n + 4) * DIM

    def cell_resident_bytes(self, col, layer):
        entry = col.entries[layer]
        if entry.state == KVState.RAW:
            return self.cell_bytes(col.n)
        return self.q8_bytes(col.n) if entry.state == KVState.COMPRESSED else 0

    def col_resident_bytes(self, col):
        return sum(self.cell_resident_bytes(col, i) for i in range(LAYERS))

    def resident_bytes(self):
        return sum(self.col_resident_bytes(col) for col in self.columns.values())

    def apply(self, action, col, layer=-1, stats=None):
        if action == "drop":
            stats.freed_bytes += self.col_resident_bytes(col)
            stats.dropped_cols += 1
            for entry in col.entries:
                entry.state, entry.backup = KVState.DROPPED, None
            return
        entry = col.entries[layer]
        resident = self.cell_resident_bytes(col, layer)
        if resident == 0:
            return
        if action == "compress" and entry.backup is None:
            if entry.state == KVState.RAW:
                entry.state = KVState.COMPRESSED
                stats.freed_bytes += resident - self.q8_bytes(col.n)
                stats.compressed += 1
            return
        if entry.backup is None:
            entry.backup = "q8" if entry.state == KVState.COMPRESSED else "f16"
            stats.written_bytes += resident
            self.on_write(resident)
            stats.stored += 1
        else:
            stats.stored_clean += 1
        entry.state = KVState.STORED
        stats.freed_bytes += resident

    @staticmethod
    def clear_cache():
        pass

    def request(self, cid, n, now):
        ctx = self.contexts.get(cid)
        if ctx is None:
            ctx = SimpleNamespace(ctx_id=cid, columns=[], running=False, reuse=0, evict_returns=0)
            self.contexts[cid] = ctx
        else:
            ctx.reuse += 1
        recomputed, restore_bytes, read_bytes, extra_s = 0, 0, 0, 0.0
        for col in ctx.columns:
            if col.dropped:
                recomputed += col.n
                extra_s += (self.costs["alpha"] * col.n
                            + self.costs["beta"] * col.n * (col.start + col.n / 2))
            for entry in col.entries:
                if entry.state == KVState.STORED:
                    read_bytes += self.q8_bytes(col.n) if entry.backup == "q8" else self.cell_bytes(col.n)
                if entry.state in (KVState.STORED, KVState.COMPRESSED):
                    restore_bytes += self.cell_bytes(col.n)
                entry.state = KVState.RAW
        extra_s += self.costs["restore_s_per_mib"] * restore_bytes / MiB
        start = 0
        if ctx.columns:
            tail = ctx.columns[-1]
            start = tail.start + tail.n
            if tail.n < TOKENS_PER_CHUNK and not any(e.backup for e in tail.entries):
                start = tail.start
                ctx.columns.pop()
                del self.columns[cid, start]
        while start < n:
            col = Column(start, min(TOKENS_PER_CHUNK, n - start), {cid})
            self.columns[cid, start] = col
            ctx.columns.append(col)
            start += col.n
        ctx.last_used = now
        return self.costs["base_s"] + extra_s, recomputed, read_bytes


def trace_events(sessions, args, seed):
    rng = random.Random(seed)
    picked = rng.sample(sessions, args.sessions)
    timelines, observed_until, events = {}, {}, []
    for cid, session in enumerate(picked):
        offset = rng.uniform(0, args.start_spread_s)
        times = tuple(offset + t for t in session.times)
        timelines[cid] = times
        observed_until[cid] = offset + session.observed_until
        for i, (t, n) in enumerate(zip(times, session.tokens)):
            if t <= args.duration_s:
                events.append((t, "request", cid, i, n))
    for t in range(args.pressure_every_s, args.duration_s + 1, args.pressure_every_s):
        actual = t - rng.uniform(0, args.pressure_every_s / 4)
        events.append((actual, "release", -1, -1, 0))
    return timelines, observed_until, events


def notice_events(timelines, observed_until, coverage, false_rate, seed, duration):
    rng = random.Random(seed)
    for cid, times in timelines.items():
        # At most one qualifying notice per turn. A reopened session invalidates its old notice.
        for i, t in enumerate(times):
            decision = t + NOTICE_DELAY_S
            draw = rng.random()
            if decision > duration:
                continue
            if i + 1 == len(times):
                if observed_until[cid] >= decision + HORIZON_S and draw < coverage:
                    yield decision, "notice", cid, i, 0
            elif times[i + 1] > decision and draw < false_rate:
                yield decision, "notice", cid, i, 0


def replay(backend, policy, clock, args, seed, variant, coverage, false_rate, trace):
    timelines, observed_until, base_events = trace
    events = list(base_events)
    if variant != "q8-all":
        events.extend(notice_events(timelines, observed_until, coverage, false_rate, seed, args.duration_s))
    events.sort()
    arm = dict(seed=seed, policy=variant, coverage=coverage, false_rate=false_rate)
    rows, predictions = [], []
    requests, lengths = {}, {}
    for t, kind, cid, turn, n in events:
        clock.t = t
        if kind == "notice":
            if requests.get(cid) == turn:
                policy.notified.add(cid)
            continue
        if kind == "request":
            policy.notified.discard(cid)
            ctx = backend.kv.contexts.get(cid)
            restored = sum(col.n for col in ctx.columns for entry in col.entries
                           if entry.state == KVState.STORED) / backend.kv.n_layers if ctx else 0
            ttft, recompute, read_bytes = backend.request(cid, n, t)
            rows.append(dict(arm, event=kind, t=t, session=cid, turn=turn, ttft_ms=ttft * 1000,
                             prefix_tokens=lengths.get(cid, 0), recomputed_tokens=recompute,
                             restored_token_equivalents=restored, read_bytes=read_bytes))
            requests[cid], lengths[cid] = turn, n
            continue
        # In each event, compare all arms at the same target resident budget.
        full = backend.kv.cell_bytes(sum(lengths.values())) * backend.kv.n_layers
        budget = int(full * (1 - args.release_fraction))
        before = backend.kv.resident_bytes()
        release = max(0, before - budget)
        for sid in requests:
            times = timelines[sid]
            at = bisect_right(times, t)
            outcome = at < len(times) and times[at] <= t + HORIZON_S
            if outcome or observed_until[sid] >= t + HORIZON_S:
                ctx = backend.kv.contexts[sid]
                predictions.append(dict(arm, t=t, session=sid, p=policy.p_ctx(ctx, t), returned=int(outcome),
                                        notified=int(sid in policy.notified)))
        stats = policy.release(backend, release, t) if release else SwapStats()
        after = backend.kv.resident_bytes()
        rows.append(dict(arm, event=kind, t=t, budget_bytes=budget, requested_bytes=release,
                         released_bytes=stats.freed_bytes, written_bytes=stats.written_bytes,
                         resident_bytes=after, shortfall_bytes=max(0, after - budget)))
    return rows, predictions


def live_backend(profile, temp, write_limit):
    from engine import MacKVEngine

    engine = MacKVEngine(MODEL, store_dir=str(temp), profile=profile, auto_profile=False)
    if (engine.kv.n_layers, engine.kv.kv_heads, engine.kv.head_dim) != (LAYERS, HEADS, DIM):
        raise RuntimeError("Unexpected 1B KV geometry")
    synthetic = {}

    def request(cid, n, now):
        toks, rng = synthetic.setdefault(cid, ([], random.Random(cid)))
        toks.extend(rng.randrange(1000, engine.model.args.vocab_size - 1000) for _ in range(n - len(toks)))
        result = engine.generate_from_prompt(cid, toks, max_tokens=1, stop=False)
        engine.kv.contexts[cid].last_used = now
        return result.ttft_s, result.swapin.recomputed_tokens, result.swapin.read_bytes

    def attach(policy):
        policy.attach(engine)
        original = engine.core.apply

        def apply(action, col, layer=-1, stats=None):
            nbytes = policy.store_bytes(engine.kv, col, layer) if action == "store" else 0
            if engine.kv.written_bytes + nbytes > write_limit:
                raise RuntimeError("Replay KV write limit reached")
            return original(action, col, layer, stats)

        engine.core.apply = apply

    return engine, SimpleNamespace(kv=engine.kv, core=engine.core, profile=profile, request=request), attach


def save_csv(path, rows):
    columns = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trace", type=Path, default=Path(WILDCHAT))
    p.add_argument("--tokenizer", type=Path, required=True)
    p.add_argument("--profile", type=Path, default=Path(PROFILES, "device_profile_Llama-3.2-1B-Instruct-4bit.json"))
    p.add_argument("--backend", choices=("sim", "mlx"), default="sim")
    p.add_argument("--trials", type=int, default=24)
    p.add_argument("--seed", type=int, default=42, help="Seed for selecting the held-out trace pool")
    p.add_argument("--first-trial", type=int, help="Starting trial seed (defaults to --seed)")
    p.add_argument("--sessions", type=int, default=8)
    p.add_argument("--pool-size", type=int, default=256)
    p.add_argument("--max-tokens", type=int, default=4096)
    p.add_argument("--duration-s", type=int, default=3600)
    p.add_argument("--start-spread-s", type=int, default=1200)
    p.add_argument("--pressure-every-s", type=int, default=300)
    p.add_argument("--release-fraction", type=float, default=0.20)
    p.add_argument("--coverage", type=float, nargs="+", default=[0, .25, .5, .75, 1])
    p.add_argument("--false-rate", type=float, nargs="+", default=[0, .05, .10])
    p.add_argument("--policies", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    p.add_argument("--max-write-gb", type=float, default=5)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    if (not 1 <= args.sessions <= args.pool_size or args.trials < 1 or args.max_tokens < 2
            or args.pressure_every_s < 1 or args.duration_s < max(args.start_spread_s, args.pressure_every_s)
            or not 0 < args.release_fraction <= 1 or args.max_write_gb <= 0
            or any(not 0 <= n <= 1 for n in args.coverage + args.false_rate)):
        p.error("Invalid replay size, time, rate or write limit")
    profile = load_profile(args.profile)
    if profile is None or profile.model != MODEL:
        p.error("Provide the measured profile for " + MODEL)
    costs = measured_costs()
    survival, sessions = load_trace(args.trace, args.tokenizer, pool_size=args.pool_size,
                                    max_tokens=args.max_tokens, seed=args.seed)
    if len(sessions) < args.sessions:
        p.error(f"Only {len(sessions)} eligible WildChat sessions")
    out = args.out or Path(RESULTS, datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_replay_" + args.backend)
    out.mkdir(parents=True, exist_ok=False)
    meta = {**vars(args), "eligible_pool": len(sessions), "horizon_s": HORIZON_S,
            "notice_delay_s": NOTICE_DELAY_S, "fit_gaps": len(survival.gaps),
            "fit_observed_last_turns": survival.n_ended,
            "profile_sha256": sha256(args.profile), "trace_sha256": sha256(args.trace),
            "tokenizer_sha256": sha256(args.tokenizer),
            "timing_input_sha256": sha256(Path(RESULTS, "restore_vs_recompute_1b.csv"))}
    (out / "meta.json").write_text(json.dumps(meta, indent=2, default=str) + "\n")
    arms = [(v, c, f) for v in args.policies for c, f in
            ([(0, 0)] if v == "q8-all" else product(args.coverage, args.false_rate))]
    rows, predictions, written_live = [], [], 0
    try:
        first_trial = args.seed if args.first_trial is None else args.first_trial
        for seed in range(first_trial, first_trial + args.trials):
            trace = trace_events(sessions, args, seed)
            order = arms.copy()
            random.Random(seed).shuffle(order)
            for variant, coverage, false_rate in order:
                clock = SimpleNamespace(t=0)
                now = lambda: clock.t
                policy = ReplayPolicy(variant, survival, now, WriteBudget(clock=now))
                if args.backend == "sim":
                    backend = SimBackend(profile, costs)
                    policy.attach(backend)
                    r, pr = replay(backend, policy, clock, args, seed, variant, coverage, false_rate, trace)
                else:
                    with tempfile.TemporaryDirectory(prefix="kvthrift-replay-") as store:
                        cap = int(args.max_write_gb * 2**30) - written_live
                        if cap <= 0:
                            raise RuntimeError("Replay KV write limit reached")
                        engine, backend, attach = live_backend(profile, store, cap)
                        attach(policy)
                        try:
                            r, pr = replay(backend, policy, clock, args, seed, variant, coverage, false_rate, trace)
                        finally:
                            written_live += engine.kv.written_bytes
                            engine.close()
                rows.extend(r)
                predictions.extend(pr)
    finally:
        save_csv(out / "events.csv", rows)
        save_csv(out / "predictions.csv", predictions)
    print(out)


if __name__ == "__main__":
    main()
