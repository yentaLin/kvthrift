"""Real memory pressure for 1a: our MLX engine serving WildChat conversations.

    python -m benchmarks.pressure.llm_load --model mlx-community/Llama-3.1-8B-Instruct-4bit \\
        --out results/runs/pressure/real/<run>/llm.csv

WildChat (allenai/WildChat, public) conversations are replayed in the engine with no release
policy, so every conversation's KV stays resident and memory use grows with real text.
`--active` conversations are interleaved turn by turn; when one ends, the next starts.  Each turn
resends the conversation so far (the real user and assistant text, chat template) and generates
`--gen-tokens` tokens: the KV holds the real replies, not the generated ones.  By default there is
no think time between turns: the replay compresses time to build pressure inside one run.

--think fixed|wildchat gives every conversation a think time after each of its turns (--think-s, or
a WildChat inter-turn gap times --think-scale, clipped to [--think-min-s, --think-max-s]; gaps from
benchmarks/pressure/traces/wildchat_gaps.json, the "eval" half, seeded).  The engine runs whichever active
conversation is ready first and waits when none is; while it waits, the batch controller checks
every --check-s (the engine is idle: a safe point).  A new conversation is ready when its slot frees.

--clear-cache (default on since 2026-11-29) hands MLX's buffer cache back to macOS after every turn,
for every policy.  Before, only a release did that, so a run without a policy kept up to ~3 GB of
freed buffers in its footprint and a policy run got part of its benefit from the clear alone
.  clear_s in --out is the time it took.

Loads the model, prints "ready <pid>", then waits for a line "go" on stdin and replays until
SIGTERM, or until the conversations run out.  One row per turn in --out.  The KV store
(--store-dir, else a temporary directory) is deleted on exit; with no policy nothing should be
written there, and --max-write-gb caps it anyway.  run_real deletes it too, in case this process
was killed.  MLX runs only in this process's main thread.
"""

import argparse
import csv
import math
import os
import random
import shutil
import signal
import sys
import tempfile
import time

from engine import osmem

from . import agent_trace
from .returns import CONV_BASE, ROLE_CHAT, ROLE_PREFILL, ROLE_RETURN, AppFreeWatch, leval_returns

HERE = os.path.dirname(os.path.abspath(__file__))
from benchmarks.paths import PROFILES
WILDCHAT = os.environ.get("WILDCHAT_PARQUET", os.path.join(
    HERE, "..", "..", "data", "wildchat", "data", "train-00000-of-00014.parquet"))
FIELDS = ["t_mono", "conv", "conv_hash", "turn", "prompt_tokens", "new_tokens", "ctx_tokens",
          "kv_resident_mib", "footprint_mib", "ttft_s", "total_s",
          "t_start", "avail_mib", "need_mib", "deficit_mib", "freed_mib", "written_mib", "release_s",
          "restore_read_mib", "stall_s", "recomputed_tokens", "wait_s", "think_s", "clear_s", "since_release_s",
          "kv_full_mib", "kv_stored_mib", "kv_dropped_mib", "role",
          "conv_resident_mib", "conv_stored_mib", "conv_dropped_mib", "conv_full_mib",
          "kv_volatile_mib", "volatile_kept_cols", "volatile_purged_cols", "volatile_reclaim_s"]
GAPS = os.environ.get("WILDCHAT_GAPS", os.path.join(HERE, "traces", "wildchat_gaps.json"))


def kv_state_mib(kv) -> dict:
    """Where the conversations' KV is: in memory, only on the SSD (STORED), or gone (DROPPED, to be
    recomputed).  kv_full = all of it, as if every cell were in memory (each shared column once)."""
    from engine.types import KVState
    stored = dropped = 0
    for col in kv.columns.values():
        cell = kv.cell_bytes(col.n)
        for e in col.entries:
            if e.state == KVState.STORED:
                stored += cell
            elif e.state == KVState.DROPPED:
                dropped += cell
    return {"kv_full_mib": kv.full_bytes() / 2**20, "kv_stored_mib": stored / 2**20, "kv_dropped_mib": dropped / 2**20,
            "kv_volatile_mib": kv.volatile_bytes() / 2**20}


def ctx_state_mib(kv, ctx) -> dict:
    """One conversation's KV: resident (RAW or compressed), only on the SSD, dropped, and all of it
    (shared columns count for every conversation that holds them)."""
    from engine.types import KVState
    res = stored = dropped = full = 0
    for col in ctx.columns:
        cell = kv.cell_bytes(col.n)
        for i, e in enumerate(col.entries):
            full += cell
            if e.state == KVState.STORED:
                stored += cell
            elif e.state == KVState.DROPPED:
                dropped += cell
            else:
                res += kv.cell_resident_bytes(col, i)
    return {"resident_mib": res / 2**20, "stored_mib": stored / 2**20, "dropped_mib": dropped / 2**20,
            "full_mib": full / 2**20}


class ReleaseLog:
    """Per-conversation release history: wraps the policy call that releases KV and
    writes one row per conversation it changed to releases.csv:
        t_mono, ctx, freed_mib, to_ssd_mib, dropped_mib (what this call did to it),
        resident_mib, stored_mib, dropped_total_mib, full_mib (its state afterwards)
        shared_freed_mib: the part of freed_mib in columns other conversations also hold (shared
        prefix); a shared column released once appears in the row of every conversation holding it
    The checks log only how many conversations a release touched; this says which, when and how much."""

    FIELDS = ["t_mono", "ctx", "freed_mib", "to_ssd_mib", "dropped_mib", "resident_mib", "stored_mib",
              "dropped_total_mib", "full_mib", "shared_freed_mib"]

    def __init__(self, eng, policy, method: str, path: str):
        self.eng, self.f = eng, open(path, "w", newline="")
        self.w = csv.DictWriter(self.f, fieldnames=self.FIELDS)
        self.w.writeheader()
        self.f.flush()
        orig = getattr(policy, method)

        def wrapped(*args, **kw):
            kv = self.eng.kv
            before = {cid: ctx_state_mib(kv, c) for cid, c in kv.contexts.items()}
            shared = lambda c: sum(kv.col_resident_bytes(x) for x in c.columns if len(x.refs) > 1) / 2**20
            sh_before = {cid: shared(c) for cid, c in kv.contexts.items()}
            out = orig(*args, **kw)
            t = time.monotonic()
            for cid, c in kv.contexts.items():
                b, a = before.get(cid), ctx_state_mib(kv, c)
                if b is None or a["resident_mib"] >= b["resident_mib"] - 1e-6:
                    continue
                self.w.writerow({"t_mono": t, "ctx": cid, "freed_mib": b["resident_mib"] - a["resident_mib"],
                                 "to_ssd_mib": max(0.0, a["stored_mib"] - b["stored_mib"]),
                                 "dropped_mib": max(0.0, a["dropped_mib"] - b["dropped_mib"]),
                                 "resident_mib": a["resident_mib"], "stored_mib": a["stored_mib"],
                                 "dropped_total_mib": a["dropped_mib"], "full_mib": a["full_mib"],
                                 "shared_freed_mib": max(0.0, sh_before.get(cid, 0.0) - shared(c))})
            self.f.flush()
            return out

        setattr(policy, method, wrapped)          # instance attribute: the policy's own calls go through it


class DeficitRule:
    """The MiB-deficit release rule, checked before every turn.

        need      = KV of the turn's new tokens + transient   (the engine knows the new tokens:
                    the prompt minus the prefix the conversation already holds)
        deficit   = need + reserve - (avail - floor)
        release   = deficit, from idle conversations (not the one about to run), oldest first,
                    written to the SSD (ThriftPolicy, admission "always"); it comes back by a
                    restore when its conversation returns

    avail is read from the last row the 1a sampler wrote (signals.csv), so the sampler stays the
    only caller of host_statistics64.  With policy "none" the deficit is computed and logged and
    nothing is released."""

    def __init__(self, eng, signals: str, policy: str, reserve_mib: float, transient_mib: float, floor_frac: float):
        from policy.policy import ThriftPolicy
        from .run_control import SamplerTail
        self.eng, self.policy_name = eng, policy
        self.reserve, self.transient, self.floor_frac = reserve_mib, transient_mib, floor_frac
        self.tail = SamplerTail(signals)
        self.policy = None
        if policy == "deficit":
            self.policy = ThriftPolicy(0, budget="fixed", admission="always", victim_order="lru")
            self.policy.attach(eng)               # charges SSD writes to the policy's write budget

    def before(self, ctx_id: str, toks: list) -> dict:
        row = self.tail.poll()
        if row is None:
            return {}
        page = int(row["page_size"])
        avail = (int(row["free_count"]) + int(row["inactive_count"])) * page / 2**20
        total = int(row["total_pages"]) * page / 2**20
        ctx = self.eng.kv.contexts.get(ctx_id)
        held = 0
        if ctx is not None:
            for a, b in zip(ctx.tokens, toks):
                if a != b:
                    break
                held += 1
        need = (len(toks) - held) * self.eng.kv.token_bytes / 2**20 + self.transient
        deficit = need + self.reserve - (avail - self.floor_frac * total)
        out = {"avail_mib": avail, "need_mib": need, "deficit_mib": deficit, "freed_mib": 0.0,
               "written_mib": 0.0, "release_s": 0.0}
        if self.policy is not None and deficit > 0:
            exclude = frozenset(id(c) for c in ctx.columns) if ctx is not None else frozenset()
            t0 = time.perf_counter()
            st = self.policy.release(self.eng, int(deficit * 2**20), time.time(), exclude=exclude)
            out.update(freed_mib=st.freed_bytes / 2**20, written_mib=st.written_bytes / 2**20,
                       release_s=time.perf_counter() - t0)
        return out


class BatchController:
    """batch_rule.BatchRule in the engine: policy "watermark" (release at the line), "ttx" (also
    start one batch early when TTX <= L) or "dynamic" (extra reserve of min(Q, r * H)).  Checked at
    safe points only: before every turn and, while every conversation thinks, every --check-s.
    Releases use the same ThriftPolicy path as DeficitRule (admission "always", least recently used
    conversation first).  With --protect-s, conversations used in the last protect_s seconds are
    not released (ThriftPolicy.protected), for every batch policy alike.  Every check is logged to
    --checks; each turn logs how long ago its conversation was last released (since_release_s), so
    the analysis can count KV read back soon after it was released.

    --release-to-volatile: every release makes its columns purgeable instead of freeing them
    (policy.ThriftPolicy).  avail then counts our purgeable KV as free, because macOS purges it
    when it needs pages, before it swaps (seed-1 volatile run, 2026-12-03: of 1,735 MiB swapped,
    89 MiB while we held purgeable KV, and macOS had already purged it then).  avail_os_mib is the
    plain free + inactive; swap_delta_mib the swap since the previous check, to verify this."""

    FIELDS = ["t_mono", "kind", "mode", "ctx", "avail_mib", "own_mib", "need_mib", "M_mib", "r_mibps", "r_slopes", "ttx_s",
              "L_s", "extra_mib", "extra_batches", "base_release_mib", "extra_released_mib", "projected_need_mib", "releasable_mib", "protected_mib",
              "shortfall_mib", "cannot_keep_up", "reason", "release_mib", "freed_mib", "written_mib", "release_s",
              "released_ctxs", "level", "need_full_mib", "weights_loaded_mib", "weights_unloaded_mib",
              "weights_out_mib", "unload_s", "weights_blocked", "weights_reloaded_mib", "resumed_without_room",
              "stored_cells", "stored_clean_cells", "dropped_cols", "write_price_s_per_gib",
              "kv_resident_after_mib", "kv_full_mib", "kv_stored_mib", "kv_dropped_mib",
              "transient_mib", "weights_deferred_mib",
              "kv_volatile_mib", "parked_cols", "park_s", "volatile_purged_cols",
              "avail_os_mib", "swap_delta_mib"]

    def __init__(self, eng, signals: str, policy: str, checks_path: str, protect_s: float = 0.0,
                 victim_order: str = "lru", admission: str = "always", survival=None, write_budget=None,
                 release_to_volatile: bool = False, **kw):
        from policy.policy import ThriftPolicy
        from .run_control import SamplerTail
        self.eng, self.tail = eng, SamplerTail(signals)
        self.rule = None                          # built at the first check (needs total RAM from the sampler)
        self.kw, self.policy_name = kw, policy
        # how much and when: our rule (batch_rule).  Which KV block and what to do with it: lru + always
        # store (the default), or KVThrift's block value (victim_order / admission "value")
        self.policy = ThriftPolicy(0, budget="fixed", admission=admission, victim_order=victim_order,
                                   survival=survival, write_budget=write_budget,
                                   protect_s=protect_s if protect_s > 0 else None,
                                   release_to_volatile=release_to_volatile)
        self.release_to_volatile = release_to_volatile
        eng.kv.volatile_free = release_to_volatile
        self.prev_swapouts = None
        self.policy.attach(eng)
        self.last_release = {}                    # ctx_id -> time.monotonic() of the last release that hit it
        self.prev_w_out = 0.0                     # weights out at the previous check: a drop means they came back
        self.resumed_without_room = 0             # turns that reloaded weights after --resume-wait-s ran out
        self.log = open(checks_path, "w", newline="")
        self.w = csv.DictWriter(self.log, fieldnames=self.FIELDS)
        self.w.writeheader()
        self.decode_s = 0.0                       # last turn's time after the first token
        self.fixed_kv_mib = None                  # set by main for the fixed-budget ablation
        self.avail_signal = "free_inactive"       # set by main: "conservative" counts only file-backed inactive pages

    def turn_s(self, new_tokens: int) -> float:
        """Expected time to the next safe point if a turn with new_tokens starts now."""
        return self.eng.profile.alpha * new_tokens + self.decode_s

    def check(self, kind: str, ctx_id: str = None, new_tokens: int = 0, dt_next_s: float = 1.0,
              context_tokens: int = 0) -> dict:
        from policy.watermark import BatchRule
        row = self.tail.poll()
        if row is None:
            return {}
        page = int(row["page_size"])
        if self.rule is None:
            self.rule = BatchRule(self.policy_name, int(row["total_pages"]) * page / 2**20, **self.kw)
        inactive = int(row["inactive_count"])
        if self.avail_signal == "conservative" and row.get("external_page_count") not in (None, ""):
            # only file-backed inactive pages can be dropped without a write; inactive anonymous pages
            # must be compressed or swapped (2026-12-03: 'free + inactive' stayed above the line while
            # macOS swapped 1.6 GiB in the value-order seed 1 run)
            inactive = min(inactive, int(row["external_page_count"]))
        avail = (int(row["free_count"]) + inactive) * page / 2**20
        avail_os = avail
        kv = self.eng.kv
        purged = kv.refresh_volatile() if kv.regions else 0
        swapouts = int(row["swapouts"]) if row.get("swapouts") not in (None, "") else None
        swap_delta = (0.0 if swapouts is None or self.prev_swapouts is None
                      else max(0, swapouts - self.prev_swapouts) * page / 2**20)
        self.prev_swapouts = swapouts
        if self.release_to_volatile:
            avail += kv.volatile_bytes() / 2**20  # purgeable: macOS takes it when it needs pages
        w_loaded, w_out = self.weights_mib()
        reloaded = max(0.0, self.prev_w_out - w_out)
        if reloaded > 0:                          # a turn brought weight layers back: no new unload for a while
            self.rule.weights_reloaded(time.monotonic())
        own = kv.resident_bytes() / 2**20 + w_loaded      # our own memory: KV and the weight layers we manage
        now = time.monotonic()
        ctx = kv.contexts.get(ctx_id) if ctx_id else None
        running = {id(c) for c in ctx.columns} if ctx is not None else set()
        protected = self.policy.protected_columns(self.eng, time.time(), allow=False)   # engine clock: time.time
        exclude = set(protected) | running
        releasable = sum(kv.col_resident_bytes(c) for c in kv.columns.values() if id(c) not in exclude) / 2**20
        protected_mib = sum(kv.col_resident_bytes(c) for c in protected.values() if id(c) not in running) / 2**20
        out = self.rule.check(now, avail, own, new_tokens * kv.token_bytes / 2**20, dt_next_s, releasable,
                              protected_mib, w_loaded, context_tokens)
        out.update(t_mono=now, kind=kind, mode=self.rule.mode + ("+tiers" if self.rule.tiers else ""), ctx=ctx_id,
                   freed_mib=0.0, written_mib=0.0, release_s=0.0, released_ctxs=0, extra_released_mib=0.0,
                   protected_mib=protected_mib, weights_loaded_mib=w_loaded, weights_unloaded_mib=0.0,
                   weights_out_mib=w_out, unload_s=0.0, weights_reloaded_mib=reloaded, weights_deferred_mib=0.0,
                   resumed_without_room=self.resumed_without_room)
        if kind == "turn" and out.get("weights_mib", 0) > 0:
            # the turn about to run needs every weight layer: unloading now only makes it reload them at
            # once.  Weights are unloaded at idle checks only; the turn check releases KV.
            out["weights_deferred_mib"], out["weights_mib"] = out["weights_mib"], 0.0
        if self.fixed_kv_mib is not None:         # fixed budget: ignore the watermark, cap our own KV
            out["release_mib"] = min(releasable, max(0.0, kv.resident_bytes() / 2**20 - self.fixed_kv_mib))
        if out.get("include_protected"):          # level 3: only the running conversation is kept
            exclude = running
        if out.get("whole_conversations"):        # level 2: round up to whole conversations
            out["release_mib"] = self.round_to_conversations(out["release_mib"], exclude)
        changed = False
        if out["release_mib"] > 0:
            before = {cid: kv.resident_bytes(c) for cid, c in kv.contexts.items()}
            t0 = time.perf_counter()
            st = self.policy.release(self.eng, int(out["release_mib"] * 2**20), time.time(), exclude=frozenset(exclude))
            out.update(freed_mib=st.freed_bytes / 2**20, written_mib=st.written_bytes / 2**20,
                       release_s=time.perf_counter() - t0)
            out.update(stored_cells=st.stored, stored_clean_cells=st.stored_clean, dropped_cols=st.dropped_cols,
                       parked_cols=st.parked_cols,
                       write_price_s_per_gib=self.policy.write_budget.shadow_price() * 2**30)
            if out.get("extra_batches"):          # what the trend actually freed beyond the watermark's share
                out["extra_released_mib"] = max(0.0, out["freed_mib"] - out["base_release_mib"])
            hit = [cid for cid, c in kv.contexts.items() if kv.resident_bytes(c) < before.get(cid, 0)]
            for cid in hit:
                self.last_release[cid] = now
            out["released_ctxs"] = len(hit)
            changed = st.freed_bytes > 0          # nothing freed: our memory did not change, the interval stays usable
        if out.get("weights_mib", 0) > 0 and self.eng.weights is not None and self.eng.weights.supported:
            wm = self.eng.weights
            layer_mib = max(wm.layer_bytes) / 2**20
            t0 = time.perf_counter()
            freed = wm.unload_layers(math.ceil(out["weights_mib"] / layer_mib))   # rear layers first, writes nothing
            self.eng.core.clear_cache()
            out.update(weights_unloaded_mib=freed / 2**20, unload_s=time.perf_counter() - t0,
                       weights_out_mib=self.weights_mib()[1])
            changed = changed or freed > 0
        out.update(parked_cols=out.get("parked_cols", 0), park_s=0.0, volatile_purged_cols=purged, avail_os_mib=avail_os,
                   swap_delta_mib=swap_delta)
        if changed:
            self.rule.released()
        self.prev_w_out = self.weights_mib()[1]
        out.update(kv_resident_after_mib=kv.resident_bytes() / 2**20, **kv_state_mib(kv))
        self.w.writerow({k: out.get(k) for k in self.FIELDS})
        self.log.flush()
        return out

    def weights_mib(self) -> tuple:
        """(loaded, unloaded) MiB of the weight layers the engine manages (0, 0 without a WeightManager)."""
        wm = self.eng.weights
        if wm is None or not wm.supported:
            return 0.0, 0.0
        out = sum(b for b, u in zip(wm.layer_bytes, wm.unloaded) if u) / 2**20
        return sum(wm.layer_bytes) / 2**20 - out, out

    def round_to_conversations(self, need_mib: float, exclude: set) -> float:
        """Level 2: take whole idle conversations, oldest first, until need is covered; the last
        one is taken whole only when what would be left of it is at most one batch."""
        kv, got = self.eng.kv, 0.0
        for c in sorted(kv.contexts.values(), key=lambda c: c.last_used):
            if c.running or any(id(col) in exclude for col in c.columns):
                continue
            res = sum(kv.col_resident_bytes(col) for col in c.columns if len(col.refs) == 1) / 2**20
            if res <= 0:
                continue
            if got + res <= need_mib or res - (need_mib - got) <= self.rule.batch_mib:
                got += res
            else:
                got = need_mib
            if got >= need_mib:
                break
        return max(got, need_mib)

    def hold_for_weights(self, max_s: float, check_s: float, stop: dict) -> float:
        """After weights were unloaded, wait (checking) until there is room to bring them back."""
        t0 = time.monotonic()
        while not stop["now"] and self.rule is not None and time.monotonic() - t0 < max_s:
            row = self.tail.poll()
            _, w_out = self.weights_mib()
            if row is None or w_out <= 0:
                break
            page = int(row["page_size"])
            if self.rule.resume_ok((int(row["free_count"]) + int(row["inactive_count"])) * page / 2**20, w_out):
                return time.monotonic() - t0
            time.sleep(check_s)
            self.check("hold", None, 0, check_s)
        if self.weights_mib()[1] > 0 and not stop["now"]:
            # out of patience: the turn will bring the weights back without room; the cooldown after the
            # reload keeps the controller from unloading them again right away
            self.resumed_without_room += 1
        return time.monotonic() - t0

    def before(self, ctx_id: str, toks: list) -> dict:
        ctx = self.eng.kv.contexts.get(ctx_id)
        held = 0
        if ctx is not None:
            for a, b in zip(ctx.tokens, toks):
                if a != b:
                    break
                held += 1
        n_new = len(toks) - held
        since = time.monotonic() - self.last_release[ctx_id] if ctx_id in self.last_release else None
        out = self.check("turn", ctx_id, n_new, self.turn_s(n_new), context_tokens=len(toks))
        return {"avail_mib": out.get("avail_mib"), "need_mib": out.get("need_mib"),
                "deficit_mib": -out["M_mib"] if out else None, "freed_mib": out.get("freed_mib", 0.0),
                "written_mib": out.get("written_mib", 0.0), "release_s": out.get("release_s", 0.0),
                "since_release_s": since}

    def after(self, r):
        self.decode_s = max(0.0, r.total_s - r.ttft_s)

    def wait(self, seconds: float, check_s: float, stop: dict):
        """Think time: sleep, checking every check_s (the engine is idle: a safe point)."""
        end = time.monotonic() + seconds
        while not stop["now"]:
            left = end - time.monotonic()
            if left <= 0:
                break
            time.sleep(min(check_s, left))
            self.check("idle", None, 0, check_s)


class SamplerLevel:
    """PressureMonitor stand-in for MzFixedStepPolicy: the macOS pressure level from the last row the
    1a sampler wrote, so the sampler stays the only caller of the system counters."""

    def __init__(self, tail):
        self.tail = tail
        self.last = None

    def sample(self):
        from policy.pressure import PressureSignal
        row = self.tail.poll()
        level = int(row["level"]) if row is not None else 1
        self.last = PressureSignal(t=time.time(), level=level)
        return self.last


class MzController:
    """"mzCache-style fixed-step release on MLX": policy.MzFixedStepPolicy, the
    baseline the agent replay already used, behind the same WildChat + other-app entry as the batch
    controller.  It reacts to the macOS pressure level, as mzCache reacts to onTrimMemory: when the
    level rises to warning (2) it owes 15 % of the full KV size, at critical (4) 25 %, once per episode
    (back to normal re-arms it); what it owes is released from the least recently used conversation,
    each conversation's cells rear layers first.  Differences from mzCache, kept the same as our
    policies so the comparison is about when and how much: KV is written to the SSD as FP16 (engine
    compression "none": no 8-bit compression in memory), and weights stay resident.  With --compression q8
    (strategy mzcache_full) releases follow mzCache's own order instead: 8-bit in RAM first, then the SSD;
    weights still stay resident (the engine serves turns back to back, so unloaded weights would be
    reloaded by the next turn).  It is run where
    the engine itself runs maintenance (after every turn) and at the idle checks while every
    conversation thinks.  Each run is logged to --checks with the batch controller's columns."""

    def __init__(self, eng, signals: str, checks_path: str, step_warn: float = 0.15, step_critical: float = 0.25):
        from policy.policy import MzFixedStepPolicy
        from .run_control import SamplerTail
        self.eng, self.tail = eng, SamplerTail(signals)
        self.monitor = SamplerLevel(self.tail)
        self.policy = MzFixedStepPolicy(monitor=self.monitor, step_warn=step_warn, step_critical=step_critical,
                                        store_fmt="f16")
        self.policy.attach(eng)
        self.log = open(checks_path, "w", newline="")
        self.w = csv.DictWriter(self.log, fieldnames=BatchController.FIELDS + ["pressure_level", "mz_event"],
                                restval="")
        self.w.writeheader()

    def check(self, kind: str) -> dict:
        kv = self.eng.kv
        t0 = time.perf_counter()
        n_log = len(self.policy.log)
        st = self.policy.maintain(self.eng, time.time())
        row = self.tail.last
        avail = ((int(row["free_count"]) + int(row["inactive_count"])) * int(row["page_size"]) / 2**20
                 if row is not None else None)
        ev = self.policy.log[-1] if len(self.policy.log) > n_log else None
        out = {"t_mono": time.monotonic(), "kind": kind, "mode": "mzcache", "avail_mib": avail,
               "own_mib": kv.resident_bytes() / 2**20, "pressure_level": self.monitor.last.level if self.monitor.last else None,
               "mz_event": int(ev["event"]) if ev else 0,
               "reason": ("mz_event" if ev and ev["event"] else "mz_owed") if st is not None else "hold",
               "release_mib": ev["need"] / 2**20 if ev else 0.0,
               "freed_mib": st.freed_bytes / 2**20 if st else 0.0, "written_mib": st.written_bytes / 2**20 if st else 0.0,
               "release_s": time.perf_counter() - t0 if st else 0.0}
        out.update(kv_resident_after_mib=kv.resident_bytes() / 2**20, **kv_state_mib(kv))
        self.w.writerow({k: out.get(k, "") for k in self.w.fieldnames})
        self.log.flush()
        return out

    def before(self, ctx_id: str, toks: list) -> dict:
        return {}

    def after(self, r):
        self.check("turn_end")

    def wait(self, seconds: float, check_s: float, stop: dict):
        end = time.monotonic() + seconds
        while not stop["now"]:
            left = end - time.monotonic()
            if left <= 0:
                break
            time.sleep(min(check_s, left))
            self.check("idle")


def kvthrift_parts(a) -> dict:
    """KVThrift's return model and write budget for value-based block choice.

    The return model is fitted to the WildChat gaps ("eval" half, as make_think) times --think-scale,
    raised to --think-min-s but NOT clipped at --think-max-s: only the replay's think times are capped.
    Until 2026-12-03 the model was also clipped at --think-max-s (60 s), so it held that no conversation
    ever returns after 60 s idle (p = 0) although 18% of the scaled gaps are longer; KVThrift then dropped
    the long conversations whenever they were released after > 60 s idle (warm seeds 1-2: 9.5 and 21 s
    return TTFT).  The share of conversations that end comes from the same file.  The horizon H is the KVThrift default (1800 s
    of real time) times the same scale.  The write budget holds --max-write-gb for this run (the
    agent replay did the same), so writing gets dearer as the run's SSD cap comes closer."""
    from policy.write_budget import WriteBudget
    budget = WriteBudget(bytes_per_day=(a.write_budget_gb or a.max_write_gb) * 1e9)
    if a.victim_order != "value" and a.admission != "value":
        # store all / drop all: a budget only with --write-budget-gb (RQ3 sweep); past it they drop
        return {"write_budget": budget} if a.write_budget_gb else {}
    import json
    from policy.survival import SurvivalModel
    if getattr(a, "_agents", None):           # agents: fit to the tool times of the trajectories NOT replayed
        gaps, n = agent_trace.heldout_gaps(0, a._test_issues, a.tool_delay_scale)   # one frozen model for all seeds
        m = SurvivalModel(horizon_s=180.0, min_samples=1)
        m.gaps = sorted(gaps)
        m.n_ended = n
        return {"survival": m, "write_budget": budget}
    g = json.load(open(GAPS))["eval"]
    scale = a.think_scale if a.think == "wildchat" else 1.0
    lo, hi = (a.think_min_s, a.think_max_s) if a.think == "wildchat" else (0.0, float("inf"))
    m = SurvivalModel(horizon_s=1800.0 * scale, min_samples=1)
    m.gaps = sorted(max(lo, x * scale) for x in g["gaps"])
    m.n_ended = g["n_ended"]
    if a.return_history:   # per-conversation reuse count (survival.py; fitted by benchmarks/sim/return_history.py)
        m.reuse_k, m.pi0_first, m.pi0_floor = 0.90, 0.488, 0.195
    return {"survival": m, "write_budget": budget}


def make_think(a):
    """Think time after a turn: 0, --think-s, or a scaled WildChat gap, as think(conversation, turn).

    --think-draw per-turn (default since 2026-11-30): the gap of (seed, conversation, turn) is fixed,
    so the same turn waits the same time in every run, whichever engine or policy serves it.
    --think-draw sequence: one seeded stream drawn in the order turns finish (the formal 1b runs
    and earlier); a turn's think time then depends on the order, which depends on service times."""
    if a.think == "none":
        return lambda conv, turn: 0.0
    if a.think == "fixed":
        return lambda conv, turn: a.think_s
    import json
    gaps = json.load(open(GAPS))["eval"]["gaps"]
    clip = lambda g: min(a.think_max_s, max(a.think_min_s, g * a.think_scale))
    if getattr(a, "think_draw", "per-turn") == "sequence":
        rng = random.Random(a.seed)
        return lambda conv, turn: clip(rng.choice(gaps))
    return lambda conv, turn: clip(random.Random(f"{a.seed}:{conv}:{turn}").choice(gaps))


def pick_conversations(path: str, n: int, seed: int, min_turns: int, min_chars: int) -> list:
    """Up to n non-toxic WildChat conversations with at least min_turns turns and min_chars of
    text, in a seeded random order.  Returns [(conversation_hash, [message dicts])]."""
    import pyarrow.parquet as pq
    pf = pq.ParquetFile(path)
    pool = []
    for b in pf.iter_batches(batch_size=4096, columns=["conversation_hash", "conversation", "turn", "toxic"]):
        d = b.to_pydict()
        for h, conv, turns, toxic in zip(d["conversation_hash"], d["conversation"], d["turn"], d["toxic"]):
            if toxic or turns < min_turns:
                continue
            msgs = [{"role": m["role"], "content": m["content"] or ""} for m in conv]
            if sum(len(m["content"]) for m in msgs) >= min_chars:
                pool.append((h, msgs))
    pool.sort(key=lambda x: x[0])                 # file order must not matter
    random.Random(seed).shuffle(pool)
    return pool[:n]


def turn_prompts(tokenizer, msgs: list, max_tokens: int) -> list:
    """Token lists to send, one per user turn: the conversation up to that user message (with
    every earlier real assistant reply) plus the generation prompt.  Stops before max_tokens."""
    out = []
    for i, m in enumerate(msgs):
        if m["role"] != "user":
            continue
        toks = tokenizer.apply_chat_template(msgs[:i + 1], add_generation_prompt=True, tokenize=True)
        if hasattr(toks, "keys"):                 # newer transformers return a BatchEncoding, not a list of ids
            toks = toks["input_ids"]
        if len(toks) > max_tokens:
            break
        out.append(list(toks))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="mlx-community/Llama-3.1-8B-Instruct-4bit")
    ap.add_argument("--out", required=True)
    ap.add_argument("--trace", default=WILDCHAT)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--conversations", type=int, default=200)
    ap.add_argument("--active", type=int, default=4, help="conversations interleaved at once")
    ap.add_argument("--min-turns", type=int, default=3)
    ap.add_argument("--min-chars", type=int, default=8000)
    ap.add_argument("--max-conv-tokens", type=int, default=8192)
    ap.add_argument("--gen-tokens", type=int, default=16)
    ap.add_argument("--max-write-gb", type=float, default=5.0)
    ap.add_argument("--store-dir", default=None, help="KV store (deleted on exit); default: a temporary directory")
    ap.add_argument("--policy", choices=["none", "deficit", "watermark", "ttx", "dynamic", "mzcache"], default="none",
                    help="deficit: DeficitRule; watermark / ttx / dynamic: BatchController (batch_rule.py)")
    ap.add_argument("--protect-s", type=float, default=0.0, help="batch policies: do not release conversations used this recently")
    ap.add_argument("--r-slopes", type=int, default=3, help="batch policies: median of this many safe-point slopes")
    ap.add_argument("--tiers", action="store_true", help="batch policies: levels 2 and 3 (batch_rule.py)")
    ap.add_argument("--victim-order", choices=["lru", "value"], default="lru",
                    help="batch policies: which KV block goes first; value = KVThrift's block value")
    ap.add_argument("--admission", choices=["always", "value", "never"], default="always",
                    help="batch policies: always write to the SSD, never (drop: recompute on return), or KVThrift value")
    ap.add_argument("--release-to-volatile", action="store_true",
                    help="batch policies: releases make KV purgeable instead of freeing it (BatchController)")
    ap.add_argument("--mz-step-warn", type=float, default=0.15, help="mzcache: share of the full KV owed at warning")
    ap.add_argument("--mz-step-critical", type=float, default=0.25, help="mzcache: share owed at critical")
    ap.add_argument("--return-history", action="store_true",
                    help="return model uses each conversation's reuse count (pi0 falls with R; reuse_k 0.90, "
                         "floor 0.195, first 0.488 fitted on WildChat by benchmarks/sim/return_history.py)")
    ap.add_argument("--avail-signal", choices=["free_inactive", "conservative"], default="free_inactive",
                    help="watermark's available memory: free + inactive (default), or free + file-backed inactive "
                         "only (conservative: inactive anonymous pages are not free)")
    ap.add_argument("--fixed-kv-mib", type=float, default=None,
                    help="RQ1 ablation: release whenever our resident KV exceeds this fixed size, whatever the "
                         "system's memory (a fixed KV budget instead of the watermark)")
    ap.add_argument("--write-budget-gb", type=float, default=None,
                    help="SSD write budget of the release policy, for every watermark arm (RQ3 sweep): once it is "
                         "spent a released column is dropped instead of written.  Default: --max-write-gb, and only "
                         "for the value arms.  --max-write-gb stays the hard safety cap")
    ap.add_argument("--compression", choices=["none", "q8"], default="none",
                    help="q8: releases follow mzCache's order (core.ladder): each layer's front columns are compressed to "
                         "8-bit and stay in RAM, the rest go to the SSD (ratio from the device profile); "
                         "compressed cells go to the SSD only when that is not enough")
    ap.add_argument("--allow-weights", action="store_true", help="level 3 may unload weight layers (needs --tiers)")
    ap.add_argument("--resume-wait-s", type=float, default=30.0, help="after unloading weights, wait at most this long for room")
    ap.add_argument("--signals", default=None, help="the sampler's signals.csv (needed to log or apply the deficit rule)")
    ap.add_argument("--reserve-mib", type=float, default=1024.0)
    ap.add_argument("--transient-mib", type=float, default=512.0)
    ap.add_argument("--transient-per-token-mib", type=float, default=0.0,
                    help="T = max(--transient-mib, this * tokens of the turn's conversation); 0 = fixed T")
    ap.add_argument("--floor-frac", type=float, default=0.10)
    ap.add_argument("--batch-mib", type=float, default=192.0)
    ap.add_argument("--reclaim-mibps", type=float, default=600.0)
    ap.add_argument("--r-floor-mibps", type=float, default=50.0)
    ap.add_argument("--clear-cache", action=argparse.BooleanOptionalAction, default=True,
                    help="clear MLX's buffer cache after every turn (all policies)")
    ap.add_argument("--think", choices=["none", "fixed", "wildchat"], default="none")
    ap.add_argument("--think-s", type=float, default=0.0, help="--think fixed: think time after every turn")
    ap.add_argument("--think-scale", type=float, default=0.1, help="--think wildchat: gap multiplier")
    ap.add_argument("--think-min-s", type=float, default=2.0)
    ap.add_argument("--think-max-s", type=float, default=60.0)
    ap.add_argument("--think-draw", choices=["per-turn", "sequence"], default="per-turn")
    ap.add_argument("--check-s", type=float, default=1.0, help="idle check interval during --think-s")
    ap.add_argument("--checks", default=None, help="watermark / ttx: one row per check (default: next to --out)")
    ap.add_argument("--return-convs", type=int, default=0, help="directed returns (returns.py): L-Eval conversations")
    ap.add_argument("--return-tokens", type=int, default=4096, help="directed returns: first prompt at most this long")
    ap.add_argument("--return-delay-s", type=float, default=5.0, help="directed returns: seconds after the app freed")
    ap.add_argument("--app-events", default=None, help="directed returns: run_real's app_events.csv")
    agent_trace.add_args(ap)
    ap.add_argument("--return-build-s", type=float, default=0.0,
                    help="directed returns: seconds after go when the long conversations are built")
    a = ap.parse_args()
    if a.policy != "none" and not a.signals:
        ap.error(f"--policy {a.policy} needs --signals")

    stop = {"now": False}
    signal.signal(signal.SIGTERM, lambda *_: stop.update(now=True))
    signal.signal(signal.SIGINT, lambda *_: stop.update(now=True))

    from engine.engine import MacKVEngine
    from engine.profile import load_profile
    store = a.store_dir or tempfile.mkdtemp(prefix="llm_load_")
    os.makedirs(store, exist_ok=True)
    try:
        prof = load_profile(os.path.join(PROFILES, f"device_profile_{a.model.split('/')[-1]}.json"))
        eng = MacKVEngine(a.model, store_dir=store, profile=prof, auto_profile=prof is None,
                       manage_weights=a.allow_weights, compression=a.compression)    # weight layers can be unloaded (and reloaded per turn)
        eng.kv.write_limit_bytes = int(a.max_write_gb * 1e9)
        agentic = agent_trace.workload(a, eng.tokenizer)
        if agentic:
            queue = agentic[0]
        else:
            convs = pick_conversations(a.trace, a.conversations, a.seed, a.min_turns, a.min_chars)
            queue = [(h, turn_prompts(eng.tokenizer, msgs, a.max_conv_tokens)) for h, msgs in convs]
            queue = [(h, p) for h, p in queue if p]
        directed = leval_returns(eng.tokenizer, a.return_convs, a.return_tokens, a.seed) if a.return_convs else []
        watch = AppFreeWatch(a.app_events)
        print("ready", os.getpid(), len(queue), flush=True)
        if sys.stdin.readline().strip() != "go":
            return
        if a.policy in ("watermark", "ttx", "dynamic"):
            rule = BatchController(eng, a.signals, a.policy, a.checks or os.path.join(os.path.dirname(a.out), "checks.csv"),
                                   floor_frac=a.floor_frac, reserve_mib=a.reserve_mib, transient_mib=a.transient_mib,
                                   transient_per_token_mib=a.transient_per_token_mib,
                                   batch_mib=a.batch_mib, reclaim_mibps=a.reclaim_mibps, r_floor_mibps=a.r_floor_mibps,
                                   protect_s=a.protect_s, slopes=a.r_slopes, tiers=a.tiers,
                                   allow_weights=a.allow_weights, victim_order=a.victim_order, admission=a.admission,
                                   release_to_volatile=a.release_to_volatile,
                                   **kvthrift_parts(a))
            rule.fixed_kv_mib = a.fixed_kv_mib
            rule.avail_signal = a.avail_signal
        elif a.policy == "mzcache":
            rule = MzController(eng, a.signals, a.checks or os.path.join(os.path.dirname(a.out), "checks.csv"),
                                step_warn=a.mz_step_warn, step_critical=a.mz_step_critical)
        elif a.signals:
            rule = DeficitRule(eng, a.signals, a.policy, a.reserve_mib, a.transient_mib, a.floor_frac)
        else:
            rule = None
        if getattr(rule, "policy", None) is not None:
            ReleaseLog(eng, rule.policy, "maintain" if isinstance(rule, MzController) else "release",
                       os.path.join(os.path.dirname(a.out), "releases.csv"))
        with open(a.out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            w.writeheader()
            think = agentic[1] if agentic else make_think(a)
            gen = agentic[2] if agentic else (lambda conv, turn: a.gen_tokens)

            def run_turn(i, h, turn, toks, role, wait_s, think_s, max_tokens=None):
                t_start = time.monotonic()
                pre = rule.before(f"c{i}", toks) if rule else {}
                ctx = eng.kv.contexts.get(f"c{i}")     # what this turn finds: resident, on the SSD, dropped
                conv = ({f"conv_{k}": v for k, v in ctx_state_mib(eng.kv, ctx).items()} if ctx is not None else
                        {"conv_resident_mib": 0.0, "conv_stored_mib": 0.0, "conv_dropped_mib": 0.0, "conv_full_mib": 0.0})
                r = eng.generate_from_prompt(f"c{i}", toks, max_tokens=max_tokens or a.gen_tokens,
                                             stop=not agentic)   # agents: exactly the planned tokens, no early EOS
                t_clear = time.perf_counter()
                if a.clear_cache:
                    eng.core.clear_cache()         # the safe point: freed buffers go back to macOS
                clear_s = time.perf_counter() - t_clear
                sw = r.swapin
                w.writerow({**pre, "t_start": t_start, "restore_read_mib": sw.read_bytes / 2**20, "stall_s": sw.stall_s,
                            "recomputed_tokens": sw.recomputed_tokens, "wait_s": wait_s, "think_s": think_s, "clear_s": clear_s,
                            "t_mono": time.monotonic(), "conv": i, "conv_hash": h, "turn": turn,
                            "prompt_tokens": len(toks), "new_tokens": len(r.tokens),
                            "ctx_tokens": sum(len(x.tokens) for x in eng.kv.contexts.values()),
                            "kv_resident_mib": eng.kv.resident_bytes() / 2**20, **kv_state_mib(eng.kv),
                            "footprint_mib": osmem.footprint() / 2**20, "ttft_s": r.ttft_s, "total_s": r.total_s,
                            "role": role, **conv, "volatile_kept_cols": sw.volatile_kept_cols,
                            "volatile_purged_cols": sw.volatile_purged_cols,
                            "volatile_reclaim_s": sw.extra.get("volatile_reclaim_s", 0.0)})
                f.flush()
                if hasattr(rule, "after"):
                    rule.after(r)

            t_go = time.monotonic()
            unbuilt, pending = list(enumerate(directed)), []
            active, nxt = [], 0
            while not stop["now"]:
                if unbuilt and time.monotonic() >= t_go + a.return_build_s:   # build, then leave them idle
                    for k, (h, first, _) in unbuilt:
                        if stop["now"]:
                            break
                        run_turn(CONV_BASE + k, h, 0, first, ROLE_PREFILL, 0.0, 0.0)
                    pending, unbuilt = unbuilt, []
                    continue
                if pending and watch.due(a.return_delay_s):   # the app has closed: every one comes back now
                    for k, (h, _, back) in pending:
                        if stop["now"]:
                            break
                        run_turn(CONV_BASE + k, h, 1, back, ROLE_RETURN, 0.0, 0.0)
                    pending = []
                    continue
                while len(active) < a.active and nxt < len(queue):
                    active.append({"i": nxt, "hash": queue[nxt][0], "prompts": queue[nxt][1], "turn": 0,
                                   "ready": time.monotonic()})
                    nxt += 1
                if not active:
                    break                          # every conversation replayed
                c = min(active, key=lambda x: x["ready"])
                active.remove(c)
                t_wait = c.pop("t_wait", None) or time.monotonic()   # an interrupted wait keeps its start
                if c["ready"] > time.monotonic():  # every active conversation is thinking: the engine idles
                    t_now = time.monotonic()
                    # with returns pending, wake at least every --check-s to see whether the app closed
                    until = min(c["ready"], t_now + a.check_s) if pending or unbuilt else c["ready"]
                    if hasattr(rule, "wait"):
                        rule.wait(until - t_now, a.check_s, stop)
                    else:
                        while not stop["now"] and time.monotonic() < until:
                            time.sleep(max(0.0, min(0.1, until - time.monotonic())))
                    if stop["now"]:
                        break
                    if time.monotonic() < c["ready"]:
                        c["t_wait"] = t_wait
                        active.append(c)           # not ready yet: look at the app again
                        continue
                if isinstance(rule, BatchController) and a.allow_weights:
                    rule.hold_for_weights(a.resume_wait_s, a.check_s, stop)   # room for the weights first
                wait_s = time.monotonic() - t_wait
                run_turn(c["i"], c["hash"], c["turn"], c["prompts"][c["turn"]], ROLE_CHAT, wait_s, c.get("think", 0.0),
                         max_tokens=gen(c["i"], c["turn"]))
                c["think"] = think(c["i"], c["turn"])
                c["ready"] = time.monotonic() + c["think"]
                c["turn"] += 1
                if c["turn"] < len(c["prompts"]):
                    active.append(c)
    finally:
        shutil.rmtree(store, ignore_errors=True)


if __name__ == "__main__":
    main()
