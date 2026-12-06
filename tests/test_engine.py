"""End-to-end checks on a real model.   python -m tests.test_engine [--model REPO]

Writes about 100 MiB of KV to a temporary directory and removes it.
"""

import argparse
import os
import shutil
import tempfile

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import mlx.core as mx
from mlx_lm.models.cache import make_prompt_cache

from engine import KVState, MacKVEngine, SimClock
from policy import BudgetController, ScriptedMonitor, SurvivalModel, ThriftPolicy, WriteBudget
from engine.weights import WeightManager

MiB = 2**20
N_OUT = 12


def stock_turns(model, turns):
    """Reference: the unmodified mlx_lm path (one contiguous KVCache per layer, greedy)."""
    cache, pending, outs = make_prompt_cache(model), [], []
    for new in turns:
        logits = model(mx.array([pending + new]), cache=cache)[:, -1, :]
        out = [int(mx.argmax(logits, axis=-1).item())]
        while len(out) < N_OUT:
            logits = model(mx.array([[out[-1]]]), cache=cache)[:, -1, :]
            out.append(int(mx.argmax(logits, axis=-1).item()))
        outs.append(out)
        pending = [out[-1]]
    return outs


def states(eng, cid):
    ctx = eng.kv.contexts[cid]
    return [e.state for col in ctx.columns for e in col.entries]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mlx-community/Llama-3.2-1B-Instruct-4bit")
    args = ap.parse_args()
    tmp = tempfile.mkdtemp(prefix="kvthrift_test_")
    clock = SimClock(1000.0)
    eng = MacKVEngine(args.model, store_dir=tmp, prefill_step=8192, clock=clock, verbose=True)
    kv, core, tok = eng.kv, eng.core, eng.tokenizer
    gen = lambda cid, toks: eng.generate(cid, toks, max_tokens=N_OUT, stop=False)

    text = " ".join(f"Item {i}: the quick brown fox jumps over the lazy dog near river {i * 7}." for i in range(45))
    T = tok.encode(text)[:700]
    U = [tok.encode(f" Question {j}: what happened to the fox near river {j}?", add_special_tokens=False) for j in range(6)]
    ref = stock_turns(eng.model, [T] + U)
    print(f"model {args.model}: {kv.n_layers} layers, {kv.token_bytes / 1024:.0f} KiB KV per token, prompt {len(T)} tokens")

    # 1. no eviction: identical to stock mlx_lm
    r = gen("A", T)
    assert r.tokens == ref[0], "turn 1 differs from stock mlx_lm"
    assert all(s == KVState.RAW for s in states(eng, "A"))
    print("1 baseline                 ok  (tokens identical to stock mlx_lm)")

    # 2. full swap-out to SSD, memory really released, restore is bit-identical
    ctx = kv.contexts["A"]
    mx.clear_cache()
    act0, full = mx.get_active_memory(), kv.full_bytes(ctx)
    ratio, st = core.swapout(ctx, 0.0)
    act1 = mx.get_active_memory()
    assert ratio == 0.0 and all(s == KVState.STORED for s in states(eng, "A"))
    assert st.written_bytes == full, (st.written_bytes, full)
    assert act0 - act1 >= 0.95 * full, f"MLX released only {(act0 - act1) / MiB:.1f} of {full / MiB:.1f} MiB"
    r = gen("A", U[0])
    assert r.tokens == ref[1], "restore from SSD changed the output"
    assert r.swapin.restored_cells == kv.n_layers * 3 and r.swapin.recomputed_tokens == 0
    print(f"2 store -> restore         ok  (freed {(act0 - act1) / MiB:.1f} MiB of MLX memory, wrote {st.written_bytes / MiB:.1f} MiB, "
          f"TTFT {r.ttft_s * 1e3:.0f} ms, stall {r.swapin.stall_s * 1e3:.0f} ms)")

    # 3. second eviction is clean (backup kept), partial ladder keeps front layers resident
    w0 = kv.written_bytes
    ratio, st = core.swapout(ctx, 0.5)
    rear, front = ctx.columns[0].entries[-1].state, ctx.columns[0].entries[0].state
    assert rear == KVState.STORED and front == KVState.RAW, "ladder must release rear layers first"
    assert st.stored_clean > 0 and kv.written_bytes - w0 < kv.full_bytes(ctx) * 0.2, "old columns must not be rewritten"
    print(eng.state_table("A"))
    r = gen("A", U[1])
    assert r.tokens == ref[2]
    print(f"3 partial ladder, clean    ok  (ratio {ratio:.2f}, {st.stored_clean} cells released without a write)")

    # 4. DROPPED columns are recomputed (not bit-identical: different batch split)
    core.apply("drop", ctx.columns[1])
    core.apply("drop", ctx.columns[-1])
    core.swapout(ctx, 0.3)
    r = gen("A", U[2])
    same = sum(a == b for a, b in zip(r.tokens, ref[3]))
    assert r.swapin.recomputed_tokens == ctx.columns[1].n + ctx.columns[-2].n or r.swapin.recomputed_tokens > 0
    assert r.tokens[0] == ref[3][0] and same >= N_OUT - 2, f"recompute diverged: {same}/{N_OUT}"
    print(f"4 drop -> recompute        ok  ({r.swapin.recomputed_tokens} tokens recomputed, {same}/{N_OUT} greedy tokens equal)")

    # 5. shared prefix: a second conversation reuses A's columns
    r = gen("B", T + U[5])
    assert r.swapin.prefix_hit_tokens >= 512, r.swapin.prefix_hit_tokens
    shared = [c for c in kv.contexts["B"].columns if len(c.refs) == 2]
    assert len(shared) >= 2
    eng.close_context("A")
    r2 = gen("B", U[4])
    assert all(c.refs == {"B"} for c in kv.contexts["B"].columns)
    print(f"5 shared prefix            ok  ({r.swapin.prefix_hit_tokens} tokens reused, TTFT {r.ttft_s * 1e3:.0f} ms)")

    # 6. q8 (mzCache Compressed state) and compressed -> SSD, on a context with no SSD copies
    eng.close_context("B")
    gen("Q", T)
    core.compression = "q8"
    ctxq = kv.contexts["Q"]
    bound, n_cols = core.derive_swapout_plan(ctxq)[0], len(ctxq.columns)
    ratio, st = core.swapout(ctxq, 0.75)
    assert st.compressed > 0 and any(s == KVState.COMPRESSED for s in states(eng, "Q")), (bound, st)
    print(eng.state_table("Q"))
    ratio, st2 = core.swapout(ctxq, 0.0)
    assert ratio == 0.0 and all(s == KVState.STORED for s in states(eng, "Q"))
    r = gen("Q", U[0])
    same = sum(a == b for a, b in zip(r.tokens, ref[1]))
    assert r.swapin.restored_cells > 0 and len(r.tokens) == N_OUT
    core.compression = "none"
    print(f"6 q8 compress              ok  (chunk_bound {bound[0]}/{n_cols}, {st.compressed} cells compressed, "
          f"lossy: {same}/{N_OUT} greedy tokens equal to FP16)")
    eng.close_context("Q")

    # 7. weight layers: unload rear-first, reload overlapped, output unchanged
    r = gen("W", T)
    assert r.tokens == ref[0]
    eng.weights = core.weights = WeightManager(eng.model, eng.model_path)
    assert eng.weights.supported
    mx.clear_cache()
    act0 = mx.get_active_memory()
    ratio, st = core.swapout(kv.contexts["W"], 0.0)
    act1 = mx.get_active_memory()
    assert st.unloaded_layers == kv.n_layers
    r = gen("W", U[0])
    assert r.tokens == ref[1], "weight reload changed the output"
    assert r.swapin.reloaded_layers == kv.n_layers
    eng.weights = core.weights = None
    print(f"7 weight unload/reload     ok  ({st.unloaded_layers} layers, freed {(act0 - act1) / MiB:.0f} MiB, TTFT {r.ttft_s * 1e3:.0f} ms)")
    eng.close_context("W")

    # 10. VOLATILE: kept -> exact output; purged with SSD copies -> restore; purged without -> recompute
    from engine import osmem
    from engine.purgeable import FakeRegion, PurgeableRegion
    gen("V", T)
    ctxv = kv.contexts["V"]
    mx.clear_cache()
    fp0, act0 = osmem.footprint(), mx.get_active_memory()
    moved = kv.park_columns(ctxv.columns)
    fp1, act1 = osmem.footprint(), mx.get_active_memory()
    assert moved == kv.full_bytes(ctxv) and all(s == KVState.VOLATILE for s in states(eng, "V"))
    assert act0 - act1 >= 0.95 * moved, "parked KV must leave MLX"
    n_parked = len(ctxv.columns)
    r = gen("V", U[0])
    assert r.tokens == ref[1] and r.swapin.volatile_kept_cols == n_parked, r.swapin
    print(f"10a park -> take back      ok  ({moved / MiB:.1f} MiB parked, footprint -{(fp0 - fp1) / MiB:.1f} MiB, "
          f"take-back {r.swapin.extra['volatile_reclaim_s'] * 1e3:.1f} ms, TTFT {r.ttft_s * 1e3:.0f} ms)")
    core.swapout(ctxv, 0.0)                          # SSD copies of every cell
    gen("V", U[1])
    kv.region_factory = FakeRegion
    kv.park_columns(ctxv.columns)
    for key in list(kv.regions):
        kv.regions[key].purge()
    r = gen("V", U[2])
    assert r.tokens == ref[3] and r.swapin.volatile_purged_cols > 0 and r.swapin.restored_cells > 0
    print(f"10b purged, SSD copies     ok  ({r.swapin.volatile_purged_cols} columns restored from the SSD)")
    kv.park_columns(ctxv.columns)
    for key in list(kv.regions):
        kv.regions[key].purge()
    r = gen("V", U[3])
    same = sum(a == b for a, b in zip(r.tokens, ref[4]))
    assert r.swapin.recomputed_tokens > 0 and same >= N_OUT - 2, (r.swapin.recomputed_tokens, same)
    kv.region_factory = PurgeableRegion
    print(f"10c purged, no copy        ok  ({r.swapin.recomputed_tokens} tokens recomputed, {same}/{N_OUT} greedy tokens equal)")
    eng.close_context("V")

    # 8. KVThrift policy: budget cut under pressure, value-based victims, write budget
    mon = ScriptedMonitor(clock)
    cap = 4 * 520 * kv.token_bytes                   # room for the three conversations below
    pol = ThriftPolicy(max_idle_kv_bytes=cap, monitor=mon,
                       controller=BudgetController(cap, persist=2, cut=0.5),
                       survival=SurvivalModel(horizon_s=1800), write_budget=WriteBudget(clock=clock), clock=clock)
    eng.policy = pol
    pol.attach(eng)
    for cid, idle in (("old", 6 * 3600), ("mid", 600), ("new", 5)):
        gen(cid, tok.encode(f"Conversation {cid}. " + text)[:520])
        clock.advance(idle if cid == "old" else 0)
    clock.advance(600)                               # old idle ~6.2 h, mid 10 min, new 10 min
    kv.contexts["new"].last_used = clock() - 5
    before = kv.resident_bytes()
    mon.set(score=0.9)
    assert eng.maintain() is None, "one sample must not trigger a release (persist=2)"
    st = eng.maintain()
    assert st is not None and st.freed_bytes >= before * 0.5 - kv.cell_bytes(256)
    cands = {c: kv.resident_bytes(kv.contexts[c]) for c in ("old", "mid", "new")}
    assert cands["old"] < cands["new"], f"the long-idle conversation must go first: {cands}"
    assert kv.resident_bytes() <= pol.controller.budget + kv.cell_bytes(256)
    print(f"8 KVThrift policy          ok  (budget {pol.controller.budget / MiB:.0f} MiB, freed {st.freed_bytes / MiB:.1f} MiB, "
          f"wrote {st.written_bytes / MiB:.1f} MiB, dropped {st.dropped_cols} columns)")
    for c in ("old", "mid", "new"):
        print(eng.state_table(c).splitlines()[0], " p_return=%.3f" % pol.survival.p_return(clock() - kv.contexts[c].last_used))
    mon.set(score=0.0)
    r = gen("old", U[0])
    print(f"   resume 'old': TTFT {r.ttft_s * 1e3:.0f} ms, restored {r.swapin.restored_cells} cells, recomputed {r.swapin.recomputed_tokens} tokens")

    # 9. restart: SSD copies survive through the index
    core.swapout(kv.contexts["mid"], 0.0)
    n_cols = len(kv.contexts["mid"].columns)
    eng.kv.save_index()
    from engine.kv_state import KVStateManager
    kv2 = KVStateManager(kv.n_layers, kv.kv_heads, kv.head_dim, tmp, args.model, eng.pool)
    assert kv2.load_index() == 3
    assert all(c.entries[0].state == KVState.STORED for c in kv2.contexts["mid"].columns) and len(kv2.contexts["mid"].columns) == n_cols
    print("9 index save / load        ok")

    print("memory:", {k: f"{v / MiB:.1f} MiB" for k, v in eng.memory().items()})
    eng.close()
    shutil.rmtree(tmp, ignore_errors=True)
    print("ALL ENGINE TESTS PASSED")


if __name__ == "__main__":
    main()
