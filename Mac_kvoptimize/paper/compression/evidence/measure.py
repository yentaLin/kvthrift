"""Timed recompute / restore with a fixed continuation. Shared by bench/phase1_* and
bench/diag_cold_decode (verified there, results/20261018_193546_diag_cold_decode_FORCED).

Every mode runs the same continuation from the same state: a cache holding the N prompt
tokens, then decode1 feeds tok1 (the reference next token) and decode2 feeds tok2 (the
reference token after tok1). tok1/tok2 come from the reference pass, not from the row's
own output, so inputs and endpoints are identical across modes; logits are compared
bitwise against the reference.

Timing points (perf_counter_ns; each after mx.eval + mx.synchronize unless noted):
  t0        start; MLX buffer cache already cleared
  t_ret     restore only: load_prompt_cache returned (no sync: mx.load is lazy)
  t_kv      all K/V arrays materialized (explicit eval, part of the restore cost)
  t_tok1    decode1 logits + argmax evaluated and the token read to host (.item())
  t_tok2    same for decode2
Per-row metrics: load_returned_ms = t_ret-t0, kv_eval_ms = t_kv-t_ret,
kv_ready_ms = t_kv-t0, decode1_ms = t_tok1-t_kv, decode2_ms = t_tok2-t_tok1,
e2e_first_token_ms = t_tok1-t0. Summaries take statistics of these per-row values,
never sums of component medians.

Thermal (vmstat.thermal: OS thermal pressure level and NSProcessInfo.thermalState) is
read before the boundary snapshot at the start and after it at the end, outside the
timed region (~20 us each): thermal_{pressure,state}_{start,end}. Recorded only; not a
validity rule.

Process (minor, major) faults are read right after each timing point (~0.4 us each);
diagnostic evidence only, not attributed to particular files.

KV cache capacity (mlx_lm KVCache, step = 256 slots): prefill allocates
ceil(N/step)*step slots, a restored cache holds exactly N. decode1 must grow the cache
(concatenate N slots + `step` zero slots, a copy) when capacity < N+1, i.e. always after
a restore, but after a prefill only when N is a multiple of step. Both costs stay inside
the timed region: prefill padding in kv_ready_ms, the decode1 expansion in decode1_ms,
so e2e_first_token_ms includes the complete cost in every mode; a restore's
kv_ready_ms does not include its later expansion. kv_capacity_end (read after t_tok2,
outside timing) and decode1_expands_cache record what happened.
"""

import math

import os

import mlx.core as mx
from mlx_lm.models.cache import load_prompt_cache, make_prompt_cache

from harness import kvio, validity, vmstat
from harness.model import cache_dtype, cache_state_bytes, lm_head
from harness.timing import ms, now_ns, sync

PHASES = ["load", "kv_eval", "decode1", "decode2"]
TIMING_FIELDS = ["load_returned_ms", "kv_eval_ms", "kv_ready_ms", "decode1_ms", "decode2_ms",
                 "e2e_first_token_ms"]
FAULT_FIELDS = [f"{p}_{k}flt" for p in PHASES for k in ("min", "maj")]
CACHE_FIELDS = ["kv_capacity_ready", "kv_capacity_end", "decode1_expands_cache"]
THERMAL_FIELDS = ["thermal_pressure_start", "thermal_pressure_end",
                  "thermal_state_start", "thermal_state_end"]


def cache_capacity_fields(cache, n: int, restore: bool) -> dict:
    """Capacity before decode1 (derived from the KVCache rule, see module docstring) and
    after decode2 (measured). Lets the bench check the derivation row by row."""
    step = getattr(type(cache[0]), "step", None)
    keys = getattr(cache[0], "keys", None)
    if step is None or keys is None or not hasattr(keys, "shape"):
        return {"kv_capacity_ready": None, "kv_capacity_end": None, "decode1_expands_cache": None}
    ready = n if restore else math.ceil(n / step) * step
    return {"kv_capacity_ready": ready, "kv_capacity_end": keys.shape[2],
            "decode1_expands_cache": ready < n + 1}


def reset_mlx_memory() -> int:
    mx.clear_cache()
    mx.reset_peak_memory()
    return mx.get_cache_memory()


LOGITS_POLICIES = ("all", "last")
KV_GROUP_SIZE = 64


def prefill(model, tokens, step, cache, logits: str = "all"):
    """Chunked prefill, same per-chunk eval/clear_cache as mlx_lm generate_step.
    Returns last-position logits (lazy).
    logits='all': the model's own __call__, lm_head on every position of the last chunk
    (the Phase 1 default). logits='last': model.model for hidden states, lm_head on the
    last position only (what a serving engine computes); KV and decode are unchanged."""
    n = tokens.shape[1]
    for i in range(0, n, step):
        chunk = tokens[:, i:i + step]
        last_chunk = i + step >= n
        if logits == "last" and last_chunk:
            h = model.model(chunk, cache=cache)
            return lm_head(model, h[:, -1:, :])[:, -1, :]
        out = model(chunk, cache=cache)
        if not last_chunk:
            mx.eval([c.state for c in cache])
            mx.clear_cache()
    return out[:, -1, :]


def quantize_cache(cache, kv_bits: int):
    """In place: replace every KVCache entry with to_quantized(KV_GROUP_SIZE, kv_bits)
    (mlx_lm maybe_quantize_kv_cache with quantized_kv_start=0). No-op for 16."""
    if kv_bits != 16:
        cache[:] = [c.to_quantized(group_size=KV_GROUP_SIZE, bits=kv_bits) for c in cache]
    return cache


def quant_accuracy(model, tokens, step, kv_bits: int, steps: int = 64) -> dict:
    """Untimed accuracy of a kv_bits cache against FP16 for the same prompt: max abs
    difference of the first decode logits, and top-1 agreement over `steps` decode steps
    with teacher forcing (both caches are fed the FP16 greedy token)."""
    ref_cache, q_cache = make_prompt_cache(model), make_prompt_cache(model)
    last = prefill(model, tokens, step, ref_cache)
    prefill(model, tokens, step, q_cache)
    quantize_cache(q_cache, kv_bits)
    tok = mx.argmax(last, axis=-1, keepdims=True)
    agree, max_abs = 0, None
    for k in range(steps):
        lr = model(tok, cache=ref_cache)[:, -1, :]
        lq = model(tok, cache=q_cache)[:, -1, :]
        mx.eval(lr, lq)
        if k == 0:
            max_abs = mx.max(mx.abs(lr.astype(mx.float32) - lq.astype(mx.float32))).item()
        tr, tq = mx.argmax(lr, axis=-1).item(), mx.argmax(lq, axis=-1).item()
        agree += tr == tq
        tok = mx.array([[tr]])
    del ref_cache, q_cache
    mx.clear_cache()
    return {"kv_bits": kv_bits, "first_logits_max_abs_diff": max_abs,
            "top1_agreement": agree / steps, "steps": steps}


def reference_cache(model, tokens, step, kv_bits: int = 16, before_decode=None):
    """Prefill once (quantizing when kv_bits < 16), then the fixed continuation:
    tok1 = argmax after prefill, tok2 = argmax after decoding tok1. before_decode(cache)
    runs on the N-token cache before decode (e.g. to save it). Returns (ref, cache info)."""
    cache = make_prompt_cache(model)
    last = prefill(model, tokens, step, cache)
    quantize_cache(cache, kv_bits)
    mx.eval(last, [c.state for c in cache])
    info = {"kv_bytes": cache_state_bytes(cache), "kv_dtype": cache_dtype(cache)}
    if before_decode is not None:
        info.update(before_decode(cache) or {})
    tok1 = mx.argmax(last, axis=-1, keepdims=True)
    logits1 = model(tok1, cache=cache)
    tok2 = mx.argmax(logits1[:, -1, :], axis=-1, keepdims=True)
    logits2 = model(tok2, cache=cache)
    mx.eval(logits1, logits2, tok2)
    ref = dict(tokens=tokens, tok1=tok1, tok2=tok2, logits1=logits1, logits2=logits2,
               kv_bits=kv_bits)
    return ref, info


def make_reference(model, tokens, step, path, budget, est_bytes,
                   kv_bits: int = 16) -> tuple[dict, dict]:
    """Prefill once (quantizing the cache when kv_bits < 16), write the KV file, and
    compute the fixed continuation. Returns (ref for timed(), info for meta.json)."""
    n = tokens.shape[1]

    def save(cache):
        t_w = now_ns()
        fbytes = kvio.save_cache_uncached(path, cache, budget, est_bytes)
        return {"file_bytes": fbytes, "write_ms": ms(t_w, now_ns())}

    ref, c = reference_cache(model, tokens, step, kv_bits, before_decode=save)
    kv_bytes, dtype, fbytes, write_ms = c["kv_bytes"], c["kv_dtype"], c["file_bytes"], c["write_ms"]
    tok1, tok2 = ref["tok1"], ref["tok2"]
    ref.update(path=path, file_bytes=fbytes)
    info = {"kv_bytes_per_token_measured": kv_bytes / n, "kv_dtype": dtype, "kv_bits": kv_bits,
            "file_bytes": fbytes, "write_ms_nocache_fullfsync": write_ms,
            "resident_after_write": kvio.resident_fraction(path),
            "tok1": tok1.item(), "tok2": tok2.item()}
    return ref, info


def gpu_wake(model, n_tokens: int = 16) -> dict:
    """Untimed: prefill n_tokens zeros + one decode on a throwaway cache, never touching
    a KV file. Used after an idle hold so the post-idle first-use penalty (seen as
    warm_idle in bench/diag_cold_decode) stays outside the next timed row. It also
    faults back any weights the system evicted during the hold, so its own duration and
    process pageins are returned as covariates of that eviction."""
    pr0 = vmstat.proc_rusage(os.getpid()) or {}
    t0 = now_ns()
    cache = make_prompt_cache(model)
    out = model(mx.zeros((1, n_tokens), dtype=mx.int32), cache=cache)
    out = model(mx.argmax(out[:, -1:, :], axis=-1), cache=cache)
    t1 = sync(out)
    pr1 = vmstat.proc_rusage(os.getpid()) or {}
    del cache, out
    mx.clear_cache()
    return {"wake_ms": ms(t0, t1),
            "wake_pid_pageins": (pr1["pageins"] - pr0["pageins"]) if pr0 and pr1 else None}


def warm_read(path):
    """Untimed read so every page of the KV file is in the page cache."""
    c = load_prompt_cache(path)
    mx.eval([x.state for x in c])
    del c


def _decode(model, cache, tok):
    """One decode step; returns (logits, timestamp after the new token is on the host)."""
    logits = model(tok, cache=cache)
    y = mx.argmax(logits[:, -1, :], axis=-1)
    sync(logits, y)
    y.item()
    return logits, now_ns()


def _fault_fields(marks) -> dict:
    out = {}
    for p, (a, b) in zip(PHASES, zip(marks, marks[1:])):
        out[f"{p}_minflt"], out[f"{p}_majflt"] = b[0] - a[0], b[1] - a[1]
    return out


def timed(model, mode: str, ref: dict, step: int, logits: str = "all") -> dict:
    """One timed row. mode 'recompute' prefills; any other mode restores ref['path'].
    With ref['kv_bits'] < 16 a recompute quantizes its cache inside the timed region
    (before t_kv), as mlx_lm generate does; a restore loads the quantized file."""
    cache_before = reset_mlx_memory()
    restore = not mode.startswith("recompute")
    if not restore:
        cache = make_prompt_cache(model)
    sync()
    th0 = vmstat.thermal()
    b0 = validity.snap()
    t0 = sync()
    f0 = vmstat.proc_faults()
    if restore:
        cache = load_prompt_cache(ref["path"])
        t_ret = now_ns()
        f_ret = vmstat.proc_faults()
        t_kv = sync([c.state for c in cache])
    else:
        last = prefill(model, ref["tokens"], step, cache, logits=logits)
        quantize_cache(cache, ref.get("kv_bits", 16))
        t_ret, f_ret = None, f0
        t_kv = sync(last, [c.state for c in cache])
    f_kv = vmstat.proc_faults()
    logits1, t_tok1 = _decode(model, cache, ref["tok1"])
    f_1 = vmstat.proc_faults()
    logits2, t_tok2 = _decode(model, cache, ref["tok2"])
    f_2 = vmstat.proc_faults()
    b1 = validity.snap()
    th1 = vmstat.thermal()
    row = {"t0_ns": t0, "t_end_ns": t_tok2, **validity.boundary_fields(b0, b1),
           "load_returned_ms": ms(t0, t_ret) if restore else None,
           "kv_eval_ms": ms(t_ret, t_kv) if restore else None,
           "kv_ready_ms": ms(t0, t_kv), "decode1_ms": ms(t_kv, t_tok1),
           "decode2_ms": ms(t_tok1, t_tok2), "e2e_first_token_ms": ms(t0, t_tok1),
           "mlx_peak_bytes": mx.get_peak_memory(), "mlx_cache_bytes_before": cache_before,
           **_fault_fields([f0, f_ret, f_kv, f_1, f_2]),
           **{f"{k}_{end}": th[k] for end, th in (("start", th0), ("end", th1)) for k in th}}
    if not restore:  # no load phase; prefill faults are in kv_eval_*
        row["load_minflt"] = row["load_majflt"] = None
    row["logits1_match"] = mx.array_equal(logits1, ref["logits1"]).item()
    row["logits2_match"] = mx.array_equal(logits2, ref["logits2"]).item()
    row.update(cache_capacity_fields(cache, ref["tokens"].shape[1], restore))
    return row


PARTIAL_FIELDS = ["partial_k", "partial_restore_ms", "partial_prefill_ms"]


def make_partial_reference(model, ref: dict, k: int, step: int, path: str, budget,
                           est_bytes: int) -> tuple[dict, dict]:
    """Partial hit (design doc section 11.1): prefill the first k prompt tokens, save that
    k-token cache as the 'offloaded' prefix, then prefill the remaining N - k tokens on the
    same cache and decode the reference tok1 / tok2. The timed partial row repeats exactly
    this split (restore k, prefill N - k), so its logits are compared with these; split
    prefill need not be bitwise equal to one full prefill, so the difference to the full
    reference is recorded as info."""
    tokens = ref["tokens"]
    cache = make_prompt_cache(model)
    head = prefill(model, tokens[:, :k], step, cache)
    mx.eval(head, [c.state for c in cache])
    fbytes = kvio.save_cache_uncached(path, cache, budget, est_bytes)
    last = prefill(model, tokens[:, k:], step, cache)
    mx.eval(last)
    logits1 = model(ref["tok1"], cache=cache)
    logits2 = model(ref["tok2"], cache=cache)
    mx.eval(logits1, logits2)
    diff = mx.max(mx.abs(logits1.astype(mx.float32) - ref["logits1"].astype(mx.float32))).item()
    same = (mx.argmax(logits1[:, -1, :]) == mx.argmax(ref["logits1"][:, -1, :])).item()
    part = {"k": k, "path": path, "file_bytes": fbytes, "logits1": logits1, "logits2": logits2}
    info = {"k": k, "file_bytes": fbytes, "first_logits_max_abs_diff_vs_full": diff,
            "argmax_same_as_full": bool(same),
            "resident_after_write": kvio.resident_fraction(path)}
    return part, info


def timed_partial(model, ref: dict, part: dict, step: int) -> dict:
    """One timed partial-hit row: t0 -> restore the k-token file (load + eval) ->
    prefill the remaining N - k tokens -> t_kv -> decode1 / decode2 (same end points as
    timed()). kv_ready_ms covers restore + prefill; both parts are also reported."""
    cache_before = reset_mlx_memory()
    tokens, k = ref["tokens"], part["k"]
    sync()
    th0 = vmstat.thermal()
    b0 = validity.snap()
    t0 = sync()
    f0 = vmstat.proc_faults()
    cache = load_prompt_cache(part["path"])
    t_ret = now_ns()
    f_ret = vmstat.proc_faults()
    t_restored = sync([c.state for c in cache])
    last = prefill(model, tokens[:, k:], step, cache)
    t_kv = sync(last, [c.state for c in cache])
    f_kv = vmstat.proc_faults()
    logits1, t_tok1 = _decode(model, cache, ref["tok1"])
    f_1 = vmstat.proc_faults()
    logits2, t_tok2 = _decode(model, cache, ref["tok2"])
    f_2 = vmstat.proc_faults()
    b1 = validity.snap()
    th1 = vmstat.thermal()
    return {"t0_ns": t0, "t_end_ns": t_tok2, **validity.boundary_fields(b0, b1),
            "load_returned_ms": ms(t0, t_ret), "kv_eval_ms": ms(t_ret, t_restored),
            "partial_k": k, "partial_restore_ms": ms(t0, t_restored),
            "partial_prefill_ms": ms(t_restored, t_kv),
            "kv_ready_ms": ms(t0, t_kv), "decode1_ms": ms(t_kv, t_tok1),
            "decode2_ms": ms(t_tok1, t_tok2), "e2e_first_token_ms": ms(t0, t_tok1),
            "mlx_peak_bytes": mx.get_peak_memory(), "mlx_cache_bytes_before": cache_before,
            **_fault_fields([f0, f_ret, f_kv, f_1, f_2]),
            **{f"{key}_{end}": th[key] for end, th in (("start", th0), ("end", th1)) for key in th},
            "logits1_match": mx.array_equal(logits1, part["logits1"]).item(),
            "logits2_match": mx.array_equal(logits2, part["logits2"]).item(),
            "kv_capacity_ready": None, "kv_capacity_end": None, "decode1_expands_cache": None}


RAW_CHUNK = 32 << 20  # MLX 0.32.1 ParallelFileReader batch size (docs/D1_methodology.md)
RAW_FIELDS = ["raw_read_ms", "raw_bytes"]


def raw_read(path: str) -> dict:
    """Timed baseline without safetensors or MLX: plain fd, sequential pread of
    RAW_CHUNK bytes into one preallocated bytearray, same file and the same page-cache
    state as a restore row. Single-threaded (MLX's reader may use several threads).
    Boundary counters and thermal are taken like timed()."""
    size = os.path.getsize(path)
    buf = bytearray(size)
    view = memoryview(buf)
    th0 = vmstat.thermal()
    b0 = validity.snap()
    t0 = now_ns()
    fd = os.open(path, os.O_RDONLY)
    try:
        off = 0
        while off < size:
            got = os.preadv(fd, [view[off:off + RAW_CHUNK]], off)
            if got <= 0:
                raise OSError(f"short read at {off} of {size}")
            off += got
    finally:
        os.close(fd)
    t1 = now_ns()
    b1 = validity.snap()
    th1 = vmstat.thermal()
    return {"t0_ns": t0, "t_end_ns": t1, "raw_read_ms": ms(t0, t1), "raw_bytes": size,
            **validity.boundary_fields(b0, b1),
            **{f"{k}_{end}": th[k] for end, th in (("start", th0), ("end", th1)) for k in th}}


def kv_path(tmp: str, n: int) -> str:
    return os.path.join(tmp, f"kv_n{n}.safetensors")
