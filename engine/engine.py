"""Engine: model + conversations + policy.  Plays the role of the llama.cpp hooks and of
examples/mz_chat in mzCache: it owns the model, calls core.swapin_prefill at the start of a
request, decodes with the stock mlx_lm path, seals the new columns, and gives the policy a
safe point (no request running, no MLX buffer in use) to release memory.

    eng = MacKVEngine("mlx-community/Llama-3.2-1B-Instruct-4bit", policy=ThriftPolicy(...))
    r = eng.chat("conv-1", "hello")          # or eng.generate(ctx_id, token_ids)
    eng.maintain()                            # also runs after every request
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field

import mlx.core as mx

from . import osmem
from .core import MzCore
from .kv_state import KVStateManager
from .profile import load_profile, profile_path, run_device_profile, save_profile
from .threadpool import ThreadPool
from .types import SwapinStats
from .weights import WeightManager


class SimClock:
    """Injectable clock so that tests and trace replays can skip idle time."""

    def __init__(self, t0: float = 0.0):
        self.t = t0

    def __call__(self) -> float:
        return self.t

    def advance(self, dt: float):
        self.t += dt


@dataclass
class GenResult:
    tokens: list
    text: str
    ttft_s: float
    total_s: float
    swapin: SwapinStats
    prompt_tokens: int = 0
    new_context: bool = False
    maintain: object = None
    extra: dict = field(default_factory=dict)


def resolve_model_path(model_id: str) -> str:
    if os.path.isdir(model_id):
        return model_id
    from huggingface_hub import snapshot_download
    try:
        return snapshot_download(model_id, local_files_only=True)
    except Exception:
        return snapshot_download(model_id)


class MacKVEngine:
    def __init__(self, model_id: str, store_dir: str = None, policy=None, compression: str = "none",
                 manage_weights: bool = False, prefill_step: int = 512, overlap: bool = True,
                 clock=time.time, profile=None, auto_profile: bool = True, nocache: bool = True,
                 restore_index: bool = False, verbose: bool = False):
        from mlx_lm import load
        self.model_id, self.clock, self.overlap, self.verbose = model_id, clock, overlap, verbose
        self.model, self.tokenizer = load(model_id)
        self.model_path = resolve_model_path(model_id)
        args = self.model.args
        heads = args.num_key_value_heads
        dim = getattr(args, "head_dim", None) or args.hidden_size // args.num_attention_heads
        n_layers = len(self.model.model.layers)
        self.store_dir = store_dir or os.path.join(os.getcwd(), ".kvthrift_store")
        self.pool = ThreadPool()
        self.kv = KVStateManager(n_layers, heads, dim, self.store_dir, model_tag=model_id,
                                 thread_pool=self.pool, nocache=nocache)
        self.weights = WeightManager(self.model, self.model_path, nocache=nocache) if manage_weights else None

        ppath = profile_path(self.store_dir, model_id)
        self.profile = profile or load_profile(ppath)
        if self.profile is None:
            if not auto_profile:      # mzCache refuses to start without a device profile
                raise RuntimeError(f"device profile {ppath} missing: run examples/device_profile.py")
            wfile = next((r[1] for r in (self.weights.index[0] if self.weights else [])), None)
            self.profile = run_device_profile(self.model, model_id, heads, dim, n_layers, self.store_dir,
                                              weight_file=wfile, starts=(0, 256, 768), io_mib=64,
                                              reps=1, verbose=verbose)
            save_profile(ppath, self.profile)

        self.core = MzCore(self.model, self.kv, self.weights, self.pool, self.profile,
                           compression=compression, prefill_step=prefill_step)
        self.policy = policy
        if policy is not None:
            policy.attach(self)
        self.stop_tokens = set(getattr(self.tokenizer, "eos_token_ids", None) or [self.tokenizer.eos_token_id])
        self._messages: dict = {}
        if restore_index:
            self.kv.load_index()

    # ---------------------------------------------------------------------------------

    def generate(self, ctx_id: str, new_tokens, max_tokens: int = 64, sampler=None,
                 on_token=None, stop: bool = True, *, forced_tokens=None,
                 run_maintenance: bool = True) -> GenResult:
        """Append `new_tokens` to the conversation and generate.  For a new conversation the
        tokens are first matched against the shared-prefix trie."""
        now = self.clock()
        if forced_tokens is not None:
            if stop or len(forced_tokens) != max_tokens or not forced_tokens:
                raise ValueError("Forced decoding needs stop=False and exactly max_tokens tokens")
        new_tokens = list(new_tokens)
        ctx = self.kv.contexts.get(ctx_id)
        is_new, hit = ctx is None, 0
        if is_new:
            ctx = self.kv.new_context(ctx_id, now)
            hit = self.kv.adopt_prefix(ctx, new_tokens)
            new_tokens = new_tokens[hit:]
        else:
            for col in ctx.columns:           # it came back again: recomputed columns proved useful
                col.probation = False
            if self.policy is not None and ctx.turns > 0:
                self.policy.observe_gap(now - ctx.last_used)
        if self.policy is not None and hasattr(self.policy, "observe_request"):
            self.policy.observe_request(now)
        ctx.running = True
        t0 = time.perf_counter()
        try:
            logits, st = self.core.swapin_prefill(ctx, new_tokens, overlap=self.overlap)
            st.prefix_hit_tokens = hit
            out = []
            tok = self._sample(logits, sampler)
            ttft = time.perf_counter() - t0
            while True:
                if forced_tokens is not None:
                    # Sampling above materializes this step's logits even during replay.
                    tok = forced_tokens[len(out)]
                out.append(tok)
                if on_token:
                    on_token(tok)
                if len(out) >= max_tokens or (stop and tok in self.stop_tokens):
                    break
                logits = self.model(mx.array([[tok]]), cache=ctx.joined)[:, -1, :]
                tok = self._sample(logits, sampler)
            ctx.tokens.extend(out)
            ctx.kv_len = ctx.joined[0].offset
            self.kv.seal(ctx)
        finally:
            ctx.running = False
        ctx.last_used = self.clock()
        ctx.turns += 1
        total = time.perf_counter() - t0
        res = GenResult(out, self.tokenizer.decode([t for t in out if t not in self.stop_tokens]),
                        ttft, total, st, prompt_tokens=len(new_tokens) + hit, new_context=is_new)
        if run_maintenance:
            res.maintain = self.maintain()
        return res

    def generate_from_prompt(self, ctx_id: str, full_tokens, **kw) -> GenResult:
        """Like an OpenAI-style request that resends the whole history: reuse the longest
        common prefix with what the conversation already holds."""
        full_tokens = list(full_tokens)
        ctx = self.kv.contexts.get(ctx_id)
        if ctx is None:
            return self.generate(ctx_id, full_tokens, **kw)
        lcp = 0
        for a, b in zip(ctx.tokens, full_tokens):
            if a != b:
                break
            lcp += 1
        if lcp < len(ctx.tokens):
            self.kv.truncate(ctx, lcp)
        return self.generate(ctx_id, full_tokens[len(ctx.tokens):], **kw)

    def chat(self, ctx_id: str, user_text: str, system: str = None, **kw) -> GenResult:
        msgs = self._messages.setdefault(ctx_id, [{"role": "system", "content": system}] if system else [])
        msgs.append({"role": "user", "content": user_text})
        prompt = self.tokenizer.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True)
        res = self.generate_from_prompt(ctx_id, prompt, **kw)
        msgs.append({"role": "assistant", "content": res.text})
        return res

    def _sample(self, logits, sampler) -> int:
        if sampler is None:
            return int(mx.argmax(logits, axis=-1).item())
        return int(sampler(logits - mx.logsumexp(logits, axis=-1, keepdims=True)).item())

    # ---------------------------------------------------------------------------------

    def maintain(self, now: float = None):
        """Safe point: let the policy release memory.  Call it from an idle loop as well."""
        if self.policy is None:
            return None
        return self.policy.maintain(self, self.clock() if now is None else now)

    def notify_tool_call(self, ctx_id: str, expected_s: float = 0.0):
        """Application hint: this conversation is waiting for a tool and will come back."""
        if self.policy is not None and hasattr(self.policy, "hint_tool_call"):
            self.policy.hint_tool_call(ctx_id, expected_s, self.clock())

    def notify_done(self, ctx_id: str):
        """Application hint: this conversation's task is finished."""
        if self.policy is not None and hasattr(self.policy, "hint_done"):
            self.policy.hint_done(ctx_id)

    def idle(self, duration_s: float, interval_s: float = 1.0, until=None) -> list:
        """Spend idle time watching memory pressure: call maintain() every interval_s for
        duration_s (or until `until()` is true).  Returns the SwapStats of every pass that
        released something.

        Without this, pressure is only looked at when a request finishes, so a conversation
        that goes quiet while the user starts a heavy application is never released.  A server
        calls this between requests (for example whenever its request queue times out).

        It runs on the calling thread on purpose: MLX must not be touched from two threads,
        and releasing KV frees MLX arrays.  With a SimClock the wait advances the clock
        instead of sleeping."""
        released, waited = [], 0.0
        while waited < duration_s and not (until is not None and until()):
            stats = self.maintain()
            if stats is not None and stats.freed_bytes:
                released.append(stats)
            if hasattr(self.clock, "advance"):
                self.clock.advance(interval_s)
            else:
                time.sleep(interval_s)
            waited += interval_s
        return released

    def close_context(self, ctx_id: str):
        ctx = self.kv.contexts.get(ctx_id)
        if ctx is not None:
            self.kv.release_context(ctx)
            self._messages.pop(ctx_id, None)
            if self.policy is not None:
                self.policy.observe_end()
            mx.clear_cache()

    def state_table(self, ctx_id: str) -> str:
        return self.kv.state_table(self.kv.contexts[ctx_id])

    def memory(self) -> dict:
        return {"kv_resident": self.kv.resident_bytes(), "kv_full": self.kv.full_bytes(),
                "kv_on_ssd": self.kv.stored_file_bytes(), "ssd_written": self.kv.written_bytes,
                "ssd_read": self.kv.read_bytes, "mlx_active": mx.get_active_memory(),
                "footprint": osmem.footprint()}

    def close(self, save_index: bool = False):
        if save_index:
            self.kv.save_index()
        self.pool.wait_idle_all()
        self.pool.shutdown()
        if self.kv.io_error is not None:   # a background release failed after the last wait
            raise RuntimeError(f"background KV release failed: {self.kv.io_error}") from self.kv.io_error
