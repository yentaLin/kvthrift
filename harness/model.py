"""Model loading and KV-size bookkeeping."""

import json
from pathlib import Path

import mlx.core as mx
from huggingface_hub import snapshot_download
from mlx.utils import tree_flatten
from mlx_lm import load

KV_DTYPE_BYTES = 2  # CLAUDE.md: expected KV bytes/token are for fp16


def load_config(repo: str) -> dict:
    """config.json only (no weights), so run setup can happen before the model loads."""
    return json.loads((Path(snapshot_download(repo, allow_patterns=["config.json"]))
                       / "config.json").read_text())


def load_model(repo: str):
    """Return (model, tokenizer, config dict, local snapshot path)."""
    path = Path(snapshot_download(repo))
    config = json.loads((path / "config.json").read_text())
    model, tokenizer = load(repo)
    mx.eval(model.parameters())
    return model, tokenizer, config, path


def expected_kv_bytes_per_token(config: dict, kv_bits: int = 16, group_size: int = 64) -> float:
    """2 (K and V) * layers * kv_heads * head_dim * dtype bytes, from config.json.
    kv_bits < 16 (mlx QuantizedKVCache, mx.quantize): packed values (bits/8 bytes per
    element) plus one fp16 scale and one fp16 bias per group_size elements."""
    n_layers = config["num_hidden_layers"]
    n_kv_heads = config.get("num_key_value_heads", config["num_attention_heads"])
    head_dim = config.get("head_dim") or config["hidden_size"] // config["num_attention_heads"]
    elements = 2 * n_layers * n_kv_heads * head_dim
    if kv_bits == 16:
        return elements * KV_DTYPE_BYTES
    return elements * kv_bits / 8 + elements / group_size * 2 * KV_DTYPE_BYTES


def cache_state_bytes(cache) -> int:
    """Bytes of the live KV (cache.state is sliced to offset, unlike cache.nbytes)."""
    return sum(a.nbytes for c in cache for _, a in tree_flatten(c.state))


def cache_dtype(cache) -> str:
    """Element dtype of the K/V; 'q<bits>' for a quantized cache (uint32-packed)."""
    bits = getattr(cache[0], "bits", None)
    return f"q{bits}" if bits else str(cache[0].state[0].dtype)


def lm_head(model, h):
    """Output projection of mlx_lm Llama / Qwen2 style models (Model.__call__ after
    self.model): tied embeddings or lm_head. Raises for other layouts."""
    args = getattr(model, "args", None)
    if getattr(args, "tie_word_embeddings", False):
        return model.model.embed_tokens.as_linear(h)
    if hasattr(model, "lm_head"):
        return model.lm_head(h)
    raise TypeError(f"{type(model).__name__}: no lm_head and untied embeddings; "
                    "--logits last is not supported for this model")


WIRED_POLICIES = ("0", "max_recommended")


def apply_wired_limit(policy: str) -> dict:
    """Set mx.set_wired_limit before the model loads. '0' is the MLX default (nothing
    kept resident: weights can be compressed or swapped under pressure);
    'max_recommended' is device_info()["max_recommended_working_set_size"], what
    vllm-metal sets at worker start (vllm_metal/utils.py set_wired_limit).
    Returns what was set, for meta.json."""
    if policy not in WIRED_POLICIES:
        raise ValueError(f"wired limit policy {policy!r} not in {WIRED_POLICIES}")
    limit = 0 if policy == "0" else int(mx.device_info()["max_recommended_working_set_size"])
    previous = mx.set_wired_limit(limit)
    return {"policy": policy, "limit_bytes": limit, "previous_bytes": previous}
