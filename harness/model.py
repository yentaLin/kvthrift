"""Model loading and KV-size bookkeeping."""

import json
from pathlib import Path

import mlx.core as mx
from huggingface_hub import snapshot_download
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


def expected_kv_bytes_per_token(config: dict) -> int:
    """2 (K and V) * layers * kv_heads * head_dim * dtype bytes, from config.json."""
    n_layers = config["num_hidden_layers"]
    n_kv_heads = config.get("num_key_value_heads", config["num_attention_heads"])
    head_dim = config.get("head_dim") or config["hidden_size"] // config["num_attention_heads"]
    return 2 * n_layers * n_kv_heads * head_dim * KV_DTYPE_BYTES


def cache_state_bytes(cache) -> int:
    """Bytes of the live KV (cache.state is sliced to offset, unlike cache.nbytes)."""
    return sum(a.nbytes for c in cache for a in c.state)


def cache_dtype(cache) -> str:
    return str(cache[0].state[0].dtype)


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
