"""Real memory pressure for 1a: our MLX engine serving WildChat conversations (real.md).

    python -m pressure_score.llm_load --model mlx-community/Llama-3.1-8B-Instruct-4bit \\
        --out pressure_score/results/real/<run>/llm.csv

WildChat (allenai/WildChat, public) conversations are replayed in the engine with no release
policy, so every conversation's KV stays resident and memory use grows with real text.
`--active` conversations are interleaved turn by turn; when one ends, the next starts.  Each turn
resends the conversation so far (the real user and assistant text, chat template) and generates
`--gen-tokens` tokens: the KV holds the real replies, not the generated ones.  There is no think
time between turns: the replay compresses time to build pressure inside one run.

Loads the model, prints "ready <pid>", then waits for a line "go" on stdin and replays until
SIGTERM, or until the conversations run out.  One row per turn in --out.  The KV store
(--store-dir, else a temporary directory) is deleted on exit; with no policy nothing should be
written there, and --max-write-gb caps it anyway.  run_real deletes it too, in case this process
was killed.  MLX runs only in this process's main thread.
"""

import argparse
import csv
import os
import random
import shutil
import signal
import sys
import tempfile
import time

from mzmac import osmem

HERE = os.path.dirname(os.path.abspath(__file__))
WILDCHAT = os.environ.get("WILDCHAT_PARQUET", os.path.join(
    HERE, "..", "..", "data", "wildchat", "data", "train-00000-of-00014.parquet"))
FIELDS = ["t_mono", "conv", "conv_hash", "turn", "prompt_tokens", "new_tokens", "ctx_tokens",
          "kv_resident_mib", "footprint_mib", "ttft_s", "total_s"]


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
    a = ap.parse_args()

    stop = {"now": False}
    signal.signal(signal.SIGTERM, lambda *_: stop.update(now=True))
    signal.signal(signal.SIGINT, lambda *_: stop.update(now=True))

    from mzmac.engine import MzEngine
    from mzmac.profile import load_profile
    store = a.store_dir or tempfile.mkdtemp(prefix="llm_load_")
    os.makedirs(store, exist_ok=True)
    try:
        prof = load_profile(os.path.join(HERE, "..", "results", f"device_profile_{a.model.split('/')[-1]}.json"))
        eng = MzEngine(a.model, store_dir=store, profile=prof, auto_profile=prof is None)
        eng.kv.write_limit_bytes = int(a.max_write_gb * 1e9)
        convs = pick_conversations(a.trace, a.conversations, a.seed, a.min_turns, a.min_chars)
        queue = [(h, turn_prompts(eng.tokenizer, msgs, a.max_conv_tokens)) for h, msgs in convs]
        queue = [(h, p) for h, p in queue if p]
        print("ready", os.getpid(), len(queue), flush=True)
        if sys.stdin.readline().strip() != "go":
            return
        with open(a.out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            w.writeheader()
            active, nxt = [], 0
            while not stop["now"]:
                while len(active) < a.active and nxt < len(queue):
                    active.append({"i": nxt, "hash": queue[nxt][0], "prompts": queue[nxt][1], "turn": 0})
                    nxt += 1
                if not active:
                    break                          # every conversation replayed
                c = active.pop(0)
                toks = c["prompts"][c["turn"]]
                r = eng.generate_from_prompt(f"c{c['i']}", toks, max_tokens=a.gen_tokens)
                w.writerow({"t_mono": time.monotonic(), "conv": c["i"], "conv_hash": c["hash"], "turn": c["turn"],
                            "prompt_tokens": len(toks), "new_tokens": len(r.tokens),
                            "ctx_tokens": sum(len(x.tokens) for x in eng.kv.contexts.values()),
                            "kv_resident_mib": eng.kv.resident_bytes() / 2**20,
                            "footprint_mib": osmem.footprint() / 2**20, "ttft_s": r.ttft_s, "total_s": r.total_s})
                f.flush()
                c["turn"] += 1
                if c["turn"] < len(c["prompts"]):
                    active.append(c)
    finally:
        shutil.rmtree(store, ignore_errors=True)


if __name__ == "__main__":
    main()
