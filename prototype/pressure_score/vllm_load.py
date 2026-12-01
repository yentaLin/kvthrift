"""The WildChat replay of llm_load.py, served by a `vllm serve` (vllm-metal) server instead of our
MLX engine: the "pure vllm-metal" arm of the 1b comparison (real.md 7.15).

    python -m pressure_score.vllm_load --url http://127.0.0.1:8000 --server-pid PID --out llm.csv

Same conversations, order, turn prompts, `--active` interleaving, think time and `--gen-tokens`
as llm_load.py (`pick_conversations`, `turn_prompts`, `make_think` are imported from it), so the
two engines receive the same token sequences: the chat template is applied here with the
model's own tokenizer and the token ids are sent to /v1/completions.  Requests go one at a time
(llm_load's engine is serial too).  vllm-metal keeps its own KV management: a paged pool of a
fixed size reserved at start (`--kv-cache-memory-bytes` on the server), prefix caching, eviction
of cached blocks when the pool is full; nothing is released under memory pressure.

Per turn in --out: the llm_load columns this client can know (t_mono, conv, conv_hash, turn,
prompt_tokens, new_tokens, ttft_s, total_s, t_start, wait_s, think_s) plus tpot_s and error.
ttft_s here is measured at the client (request sent -> first streamed token), so it includes
HTTP and server queueing; llm_load's is measured inside the engine.

Waits for the server's /health, prints "ready <server pid> <conversations>", then waits for "go"
on stdin like llm_load.  Never imports MLX (HTTP only).
"""

import argparse
import csv
import json
import os
import signal
import sys
import time

import httpx

from . import agent_trace
from .llm_load import WILDCHAT, make_think, pick_conversations, turn_prompts
from .returns import CONV_BASE, ROLE_CHAT, ROLE_PREFILL, ROLE_RETURN, AppFreeWatch, leval_returns

FIELDS = ["t_mono", "conv", "conv_hash", "turn", "prompt_tokens", "new_tokens", "ttft_s", "total_s", "tpot_s",
          "t_start", "wait_s", "think_s", "error", "role"]


def wait_health(url: str, timeout_s: float):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        try:
            if httpx.get(f"{url}/health", timeout=2.0).status_code == 200:
                return
        except httpx.HTTPError:
            pass
        time.sleep(1.0)
    raise SystemExit(f"server at {url} not healthy after {timeout_s:.0f} s")


def stream_completion(client: httpx.Client, url: str, model: str, tokens: list, max_tokens: int, timeout: float,
                      ignore_eos: bool = False) -> dict:
    body = {"model": model, "prompt": tokens, "max_tokens": max_tokens, "temperature": 0, "stream": True,
            "stream_options": {"include_usage": True}}
    if ignore_eos:
        body["ignore_eos"] = True              # vLLM sampling extension: generate exactly max_tokens
    t0 = time.perf_counter()
    first = last = None
    usage, n_chunks = {}, 0
    try:
        with client.stream("POST", f"{url}/v1/completions", json=body, timeout=timeout) as r:
            r.raise_for_status()
            for line in r.iter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                chunk = json.loads(data)
                if chunk.get("usage"):
                    usage = chunk["usage"]
                for ch in chunk.get("choices") or []:
                    if ch.get("text"):
                        now = time.perf_counter()
                        first = first or now
                        last = now
                        n_chunks += 1
    except (httpx.HTTPError, json.JSONDecodeError) as e:
        return {"error": f"{type(e).__name__}: {e}"[:200]}
    end = time.perf_counter()
    if first is None:
        return {"error": "no text streamed"}
    n_out = usage.get("completion_tokens") or n_chunks
    return {"ttft_s": first - t0, "total_s": end - t0,
            "tpot_s": (last - first) / (n_out - 1) if n_out and n_out > 1 else None,
            "prompt_tokens": usage.get("prompt_tokens", len(tokens)), "new_tokens": n_out, "error": ""}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--server-pid", type=int, required=True)
    ap.add_argument("--model", default="mlx-community/Llama-3.1-8B-Instruct-4bit")
    ap.add_argument("--out", required=True)
    ap.add_argument("--trace", default=WILDCHAT)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--conversations", type=int, default=200)
    ap.add_argument("--active", type=int, default=4)
    ap.add_argument("--min-turns", type=int, default=3)
    ap.add_argument("--min-chars", type=int, default=8000)
    ap.add_argument("--max-conv-tokens", type=int, default=8192)
    ap.add_argument("--gen-tokens", type=int, default=16)
    ap.add_argument("--think", choices=["none", "fixed", "wildchat"], default="none")
    ap.add_argument("--think-s", type=float, default=0.0)
    ap.add_argument("--think-scale", type=float, default=0.1)
    ap.add_argument("--think-min-s", type=float, default=2.0)
    ap.add_argument("--think-max-s", type=float, default=60.0)
    ap.add_argument("--think-draw", choices=["per-turn", "sequence"], default="per-turn")
    ap.add_argument("--load-timeout-s", type=float, default=600.0)
    ap.add_argument("--request-timeout-s", type=float, default=300.0)
    ap.add_argument("--return-convs", type=int, default=0)
    ap.add_argument("--return-tokens", type=int, default=4096)
    ap.add_argument("--return-delay-s", type=float, default=5.0)
    ap.add_argument("--app-events", default=None)
    ap.add_argument("--return-build-s", type=float, default=0.0)
    agent_trace.add_args(ap)
    a = ap.parse_args()

    stop = {"now": False}
    signal.signal(signal.SIGTERM, lambda *_: stop.update(now=True))
    signal.signal(signal.SIGINT, lambda *_: stop.update(now=True))

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model)
    agentic = agent_trace.workload(a, tok)
    if agentic:
        queue = agentic[0]
    else:
        convs = pick_conversations(a.trace, a.conversations, a.seed, a.min_turns, a.min_chars)
        queue = [(h, turn_prompts(tok, msgs, a.max_conv_tokens)) for h, msgs in convs]
        queue = [(h, p) for h, p in queue if p]
    directed = leval_returns(tok, a.return_convs, a.return_tokens, a.seed) if a.return_convs else []
    watch = AppFreeWatch(a.app_events)
    wait_health(a.url, a.load_timeout_s)
    model = httpx.get(f"{a.url}/v1/models", timeout=10.0).json()["data"][0]["id"]
    print("ready", a.server_pid, len(queue), flush=True)
    if sys.stdin.readline().strip() != "go":
        return
    think = agentic[1] if agentic else make_think(a)
    gen = agentic[2] if agentic else (lambda conv, turn: a.gen_tokens)
    client = httpx.Client()
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()

        def run_turn(i, h, turn, toks, role, t_wait, think_s, max_tokens=None):
            t_start = time.monotonic()
            r = stream_completion(client, a.url, model, toks, max_tokens or a.gen_tokens, a.request_timeout_s,
                                  ignore_eos=bool(agentic))
            w.writerow({**r, "t_mono": time.monotonic(), "conv": i, "conv_hash": h, "turn": turn,
                        "t_start": t_start, "wait_s": t_start - t_wait, "think_s": think_s, "role": role})
            f.flush()
            return r

        t_go = time.monotonic()
        unbuilt, pending = list(enumerate(directed)), []    # directed returns (returns.py)
        active, nxt = [], 0
        while not stop["now"]:
            if unbuilt and time.monotonic() >= t_go + a.return_build_s:
                for k, (h, first, _) in unbuilt:
                    if stop["now"]:
                        break
                    run_turn(CONV_BASE + k, h, 0, first, ROLE_PREFILL, time.monotonic(), 0.0)
                pending, unbuilt = unbuilt, []
                continue
            if pending and watch.due(a.return_delay_s):
                for k, (h, _, back) in pending:
                    if stop["now"]:
                        break
                    run_turn(CONV_BASE + k, h, 1, back, ROLE_RETURN, time.monotonic(), 0.0)
                pending = []
                continue
            while len(active) < a.active and nxt < len(queue):
                active.append({"i": nxt, "hash": queue[nxt][0], "prompts": queue[nxt][1], "turn": 0,
                               "ready": time.monotonic()})
                nxt += 1
            if not active:
                break
            c = min(active, key=lambda x: x["ready"])
            active.remove(c)
            t_wait = c.pop("t_wait", None) or time.monotonic()
            until = min(c["ready"], time.monotonic() + 1.0) if pending or unbuilt else c["ready"]
            while not stop["now"] and time.monotonic() < until:
                time.sleep(max(0.0, min(0.1, until - time.monotonic())))
            if stop["now"]:
                break
            if time.monotonic() < c["ready"]:
                c["t_wait"] = t_wait
                active.append(c)                  # not ready yet: look at the app again
                continue
            r = run_turn(c["i"], c["hash"], c["turn"], c["prompts"][c["turn"]], ROLE_CHAT, t_wait, c.get("think", 0.0),
                         max_tokens=gen(c["i"], c["turn"]))
            if agentic and r.get("error"):
                continue                          # a failed step: the agent cannot go on (its next step needs this one)
            c["think"] = think(c["i"], c["turn"])
            c["ready"] = time.monotonic() + c["think"]
            c["turn"] += 1
            if c["turn"] < len(c["prompts"]):
                active.append(c)

if __name__ == "__main__":
    main()
