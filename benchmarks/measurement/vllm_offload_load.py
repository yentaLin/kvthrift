"""Phase 1c under load: multi-turn trace replay against `vllm serve`, offload on vs off. Client only; never imports MLX. The
server is started by you (bench/vllm_offload_ttft.py shows the offload on / off command
lines); run this once per server configuration.

    uv run python -m benchmarks.measurement.vllm_offload_load --offload on --server-cmd "<vllm serve ...>" \
        --data wildchat.jsonl --rates 0.05 0.1 0.2

Sessions arrive as a Poisson process at each rate (sessions/s) for --duration-s. A session
replays one trace conversation: turn t sends every message up to and including user turn
t (the trace's own assistant replies, as recorded), so turn t's prompt extends turn
t - 1's and prefixes are reused the way a chat client reuses them. After a turn completes
the session waits an exponential think time (mean --think-s) before the next one;
--max-turns caps a session. Sessions that arrive within the window run all their turns;
the rate's summary waits for them. Rates run in the order given. Every session uses a
conversation not used before in this run (one cursor across rates), so a rate never hits
prefixes cached by an earlier rate; when the trace runs out, arrivals stop and the rate is
flagged `trace_exhausted`.

Per request (requests.csv): rate, session, turn, send time, TTFT (send -> first streamed
content), TPOT ((last token - first token) / (completion tokens - 1)), E2E, prompt and
completion tokens (usage), error. Per rate (summary.json / summary.md): TTFT and TPOT
p50 / p90 / p99, completed requests / s and output tokens / s over the rate's makespan,
goodput = share of requests with TTFT <= --slo-ttft-ms and TPOT <= --slo-tpot-ms, and
/metrics deltas (prefix cache, kv_offload, preemptions) around the rate.

--synthetic generates random-word conversations (plumbing only, never for results).
Threads only wait on HTTP (no MLX in this process).
"""

import argparse
import json
import random
import subprocess
import sys
import threading
import time
from pathlib import Path

import httpx

from benchmarks.measurement.vllm_offload_ttft import delta, parse_metrics
from benchmarks.measurement.harness.preflight import REPO_ROOT, gate
from benchmarks.measurement.harness.runner import CsvLog, RunDir

FIELDS = ["rate", "session", "turn", "t_send_s", "ttft_ms", "tpot_ms", "e2e_ms",
          "prompt_tokens", "completion_tokens", "error"]


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default="mlx-community/Llama-3.1-8B-Instruct-4bit")
    ap.add_argument("--offload", choices=["on", "off"], required=True)
    ap.add_argument("--server-cmd", required=True, help="exact `vllm serve` line, recorded in meta")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--data", type=Path, nargs="+", help="WildChat-style .jsonl / .parquet")
    src.add_argument("--synthetic", type=int, metavar="N_CONV", help="plumbing only")
    ap.add_argument("--rates", type=float, nargs="+", default=[0.05, 0.1, 0.2],
                    help="session arrival rates (sessions / s)")
    ap.add_argument("--duration-s", type=float, default=180.0)
    ap.add_argument("--think-s", type=float, default=5.0)
    ap.add_argument("--max-turns", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--max-conversations", type=int, default=2000,
                    help="conversations read from --data (read in batches; stops early)")
    ap.add_argument("--max-prompt-chars", type=int, default=12000,
                    help="skip conversations whose last turn exceeds this (keeps under max-model-len)")
    ap.add_argument("--slo-ttft-ms", type=float, default=2000.0)
    ap.add_argument("--slo-tpot-ms", type=float, default=200.0)
    ap.add_argument("--timeout-s", type=float, default=600.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", default="vllm_offload_load")
    ap.add_argument("--force", action="store_true")
    return ap.parse_args(argv)


# --- trace ------------------------------------------------------------------------------

def sessions_from(conversations: list[dict], max_turns: int, max_chars: int) -> list[list[list[dict]]]:
    """Each session = its turns; a turn = the message list sent (history + user turn)."""
    out = []
    for conv in conversations:
        msgs = [{"role": m["role"], "content": m["content"]} for m in conv.get("conversation") or []
                if m.get("role") in ("user", "assistant", "system") and m.get("content")]
        turns = [msgs[:k + 1] for k, m in enumerate(msgs) if m["role"] == "user"][:max_turns]
        if turns and sum(len(m["content"]) for m in turns[-1]) <= max_chars:
            out.append(turns)
    return out


def synthetic_conversations(n: int, rng: random.Random) -> list[dict]:
    words = "alpha beta gamma delta kv cache metal offload restore prefill decode swap page".split()
    say = lambda k: " ".join(rng.choice(words) for _ in range(k))
    return [{"conversation": [m for _ in range(rng.randint(1, 4)) for m in
                              ({"role": "user", "content": say(rng.randint(20, 200))},
                               {"role": "assistant", "content": say(rng.randint(10, 80))})]}
            for _ in range(n)]


# --- one request ------------------------------------------------------------------------

def stream_chat(client: httpx.Client, url: str, model: str, messages, max_tokens: int,
                timeout: float) -> dict:
    """Streams one chat completion. Returns ttft / tpot / e2e (ms), token counts, error."""
    body = {"model": model, "messages": messages, "max_tokens": max_tokens, "temperature": 0,
            "stream": True, "stream_options": {"include_usage": True}}
    t0 = time.perf_counter_ns()
    first = last = None
    usage = {}
    try:
        with client.stream("POST", f"{url}/v1/chat/completions", json=body, timeout=timeout) as r:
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
                    if (ch.get("delta") or {}).get("content"):
                        now = time.perf_counter_ns()
                        first = first or now
                        last = now
    except (httpx.HTTPError, json.JSONDecodeError) as e:
        return {"error": f"{type(e).__name__}: {e}"[:200]}
    end = time.perf_counter_ns()
    if first is None:
        return {"error": "no content streamed"}
    n_out = usage.get("completion_tokens")
    return {"ttft_ms": (first - t0) / 1e6, "e2e_ms": (end - t0) / 1e6,
            "tpot_ms": (last - first) / 1e6 / (n_out - 1) if n_out and n_out > 1 else None,
            "prompt_tokens": usage.get("prompt_tokens"), "completion_tokens": n_out, "error": ""}


# --- one rate -----------------------------------------------------------------------------

def run_rate(args, client, rate: float, sessions, cursor: dict, rng: random.Random,
             log: CsvLog) -> dict:
    """Poisson session arrivals for duration_s, each taking the next unused session
    (cursor['next']); returns sessions started, makespan and trace_exhausted."""
    lock = threading.Lock()
    threads = []
    t_start = time.perf_counter()

    def session(sid, turns, think):
        for t, messages in enumerate(turns):
            t_send = time.perf_counter() - t_start
            res = stream_chat(client, args.url, args.model, messages, args.max_tokens, args.timeout_s)
            with lock:
                log.write({"rate": rate, "session": sid, "turn": t, "t_send_s": round(t_send, 3), **res})
            if t + 1 < len(turns):
                time.sleep(think.pop())

    t, sid, exhausted = rng.expovariate(rate), 0, False
    while t < args.duration_s:
        if cursor["next"] >= len(sessions):
            exhausted = True
            break
        time.sleep(max(0.0, t - (time.perf_counter() - t_start)))
        turns = sessions[cursor["next"]]
        cursor["next"] += 1
        think = [rng.expovariate(1 / args.think_s) for _ in turns]
        th = threading.Thread(target=session, args=(sid, turns, think), daemon=True)
        th.start()
        threads.append(th)
        sid += 1
        t += rng.expovariate(rate)
    for th in threads:
        th.join()
    return {"sessions": sid, "makespan_s": time.perf_counter() - t_start,
            "trace_exhausted": exhausted}


def pct(xs, q):
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return None
    pos = (len(xs) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)


def summarize_rate(rows: list[dict], makespan_s: float, slo_ttft: float, slo_tpot: float) -> dict:
    ok = [r for r in rows if not r.get("error")]
    good = [r for r in ok if r["ttft_ms"] <= slo_ttft and (r["tpot_ms"] is None or r["tpot_ms"] <= slo_tpot)]
    out = {"requests": len(rows), "errors": len(rows) - len(ok),
           "req_per_s": len(ok) / makespan_s if makespan_s else None,
           "out_tok_per_s": sum(r["completion_tokens"] or 0 for r in ok) / makespan_s if makespan_s else None,
           "goodput_frac": len(good) / len(rows) if rows else None}
    for m in ("ttft_ms", "tpot_ms", "e2e_ms"):
        for q in (0.5, 0.9, 0.99):
            out[f"{m}_p{round(q * 100)}"] = pct([r[m] for r in ok], q)
    return out


def main(argv=None):
    from benchmarks.measurement.harness.meta import end_state  # imports MLX (versions); keep tests MLX-free
    args = parse_args(argv)
    # The server (8B) is already running when the client starts, so swap is recorded
    # (INFO), not gating; git, power, pressure and disk still gate.
    pre = gate([], cold=False, force=args.force, swap_gating=False)
    rng = random.Random(args.seed)
    if args.synthetic:
        convs = synthetic_conversations(args.synthetic, rng)
    else:
        from benchmarks.measurement.wildchat_reuse import load_conversations
        convs = load_conversations(args.data, args.max_conversations)
    sessions = sessions_from(convs, args.max_turns, args.max_prompt_chars)
    rng.shuffle(sessions)
    if not sessions:
        sys.exit("no usable conversations")
    run = RunDir(f"{args.name}_offload{args.offload}" + ("_SYNTHETIC" if args.synthetic else ""),
                 pre["run_class"])
    print(f"results -> {run.path}  ({len(sessions)} sessions available)")
    sha = subprocess.run(["git", "-C", str(REPO_ROOT.parent / "vllm-metal"), "rev-parse", "HEAD"],
                         capture_output=True, text=True).stdout.strip()
    client = httpx.Client(timeout=args.timeout_s)
    meta = {"run_class": pre["run_class"], "preflight": pre, "args": {k: str(v) for k, v in vars(args).items()},
            "vllm_metal_sha": sha, "sessions_available": len(sessions),
            "models_endpoint": client.get(f"{args.url}/v1/models").json()}
    run.write_json("meta.json", meta)
    log = CsvLog(run.file("requests.csv"), FIELDS)
    summary = {"run_class": pre["run_class"], "offload": args.offload,
               "synthetic": bool(args.synthetic), "per_rate": {}}
    try:
        stream_chat(client, args.url, args.model, [{"role": "user", "content": "hi"}], 4, args.timeout_s)
        cursor = {"next": 0}
        for rate in args.rates:
            m0 = parse_metrics(client.get(f"{args.url}/metrics").text)
            n0 = len(log.rows)
            window = run_rate(args, client, rate, sessions, cursor, rng, log)
            m1 = parse_metrics(client.get(f"{args.url}/metrics").text)
            s = summarize_rate(log.rows[n0:], window["makespan_s"], args.slo_ttft_ms, args.slo_tpot_ms)
            summary["per_rate"][str(rate)] = {**window, **s, "metrics_delta": delta(m0, m1)}
            print(f"rate {rate}/s: {s['requests']} requests, TTFT p50 {s['ttft_ms_p50']} ms, "
                  f"p99 {s['ttft_ms_p99']} ms, goodput {s['goodput_frac']}")
    finally:
        log.close()
        client.close()
    summary["end_state"] = end_state()
    run.write_json("summary.json", summary)
    f = lambda x, d=1: "–" if x is None else f"{x:.{d}f}"
    lines = [f"# Phase 1c load — offload {args.offload}" + (" (SYNTHETIC, plumbing only)" if args.synthetic else ""),
             "", f"model {args.model}; SLO TTFT <= {args.slo_ttft_ms:g} ms, TPOT <= {args.slo_tpot_ms:g} ms", "",
             "| sessions/s | requests | errors | TTFT p50 / p90 / p99 ms | TPOT p50 / p99 ms | req/s | out tok/s | goodput |",
             "|---|---|---|---|---|---|---|---|"]
    for rate, s in summary["per_rate"].items():
        lines.append(f"| {rate} | {s['requests']} | {s['errors']} | {f(s['ttft_ms_p50'])} / {f(s['ttft_ms_p90'])} / "
                     f"{f(s['ttft_ms_p99'])} | {f(s['tpot_ms_p50'])} / {f(s['tpot_ms_p99'])} | "
                     f"{f(s['req_per_s'], 3)} | {f(s['out_tok_per_s'])} | {f(s['goodput_frac'], 3)} |")
    with open(run.file("summary.md"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
