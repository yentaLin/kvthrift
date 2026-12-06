"""Self-tests for bench/vllm_offload_load against a local fake OpenAI-style streaming server
(127.0.0.1, random port). No MLX, no vLLM, < 3 s.

    uv run python -m tests.test_vllm_offload_load
"""

import json
import random
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import httpx

from benchmarks.measurement import vllm_offload_load as load

SEEN = []


class Fake(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        body = (b"vllm:prefix_cache_hits_total 3\n" if self.path == "/metrics"
                else json.dumps({"data": [{"id": "m"}]}).encode())
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        SEEN.append(req)
        if req["messages"][-1]["content"] == "fail":
            self.send_response(500)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        time.sleep(0.02)                                   # TTFT >= 20 ms
        for tok in ("a", "b", "c"):
            self.wfile.write(f"data: {json.dumps({'choices': [{'delta': {'content': tok}}]})}\n\n".encode())
            self.wfile.flush()
            time.sleep(0.01)                               # ~10 ms between tokens
        usage = {"choices": [], "usage": {"prompt_tokens": 7, "completion_tokens": 3}}
        self.wfile.write(f"data: {json.dumps(usage)}\n\ndata: [DONE]\n\n".encode())


def test_sessions_and_synthetic():
    conv = [{"conversation": [{"role": "user", "content": "q1"}, {"role": "assistant", "content": "a1"},
                              {"role": "user", "content": "q2"}, {"role": "assistant", "content": "a2"}]},
            {"conversation": [{"role": "user", "content": "x" * 50}]}]
    s = load.sessions_from(conv, max_turns=4, max_chars=40)
    assert len(s) == 1 and len(s[0]) == 2                  # long one skipped
    assert [m["content"] for m in s[0][1]] == ["q1", "a1", "q2"]   # history + user turn
    syn = load.synthetic_conversations(5, random.Random(0))
    assert len(load.sessions_from(syn, 4, 10**6)) == 5


def test_stream_and_rate():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Fake)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        with httpx.Client() as c:
            r = load.stream_chat(c, url, "m", [{"role": "user", "content": "hi"}], 3, 10)
            assert r["error"] == "" and r["ttft_ms"] >= 20 and r["completion_tokens"] == 3, r
            assert 5 <= r["tpot_ms"] <= 100 and r["e2e_ms"] >= r["ttft_ms"], r
            bad = load.stream_chat(c, url, "m", [{"role": "user", "content": "fail"}], 3, 10)
            assert bad["error"].startswith("HTTPStatusError"), bad
            sessions = load.sessions_from(load.synthetic_conversations(6, random.Random(1)), 3, 10**6)
            rows = []
            log = SimpleNamespace(rows=rows, write=rows.append)
            args = SimpleNamespace(url=url, model="m", max_tokens=3, timeout_s=10, duration_s=0.5,
                                   think_s=0.01)
            cursor = {"next": 0}
            w = load.run_rate(args, c, 20.0, sessions, cursor, random.Random(2), log)
            assert w["trace_exhausted"] and w["sessions"] == 6 == cursor["next"], w   # each used once
            assert len(rows) == sum(len(t) for t in sessions)
            assert all(r["error"] == "" for r in rows)
            s = load.summarize_rate(rows, w["makespan_s"], slo_ttft=1000, slo_tpot=1000)
            assert s["goodput_frac"] == 1.0 and s["ttft_ms_p50"] >= 20 and s["errors"] == 0, s
            s = load.summarize_rate(rows, w["makespan_s"], slo_ttft=1, slo_tpot=1000)
            assert s["goodput_frac"] == 0.0
    finally:
        srv.shutdown()


if __name__ == "__main__":
    test_sessions_and_synthetic()
    test_stream_and_rate()
    print("tests/test_vllm_offload_load.py: all passed")
