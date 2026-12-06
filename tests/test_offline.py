"""Self-tests for the offline / client pieces: H3 replay (benchmarks.measurement.wildchat_reuse) and the
Phase 1c metrics parsing. No MLX, no tokenizer, no network, < 1 s.

    uv run python -m tests.test_offline
"""

from benchmarks.measurement import wildchat_reuse as h3
from benchmarks.measurement.vllm_offload_ttft import delta, parse_metrics

BT = 4                                    # block tokens in these tests
COST = dict(h3.DEFAULT_COST)


def _req(tokens, turn=0, t=0.0):
    return {"tokens": tokens, "turn": turn, "t": t, "hashes": h3.chain_hashes(tokens, BT)}


def test_hashes():
    a = h3.chain_hashes(list(range(10)), BT)
    assert len(a) == 2                                    # partial block dropped
    b = h3.chain_hashes(list(range(8)) + [99, 98, 97, 96], BT)
    assert b[:2] == a and len(b) == 3                     # shared prefix -> same chain
    c = h3.chain_hashes([1, 2, 3, 4] + list(range(4, 8)), BT)
    d = h3.chain_hashes([9, 2, 3, 4] + list(range(4, 8)), BT)
    assert c[1] != d[1]                                   # same block, different prefix


def test_store():
    s = h3.Store(cap_bytes=2 * 10, block_bytes=10)
    s.put(b"a"); s.put(b"b"); s.touch(b"a"); s.put(b"c")   # evicts b (LRU, never read)
    assert b"b" not in s and b"a" in s and b"c" in s
    assert s.written == 30 and s.evicted == 10 and s.never_read_bytes == 10
    s.finish()
    assert s.never_read_bytes == 20                       # c never read


def test_simulate():
    conv1 = list(range(16))
    reqs = [_req(conv1, 0, 0), _req(conv1 + list(range(100, 108)), 1, 60), _req(conv1, 0, 61)]
    r = h3.simulate(reqs, "all", 0, BT, 10, min_len=0, cost=COST)
    assert r["bytes_written"] == 6 * 10                   # 4 blocks, then 2 new ones
    assert r["hit_tokens"] == 16 + 16 and r["requests_with_hit"] == 2
    r2 = h3.simulate(reqs, "second_hit", 0, BT, 10, min_len=0, cost=COST)
    assert r2["bytes_written"] == 4 * 10 and r2["hit_tokens"] == 16   # written at 2nd sight
    r3 = h3.simulate(reqs, "min_len", 0, BT, 10, min_len=20, cost=COST)
    assert r3["bytes_written"] == 6 * 10 and r3["hit_tokens"] == 16   # only the long request
    r4 = h3.simulate(reqs, "cost_model", 0, BT, 10, min_len=0,
                     cost={**COST, "write_ms_per_token": 1e9})
    assert r4["bytes_written"] == 0                       # writing never pays off


def test_skew_and_requests():
    reqs = [_req(list(range(8)), t=i) for i in range(5)] + [_req(list(range(50, 54)), t=9)]
    sk = h3.skew(reqs)
    assert sk["blocks"] == 3 and sk["blocks_never_reused_frac"] == 1 / 3
    assert sk["reuse_interval_s"]["p50"] == 1
    conv = [{"conversation": [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"},
                              {"role": "user", "content": "c"}], "timestamp": 100.0},
            {"conversation": [{"role": "user", "content": "x"}], "timestamp": 30.0}]
    rs = h3.requests_from(conv, lambda msgs: [len(m["content"]) for m in msgs], turn_gap_s=60)
    assert [(r["conv"], r["turn"], r["t"]) for r in rs] == [(1, 0, 30.0), (0, 0, 100.0), (0, 1, 160.0)]
    assert rs[2]["tokens"] == [1, 1, 1]                   # whole history up to user turn 2


def test_token_ids():
    assert h3.token_ids([5, 6]) == [5, 6]
    assert h3.token_ids({"input_ids": [5, 6], "attention_mask": [1, 1]}) == [5, 6]
    assert h3.token_ids({"input_ids": [[5, 6]]}) == [5, 6]


def test_parquet_limit(tmp):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from pathlib import Path
    conv = [[{"role": "user", "content": f"q{i}"}] for i in range(1200)]
    path = Path(tmp) / "w.parquet"
    pq.write_table(pa.table({"conversation": conv, "timestamp": [float(i) for i in range(1200)],
                             "other": list(range(1200))}), path, row_group_size=300)
    out = h3.load_conversations([path], limit=700)
    assert len(out) == 700 and out[-1]["conversation"][0]["content"] == "q699"
    assert out[3]["timestamp"] == 3.0


def test_metrics():
    text = """# HELP x
vllm:prefix_cache_hits_total{model="m"} 10
vllm:prefix_cache_hits_total{model="n"} 5
vllm:kv_offload_fs_store_bytes 2048
vllm:num_requests_running 3
vllm:kv_offload_total_bytes_total{engine="0",transfer_type="GPU_to_CPU"} 100
vllm:kv_offload_total_bytes_total{engine="0",transfer_type="CPU_to_GPU"} 7
vllm:kv_offload_total_bytes_created{engine="0",transfer_type="GPU_to_CPU"} 1.79e+09
"""
    m = parse_metrics(text)
    assert m == {"vllm:prefix_cache_hits_total": 15.0, "vllm:kv_offload_fs_store_bytes": 2048.0,
                 "vllm:kv_offload_total_bytes_total[GPU_to_CPU]": 100.0,
                 "vllm:kv_offload_total_bytes_total[CPU_to_GPU]": 7.0}, m
    assert delta(m, {**m, "vllm:prefix_cache_hits_total": 20.0}) == {"vllm:prefix_cache_hits_total": 5.0}


if __name__ == "__main__":
    test_hashes()
    test_store()
    test_simulate()
    test_skew_and_requests()
    test_token_ids()
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        test_parquet_limit(tmp)
    test_metrics()
    print("tests/test_offline.py: all passed")
