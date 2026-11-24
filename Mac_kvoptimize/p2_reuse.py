"""P2：分開驗證 prefix reuse、closed-loop 併發及交錯多輪 session。"""

import argparse
import ast
from concurrent.futures import ThreadPoolExecutor
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import random
import re
import socket
import statistics
import sys
import time
import urllib.error
import urllib.request
import uuid
from datetime import datetime, timezone

import p0_smoke as p0
import p1_context as p1
from p2_events import EventCollector


ROOT = p1.ROOT
MODEL = p1.MODEL
BLOCKS = 288
BLOCK_SIZE = 16
MAX_LEN = 2048
ACTIVE_EVENTS = None
ENV = {**p1.ENV, "VLLM_SERVER_DEV_MODE": "1"}
SERVER_ARGS = [
    "serve", MODEL, "--served-model-name", MODEL,
    "--revision", p1.REVISION, "--tokenizer-revision", p1.REVISION,
    "--host", "127.0.0.1", "--port", "8000", "--dtype", "bfloat16",
    "--seed", "0", "--max-model-len", str(MAX_LEN), "--max-num-seqs", "4",
    "--block-size", "16", "--num-gpu-blocks-override", str(BLOCKS),
    "--max-num-batched-tokens", "2048", "--enable-chunked-prefill",
    "--enable-prefix-caching", "--enable-prompt-tokens-details",
    "--kv-cache-metrics", "--kv-cache-metrics-sample", "1.0",
]
COUNTERS = (
    "prefix_cache_queries_total", "prefix_cache_hits_total", "num_preemptions_total",
    "request_prefill_kv_computed_tokens_sum", "request_prefill_time_seconds_sum",
    "request_decode_time_seconds_sum", "request_queue_time_seconds_sum",
    "request_prefill_time_seconds_count", "kv_block_lifetime_seconds_count",
)


def api(path, payload):
    req = urllib.request.Request(p0.BASE + path, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=15) as response:
            return json.load(response)
    except urllib.error.HTTPError as error:
        body = error.read().decode(errors="replace")
        raise RuntimeError(f"HTTP {error.code} {path}: {body}") from error


def metrics():
    raw = p0.get("/metrics")
    parsed = p1.parse_metrics(raw)
    values = {name: p1.metric(parsed, name) for name in COUNTERS}
    return raw, values


def settled_metrics(before, count, queries, hits):
    deadline = time.monotonic() + 15
    while True:
        raw, after = metrics()
        completed = after["request_prefill_time_seconds_count"] - before["request_prefill_time_seconds_count"]
        if completed > count:
            raise ValueError("指標包含額外請求；請勿同時使用此 server")
        if (completed == count
                and after["prefix_cache_queries_total"] - before["prefix_cache_queries_total"] == queries
                and after["prefix_cache_hits_total"] - before["prefix_cache_hits_total"] == hits):
            return raw, after
        if time.monotonic() >= deadline:
            raise TimeoutError("完成請求後，metrics 尚未反映本組請求數；停止以免錯誤歸因")
        time.sleep(0.2)


def reset(out, label):
    result = api("/reset_prefix_cache", {})
    p0.save(out / (label + "_reset.json"), result)
    if result.get("success") is not True:
        raise ValueError("prefix cache reset 未成功，不能將下一個請求標記為 cold")


def common_prefix(a, b):
    for index, (left, right) in enumerate(zip(a, b)):
        if left != right:
            return index
    return min(len(a), len(b))


def build_workload(seed=0):
    source = json.loads(p1.SOURCE_REQUEST.read_text())
    anchor = source["prompt"]
    if source["model"] != MODEL or len(anchor) != 1024:
        raise ValueError("P0 source request 不符")
    vocabulary = sorted(set(anchor))
    if len(vocabulary) < 8:
        raise ValueError("已驗證 token vocabulary 不足")
    rng = random.Random(seed)

    def fresh(length, first):
        result = [rng.choice(vocabulary) for _ in range(length)]
        result[0] = first
        return result

    targets = {}
    for shared in (0, 256, 512, 768, 1024):
        target = list(anchor)
        if shared < 1024:
            suffix = [rng.choice(vocabulary) for _ in range(1024 - shared)]
            suffix[0] = next(token for token in vocabulary if token != anchor[shared])
            target = anchor[:shared] + suffix
        if common_prefix(anchor, target) != shared:
            raise ValueError("前綴比例建構錯誤")
        targets[str(shared)] = target
    independent = [fresh(1024, vocabulary[index]) for index in range(4)]
    sessions = [{"initial": fresh(256, vocabulary[index]),
                 "user_turns": [[rng.choice(vocabulary) for _ in range(256)] for _ in range(3)]}
                for index in range(4)]
    retention = [fresh(1024, vocabulary[index]) for index in range(6)]
    return {"seed": seed, "anchor": anchor, "targets": targets,
            "independent": independent, "sessions": sessions, "retention": retention,
            "note": "以 P0 已驗證的 token IDs 建構 synthetic traces；partial cases 第一個不同位置精確受控，不代表自然語言品質。"}


def validate_server(text, log):
    parsed = p1.parse_metrics(text)
    entries = parsed.get("vllm:cache_config_info", [])
    if len(entries) != 1:
        raise ValueError("找不到單一 cache_config_info")
    labels = dict(re.findall(r'(\w+)="([^"\\]*)"', entries[0][0]))
    expected = {"num_gpu_blocks": str(BLOCKS), "block_size": "16",
                "kv_cache_size_tokens": str(BLOCKS * BLOCK_SIZE),
                "enable_prefix_caching": "True", "kv_offloading_size": "None"}
    for key, value in expected.items():
        if labels.get(key) != value:
            raise ValueError(f"有效設定不符：{key}={labels.get(key)}，預期 {value}")
    matches = re.findall(r"non-default args: (\{.*\})", log)
    if len(matches) != 1:
        raise ValueError("無法核對本次 server 啟動參數")
    class ConfigLiteral(ast.NodeTransformer):
        def visit_Call(self, node):
            if isinstance(node.func, ast.Name) and node.func.id == "KVEventsConfig" and not node.args:
                if any(keyword.arg is None for keyword in node.keywords):
                    raise ValueError("不支援的 KVEventsConfig 紀錄")
                return ast.Dict(keys=[ast.Constant(keyword.arg) for keyword in node.keywords],
                                values=[keyword.value for keyword in node.keywords])
            return node

    flags = ast.literal_eval(ConfigLiteral().visit(ast.parse(matches[0], mode="eval")))
    expected_flags = {"revision": p1.REVISION, "tokenizer_revision": p1.REVISION,
                      "max_model_len": MAX_LEN, "max_num_seqs": 4,
                      "max_num_batched_tokens": 2048, "dtype": "bfloat16",
                      "enable_prompt_tokens_details": True, "kv_cache_metrics": True,
                      "kv_cache_metrics_sample": 1.0}
    for key, value in expected_flags.items():
        if flags.get(key) != value:
            raise ValueError(f"啟動設定不符：{key}={flags.get(key)}，預期 {value}")
    if flags.get("served_model_name") not in (MODEL, [MODEL]):
        raise ValueError("API 模型名稱必須固定")
    events = flags.get("kv_events_config")
    if (not isinstance(events, dict) or not events.get("enable_kv_cache_events")
            or events.get("publisher") != "zmq"
            or not events.get("endpoint", "").startswith("ipc:///tmp/mac_kv_p2_")):
        raise ValueError("尚未啟用本輪的本機 KV event publisher")
    if flags.get("kv_transfer_config") is not None or any(word in log for word in (
        "MetalOffloadingConnector", "OffloadingConnector", "TurboQuant enabled"
    )):
        raise ValueError("本輪不得啟用 offloading／TurboQuant")
    if f"Shared attention cache: {BLOCKS} blocks," not in log or "Application startup complete" not in log:
        raise ValueError("尚未確認 Metal KV allocation 與 API ready")
    if "dtype=torch.bfloat16" not in log:
        raise ValueError("尚未確認 bfloat16 啟動設定")
    if p1.metric(parsed, "num_requests_running") or p1.metric(parsed, "num_requests_waiting"):
        raise ValueError("server 尚有其他請求")
    return {"cache_config": labels, "startup_flags": flags}


def prepare():
    with socket.socket() as sock:
        if sock.connect_ex(("127.0.0.1", 8000)) == 0:
            raise ValueError("8000 port 仍有服務，請先在 P1 server 終端機按 Ctrl+C")
    git = p0.command(["git", "-C", str(ROOT.parent / "vllm-metal"), "rev-parse", "HEAD"])
    dirty = p0.command(["git", "-C", str(ROOT.parent / "vllm-metal"), "status", "--short"])
    if git.get("stdout", "").strip() != p1.BACKEND_REVISION or dirty.get("returncode") != 0 or dirty.get("stdout", "").strip():
        raise ValueError("請先確認 backend 為未修改的 dafa052")
    checkpoint = Path.home() / ".cache/huggingface/hub" / (
        "models--mlx-community--Llama-3.1-8B-Instruct-4bit/snapshots/" + p1.REVISION
    )
    for filename in ("config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json"):
        if not (checkpoint / filename).is_file():
            raise ValueError(f"離線 checkpoint 缺少 {filename}")
    workload = build_workload()
    # 四個獨立 1024+64 請求各需 68 blocks，另保留 null block。
    if 4 * 68 > BLOCKS - 1 or MAX_LEN > (BLOCKS - 1) * BLOCK_SIZE:
        raise ValueError("P2 配置無法容納預定 workload")
    out = ROOT / "results/Phase 2 Prefix and Sessions" / (
        "run_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ_") + uuid.uuid4().hex[:8]
    )
    out.mkdir(parents=True)
    events = {"enable_kv_cache_events": True, "publisher": "zmq", "topic": "p2",
              "endpoint": "ipc:///tmp/mac_kv_p2_" + uuid.uuid4().hex + ".sock"}
    p0.save(out / "server_command.json", {"argv": [str(p1.VLLM), *SERVER_ARGS,
            "--kv-events-config", json.dumps(events)], "environment": ENV, "events": events})
    p0.save(out / "workload.json", workload)
    p0.save(out / "environment.json", {
        "model": MODEL, "revision": p1.REVISION, "git": git, "git_status": dirty,
        "packages": {name: importlib.metadata.version(name) for name in ("vllm", "vllm-metal", "mlx", "mlx-lm", "msgspec", "pyzmq")},
        "workload_sha256": hashlib.sha256(json.dumps(workload, sort_keys=True).encode()).hexdigest(),
        "kv_dtype_evidence": "dafa052 allocation 路徑與 bfloat16 啟動設定，非直接 tensor 讀值。",
    })
    p0.snapshot(out, "before_model")
    p0.save(out / "status.json", {"status": "prepared"})
    print(out)


def run_request(out, label, prompt, expected_cached=None, session=None):
    payload = {"model": MODEL, "prompt": prompt, "add_special_tokens": False,
               "max_tokens": 64, "ignore_eos": True, "temperature": 0, "seed": 0,
               "stream": True, "stream_options": {"include_usage": True}, "return_token_ids": True,
               "request_id": label + "_" + uuid.uuid4().hex[:8]}
    if session is not None:
        payload["session_id"] = session
    result = p0.request(payload, out, label, expected_prompt_tokens=len(prompt),
                        allow_batched_chunks=True)
    details = result["usage"].get("prompt_tokens_details")
    cached = details.get("cached_tokens") if isinstance(details, dict) else None
    if not isinstance(cached, int) or not 0 <= cached < len(prompt):
        raise ValueError(f"{label} 缺少有效的 per-request cached_tokens，不能以 TTFT 猜測 hit")
    p0.save(out / (label + "_cache.json"), {"cached_tokens": cached, "expected_cached_tokens": expected_cached})
    if expected_cached is not None and cached != expected_cached:
        raise ValueError(f"{label} cached_tokens={cached}，預期 {expected_cached}；保留資料並停止")
    result["cached_tokens"] = cached
    return result


def observed_group(out, label, prompts, concurrency=1, expected_cached=None, sessions=None, observe=False):
    if ACTIVE_EVENTS is None:
        raise ValueError("KV event collector 未啟動")
    event_cursor = ACTIVE_EVENTS.mark()
    before_raw, before = metrics()
    (out / (label + "_before_metrics.txt")).write_text(before_raw)
    requests = []

    def task(index):
        started = time.perf_counter()
        result = run_request(out, f"{label}_q{index}", prompts[index],
                             None if expected_cached is None else expected_cached[index],
                             None if sessions is None else sessions[index])
        return {"index": index, "arrival_monotonic_s": started, "result": result}

    def execute():
        start = time.perf_counter()
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            futures = [pool.submit(task, index) for index in range(len(prompts))]
            # Executor 會等所有已提交請求結束，失敗時保留其他請求的原始輸出。
            requests.extend(future.result() for future in futures)
        return time.perf_counter() - start

    sampled = None
    if observe:
        with p1.Observer(out, label, p1.server_pids(out)) as observer:
            elapsed = execute()
        sampled = p1.observed_summary(observer)
        running = [sample["running"] for sample in observer.samples if "running" in sample]
        sampled["sampled_peak_running_requests"] = max(running) if running else None
    else:
        elapsed = execute()
    expected_hits = sum(item["result"]["cached_tokens"] for item in requests)
    after_raw, after = settled_metrics(before, len(prompts), sum(map(len, prompts)), expected_hits)
    (out / (label + "_after_metrics.txt")).write_text(after_raw)
    delta = {name: after[name] - before[name] for name in COUNTERS}
    if delta["prefix_cache_queries_total"] != sum(map(len, prompts)) or delta["prefix_cache_hits_total"] != expected_hits:
        raise ValueError(f"{label} per-request cached_tokens 與全域 prefix counters 不符")
    result = {"label": label, "concurrency": concurrency, "elapsed_s": elapsed,
              "output_tokens_per_s": len(prompts) * 64 / elapsed,
              "requests": requests, "metrics_delta": delta, "sampled_memory": sampled,
              "cache_events": ACTIVE_EVENTS.since(event_cursor)}
    p0.save(out / (label + "_group.json"), result)
    return result


def single(out, label, prompt, expected_cached=None, session=None):
    return observed_group(out, label, [prompt], expected_cached=[expected_cached],
                          sessions=[session])["requests"][0]["result"]


def prefix_phase(out, workload, repetitions):
    rng = random.Random(0)
    schedule = []
    rows = []
    for round_index in range(1, repetitions + 1):
        cases = [0, 256, 512, 768, 1024]
        rng.shuffle(cases)
        schedule.extend({"round": round_index, "shared": shared} for shared in cases)
    p0.save(out / "schedule.json", schedule)
    for item in schedule:
        shared = item["shared"]
        label = f"r{item['round']:02d}_shared{shared}"
        target = workload["targets"][str(shared)]
        reset(out, label + "_cold")
        cold = single(out, label + "_cold", target, 0)
        reset(out, label + "_seed")
        single(out, label + "_seed", workload["anchor"], 0)
        expected = min(shared, 1008)
        warm = single(out, label + "_probe", target, expected)
        rows.append({"round": item["round"], "shared_tokens": shared,
                     "cached_tokens": warm["cached_tokens"],
                     "cold_ttft_s": cold["ttft_s"], "warm_ttft_s": warm["ttft_s"],
                     "paired_ttft_speedup": cold["ttft_s"] / warm["ttft_s"],
                     "cold_tpot_s": cold["tpot_s"], "warm_tpot_s": warm["tpot_s"],
                     "output_exact_match": cold["received_token_ids"] == warm["received_token_ids"]})
        p1.write_csv(out / "pairs.csv", rows)
        print(f"前綴 {shared / 1024:.0%}：cached={warm['cached_tokens']}，TTFT {cold['ttft_s']:.3f} → {warm['ttft_s']:.3f}s", flush=True)
    summary = []
    for shared in (0, 256, 512, 768, 1024):
        group = [row for row in rows if row["shared_tokens"] == shared]
        summary.append({"shared_tokens": shared, "pairs": len(group),
                        "cached_tokens": group[0]["cached_tokens"],
                        "cold_ttft_s_median": statistics.median(row["cold_ttft_s"] for row in group),
                        "warm_ttft_s_median": statistics.median(row["warm_ttft_s"] for row in group),
                        "paired_speedup_median": statistics.median(row["paired_ttft_speedup"] for row in group),
                        "output_mismatch_pairs": sum(not row["output_exact_match"] for row in group)})
    p1.write_csv(out / "summary.csv", summary)
    p0.save(out / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return "passed_with_output_mismatches" if any(not row["output_exact_match"] for row in rows) else "passed"


def concurrency_phase(out, workload, repetitions):
    for c in (1, 2, 4):
        label = f"warmup_c{c}"
        reset(out, label)
        observed_group(out, label, workload["independent"], c, [0] * 4)
    schedule = []
    rng = random.Random(0)
    for round_index in range(1, repetitions + 1):
        cases = [1, 2, 4]
        rng.shuffle(cases)
        schedule.extend({"round": round_index, "concurrency": c} for c in cases)
    p0.save(out / "schedule.json", schedule)
    rows = []
    for item in schedule:
        c = item["concurrency"]
        label = f"r{item['round']:02d}_c{c}"
        reset(out, label)
        group = observed_group(out, label, workload["independent"], c, [0] * 4, observe=True)
        results = [item["result"] for item in group["requests"]]
        rows.append({"round": item["round"], "concurrency": c, "requests": 4,
                     "batch_elapsed_s": group["elapsed_s"], "output_tokens_per_s": group["output_tokens_per_s"],
                     "ttft_s_median": statistics.median(result["ttft_s"] for result in results),
                     "tpot_s_median": statistics.median(result["tpot_s"] for result in results),
                     "queue_time_s_sum": group["metrics_delta"]["request_queue_time_seconds_sum"],
                     "preemptions": group["metrics_delta"]["num_preemptions_total"],
                     "block_lifetime_events": group["metrics_delta"]["kv_block_lifetime_seconds_count"],
                     "removed_prefix_hashes": group["cache_events"]["removed_hash_occurrences"],
                     "sampled_peak_running_requests": group["sampled_memory"]["sampled_peak_running_requests"],
                     "sampled_peak_footprint_bytes": group["sampled_memory"]["sampled_peak_footprint_bytes"]})
        p1.write_csv(out / "batches.csv", rows)
        print(json.dumps(rows[-1], ensure_ascii=False), flush=True)
    p0.save(out / "summary.json", rows)
    return "memory_incomplete" if any(row["sampled_peak_footprint_bytes"] is None for row in rows) else "passed"


def sessions_phase(out, workload, repetitions):
    rows = []
    retention_results = []
    p0.save(out / "schedule.json", {"turns": 4, "sessions": 4,
                                    "order": "各 turn 依序 A、B、C、D；session 之間不 reset，repetition 之間 reset。"})
    for repetition in range(1, repetitions + 1):
        reset(out, f"r{repetition:02d}_sessions")
        histories = [list(session["initial"]) for session in workload["sessions"]]
        for turn in range(4):
            for index, history in enumerate(histories):
                label = f"r{repetition:02d}_s{index}_turn{turn}"
                group = observed_group(out, label, [history], sessions=[f"r{repetition}_s{index}"])
                result = group["requests"][0]["result"]
                if turn == 0 and result["cached_tokens"] != 0:
                    raise ValueError("不同 session 的首輪意外共享 prefix")
                rows.append({"repetition": repetition, "session": index, "turn": turn,
                             "input_tokens": len(history), "cached_tokens": result["cached_tokens"],
                             "ttft_s": result["ttft_s"], "tpot_s": result["tpot_s"],
                             "block_lifetime_events": group["metrics_delta"]["kv_block_lifetime_seconds_count"],
                             "removed_prefix_hashes": group["cache_events"]["removed_hash_occurrences"],
                             "preemptions": group["metrics_delta"]["num_preemptions_total"]})
                history.extend(result["received_token_ids"])
                if turn < 3:
                    history.extend(workload["sessions"][index]["user_turns"][turn])
                p1.write_csv(out / "sessions.csv", rows)
        # 單獨的保留測試：先 seed A，再用五個獨立 prompt 超過 pool 的快取容量，最後 revisit A。
        reset(out, f"r{repetition:02d}_retention")
        removed_keys = []
        seed_keys = []
        for index, prompt in enumerate(workload["retention"]):
            group = observed_group(out, f"r{repetition:02d}_retention_fill{index}", [prompt], expected_cached=[0])
            removed_keys.extend(group["cache_events"]["removed_hash_keys"])
            if index == 0:
                seed_keys = group["cache_events"]["stored_hash_keys"]
        group = observed_group(out, f"r{repetition:02d}_retention_revisit", [workload["retention"][0]])
        probe = group["requests"][0]["result"]
        retention = {"repetition": repetition,
                     "cached_tokens_after_other_sessions": probe["cached_tokens"],
                     "removed_prefix_hashes_before_revisit": len(removed_keys),
                     "seed_hashes_removed_before_revisit": len(set(seed_keys) & set(removed_keys)),
                     "first_seed_hash_removed": bool(seed_keys and seed_keys[0] in removed_keys),
                     "note": "以 BlockStored／BlockRemoved 的 prefix hash key 交叉核對；hash 不是 physical block ID。"}
        retention_results.append(retention)
        p0.save(out / f"r{repetition:02d}_retention_result.json", retention)
    p0.save(out / "summary.json", {"requests": len(rows),
            "cached_tokens": sum(row["cached_tokens"] for row in rows),
            "block_lifetime_events": sum(row["block_lifetime_events"] for row in rows),
            "removed_prefix_hashes": sum(row["removed_prefix_hashes"] for row in rows),
            "retention": retention_results,
            "note": "此摘要僅含 multi-turn；retention 填入與 revisit 的事件另見 group.json。"})
    return "passed" if all(item["seed_hashes_removed_before_revisit"] > 0 for item in retention_results) else "retention_eviction_not_observed"


def bench(run, phase, repetitions, *, retry=False):
    global ACTIVE_EVENTS
    if not 1 <= repetitions <= 20:
        raise ValueError("repetitions 必須介於 1 與 20")
    name = phase
    if retry:
        name += datetime.now(timezone.utc).strftime("_retry_%Y%m%dT%H%M%SZ_") + uuid.uuid4().hex[:8]
    out = run / name
    if out.exists():
        raise ValueError("這個 phase 已有資料；勿混合重跑，請建立新的 server run")
    log = (run / "server.log").read_text()
    effective = validate_server(p0.get("/metrics"), log)
    models = json.loads(p0.get("/v1/models"))
    if len(models["data"]) != 1 or models["data"][0]["id"] != MODEL:
        raise ValueError("API 模型名稱不符")
    out.mkdir()
    p0.save(out / "effective_config.json", effective)
    (out / "server_startup.log").write_text(log)
    workload = json.loads((run / "workload.json").read_text())
    p0.snapshot(out, "after_model")
    p0.save(out / "status.json", {"status": "running", "repetitions": repetitions})
    print(f"P2 {phase} 結果目錄：{out}", flush=True)
    status = "failed"
    events = json.loads((run / "server_command.json").read_text())["events"]
    collector = EventCollector(events["endpoint"], out)
    try:
        ACTIVE_EVENTS = collector.__enter__()
        # 每個 phase 先暖機 cold 與 hit 路徑，正式 trace 前再 reset。
        reset(out, "warmup")
        single(out, "warmup_cold", workload["anchor"], 0)
        single(out, "warmup_hit", workload["anchor"], 1008)
        collector.require_stored_events()
        reset(out, "before_measurement")
        p0.snapshot(out, "before_measurement")
        handler = {"prefix": prefix_phase, "concurrency": concurrency_phase, "sessions": sessions_phase}[phase]
        status = handler(out, workload, repetitions)
        p0.save(out / "status.json", {"status": status, "repetitions": repetitions})
    except (Exception, KeyboardInterrupt) as error:
        status = "failed"
        p0.save(out / "status.json", {"status": "failed", "error": repr(error)})
        raise
    finally:
        try:
            collector.__exit__(None, None, None)
        except Exception as error:
            status = "failed"
            p0.save(out / "status.json", {"status": "failed", "error": repr(error)})
            raise
        finally:
            ACTIVE_EVENTS = None
            p0.snapshot(out, "after_measurement")
            print(f"狀態：{status}；原始資料：{out}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("prepare")
    serve = sub.add_parser("serve")
    serve.add_argument("--run-dir", type=Path, required=True)
    measure = sub.add_parser("bench")
    measure.add_argument("--run-dir", type=Path, required=True)
    measure.add_argument("--phase", choices=("prefix", "concurrency", "sessions"), default="prefix")
    measure.add_argument("--repetitions", type=int, default=2)
    measure.add_argument("--retry", action="store_true", help="另建補測目錄，保留原 phase 的原始資料與狀態")
    args = parser.parse_args()
    if args.action == "prepare":
        prepare()
    elif args.action == "serve":
        saved = json.loads((args.run_dir / "server_command.json").read_text())
        os.environ.update(saved["environment"])
        os.execv(saved["argv"][0], saved["argv"])
    else:
        bench(args.run_dir.resolve(), args.phase, args.repetitions, retry=args.retry)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"P2 停止：{error}", file=sys.stderr, flush=True)
        raise SystemExit(1)
