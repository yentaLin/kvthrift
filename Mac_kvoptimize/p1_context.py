"""P1：固定 server 配置，比較 256／1024／2048／4096 input tokens。"""

import argparse
import ast
import csv
import hashlib
import importlib.metadata
import json
import math
import os
import random
import re
import socket
import statistics
import subprocess
import sys
import threading
import time
import urllib.request
import uuid
from datetime import datetime, timezone
from pathlib import Path

import p0_smoke as p0


ROOT = Path(__file__).resolve().parent
VLLM = ROOT.parent / "vllm-metal/.venv-vllm-metal/bin/vllm"
MODEL = "mlx-community/Llama-3.1-8B-Instruct-4bit"
REVISION = "90215b22ec18e72f623dde2ea7af4097025160e2"
BACKEND_REVISION = "dafa052ff3a02374a7f5e94b8afb4f796885ccc9"
LENGTHS = (256, 1024, 2048, 4096)
BLOCKS = 272
BLOCK_SIZE = 16
POOL_TOKENS = BLOCKS * BLOCK_SIZE
USABLE_TOKENS = (BLOCKS - 1) * BLOCK_SIZE
MAX_LEN = max(LENGTHS) + 64
ENV = {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
       "VLLM_METAL_BACKEND": "mlx", "VLLM_MLX_DEVICE": "gpu"}
SOURCE_REQUEST = ROOT / (
    "results/Phase 0 Baseline Validation/single_626188f8/"
    "retry_72f171c3/request.json"
)
SERVER_ARGS = [
    "serve", MODEL, "--served-model-name", MODEL,
    "--revision", REVISION, "--tokenizer-revision", REVISION,
    "--host", "127.0.0.1", "--port", "8000", "--dtype", "bfloat16",
    "--seed", "0", "--max-model-len", str(MAX_LEN), "--max-num-seqs", "1",
    "--block-size", str(BLOCK_SIZE), "--num-gpu-blocks-override", str(BLOCKS),
    "--max-num-batched-tokens", "2048", "--enable-chunked-prefill",
    "--no-enable-prefix-caching",
]


def parse_metrics(text):
    result = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        fields = line.split()
        if len(fields) < 2:
            continue
        name = fields[0].split("{", 1)[0]
        result.setdefault(name, []).append((fields[0], float(fields[1])))
    return result


def metric(metrics, name):
    entries = metrics.get("vllm:" + name, [])
    if len(entries) != 1:
        raise ValueError(f"指標 {name} 應只有一個 engine／模型，實際為 {len(entries)}")
    return entries[0][1]


def validate_server(text, log):
    metrics = parse_metrics(text)
    entries = metrics.get("vllm:cache_config_info", [])
    if len(entries) != 1:
        raise ValueError("找不到單一 cache_config_info")
    labels = dict(re.findall(r'(\w+)="([^"\\]*)"', entries[0][0]))
    expected = {"num_gpu_blocks": str(BLOCKS), "block_size": str(BLOCK_SIZE),
                "kv_cache_size_tokens": str(POOL_TOKENS), "enable_prefix_caching": "False",
                "kv_offloading_size": "None"}
    for key, value in expected.items():
        if labels.get(key) != value:
            raise ValueError(f"有效設定不符：{key}={labels.get(key)}，預期 {value}")
    matches = re.findall(r"non-default args: (\{.*\})", log)
    if len(matches) != 1:
        raise ValueError("server.log 必須包含這次啟動的 non-default args")
    flags = ast.literal_eval(matches[0])
    expected_flags = {"revision": REVISION, "tokenizer_revision": REVISION,
                      "max_model_len": MAX_LEN, "max_num_seqs": 1,
                      "max_num_batched_tokens": 2048, "dtype": "bfloat16",
                      "enable_prefix_caching": False}
    for key, value in expected_flags.items():
        if flags.get(key) != value:
            raise ValueError(f"啟動設定不符：{key}={flags.get(key)}，預期 {value}")
    if flags.get("served_model_name") not in (MODEL, [MODEL]):
        raise ValueError("必須固定 served_model_name，避免離線模式使用本機路徑作為 API 名稱")
    if flags.get("kv_transfer_config") is not None:
        raise ValueError("這輪不得設定 KV connector")
    if any(word in log for word in ("MetalOffloadingConnector", "OffloadingConnector",
                                    "TurboQuant enabled")):
        raise ValueError("啟動紀錄出現 offloading connector 或 TurboQuant")
    if not re.search(r"Shared attention cache: 272 blocks,", log):
        raise ValueError("尚未確認實際 Metal KV allocation 為 272 blocks")
    if "dtype=torch.bfloat16" not in log or "Application startup complete" not in log:
        raise ValueError("尚未確認 bfloat16 啟動設定與 API ready")
    if metric(metrics, "num_requests_running") or metric(metrics, "num_requests_waiting"):
        raise ValueError("server 尚有其他請求；請先等它們完成")
    return {"cache_config": labels, "startup_flags": flags,
            "kv_dtype_evidence": "啟動 dtype=torch.bfloat16；dafa052 的 model_lifecycle 將 target_dtype 傳給 KV allocation，非直接 tensor 讀值。"}


def page_counters(text):
    counters = {}
    page_size = re.search(r"page size of (\d+) bytes", text)
    if page_size:
        counters["page_size"] = int(page_size[1])
    for name in ("Swapins", "Swapouts", "Pages occupied by compressor"):
        match = re.search(re.escape(name) + r":\s+(\d+)", text)
        if match:
            counters[name] = int(match[1])
    return counters


def quick_command(args):
    try:
        completed = subprocess.run(args, capture_output=True, text=True, timeout=5)
        return {"args": args, "returncode": completed.returncode,
                "stdout": completed.stdout, "stderr": completed.stderr}
    except (OSError, subprocess.TimeoutExpired) as error:
        return {"args": args, "error": str(error)}


class Observer:
    """取樣值是觀測到的峰值下界，不代表硬體真正峰值。"""

    def __init__(self, out, label, pids):
        self.path = out / (label + "_samples.jsonl")
        self.pids = pids
        self.stop = threading.Event()
        self.samples = []
        self.thread = threading.Thread(target=self.collect, daemon=True)

    def collect(self):
        with self.path.open("w") as raw:
            while not self.stop.is_set():
                sample = {"monotonic_s": time.perf_counter(), "utc": datetime.now(timezone.utc).isoformat()}
                try:
                    with urllib.request.urlopen(
                        p0.BASE + "/metrics", timeout=3
                    ) as response:
                        sample["metrics_text"] = response.read().decode()
                    metrics = parse_metrics(sample["metrics_text"])
                    sample["kv_usage_ratio"] = metric(metrics, "kv_cache_usage_perc")
                    sample["running"] = metric(metrics, "num_requests_running")
                except (OSError, ValueError) as error:
                    sample["metrics_error"] = str(error)
                sample["vm_stat"] = quick_command(["vm_stat"])
                args = ["footprint", "--noCategories", "-f", "bytes"]
                for pid in self.pids:
                    args.extend(["-p", str(pid)])
                sample["footprint"] = quick_command(args)
                match = re.search(r"Summary Footprint:\s+(\d+) B", sample["footprint"].get("stdout", ""))
                if match:
                    sample["footprint_bytes"] = int(match[1])
                sample["finished_monotonic_s"] = time.perf_counter()
                raw.write(json.dumps(sample, ensure_ascii=False) + "\n")
                raw.flush()
                self.samples.append(sample)
                self.stop.wait(1)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *args):
        self.stop.set()
        self.thread.join(timeout=20)
        if self.thread.is_alive():
            raise RuntimeError("監測執行緒未能結束，停止後續請求")


def prepare():
    if MAX_LEN > USABLE_TOKENS:
        raise ValueError(f"序列上限 {MAX_LEN} 超過扣除 null block 後的可用容量 {USABLE_TOKENS}")
    with socket.socket() as sock:
        if sock.connect_ex(("127.0.0.1", 8000)) == 0:
            raise ValueError("8000 port 仍有服務；請先在原 server 終端機按 Ctrl+C")
    git = p0.command(["git", "-C", str(ROOT.parent / "vllm-metal"), "rev-parse", "HEAD"])
    git_status = p0.command(["git", "-C", str(ROOT.parent / "vllm-metal"), "status", "--short"])
    if git.get("returncode") != 0 or git.get("stdout", "").strip() != BACKEND_REVISION:
        raise ValueError("backend revision 與已核對的 dafa052 不同，請先核對配置與 KV allocation 路徑")
    if git_status.get("returncode") != 0 or git_status.get("stdout", "").strip():
        raise ValueError("vllm-metal 有未提交變更；請先確認這輪要使用的 backend 狀態")
    checkpoint = Path.home() / ".cache/huggingface/hub" / (
        "models--mlx-community--Llama-3.1-8B-Instruct-4bit/snapshots/" + REVISION
    )
    for name in ("config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json"):
        if not (checkpoint / name).is_file():
            raise ValueError(f"離線 checkpoint 檔案不存在：{checkpoint / name}")
    source = json.loads(SOURCE_REQUEST.read_text())
    if len(source["prompt"]) != 1024 or source["model"] != MODEL:
        raise ValueError("P0 source request 的模型或 token 數不符")
    out = ROOT / "results/Phase 1 Context Scaling" / (
        "run_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ_") + uuid.uuid4().hex[:8]
    )
    out.mkdir(parents=True)
    master = (source["prompt"] * 4)[:4096]
    p0.save(out / "workload.json", {"master_token_ids": master, "source": str(SOURCE_REQUEST),
                                    "construction": "將 P0 的 1024 token IDs 重複四次，再取各長度的前綴。"})
    p0.save(out / "server_command.json", {"argv": [str(VLLM), *SERVER_ARGS], "environment": ENV})
    packages = {name: importlib.metadata.version(name) for name in ("vllm", "vllm-metal", "mlx", "mlx-lm")}
    p0.save(out / "environment.json", {
        "packages": packages, "model": MODEL, "revision": REVISION,
        "checkpoint": str(checkpoint), "model_config": json.loads((checkpoint / "config.json").read_text()),
        "git": git,
        "git_status": git_status,
        "workload_sha256": hashlib.sha256(json.dumps(master).encode()).hexdigest(),
    })
    p0.snapshot(out, "before_model")
    p0.save(out / "status.json", {"status": "prepared"})
    print(out)


def server_pids(out):
    data = json.loads((out / "after_model.json").read_text())
    for entry in data:
        if entry["args"][0] == "footprint":
            args = entry["args"]
            return [args[index + 1] for index, arg in enumerate(args) if arg == "-p"]
    raise ValueError("無法取得 server 程序樹 PID，不執行記憶體量測")


def observed_summary(observer):
    samples = observer.samples
    active = [sample for sample in samples if sample.get("running", 0) > 0]
    ratios = [sample["kv_usage_ratio"] for sample in active if "kv_usage_ratio" in sample]
    footprints = [sample["footprint_bytes"] for sample in active if "footprint_bytes" in sample]
    return {"sample_count": len(samples), "active_sample_count": len(active),
            "sampled_peak_kv_usage_ratio": max(ratios) if ratios else None,
            "sampled_peak_footprint_bytes": max(footprints) if footprints else None,
            "footprint_error_samples": sum("footprint_bytes" not in sample for sample in samples)}


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def bench(out, repetitions, seed):
    if not 1 <= repetitions <= 100:
        raise ValueError("repetitions 必須介於 1 與 100")
    status_path = out / "bench_status.json"
    if status_path.exists():
        raise ValueError("這個 run 已執行過 bench；請使用新的 server run，避免混合資料")
    log = (out / "server.log").read_text()
    metrics_text = p0.get("/metrics")
    effective = validate_server(metrics_text, log)
    (out / "server_startup.log").write_text(log)
    p0.save(out / "effective_config.json", effective)
    models = json.loads(p0.get("/v1/models"))
    if len(models["data"]) != 1 or models["data"][0]["id"] != MODEL:
        raise ValueError("API model 與計畫不符")
    p0.save(out / "models.json", models)
    p0.snapshot(out, "after_model")
    pids = server_pids(out)
    workload = json.loads((out / "workload.json").read_text())["master_token_ids"]
    schedule = []
    rng = random.Random(seed)
    for round_index in range(1, repetitions + 1):
        order = list(LENGTHS)
        rng.shuffle(order)
        schedule.extend({"round": round_index, "input_tokens": length} for length in order)
    p0.save(out / "schedule.json", {"seed": seed, "warmup_lengths": LENGTHS, "measurements": schedule})
    rows = []
    status = {"status": "running", "valid_measurements": 0}
    p0.save(status_path, status)
    print(f"結果目錄：{out}", flush=True)

    def run(length, label):
        payload = {"model": MODEL, "prompt": workload[:length], "add_special_tokens": False,
                   "max_tokens": 64, "ignore_eos": True, "temperature": 0, "seed": 0,
                   "stream": True, "stream_options": {"include_usage": True}, "return_token_ids": True}
        before_metrics = p0.get("/metrics")
        (out / (label + "_before_metrics.txt")).write_text(before_metrics)
        before_vm = quick_command(["vm_stat"])
        with Observer(out, label, pids) as observer:
            result = p0.request(payload, out, label, expected_prompt_tokens=length)
        after_vm = quick_command(["vm_stat"])
        after_metrics = p0.get("/metrics")
        (out / (label + "_after_metrics.txt")).write_text(after_metrics)
        preemptions = metric(parse_metrics(after_metrics), "num_preemptions_total") - metric(parse_metrics(before_metrics), "num_preemptions_total")
        memory = observed_summary(observer)
        memory.update(before_vm_stat=before_vm, after_vm_stat=after_vm)
        p0.save(out / (label + "_memory.json"), memory)
        if preemptions != 0:
            raise ValueError(f"{label} 出現 preemption，不納入無搶占的 context scaling")
        before = page_counters(before_vm.get("stdout", ""))
        after = page_counters(after_vm.get("stdout", ""))
        deltas = {}
        for counter in ("Swapins", "Swapouts"):
            deltas[counter] = ((after[counter] - before[counter]) * after["page_size"]
                               if counter in before and counter in after and "page_size" in after else None)
        return {"label": label, "input_tokens": length, "output_tokens": 64,
                "ttft_s": result["ttft_s"], "tpot_s": result["tpot_s"], "e2e_s": result["e2e_s"],
                "logical_input_kv_bytes_bf16": length * 131072,
                "logical_max_kv_bytes_bf16": (length + 64) * 131072,
                "logical_max_blocks": math.ceil((length + 64) / BLOCK_SIZE),
                "sampled_peak_kv_usage_ratio": memory["sampled_peak_kv_usage_ratio"],
                "sampled_peak_footprint_bytes": memory["sampled_peak_footprint_bytes"],
                "active_sample_count": memory["active_sample_count"],
                "preemptions_delta": preemptions,
                "system_swapin_bytes_delta": deltas["Swapins"],
                "system_swapout_bytes_delta": deltas["Swapouts"]}

    try:
        for length in LENGTHS:
            run(length, f"warmup_n{length}")
        p0.snapshot(out, "before_measurement")
        for item in schedule:
            length = item["input_tokens"]
            rows.append(run(length, f"r{item['round']:02d}_n{length}"))
            write_csv(out / "requests.csv", rows)
            status["valid_measurements"] = len(rows)
            p0.save(status_path, status)
        summaries = []
        for length in LENGTHS:
            group = [row for row in rows if row["input_tokens"] == length]
            summary = {"input_tokens": length, "requests": len(group)}
            for name in ("ttft_s", "tpot_s", "e2e_s"):
                values = [row[name] for row in group]
                summary.update({name + "_median": statistics.median(values), name + "_min": min(values), name + "_max": max(values)})
            for name in ("sampled_peak_kv_usage_ratio", "sampled_peak_footprint_bytes"):
                values = [row[name] for row in group if row[name] is not None]
                summary[name + "_median"] = statistics.median(values) if values else None
                summary[name + "_max"] = max(values) if values else None
                summary[name + "_valid_requests"] = len(values)
            summary["logical_input_kv_bytes_bf16"] = group[0]["logical_input_kv_bytes_bf16"]
            summaries.append(summary)
        write_csv(out / "summary.csv", summaries)
        p0.save(out / "summary.json", {"results": summaries, "notes": [
            "warmup 不納入統計；小樣本不報告 p95。",
            "記憶體與 KV usage 是約每秒取樣的觀測值，不是真正峰值；footprint 缺值不以 RSS 代替。",
            "swap 計數屬全系統，不能歸因於 server；KV bytes／blocks 是 BF16 幾何推算。",
            "MLX allocator active／cached／peak 未由 API 提供，這輪未量測。",
            "模型已在所有 context 長度 warmup；footprint 可能反映固定 pool 與保留的暫存配置。",
        ]})
        print("\n輸入長度 | TTFT 中位數(s) | TPOT 中位數(ms) | E2E 中位數(s) | KV使用率峰值中位數 | footprint峰值中位數(GiB)", flush=True)
        for row in summaries:
            ratio = row["sampled_peak_kv_usage_ratio_median"]
            footprint = row["sampled_peak_footprint_bytes_median"]
            kv_text = f"{ratio * 100:.1f}%" if ratio is not None else "缺值"
            footprint_text = f"{footprint / 2**30:.3f}" if footprint is not None else "缺值"
            print(f"{row['input_tokens']:>8} | {row['ttft_s_median']:>14.3f} | {row['tpot_s_median'] * 1000:>15.2f} | {row['e2e_s_median']:>13.3f} | {kv_text:>18} | {footprint_text:>24}", flush=True)
        status["status"] = "passed"
        if any(row["sampled_peak_footprint_bytes"] is None
               or row["sampled_peak_kv_usage_ratio"] is None
               or row["system_swapin_bytes_delta"] is None
               or row["system_swapout_bytes_delta"] is None
               or not row["active_sample_count"] for row in rows):
            status["status"] = "latency_passed_memory_incomplete"
        p0.save(status_path, status)
    except (Exception, KeyboardInterrupt) as error:
        status.update(status="failed", error=repr(error))
        p0.save(status_path, status)
        raise
    finally:
        p0.snapshot(out, "after_measurement")
        print(f"狀態：{status['status']}；原始資料：{out}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("prepare")
    serve = sub.add_parser("serve")
    serve.add_argument("--run-dir", type=Path, required=True)
    measure = sub.add_parser("bench")
    measure.add_argument("--run-dir", type=Path, required=True)
    measure.add_argument("--repetitions", type=int, default=4)
    measure.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare()
    elif args.action == "serve":
        saved = json.loads((args.run_dir / "server_command.json").read_text())
        os.environ.update(saved["environment"])
        os.execv(saved["argv"][0], saved["argv"])
    else:
        bench(args.run_dir.resolve(), args.repetitions, args.seed)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"P1 停止：{error}", file=sys.stderr, flush=True)
        raise SystemExit(1)
