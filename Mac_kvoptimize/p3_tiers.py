"""P3：同一份 trace 與配置 KV 記憶體預算，比較 gpu／host／file。"""

import argparse
import ast
import csv
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import random
import re
import shutil
import socket
import sys
import time
import uuid
from datetime import datetime, timezone

import p0_smoke as p0
import p1_context as p1


ROOT, MODEL = p1.ROOT, p1.MODEL
HOST_BYTES = 384 * 2**20
BLOCK_BYTES = 2 * 2**20
ARMS = {"gpu": {"blocks": 288, "host_bytes": 0},
        "host": {"blocks": 96, "host_bytes": HOST_BYTES},
        "file": {"blocks": 96, "host_bytes": HOST_BYTES}}


def workload():
    source = json.loads(p1.SOURCE_REQUEST.read_text())
    vocabulary = sorted(set(source["prompt"]))
    rng = random.Random(3)
    prompts = [[rng.choice(vocabulary) for _ in range(1024)] for _ in range(14)]
    if len({tuple(prompt[:16]) for prompt in prompts}) != len(prompts):
        raise ValueError("synthetic prompts 意外共用第一個 block")
    trace = [{"label": "warmup", "prompt": prompts[0], "measured": False}]
    trace += [{"label": f"no_reuse_{i}", "prompt": prompts[i + 1], "measured": True} for i in range(4)]
    trace += [{"label": "reuse_seed", "prompt": prompts[5], "measured": True},
              {"label": "reuse_probe", "prompt": prompts[5], "measured": True},
              {"label": "short_seed", "prompt": prompts[6], "measured": True},
              {"label": "short_filler", "prompt": prompts[7], "measured": True},
              {"label": "short_probe", "prompt": prompts[6], "measured": True}]
    trace += [{"label": f"spill_fill_{i}", "prompt": prompts[i + 8], "measured": True} for i in range(6)]
    trace += [{"label": "spill_probe", "prompt": prompts[8], "measured": True}]
    return trace


def command(arm, out):
    cfg = ARMS[arm]
    args = [str(p1.VLLM), "serve", MODEL, "--served-model-name", MODEL,
            "--revision", p1.REVISION, "--tokenizer-revision", p1.REVISION,
            "--host", "127.0.0.1", "--port", "8000", "--dtype", "bfloat16", "--seed", "0",
            "--max-model-len", "1088", "--max-num-seqs", "1", "--block-size", "16",
            "--num-gpu-blocks-override", str(cfg["blocks"]), "--max-num-batched-tokens", "2048",
            "--enable-chunked-prefill", "--enable-prefix-caching", "--enable-prompt-tokens-details",
            "--distributed-executor-backend", "uni"]
    if arm != "gpu":
        extra = {"cpu_bytes_to_use": cfg["host_bytes"], "block_size": 16,
                 "offload_prompt_only": True, "secondary_tiers": []}
        if arm == "file":
            extra["secondary_tiers"] = [{"type": "fs", "root_dir": str(out / "kv_store"), "max_size_gib": 1.0}]
        args += ["--kv-transfer-config", json.dumps({
            "kv_connector": "MetalOffloadingConnector",
            "kv_connector_module_path": "vllm_metal.v1.kv_offload.connector",
            "kv_role": "kv_both", "kv_connector_extra_config": extra})]
    return args


def prepare(arm):
    with socket.socket() as sock:
        if sock.connect_ex(("127.0.0.1", 8000)) == 0:
            raise ValueError("8000 port 仍有 server；請先在舊 server 終端機按 Ctrl+C")
    git = p0.command(["git", "-C", str(ROOT.parent / "vllm-metal"), "rev-parse", "HEAD"])
    dirty = p0.command(["git", "-C", str(ROOT.parent / "vllm-metal"), "status", "--short"])
    if git.get("stdout", "").strip() != p1.BACKEND_REVISION or dirty.get("returncode") != 0 or dirty.get("stdout", "").strip():
        raise ValueError("backend 必須為未修改的 dafa052")
    checkpoint = Path.home() / ".cache/huggingface/hub" / (
        "models--mlx-community--Llama-3.1-8B-Instruct-4bit/snapshots/" + p1.REVISION)
    for name in ("config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json"):
        if not (checkpoint / name).is_file():
            raise ValueError(f"checkpoint 缺少 {name}")
    base = ROOT / "results/Phase 3 KV Tiers"
    base.mkdir(parents=True, exist_ok=True)
    if arm == "file" and shutil.disk_usage(base).free < 2 * 2**30:
        raise ValueError("file tier 需要容納 1 GiB cap 與量測紀錄的空間")
    out = base / (datetime.now(timezone.utc).strftime("run_%Y%m%dT%H%M%SZ_") + arm + "_" + uuid.uuid4().hex[:8])
    out.mkdir()
    trace = workload()
    digest = hashlib.sha256(json.dumps(trace, sort_keys=True).encode()).hexdigest()
    env = {**p1.ENV, "MAC_KV_P3_TRACE": str(out / "io_trace.jsonl"),
           "PYTHONPATH": os.pathsep.join([str(ROOT / "p3_startup"), str(ROOT), os.environ.get("PYTHONPATH", "")])}
    metadata = {"arm": arm, "argv": command(arm, out), "environment": env,
                "gpu_blocks": ARMS[arm]["blocks"], "host_bytes": ARMS[arm]["host_bytes"],
                "configured_kv_memory_bytes": ARMS[arm]["blocks"] * BLOCK_BYTES + ARMS[arm]["host_bytes"],
                "model_revision": p1.REVISION, "backend_git": git, "workload_sha256": digest,
                "packages": {name: importlib.metadata.version(name) for name in ("vllm", "vllm-metal", "mlx", "mlx-lm")}}
    p0.save(out / "server_command.json", metadata)
    p0.save(out / "workload.json", trace)
    p0.snapshot(out, "before_model")
    p0.save(out / "status.json", {"status": "prepared"})
    print(out)


def scalar(raw, name, **labels):
    entries = p1.parse_metrics(raw).get("vllm:" + name, [])
    values = [value for series, value in entries if all(f'{key}="{val}"' in series for key, val in labels.items())]
    return sum(values) if values else None


def counter_delta(before, after, name, **labels):
    old, new = scalar(before, name, **labels), scalar(after, name, **labels)
    # Offloading counters 可能在第一次 transfer 後才建立 series。
    # 兩邊皆缺少仍保留 None，不把不支援的指標當成 0。
    return new - (old if old is not None else 0) if new is not None else None


def request_deltas(before, after):
    values = {}
    for name in ("request_prefill_kv_computed_tokens_sum", "kv_offload_load_bytes_total",
                 "kv_offload_store_bytes_total", "kv_offload_tiering_read_bytes_total",
                 "kv_offload_tiering_write_bytes_total", "kv_offload_tiering_read_time_total"):
        values[name + "_delta"] = counter_delta(before, after, name)
    for source in ("device", "host", "disk"):
        values[source + "_cached_tokens_delta"] = counter_delta(
            before, after, "prompt_tokens_cached_by_source_total", source=source)
    return values


def output_checks(out):
    checks = {}
    for seed, probe in (("reuse_seed", "reuse_probe"), ("short_seed", "short_probe"), ("spill_fill_0", "spill_probe")):
        left_request = json.loads((out / (seed + "_request.json")).read_text())
        right_request = json.loads((out / (probe + "_request.json")).read_text())
        for field in ("model", "prompt", "temperature", "seed", "max_tokens", "add_special_tokens"):
            if left_request.get(field) != right_request.get(field):
                raise ValueError(f"{seed} 與 {probe} 的 {field} 不同，不能做配對輸出檢查")
        left = json.loads((out / (seed + "_result.json")).read_text())["received_token_ids"]
        right = json.loads((out / (probe + "_result.json")).read_text())["received_token_ids"]
        difference = next((index for index, (a, b) in enumerate(zip(left, right)) if a != b), None)
        checks[probe] = {"seed": seed, "equal": left == right,
                         "first_difference_0based": difference,
                         "different_positions": [index for index, (a, b) in enumerate(zip(left, right)) if a != b],
                         "cold_token": left[difference] if difference is not None else None,
                         "probe_token": right[difference] if difference is not None else None}
    return checks


def assess_restore(summary, rows):
    arm, io = summary["arm"], summary["io"]
    if any(not item["equal"] for item in summary.get("probe_output_checks", {}).values()):
        return "requires_correctness_validation"
    if arm == "file" and io["unique_useful_restored_keys"] == 0:
        return "file_restore_not_observed"
    if arm == "host" and (io["unique_host_to_gpu_restored_keys"] == 0
                          or not any((row["host_cached_tokens_delta"] or 0) > 0 for row in rows)):
        return "host_restore_not_observed"
    if not summary["reuse_probe_matches_seed"]:
        return "passed_with_output_mismatch"
    if arm == "file" and io["native_c_syscall_bytes_unavailable"]:
        return "restore_measured_application_bytes_incomplete"
    return "passed"


def validate(log, raw, cfg):
    entries = p1.parse_metrics(raw).get("vllm:cache_config_info", [])
    if len(entries) != 1:
        raise ValueError("找不到單一 cache_config_info")
    labels = dict(re.findall(r'(\w+)="([^"\\]*)"', entries[0][0]))
    for name, expected in {"num_gpu_blocks": str(cfg["gpu_blocks"]), "block_size": "16", "enable_prefix_caching": "True"}.items():
        if labels.get(name) != expected:
            raise ValueError(f"有效配置不符：{name}={labels.get(name)}，預期 {expected}")
    if f"Shared attention cache: {cfg['gpu_blocks']} blocks," not in log or "Application startup complete" not in log:
        raise ValueError("尚未確認實際 allocation 與 API ready")
    # JSON CLI 參數會以 dataclass repr 出現在 log，只把指定設定物件轉為 literals。
    class Literals(ast.NodeTransformer):
        def visit_Call(self, node):
            if isinstance(node.func, ast.Name) and node.func.id in ("KVTransferConfig", "KVEventsConfig") and not node.args:
                if any(item.arg is None for item in node.keywords):
                    raise ValueError("不支援的設定紀錄")
                return ast.Dict(keys=[ast.Constant(item.arg) for item in node.keywords], values=[item.value for item in node.keywords])
            return node
    match = re.search(r"non-default args: (\{.*\})", log)
    if not match:
        raise ValueError("缺少啟動參數")
    flags = ast.literal_eval(Literals().visit(ast.parse(match[1], mode="eval")))
    for name, expected in {"revision": p1.REVISION, "tokenizer_revision": p1.REVISION, "max_model_len": 1088,
                           "max_num_seqs": 1, "dtype": "bfloat16", "enable_prompt_tokens_details": True}.items():
        if flags.get(name) != expected:
            raise ValueError(f"啟動配置不符：{name}={flags.get(name)}")
    transfer = flags.get("kv_transfer_config")
    if cfg["arm"] == "gpu":
        if transfer is not None or "KV offloading host pool:" in log:
            raise ValueError("gpu arm 不得啟用 offloading")
    else:
        if not isinstance(transfer, dict) or transfer.get("kv_connector") != "MetalOffloadingConnector":
            raise ValueError("缺少 Metal offloading connector")
        extra = transfer.get("kv_connector_extra_config", {})
        if extra.get("cpu_bytes_to_use") != cfg["host_bytes"] or "KV offloading host pool:" not in log:
            raise ValueError("host pool requested／runtime 證據不符")
        pool = re.search(r"KV offloading host pool: [\d.]+ MB \((\d+) chunks x (\d+) blocks,", log)
        if not pool or int(pool[1]) * int(pool[2]) * BLOCK_BYTES != cfg["host_bytes"]:
            raise ValueError("host pool 的有效 chunks／blocks 容量不符")
        tiers = extra.get("secondary_tiers", [])
        if cfg["arm"] == "host" and tiers:
            raise ValueError("host arm 不得設定 file tier")
        if cfg["arm"] == "file":
            if (len(tiers) != 1 or tiers[0].get("type") not in ("fs", "MetalFileSystemTierManager")
                    or tiers[0].get("max_size_gib") != 1.0):
                raise ValueError("file arm 必須有 1 GiB cap 的 fs tier")
    if scalar(raw, "num_requests_running") or scalar(raw, "num_requests_waiting"):
        raise ValueError("server 有其他請求")
    return {"cache_config": labels, "startup_flags": flags}


def read_trace(path, offset=0):
    if not path.exists():
        raise ValueError("缺少量測 hook trace；請使用 p3_server.fish 啟動")
    with path.open("rb") as stream:
        stream.seek(offset)
        lines = stream.read().splitlines()
    return [json.loads(line) for line in lines if line]


def io_summary(events, successful_ids):
    io = [event for event in events if event["kind"] == "fs_io"]
    written = {key for event in io if event["operation"] == "store" for key in event["keys"]}
    loaded = {key for event in io if event["operation"] == "load" for key in event["keys"]}
    restored = {item["key"] for event in events if event["kind"] == "gpu_load_completed"
                and any(request_id in event["request_id"] for request_id in successful_ids)
                for item in event["keys"] if item["source"] == "disk"}
    host_restored = {item["key"] for event in events if event["kind"] == "gpu_load_completed"
                     and any(request_id in event["request_id"] for request_id in successful_ids)
                     for item in event["keys"] if item["source"] == "host"}
    useful = written & loaded & restored
    native_c = any(event.get("backend") == "native_c" for event in io)
    return {"application_write_bytes": None if native_c else sum(event.get("application_write_bytes", 0) or 0 for event in io),
            "application_read_bytes": None if native_c else sum(event.get("application_read_bytes", 0) or 0 for event in io),
            "new_file_payload_bytes": sum(event["completed_payload_bytes"] for event in io if event["operation"] == "store"),
            "unique_written_keys": len(written), "unique_file_loaded_keys": len(loaded),
            "unique_host_to_gpu_restored_keys": len(host_restored),
            "unique_file_to_gpu_restored_keys": len(restored), "unique_useful_restored_keys": len(useful),
            "useful_restore_fraction": len(useful) / len(written) if written else None,
            "useful_keys": sorted(useful), "native_c_syscall_bytes_unavailable": native_c}


def wait_completed(before, arm):
    deadline = time.monotonic() + 30
    while True:
        raw = p0.get("/metrics")
        completed = scalar(raw, "request_prefill_time_seconds_count")
        if completed is None:
            raise ValueError("缺少完成請求指標")
        if completed - before > 1:
            raise ValueError("出現額外請求，不能歸因本次 metrics")
        names = [] if arm == "gpu" else ["kv_offload_cpu_cache_usage_perc"]
        if arm == "file":
            names += ["kv_offload_tiering_active_cascade_jobs", "kv_offload_tiering_active_promotion_jobs"]
        active = [scalar(raw, name) for name in names]
        if completed - before == 1 and all(value == 0 for value in active):
            return raw
        if time.monotonic() > deadline:
            raise TimeoutError("等待 offloading／metrics 完成逾時；保留原始結果")
        time.sleep(0.2)


def bench(out):
    cfg = json.loads((out / "server_command.json").read_text())
    if (out / "bench_status.json").exists():
        raise ValueError("此 run 已執行過 bench，重跑請重新建立 server run")
    log = (out / "server.log").read_text()
    p0.save(out / "effective_config.json", validate(log, p0.get("/metrics"), cfg))
    models = json.loads(p0.get("/v1/models"))
    if len(models["data"]) != 1 or models["data"][0]["id"] != MODEL:
        raise ValueError("API model 名稱不符")
    trace_path = out / "io_trace.jsonl"
    if not any(event["kind"] == "hook_installed" for event in read_trace(trace_path)):
        raise ValueError("量測 hook 未啟動")
    p0.snapshot(out, "after_model")
    rows, successful_ids = [], []
    status = {"status": "running", "arm": cfg["arm"]}
    p0.save(out / "bench_status.json", status)
    print(f"P3 {cfg['arm']} 結果目錄：{out}", flush=True)
    offset = None
    try:
        for item in json.loads((out / "workload.json").read_text()):
            label = item["label"]
            before = p0.get("/metrics")
            (out / (label + "_before_metrics.txt")).write_text(before)
            count = scalar(before, "request_prefill_time_seconds_count")
            if count is None:
                raise ValueError("缺少 request count")
            request_id = "p3_" + label + "_" + uuid.uuid4().hex[:8]
            payload = {"model": MODEL, "prompt": item["prompt"], "add_special_tokens": False,
                       "max_tokens": 64, "ignore_eos": True, "temperature": 0, "seed": 0,
                       "stream": True, "stream_options": {"include_usage": True},
                       "return_token_ids": True, "request_id": request_id}
            result = p0.request(payload, out, label, allow_batched_chunks=True)
            after = wait_completed(count, cfg["arm"])
            (out / (label + "_after_metrics.txt")).write_text(after)
            details = result["usage"].get("prompt_tokens_details")
            cached = details.get("cached_tokens") if isinstance(details, dict) else None
            if not isinstance(cached, int):
                raise ValueError("缺少 per-request cached_tokens")
            if not item["measured"]:
                time.sleep(0.5)
                hooks = read_trace(trace_path)
                if cfg["arm"] != "gpu" and not any(event.get("module") == "vllm.v1.kv_offload.tiering.manager" for event in hooks):
                    raise ValueError("offloading manager hook 未安裝")
                if cfg["arm"] == "file" and not any(event["kind"] == "fs_io_backend" for event in hooks):
                    raise ValueError("filesystem I/O hook 未安裝")
                offset = trace_path.stat().st_size
                p0.snapshot(out, "before_measurement")
                continue
            successful_ids.append(request_id)
            row = {"label": label, "request_id": request_id, "ttft_s": result["ttft_s"],
                   "tpot_s": result["tpot_s"], "e2e_s": result["e2e_s"], "cached_tokens": cached,
                   "largest_chunk_tokens": result["largest_chunk_tokens"]}
            row.update(request_deltas(before, after))
            rows.append(row)
            p1.write_csv(out / "requests.csv", rows)
        if offset is None:
            raise ValueError("未完成 warmup")
        events = read_trace(trace_path, offset)
        summary = {"arm": cfg["arm"], "workload_sha256": cfg["workload_sha256"],
                   "configured_kv_memory_bytes": cfg["configured_kv_memory_bytes"],
                   "probes": [row for row in rows if row["label"].endswith("probe")],
                   "io": io_summary(events, successful_ids),
                   "notes": ["單一 exploratory trace，尚無 repetitions／CI，不報告 p95。",
                             "以用戶端 token event 計時，允許傳輸合併 tokens；TPOT 是用戶端平均間隔。",
                             "file I/O 可能命中 OS cache；不是 physical SSD／NAND bytes 或純 SSD latency。",
                             "三組配置 KV bytes 相同，但 host 與 GPU 可能持有重複 KV，不保證 unique capacity 相同。"]}
        seed = json.loads((out / "reuse_seed_result.json").read_text())
        probe = json.loads((out / "reuse_probe_result.json").read_text())
        summary["reuse_probe_matches_seed"] = seed["received_token_ids"] == probe["received_token_ids"]
        summary["probe_output_checks"] = output_checks(out)
        status["status"] = assess_restore(summary, rows)
        p0.save(out / "summary.json", summary)
        p0.save(out / "bench_status.json", status)
        print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    except (Exception, KeyboardInterrupt) as error:
        status.update(status="failed", error=repr(error))
        p0.save(out / "bench_status.json", status)
        raise
    finally:
        p0.snapshot(out, "after_measurement")
        print(f"狀態：{status['status']}；結果：{out}", flush=True)


def reanalyze(out):
    summary = json.loads((out / "summary.json").read_text())
    old_status = json.loads((out / "bench_status.json").read_text())
    if old_status["status"] in ("running", "failed"):
        raise ValueError("僅能重分析已完成的 trace，不修改 running／failed run")
    with (out / "requests.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    expected = [item["label"] for item in json.loads((out / "workload.json").read_text()) if item["measured"]]
    if [row["label"] for row in rows] != expected:
        raise ValueError("request 清單與 workload 不符，拒絕重建摘要")
    updates = {}
    for row in rows:
        label = row["label"]
        result = json.loads((out / (label + "_result.json")).read_text())
        if (not result["valid"] or not result["done"] or result["usage"]["prompt_tokens"] != 1024
                or result["usage"]["completion_tokens"] != 64 or len(result["received_token_ids"]) != 64):
            raise ValueError(f"{label} 不完整，拒絕重建摘要")
        before = (out / (label + "_before_metrics.txt")).read_text()
        after = (out / (label + "_after_metrics.txt")).read_text()
        updates[label] = request_deltas(before, after)
        row.update(updates[label])
    for probe in summary["probes"]:
        probe.update(updates[probe["label"]])
    summary["probe_output_checks"] = output_checks(out)
    new_status = assess_restore(summary, rows)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ_") + uuid.uuid4().hex[:8]
    backups = {}
    for name in ("requests.csv", "summary.json", "bench_status.json"):
        original = out / name
        target = out / (original.stem + ".pre_metrics_fix_" + stamp + original.suffix)
        shutil.copyfile(original, target)
        backups[name] = target.name
    audit = {"reason": "重建已保存的 cache-source counters、首次建立的 offload series，以及三組 seed／probe 配對輸出檢查。",
             "previous_status": old_status["status"], "new_status": new_status, "backups": backups,
             "raw_data_unchanged": True, "model_requests_sent": 0}
    audit_name = "metrics_reanalysis_" + stamp + ".json"
    p0.save(out / audit_name, audit)
    summary["metrics_reanalysis"] = audit_name
    p1.write_csv(out / "requests.csv", rows)
    p0.save(out / "summary.json", summary)
    p0.save(out / "bench_status.json", {**old_status, "status": new_status, "metrics_reanalysis": audit_name})
    print(json.dumps({"run": str(out), **audit, "probes": summary["probes"]}, ensure_ascii=False, indent=2))


def compare(runs):
    summaries = [json.loads((run / "summary.json").read_text()) for run in runs]
    if {item["arm"] for item in summaries} != set(ARMS) or len(summaries) != 3:
        raise ValueError("需要 gpu／host／file 三個 run")
    if len({item["workload_sha256"] for item in summaries}) != 1:
        raise ValueError("workload checksum 不同，不能直接比較")
    if len({item["configured_kv_memory_bytes"] for item in summaries}) != 1:
        raise ValueError("配置 KV 記憶體預算不一致")
    boots = []
    for run in runs:
        records = json.loads((run / "before_model.json").read_text())
        boot = [record.get("stdout", "").strip() for record in records if record["args"] == ["sysctl", "kern.bootsessionuuid"]]
        if len(boot) != 1:
            raise ValueError("缺少唯一的 Boot ID")
        boots.extend(boot)
    if len(set(boots)) != 1:
        raise ValueError("三組不在同一 Boot，需分層分析，不能直接當成相同條件比較")
    gpu_run = next(run for run, item in zip(runs, summaries) if item["arm"] == "gpu")
    for run, summary in zip(runs, summaries):
        state = json.loads((run / "bench_status.json").read_text())["status"]
        print(summary["arm"], "status=", state)
        for row in summary["probes"]:
            label = row["label"]
            original = json.loads((gpu_run / (label + "_result.json")).read_text())["received_token_ids"]
            output = json.loads((run / (label + "_result.json")).read_text())["received_token_ids"]
            print(f"  {label}: TTFT={row['ttft_s']:.3f}s，device/host/disk={row['device_cached_tokens_delta']}/{row['host_cached_tokens_delta']}/{row['disk_cached_tokens_delta']}，與 gpu 輸出完全相同={original == output}")
        print("  file IO:", {key: value for key, value in summary["io"].items() if key != "useful_keys"})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    create = sub.add_parser("prepare")
    create.add_argument("--arm", choices=ARMS, required=True)
    for name in ("serve", "bench", "reanalyze"):
        child = sub.add_parser(name)
        child.add_argument("--run-dir", type=Path, required=True)
    comparison = sub.add_parser("compare")
    comparison.add_argument("runs", nargs=3, type=Path)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.arm)
    elif args.action == "serve":
        cfg = json.loads((args.run_dir / "server_command.json").read_text())
        os.environ.update(cfg["environment"])
        os.execv(cfg["argv"][0], cfg["argv"])
    elif args.action == "compare":
        compare(args.runs)
    elif args.action == "reanalyze":
        reanalyze(args.run_dir.resolve())
    else:
        bench(args.run_dir.resolve())


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"P3 停止：{error}", file=sys.stderr, flush=True)
        raise SystemExit(1)
