"""P0：固定 token IDs，依序執行一次 warmup 與八次串流量測。"""
'''
重用相同 token IDs，依序執行 1 次 warmup＋8 次量測。
記錄 TTFT、TPOT、E2E，核對每次實際 token 數。
保存原始串流、記憶體／swap 快照及 process footprint；若權限不足，保留錯誤紀錄。
'''

import argparse
import hashlib
import importlib.metadata
import json
import statistics
import subprocess
import time
import urllib.error
import urllib.request
import uuid
from datetime import datetime, timezone
from pathlib import Path


BASE = "http://127.0.0.1:8000"
ROOT = Path(__file__).resolve().parent


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def command(args):
    try:
        result = subprocess.run(args, capture_output=True, text=True, timeout=20)
        return {"args": args, "returncode": result.returncode,
                "stdout": result.stdout, "stderr": result.stderr}
    except (OSError, subprocess.TimeoutExpired) as error:
        return {"args": args, "error": str(error)}


def get(path):
    with urllib.request.urlopen(BASE + path, timeout=10) as response:
        return response.read().decode()


def snapshot(out, name):
    commands = [
        ["date", "-u"], ["sw_vers"], ["sysctl", "kern.bootsessionuuid"],
        ["sysctl", "vm.swapusage"], ["memory_pressure", "-Q"],
        ["vm_stat"], ["pmset", "-g", "batt"],
        ["ps", "-axo", "pid=,ppid=,rss=,command="],
    ]
    records = [command(args) for args in commands]
    listener = command(["lsof", "-nP", "-iTCP:8000", "-sTCP:LISTEN", "-t"])
    records.append(listener)
    pids = {int(pid) for pid in listener.get("stdout", "").split() if pid.isdigit()}
    tree = []
    for line in records[-2].get("stdout", "").splitlines():
        parts = line.split(None, 3)
        if len(parts) == 4 and parts[0].isdigit() and parts[1].isdigit():
            tree.append((int(parts[0]), int(parts[1])))
    while True:
        expanded = pids | {pid for pid, parent in tree if parent in pids}
        if expanded == pids:
            break
        pids = expanded
    if pids:
        args = ["footprint", "-f", "bytes"]
        for pid in sorted(pids):
            args.extend(["-p", str(pid)])
        records.append(command(args))
    save(out / (name + ".json"), records)
    try:
        (out / (name + "_metrics.txt")).write_text(get("/metrics"))
    except (OSError, urllib.error.URLError) as error:
        (out / (name + "_metrics_error.txt")).write_text(str(error))


def request(payload, out, label, *, expected_prompt_tokens=1024, allow_batched_chunks=False):
    save(out / (label + "_request.json"), payload)
    req = urllib.request.Request(
        BASE + "/v1/completions", data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    first = last = None
    token_ids = []
    usage = None
    finish = None
    done = False
    largest_chunk = 0
    started = datetime.now(timezone.utc).isoformat()
    t0 = time.perf_counter()
    with (out / (label + "_events.jsonl")).open("w") as raw:
        try:
            with urllib.request.urlopen(req, timeout=180) as response:
                for line in response:
                    received = time.perf_counter() - t0
                    text = line.decode().strip()
                    raw.write(json.dumps({"elapsed_s": received, "line": text}) + "\n")
                    raw.flush()
                    if not text.startswith("data:"):
                        continue
                    data = text[5:].strip()
                    if data == "[DONE]":
                        done = True
                        break
                    event = json.loads(data)
                    if event.get("error"):
                        raise RuntimeError(json.dumps(event, ensure_ascii=False))
                    if event.get("usage") is not None:
                        usage = event["usage"]
                    for choice in event.get("choices", []):
                        ids = choice.get("token_ids") or []
                        if ids:
                            if first is None:
                                first = received
                            last = received
                            token_ids.extend(ids)
                            largest_chunk = max(largest_chunk, len(ids))
                        if choice.get("finish_reason") is not None:
                            finish = choice["finish_reason"]
        except urllib.error.HTTPError as error:
            body = error.read().decode(errors="replace")
            (out / (label + "_http_error.txt")).write_text(body)
            raise RuntimeError(f"HTTP {error.code}: {body}") from error
    e2e = time.perf_counter() - t0
    result = {
        "label": label, "started_utc": started, "usage": usage,
        "finish_reason": finish, "done": done, "e2e_s": e2e,
        "ttft_s": first, "tpot_s": None, "received_token_ids": token_ids,
        "largest_chunk_tokens": largest_chunk,
    }
    if first is not None and len(token_ids) > 1:
        result["tpot_s"] = (last - first) / (len(token_ids) - 1)
    result["valid"] = bool(
        done and usage and usage.get("prompt_tokens") == expected_prompt_tokens
        and usage.get("completion_tokens") == 64 and len(token_ids) == 64
        and finish == "length" and first is not None
        and (allow_batched_chunks or largest_chunk == 1)
    )
    save(out / (label + "_result.json"), result)
    if not result["valid"]:
        raise RuntimeError(f"{label} 的 token 數、結束狀態或串流粒度不符，請檢查 result.json")
    print(f"{label}: TTFT={first:.3f}s，TPOT={result['tpot_s'] * 1000:.2f}ms，E2E={e2e:.3f}s", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", type=Path, required=True)
    args = parser.parse_args()
    payload = json.loads(args.request.read_text())
    if len(payload["prompt"]) != 1024:
        raise ValueError("輸入必須是既有的 1024 token IDs")
    payload.pop("min_tokens", None)
    payload.update(stream=True, stream_options={"include_usage": True},
                   return_token_ids=True, max_tokens=64, ignore_eos=True)
    out = ROOT / "results" / "Phase 0 Baseline Validation" / (
        "smoke_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ_") + uuid.uuid4().hex[:8]
    )
    out.mkdir(parents=True)
    print(f"結果目錄：{out}", flush=True)
    packages = {}
    for name in ("vllm", "vllm-metal", "mlx", "mlx-lm"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    save(out / "manifest.json", {
        "source_request": str(args.request.resolve()), "payload": payload,
        "prompt_sha256": hashlib.sha256(json.dumps(payload["prompt"]).encode()).hexdigest(),
        "packages": packages, "warmup": 1, "measurements": 8, "concurrency": 1,
        "git": command(["git", "-C", str(ROOT.parent / "vllm-metal"), "rev-parse", "HEAD"]),
        "git_status": command(["git", "-C", str(ROOT.parent / "vllm-metal"), "status", "--short"]),
        "note": "記憶體快照為已載入模型後的量測前後狀態；checkpoint revision 與有效配置另行確認。",
    })
    results = []
    status = {"status": "running"}
    save(out / "status.json", status)
    try:
        (out / "models.json").write_text(get("/v1/models"))
        snapshot(out, "before_warmup")
        request(payload, out, "warmup")
        snapshot(out, "before_measurement")
        for index in range(1, 9):
            results.append(request(payload, out, f"measure_{index:02d}"))
        summary = {"valid_requests": len(results)}
        for metric in ("ttft_s", "tpot_s", "e2e_s"):
            values = [result[metric] for result in results]
            summary[metric] = {"median": statistics.median(values),
                               "min": min(values), "max": max(values)}
        save(out / "summary.json", summary)
        print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
        status = {"status": "passed", "valid_measurements": len(results)}
    except (Exception, KeyboardInterrupt) as error:
        status = {"status": "failed", "error": repr(error), "valid_measurements": len(results)}
        raise
    finally:
        save(out / "status.json", status)
        snapshot(out, "after_measurement")
        print(f"原始資料已保存：{out}", flush=True)


if __name__ == "__main__":
    main()
