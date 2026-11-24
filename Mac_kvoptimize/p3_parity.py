"""P3 file restore 的 top-K 診斷；另存結果，不用於 latency 比較。"""

import argparse
import json
from pathlib import Path
import urllib.error
import urllib.request
import uuid
from datetime import datetime, timezone

import p0_smoke as p0
import p3_tiers as p3


def complete(out, label, prompt, salt, top_k):
    payload = {"model": p3.MODEL, "prompt": prompt, "add_special_tokens": False,
               "max_tokens": 64, "ignore_eos": True, "temperature": 0, "seed": 0,
               "stream": False, "return_token_ids": True, "cache_salt": salt,
               "request_id": "parity_" + label + "_" + uuid.uuid4().hex[:8]}
    if top_k:
        payload.update(logprobs=5, return_tokens_as_token_ids=True)
    p0.save(out / (label + "_request.json"), payload)
    before = p0.get("/metrics")
    (out / (label + "_before_metrics.txt")).write_text(before)
    count = p3.scalar(before, "request_prefill_time_seconds_count")
    if count is None:
        raise ValueError("缺少 request count")
    request = urllib.request.Request(p0.BASE + "/v1/completions", data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=180) as response:
            result = json.load(response)
    except urllib.error.HTTPError as error:
        body = error.read().decode(errors="replace")
        (out / (label + "_http_error.txt")).write_text(body)
        raise RuntimeError(f"HTTP {error.code}: {body}") from error
    p0.save(out / (label + "_response.json"), result)
    choice = result["choices"][0]
    if (result["usage"]["prompt_tokens"] != 1024 or result["usage"]["completion_tokens"] != 64
            or choice.get("finish_reason") != "length" or len(choice.get("token_ids") or []) != 64):
        raise ValueError(f"{label} 的 token 數或結束狀態不符")
    after = p3.wait_completed(count, "file")
    (out / (label + "_after_metrics.txt")).write_text(after)
    deltas = p3.request_deltas(before, after)
    p0.save(out / (label + "_deltas.json"), deltas)
    return result, deltas


def topk_comparison(cold, restored):
    a, b = cold["choices"][0], restored["choices"][0]
    left, right = a["token_ids"], b["token_ids"]
    index = next((i for i, (x, y) in enumerate(zip(left, right)) if x != y), None)
    if index is None:
        return {"classification": "EXACT", "different_positions": []}
    cold_top = a["logprobs"]["top_logprobs"][index]
    restored_top = b["logprobs"]["top_logprobs"][index]
    cold_key, restored_key = f"token_id:{left[index]}", f"token_id:{right[index]}"
    mutual = restored_key in cold_top and cold_key in restored_top
    return {"classification": "TOP_K_MATCH" if mutual else "FAIL",
            "first_difference_0based": index,
            "different_positions": [i for i, (x, y) in enumerate(zip(left, right)) if x != y],
            "cold_token": left[index], "restored_token": right[index],
            "cold_top_logprobs": cold_top, "restored_top_logprobs": restored_top,
            "cold_margin": cold_top.get(cold_key) - cold_top.get(restored_key) if mutual else None,
            "restored_margin": restored_top.get(restored_key) - restored_top.get(cold_key) if mutual else None,
            "note": "TOP_K_MATCH 是數值診斷線索，不代表 KV payload 已證明逐 byte 相同。"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--repetitions", type=int, default=2)
    args = parser.parse_args()
    if not 1 <= args.repetitions <= 5:
        raise ValueError("repetitions 必須介於 1 與 5")
    run = args.run_dir.resolve()
    config = json.loads((run / "server_command.json").read_text())
    if config["arm"] != "file":
        raise ValueError("必須使用目前運行中的 P3 file server")
    p3.validate((run / "server.log").read_text(), p0.get("/metrics"), config)
    prompts = {item["label"]: item["prompt"] for item in json.loads((run / "workload.json").read_text())}
    out = run / (datetime.now(timezone.utc).strftime("parity_%Y%m%dT%H%M%SZ_") + uuid.uuid4().hex[:8])
    out.mkdir()
    p0.save(out / "status.json", {"status": "running"})
    print(f"診斷目錄：{out}", flush=True)
    rows = []
    try:
        for repetition in range(1, args.repetitions + 1):
            # 新 salt 保證首個參考請求不命中既有本機／host／file 前綴。
            salt = "p3_parity_" + uuid.uuid4().hex
            cold, delta = complete(out, f"r{repetition}_cold", prompts["spill_fill_0"], salt, True)
            if (delta["request_prefill_kv_computed_tokens_sum_delta"] != 1024
                    or any((delta[source + "_cached_tokens_delta"] or 0) != 0 for source in ("device", "host", "disk"))):
                raise ValueError("新 salt 的 cold reference 仍有 cache hit")
            for index in range(1, 6):
                complete(out, f"r{repetition}_filler{index}", prompts[f"spill_fill_{index}"], salt, False)
            restored, delta = complete(out, f"r{repetition}_restored", prompts["spill_fill_0"], salt, True)
            if not (delta["disk_cached_tokens_delta"] or 0) > 0:
                raise ValueError("診斷請求未實際命中 file tier，不能比較 restore 路徑")
            row = {"repetition": repetition, "salt": salt, **topk_comparison(cold, restored),
                   "disk_cached_tokens": delta["disk_cached_tokens_delta"]}
            rows.append(row)
            p0.save(out / "summary.json", rows)
            print(json.dumps(row, ensure_ascii=False, indent=2), flush=True)
        p0.save(out / "status.json", {"status": "diagnostic_complete", "classifications": [row["classification"] for row in rows]})
    except (Exception, KeyboardInterrupt) as error:
        p0.save(out / "status.json", {"status": "failed", "error": repr(error)})
        raise
    finally:
        print(f"診斷資料：{out}；本次不作效能比較。", flush=True)


if __name__ == "__main__":
    main()
