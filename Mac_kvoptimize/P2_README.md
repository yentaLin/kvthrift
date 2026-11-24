# P2 Prefix Reuse 與 Sessions

P2 分開測前綴重用、closed-loop 併發及多輪交錯 session。沿用 dafa052 backend 與 revision 90215b22ec18e72f623dde2ea7af4097025160e2 的 8B 4-bit checkpoint，不修改 backend。

固定 max-num-seqs=4、max-model-len=2048、max-num-batched-tokens=2048、288 blocks（BF16 理論配置 576 MiB）；扣除 null block 可用 287 blocks／4592 tokens。四個獨立 1024+64 請求各需 68 blocks，共 272，小於可用容量，併發測試不刻意製造 capacity 不足。所有 P2 phase 使用同一配置。P1 的 pool 與 prefix 設定不同，因此其數字僅供背景參考，不直接作為 P2 A/B。

啟用 prefix caching、per-request prompt token details，以及 sample=1.0 的 KV residency metrics。另使用既有 pyzmq／msgspec 收集原生 KV events；publisher 使用每輪唯一的本機 IPC socket，不另開 TCP listener。Offloading／TurboQuant 不啟用。VLLM_SERVER_DEV_MODE=1 僅供本機測試使用 /reset_prefix_cache；每次確認 success=true 才將下一請求標記為 cold。Cold 指 KV prefix miss，不代表 weights 或 OS file cache cold，也不需要重新開機。

## 執行

先在 P1 server 終端機按 Ctrl+C，再在 fish 執行：

```fish
cd /Users/linyanda/Developer/CMU/llmsys/Project/profile/Mac_kvoptimize
fish p2_server.fish
```

API ready 後，在另一個終端機切到相同目錄、等待固定 10 秒，再執行啟動腳本印出的 bench 指令。預設 phase=prefix、repetitions=2。若某 phase 失敗，保留其資料；同一個 P2 server 仍運行時可加 --retry，另存到 phase_retry_時間_UUID 目錄，不覆寫原 phase。三個 phase 可以使用同一 server，彼此會明確 reset。

```fish
sleep 10
../vllm-metal/.venv-vllm-metal/bin/python p2_reuse.py bench --run-dir "本輪完整結果目錄" --phase prefix
../vllm-metal/.venv-vllm-metal/bin/python p2_reuse.py bench --run-dir "本輪完整結果目錄" --phase concurrency
../vllm-metal/.venv-vllm-metal/bin/python p2_reuse.py bench --run-dir "本輪完整結果目錄" --phase sessions
```

建議逐 phase 檢查結果，先確認 prefix hit 的回報可信，再測 concurrency 與 sessions。小樣本僅報中位數／逐次資料，不宣稱穩定 p95。

初版 run_20261102T013326Z_520ccc7c 的 prefix 第二輪曾因某個 event 合併兩個 tokens 而被嚴格檢查拒絕；實際 prompt／completion 分別為 1024／64，串流正常結束。P2 現在允許傳輸合併 tokens，仍核對 token IDs 數量、usage 與結束狀態，保存 largest_chunk_tokens；TTFT／TPOT 為用戶端觀察值，不能解讀為精確的逐 token GPU 時序。原失敗狀態保留，完整 prefix 重複比較仍需補測。

## Prefix

固定 1024 input + 64 output，構造與 anchor 精確共享 0／256／512／768／1024 tokens 的 probe。使用已驗證的 token vocabulary 與固定 seed 建構 suffix，第一個分歧位置保證不同；不以文字看起來相似判斷 prefix。

每對量測流程是 reset → cold probe → reset → seed anchor → warm probe。Cold 與 warm 使用完全相同 probe token IDs，以 paired TTFT 差異解讀重用效果。Seed 與兩次暖機另存，不納入 pairs 統計。每輪打亂 prefix 比例順序。

預期 cached tokens 分別為 0／256／512／768／1008。完全相同 prompt 也需重算最後一個 token 的 logits，且本版以 16-token block 對齊，所以 1024 的最大 hit 是 1008。檢查每請求 usage.prompt_tokens_details.cached_tokens，並與 /metrics 的 prefix queries／hits 增量交叉核對；未符合則保存結果並停止。等待 server metrics 反映本組已完成請求後才做歸因。

保存 cold／warm 的生成 token IDs，比對 greedy output 是否完全相同。若不相同，標記 passed_with_output_mismatches，保留資料供數值／正確性檢查，不直接將該對作為有效最佳化證據。

## Concurrency

每組皆為同一批四個互不共享前綴的 1024+64 請求；reset 後，以 client max-in-flight=1／2／4 執行。這是 closed-loop 負載，下一個請求會在 worker 可用時送出，不是固定 arrival rate 的 open-loop replay。保存實際 arrival_monotonic_s 與原始 request ID。

比對 batch elapsed、aggregate output tokens/s、每請求 TTFT／TPOT、server queue time、preemption、prefix hits 與推論期間取樣的 running requests／footprint。全域 counters 與 cache events 只歸因到整個 batch，不錯誤分攤給重疊的單一請求。樣本數不足時不報 p95。若 server 未實際同時執行多個請求，不能僅憑 client concurrency 宣稱完成 backend batching 驗證。

正式量測前，concurrency=1／2／4 各執行一批四個請求作暖機，另存、不納入 batches.csv。

## Sessions 與 idle retention

四個獨立 session，依序 A1、B1、C1、D1、A2……，共四輪。每個 session 初始 256 tokens；下一輪串上實際生成的 64 token IDs 與新 256-token user segment，故 input 長度為 256／576／896／1216。不同 session 不 reset；每個 repetition 開始前 reset。session_id 只作識別，真正的歷史由用戶端完整重送。

另做 retention probe：reset → seed A → 五個獨立 1024-token prompt → revisit A。總量超過固定 pool 的 idle cache 容量，核對 A 的 BlockStored hash keys 是否出現在後續 BlockRemoved，再觀察 revisit 實際 cached tokens。Revisit miss 本身不是 eviction 的充分證據；無命中也不能稱為 SSD restore，這輪沒有 offloading。

kv_block_lifetime_seconds_count 的增量標記為 block_lifetime_events；該 instrumentation 可能包含沒有 prefix hash 的 block 回收，不能單獨當成 prefix eviction 計數。真正的移除證據另取自 BlockRemoved，保存 hash occurrences 與 unique hash keys；hash key 不是 physical block ID，也不等於 SSD unique restored blocks。num_preemptions 是 active request 被搶占的指標，與 idle cached block eviction 分開判讀。Prefix cache 中可重用但 idle 的 blocks 可能位於 free queue，因此 KV usage=0 不等於 cache 已清空。

每個 phase 在暖機前啟動 subscriber，暖機後必須收到 BlockStored 才繼續。保存原始 multipart frames、msgpack 解碼內容與 sequence；中途 sequence gap 會使 phase 失敗。組間等待事件流短暫穩定再分段；事件傳輸仍非硬體同步的即時 trace。

## 輸出與限制

- 每 phase 分開保存 status、requested／effective 設定、Boot／memory snapshots、raw request／SSE／usage，以及每組 before／after metrics。
- Prefix：pairs.csv、summary.csv／json；concurrency：batches.csv、summary.json；sessions：sessions.csv、retention_result.json、summary.json。
- 每組 group.json 保存完整 metrics delta 與原生 cache event 摘要，kv_events.jsonl 保存原始事件流。指標缺失或歸因不符時停止；失敗不混入成功結果。
- Prefix／sessions 的 footprint 只有 phase 邊界快照；concurrency 使用 P1 Observer 作期間取樣。取樣間隔包含工具執行時間，峰值只是觀測下界，採樣也可能影響效能。沒有 MLX allocator 的 active／cached／peak 指標。
- 全系統 swap 與 footprint 邊界快照不能單獨用來判定模型導致 memory pressure。這輪不做背景記憶體壓力或 SSD tier 實驗。
