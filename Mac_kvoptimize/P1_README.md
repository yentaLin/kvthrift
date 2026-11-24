# P1 Context Scaling

目的：在同一個 server、同一模型與固定 KV pool 下，只改輸入長度，觀察 latency、邏輯 KV 用量及實體記憶體是否同步成長。

| 項目 | 固定設定 |
| --- | --- |
| 模型 | mlx-community/Llama-3.1-8B-Instruct-4bit |
| Backend commit | dafa052ff3a02374a7f5e94b8afb4f796885ccc9，工作目錄無未提交變更 |
| Model／tokenizer revision | 90215b22ec18e72f623dde2ea7af4097025160e2，離線使用既有 checkpoint |
| 輸入 | 256／1024／2048／4096 token IDs |
| 輸出 | 64 tokens，temperature=0，seed=0，ignore_eos=True |
| Concurrency | 1 |
| API 模型名稱 | 以 --served-model-name 固定為 mlx-community/Llama-3.1-8B-Instruct-4bit，避免離線模式改成本機路徑 |
| KV pool | 272 blocks × 16 tokens = 4352 個配置 slots，BF16 理論約 544 MiB；扣除 1 個 null block，實際可用 4336 tokens |
| 最大序列長度 | 4160 = 4096 input + 64 output，小於實際可用容量 |
| Prefill | chunked prefill，固定每批最多 2048 tokens |
| Prefix caching／offloading／TurboQuant | 關閉／不設定 connector／不啟用 |
| 重複次數 | 各長度 warmup 一次，預設各量測四次；每輪以 seed=0 打亂長度順序 |

不改動 vllm-metal backend。p0_smoke.request 僅新增 expected_prompt_tokens 參數；P0 預設仍為 1024。

## 執行方式

先在原 server 終端機按 Ctrl+C，確認它已停止。保留原始 P0 結果。保持供電及背景負載條件一致，不同時送其他 API 請求。

在 fish 終端機 A 執行：

```fish
cd /Users/linyanda/Developer/CMU/llmsys/Project/profile/Mac_kvoptimize
fish p1_server.fish
```

腳本先保存模型載入前快照、版本、checkpoint 與啟動參數，再啟動 server，完整輸出寫入獨立的 server.log。若 8000 port 仍有服務，會停止；不自動終止任何程序。

看到 Application startup complete 後，在終端機 B 執行啟動腳本印出的 bench 指令。執行前等待固定 10 秒，讓啟動工作結束：

```fish
sleep 10
../vllm-metal/.venv-vllm-metal/bin/python p1_context.py bench --run-dir "啟動腳本印出的完整結果目錄"
```

預設共 4 次 warmup 與 16 次正式請求。若要每組 8 次，於第一次執行 bench 時增加 --repetitions 8。同一 run 不可重複執行 bench，避免將不同條件混合；重跑請重新啟動一個 server run。

若 backend 判定可用容量不足，或有效 blocks 並非 272，先保留失敗紀錄並停止；不要各長度使用不同 pool。程式會核對啟動 log、effective cache metrics、模型名稱、逐 token 串流及實際 input／output tokens，發生 preemption 或 API 錯誤即保留 partial results 並停止。

初版曾把 max-model-len 設為 4352，因未扣除 null block，在 run_20261101T222848Z_b8b805c4 啟動失敗。該 run 保留為失敗紀錄；修正後使用新的 run，不重用舊的 server_command.json。

## 如何解讀

- 同一份 P0 1024-token workload 重複四次，再取各長度前綴；這是受控的 synthetic workload，不代表自然對話。1024-token case 保留原始 token IDs。
- 固定模型參數與 BF16 KV 的幾何推算，輸入 KV payload 分別約 32／128／256／512 MiB；加上 64 個 output tokens 約再增加 8 MiB。這些是邏輯 payload，不是實際 footprint。
- KV pool 固定預配置，因此更長的 context 不保證更大的 footprint。取樣 during-request KV usage，與 logical_max_blocks 的推算分開保存，不把使用率換算值當成精確 block counter。
- 所有長度都完成 warmup 後才正式量測；暫存 buffer／allocator 保留可能使各長度的 footprint 接近。這輪用來研究 warm serving，不能當作每種長度的獨立冷啟動記憶體需求。
- TTFT 是用戶端從送出到收到第一個 token 的時間；TPOT=(最後 token 時間−第一 token 時間)/63；E2E 到串流結束。小樣本僅報告 median／min／max。
- Observer 在每次請求期間反覆抓取 /metrics、vm_stat 與程序樹 footprint，每輪完成後等待一秒。實際取樣間隔可能大於一秒，觀察到的峰值只是下界；採樣本身也有成本。同步量測的兩個記憶體工具並非同一瞬間取樣。
- footprint 權限不足時保留錯誤，標記 memory incomplete，不使用 RSS 冒充 footprint；MLX active／cached／peak 沒有公開 API 資料，因此未量測。
- swap deltas 是全系統 page 計數差乘以 page size，不能直接當成此模型的 SSD 寫入量。
- KV dtype 證據來自 pinned backend 的 allocation 路徑與 server 的 bfloat16 設定；沒有直接讀取運行中的 tensor dtype。
- P1 的 pool 與 P0 不同，P1 的 1024 case 必須重測；不要將兩輪 footprint 差全部歸因於 context。
- 8K 不在這輪範圍內。先檢查 4K 的容量、壓力與 swap，再決定下一輪。

## 結果檔案

- environment.json、server_command.json、effective_config.json、server.log：環境與 requested／effective 設定。
- before_model.json、after_model.json、before_measurement.json、after_measurement.json：含 Boot ID 的系統／程序快照。
- workload.json、schedule.json：token IDs、checksum 與確切量測順序。
- 每個請求的 request／events／result、before／after metrics、samples、memory：原始資料與失敗證據。
- requests.csv：每次量測的延遲、取樣峰值、邏輯 KV 推算與全系統 swap deltas。
- summary.csv、summary.json、bench_status.json：每組 latency 摘要、限制與完整性狀態。結果產生後再以 CSV 繪製 context 對 latency、KV usage 與 footprint 的圖。
