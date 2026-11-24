# Agent KV 重播

## 個別 block 釋放與 q8 先導

正式實驗一律從 `kv-profiling` 的 `codex/kvthrift-p0` 分支下的 `prototype/` 執行。`profile/Mac_mzcache/` 留存的是舊版。`PYTHON` 指向已安裝此專案依賴的 Python，`VLLM_PYTHON` 指向已安裝 vLLM-Metal 的 Python。兩者可以是同一個環境。正式測試前先準備本機 checkpoint 與 `results/device_profile_*.json`。C 的 WildChat 擬合可由 `--wildchat-gaps` 指定現有 JSON，也可透過 `WILDCHAT_PARQUET` 指向語料分片以重建。

vLLM-Metal 先導會啟動獨立的 8B 引擎，先確認暖回訪命中 128 個完整 block，再比較閒置取樣、清除這些 block 的 prefix 索引與整池 sleep。每段記錄引擎程序的 footprint、系統可用頁面和 swap-out。模型權重留在 RAM。

```sh
"$VLLM_PYTHON" -m experiments.probe_block_release \
  --blocks 128 --out /tmp/vllm-block-release-128.json
```

清除 prefix 索引會驗證下一次確實是 cache miss。若索引清除後 footprint 沒下降，而 sleep 後下降，代表現有介面的邏輯淘汰不足以完成個別 block 的實體釋放。下一階段需先驗證候選實體釋放實作，再把 B、C 接上 paged KV。正式比較包含原生 **A0** 與啟用原生 offloading／sleep 的 **A1**。

q8 先導固定權重常駐，以獨立副本比較 resident、SSD FP16、RAM q8、SSD q8 與兩種混合路徑。CSV 分開記錄首次寫入、後續沿用副本、釋放耗時、實際讀寫量、RAM／SSD cell 數和 TTFT。

```sh
"$PYTHON" -m experiments.exp1_restore \
  --model mlx-community/Llama-3.1-8B-Instruct-4bit \
  --q8 --n 2048 --reps 2 --q8-modes stored hybrid_q8 --tag 8b_agent_q8
```

`hybrid_f16` 是 RAM q8 搭配 FP16 SSD 的既有 mzCache 路徑。`hybrid_q8` 使用與 C 相同的 q8 SSD 格式，供 B、C 比較。

## 錄製並重播

任務 JSON 是一個清單。每個任務包含唯一的 `id`、`question` 和 `documents` 字典。可以另填 `context` 讓前綴增長到要比較的長度。

```json
[
  {
    "id": "lookup-1",
    "question": "Use lookup on the launch document. Then answer with the launch code.",
    "documents": {"launch": "The launch code is lilac."},
    "tool_delays_s": {"launch": 12},
    "gold_answer": "lilac",
    "context": "Optional reference material to prefill before the tool call."
  }
]
```

紀錄器由模型產生 lookup 動作，執行本機查表，再把結果交回模型。它保存請求和輸出 token IDs，以及工具等待時間。`tool_delays_s` 可依文件指定延遲，其餘使用 `--tool-delay-s`。提供 `gold_answer` 的任務會用忽略大小寫與空白差異的完全匹配計分。錄製出錯時仍保存已完成步驟與錯誤，並標記為 `partial`，供除錯。

正式使用多個交錯任務，讓壓力區間涵蓋工具返回前與返回後。現有 agent 也可直接輸出同樣格式的 JSON，包含 `version: 1`、`model`、可選 `revision`、`warmup_steps` 和 `steps`。每步包含唯一的 `step_id`、`session`、量測起點後秒數 `t`、`prompt_token_ids` 和 `output_token_ids`。另外在回訪步驟填 `tool_wait_s`，記錄工具從啟動到結果可用的秒數。

```sh
"$PYTHON" -m experiments.record_agent_trace \
  --tasks /tmp/agent-tasks.json --tool-delay-s 12 --out /tmp/agent-trace.json
```

MLX 先導的三組是 `mlx-resident`、`mlx-mzcache`、`mlx-kvthrift`。先用 `--scripted --scripted-level 4` 演練壓力後的路徑，再依實際機器狀態校準 allocator 的容量。以下假設先導找到了合適的 `--hold-mib`，執行時替換 `HOLD_MIB` 的值。

```sh
"$PYTHON" -m experiments.agent_replay run \
  --trace /tmp/agent-trace.json --policy mlx-resident --round 1 \
  --hold-mib "$HOLD_MIB" --pressure-start 5 --pressure-end 40 \
  --out results/agent-r1-resident
```

三組同樣暖機、固定權重常駐，並強制重播紀錄的輸出 tokens，忽略 EOS。B 於同一段壓力內，首次進入 warning 時釋放 15%，首次到 critical 時釋放 25%。回到 normal 才可重新觸發。B、C 有共同的累計 KV 檔案寫入上限（`--max-write-gb`，預設 5 GB），每個 cell 寫入前先檢查。

2026-11-23 先導之後的三項修改（`--sync-io` 可回到先導時的作法，方便對照）：

1. **C 在 critical 時也檢查效果。** `FeedbackController` 在 critical 時改為觀察 1 次取樣就判斷（warning 是 3 次），無效時同樣等待，連續 3 次無效就停手。之後只有壓力從 critical 以下升到 critical，或壓縮與 swap 速度明顯升高時，才會再試。
2. **C 保護最近用過的對話。** `--protect-s`（預設 10 秒）內用過的對話不算進閒置 KV 預算，也不會被釋放。只有這段壓力中已有一次釋放被判定有效，才可以釋放它們。
3. **壓縮與寫入移到背景。** B、C 共用：主執行緒只把 cell 從 MLX 複製成 numpy，壓縮與寫 SSD 交給背景執行緒（utility QoS）。每次維護佔用主執行緒最多 `--max-pass-ms`（預設 50 ms），做不完的留到下一次；B 一次事件該釋放的量不變，只是分到後面幾次維護完成。回訪時先等該對話尚未完成的背景工作，等待時間記在 `pending_wait_ms`。`--write-mibps` 可限制背景寫入速度，預設不限制。

重播依 trace 順序串行送出。回訪最早可送出時間是「原定時間」與「同 session 上一步完成時間加工具等待」的較晚者。`lateness_ms` 從這個最早可送出時間起算。`session_gap_ms` 從上一個請求實際完成時起算，包含暖機後的第一次回訪。各組外部壓力仍依共同的時鐘時程。

C 使用 WildChat 對話空檔擬合存活機率，且不接收完成通知。WildChat 的對話間隔與 agent 工具等待可能分布不同，此處未驗證 agent 預測校準。報告保存擬合來源與 SHA-256。以相同實驗參數依序執行 A0、B、C，其中 C 可額外指定 `--wildchat-gaps`。allocator 在外部程序中逐步配置，遇到嚴重壓力或 swap-out 上限將結束該輪。每個正式配對輪開始前重開機。組別順序以輪次輪替，第 1 輪 A0→B→C，第 2 輪 B→C→A0，第 3 輪 C→A0→B。

## 報告與面板

```sh
"$PYTHON" -m experiments.agent_replay_report \
  results/agent-r1-resident results/agent-r1-mzcache results/agent-r1-kvthrift \
  --out results/agent-r1-report
```

- `paired_steps.csv` 逐步比較 TTFT、整個請求耗時、重算、送出延遲和實際 session 間隔。樣本少時以這張表為主。
- `rounds.csv` 收錄起始 footprint 和 swap、背景 slowdown、釋放與缺口、寫入量、回訪需重算的次數。維護總耗時包含壓縮及 I/O，C 的候選建表與排序另列。回訪少於 20 筆時，nearest-rank p95 等於最大值，CSV 會標示。釋放量是以 KV 狀態計算的 bytes。程序 footprint 是呼叫維護前後的實際取樣。
- `background_tradeoff.png` 以背景程式在壓力期間相對於暖機後基準的 slowdown 為橫軸，並列 KV 寫入量與釋放時觀察到的 footprint 下降。
- `checks.json` 逐組標示釋放和 SSD 還原，並記錄組別實際順序。報告檢查暖機後 footprint 差距，預設容許 128 MiB。正式輪用 `--formal` 驗證各輪使用不同的 boot、各組依指定順序串行、外部配置達到目標、起始 swap 和工具等待有記錄。B、C 各自要觀察到釋放，三組都要有背景程式量測。SSD 還原只列為觀測結果，零次 SSD 還原的輪次同樣可納入。

可用 `open experiments/compare_runs.html` 同時匯入三組 `events.csv`。面板可以用時間游標對照記憶體壓力、政策維護耗時、回訪重算與背景存取延遲。
