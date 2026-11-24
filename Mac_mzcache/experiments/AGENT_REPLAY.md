# Agent KV 重播

## 個別 block 釋放與 q8 先導

從 `profile/` 執行 vLLM-Metal 先導。程式啟動獨立的 8B 引擎，先確認暖回訪命中 128 個完整 block，再比較閒置取樣、清除這些 block 的 prefix 索引與整池 sleep。每段都記錄引擎程序的 footprint、系統可用頁面和 swap-out。模型權重留在 RAM。

```sh
vllm-metal/.venv-vllm-metal/bin/python -m Mac_kvoptimize.probe_block_release \
  --blocks 128 --out /tmp/vllm-block-release-128.json
```

清除 prefix 索引會驗證下一次確實是 cache miss。若索引清除後 footprint 沒下降，而 sleep 後下降，代表現有介面的邏輯淘汰不足以完成個別 block 的實體釋放。下一階段需先驗證候選實體釋放實作，再把 B、C 接上 paged KV。正式比較包含原生 **A0** 與啟用原生 offloading／sleep 的 **A1**。

其餘指令從 `profile/Mac_mzcache/` 執行。q8 先導固定權重常駐，以獨立副本比較 resident、SSD FP16、RAM q8、SSD q8 與兩種混合路徑。CSV 分開記錄首次寫入、後續沿用副本、釋放耗時、實際讀寫量、RAM／SSD cell 數和 TTFT。

```sh
../kv-profiling/.venv/bin/python -m experiments.exp1_restore \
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
    "context": "Optional reference material to prefill before the tool call."
  }
]
```

紀錄器由模型產生 lookup 動作，執行本機查表，再把結果交回模型。它保存確切的請求和輸出 token IDs。模擬較慢本機工具時可加 `--tool-delay-s`。正式使用多個交錯任務，讓壓力區間涵蓋工具返回前與返回後。現有 agent 也可直接輸出同樣格式的 JSON，包含 `version: 1`、`model`、可選 `revision`、`warmup_steps` 和 `steps`。每步包含唯一的 `step_id`、`session`、量測起點後秒數 `t`、`prompt_token_ids` 和 `output_token_ids`。

```sh
../kv-profiling/.venv/bin/python -m experiments.record_agent_trace \
  --tasks /tmp/agent-tasks.json --tool-delay-s 12 --out /tmp/agent-trace.json
```

MLX 先導的三組是 `mlx-resident`、`mlx-mzcache`、`mlx-kvthrift`。先用 `--scripted --scripted-level 4` 演練壓力後的路徑，再依實際機器狀態校準 allocator 的容量。以下假設先導找到了合適的 `--hold-mib`，執行時替換 `HOLD_MIB` 的值。

```sh
../kv-profiling/.venv/bin/python -m experiments.agent_replay run \
  --trace /tmp/agent-trace.json --policy mlx-resident --round 1 \
  --hold-mib "$HOLD_MIB" --pressure-start 5 --pressure-end 40 \
  --out results/agent-r1-resident
```

以完全相同的參數執行 B、C，只替換 policy 和輸出目錄。三組同樣暖機、固定權重常駐，並強制重播紀錄的輸出 tokens，忽略 EOS。C 不接收完成通知。allocator 在外部程序中逐步配置，遇到嚴重壓力或 swap-out 上限會終止該輪。每個正式配對輪開始前重開機，並交錯組別順序，例如 A0→B→C、B→C→A0、C→A0→B。

## 報告與面板

```sh
../kv-profiling/.venv/bin/python -m experiments.agent_replay_report \
  results/agent-r1-resident results/agent-r1-mzcache results/agent-r1-kvthrift \
  --out results/agent-r1-report
```

- `paired_steps.csv` 逐步比較 TTFT、整個請求耗時與重算。樣本少時以這張表為主。
- `rounds.csv` 收錄開始 footprint 和 swap、背景 slowdown、實際釋放與缺口、寫入量、維護與建表耗時，以及回訪時真的需要重算的次數。釋放量是 KV 狀態計算的 bytes。程序 footprint 是呼叫維護前後的實際取樣。
- `background_tradeoff.png` 以背景程式在壓力期間相對於暖機後基準的 slowdown 為橫軸，並列 KV 寫入量與釋放時觀察到的 footprint 下降。
- `checks.json` 標示是否觀察到釋放、SSD 還原、重算與背景程式取樣。報告會檢查暖機後 footprint 差距，預設容許 128 MiB。正式輪用 `--formal` 驗證各輪使用不同的 boot、三組外部配置都達到目標、每組起始 swap 有記錄，且結果有觀察到釋放、還原和背景程式量測。

可用 `open experiments/compare_runs.html` 同時匯入三組 `events.csv`。面板可以用時間游標對照記憶體壓力、政策維護耗時、回訪重算與背景存取延遲。
