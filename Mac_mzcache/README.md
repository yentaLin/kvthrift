# Mac_mzcache：mzCache 架構的 macOS / MLX 移植 + KVThrift 策略

> 獨立 MLX 原型。既有量測支持 KV 還原、重疊與記憶體釋放機制。新版 WildChat 重播比較了 q8 保存、部分結束通知與價值准入，結果見下節。端到端的同機程式效益與整機寫入仍待實機驗證。

## WildChat 重播與修訂結果

新版重播以對話雜湊切分訓練和保留資料，用同一個 WildChat 分片的助理回覆時間戳建立對話內的回合間隔，並依 1B tokenizer 計算前綴長度。模擬保留不超過 4,096 tokens 的對話，將開始時間錯開，另外安排多個壓力事件。各策略共用同一批請求、通知與每次釋放後的常駐 KV 目標。這是用真實回合間隔搭配合成併發與壓力的離線重播。回覆間隔包含生成時間。

校準目標是決策後 30 分鐘內是否觀察到下一輪。沒有觀察到下一輪且資料觀察期不足時，該決策點不計入校準；超過 30 分鐘後的回訪仍照常重播並計入延遲。以分片最後一筆助理時間戳近似可觀察的資料截止時間。結束通知在資料中最後一輪後 30 秒合成，只在具完整後續觀察窗口時抽樣。誤報每個合格的非末輪各抽樣一次，下一輪回訪會清除先前的通知。這些參數描述模擬情境，無法推算實際應用的通知覆蓋或準確度。

| 策略 | 被通知結束的 KV | 其他 KV | 排序 |
|---|---|---|---|
| q8 全保存 | 無通知 | q8 保存 | LRU |
| 通知＋q8 全保存 | 優先釋放，可丟棄 | q8 保存 | LRU |
| 通知＋q8 價值准入 | 同上 | 依回訪機率與成本決定 | LRU |
| 通知＋q8 價值准入與排序 | 同上 | 依回訪機率與成本決定 | 價值密度 |

未收到通知的對話沿用原存活模型。各組保留既有 SSD 副本，只有整段共享 KV 的參照對話都被通知結束時，才套用通知的優先釋放規則。本次模擬與 MLX 驗證入口都使用對話專用 KV，未涵蓋跨對話共用前綴。

- [新版圖 2](results/replay/fig2_replay_writes.png)、[新版圖 8](results/replay/fig8_replay_tradeoff.png) 與[結果表](results/replay/replay_summary.csv)。8 個對話、48 組重播、616 次回訪的主設定下，50% 結束通知覆蓋率、零誤報時，q8 全保存寫入 896.8 MiB，單用通知是 225.0 MiB，同樣使用 LRU 再加價值准入是 215.5 MiB，改用價值排序是 180.7 MiB。單用通知約省 75% 的引擎寫入，固定 LRU 再用價值准入約額外省 4.2%。三種通知策略在此設定的模擬中皆未出現比配對 q8 基準慢超過 200 ms 的回訪。各組達到相同常駐目標，按層保存和整欄丟棄造成不同的超額釋放，主設定的最大常駐量差約 8 MiB。
- [新版圖 9](results/replay/fig9_replay_sensitivity.png) 顯示改變對話數或收緊記憶體預算後的結果。在主設定的 50% 覆蓋率、5% 誤報率下，三個通知策略皆出現 2 次超過 200 ms 的回訪。結果表包含實際釋放量、釋放缺口、讀寫量、復原／重算的歷史 token 比例與決策點校準。SSD 復原以跨層 token 等值計算。
- 論文可把 q8 與結束通知的效益分開呈現，再以相同通知與排序的對照組估計預測的邊際收益。模擬 TTFT 採用 1B 量測成本，整機寫入、真實壓力、8B 效能與實際通知仍需另行量測。

從原型目錄執行下列指令。將 `WILDCHAT_PARQUET`、`LLAMA_TOKENIZER_JSON` 設為 WildChat parquet 與 Llama-3.2-1B-Instruct-4bit checkpoint 的 tokenizer.json 路徑。

```bash
python -m experiments.exp11_replay --trace "$WILDCHAT_PARQUET" --tokenizer "$LLAMA_TOKENIZER_JSON" --trials 48 --out results/replay-base
```

```bash
python -m experiments.exp11_replay --trace "$WILDCHAT_PARQUET" --tokenizer "$LLAMA_TOKENIZER_JSON" --trials 48 --sessions 32 --coverage .5 1 --false-rate 0 .05 --out results/replay-dense
```

```bash
python -m experiments.exp11_replay --trace "$WILDCHAT_PARQUET" --tokenizer "$LLAMA_TOKENIZER_JSON" --trials 48 --release-fraction .5 --coverage .5 1 --false-rate 0 .05 --out results/replay-deeper
```

```bash
python -m experiments.replay_report --run base results/replay-base --run dense results/replay-dense --run deeper results/replay-deeper --out results/replay
```

需要驗證模擬器時，先以少量 `--trials` 與相同參數各跑一次 `--backend sim` 和 `--backend mlx`。`--first-trial` 可從指定重播種子開始，維持 `--seed` 所選的同一批保留對話。MLX 後端依 trace 的長度產生固定 token，使用虛擬時間推進事件，以實際引擎量測還原、重算與 TTFT。該後端預設最多寫 5 GiB KV payload，並會清除暫存 KV。逐請求／逐釋放事件可用 `python -m experiments.replay_report --validate SIM_DIR MLX_DIR --out RESULTS_DIR` 比較。

[1B 配對驗證](results/replay/replay_validation.csv)選擇同時包含還原與重算的第 47 組重播，比較 q8 全保存與價值准入（50% 覆蓋、5% 誤報）。每組有 12 次釋放事件、19 次回訪。各次釋放量與累計讀寫、重算帳目皆一致。相對 q8 基準的 TTFT 差值平均絕對誤差為 20 ms，絕對 TTFT 的平均絕對誤差則有 237–245 ms。此結果支持該組重播的狀態與 I/O 帳目，絕對延遲仍需另外校準。[逐事件結果](results/replay/replay_validation_events.csv)

寫入預算在每層保存前按實際格式檢查，已有副本的釋放不扣額度。當額度與重算上限都卡住時，策略保留該 KV 並記錄釋放缺口。這是引擎 KV payload 額度，整機裝置寫入需另外量測。E 歷史項維持預設關閉。

## 多輪實驗比較

從 `Mac_mzcache/` 執行 `open experiments/compare_runs.html`。面板先顯示五輪示意資料，可一次匯入多個 CSV，依策略與輪次比較。選「全部輪次」看每輪的摘要，選單輪後可移動時間游標。現有 WildChat 的 `results/replay-base/events.csv` 可直接匯入，並切換通知覆蓋率與誤報率。

實機測試時，每個策略、每輪各開一份取樣紀錄。下例每秒取樣一次，持續 60 秒。在取樣啟動時用同一個起點開始該輪實驗。省略 `--duration` 可在實驗結束時用 Ctrl+C 停止，省略 `--pid` 則只記錄全系統資料。

```bash
python3 -m experiments.record_memory --policy vllm --round 1 \
  --out results/memory-vllm-r1.csv --pid 12345 --duration 60
```

三組策略 ID 為 `vllm`、`vllm-mzcache` 和 `vllm-kvthrift`。若測的是獨立 MLX 原型，可用 `mlx-resident`、`mlx-mzcache`、`mlx-kvthrift` 標示。取樣程式會記錄 macOS 壓力等級、估計可用頁面、swap、壓縮器與指定程序的 footprint。KV 與請求資料由實驗程式另外輸出，與取樣檔一起匯入。

| 欄位 | 定義 |
|---|---|
| `policy,round,t` | 必填。相同策略與輪次共用時間原點，`t` 是該輪開始後的秒數。 |
| `kv_mib,kv_budget_mib` | 同一筆取樣的常駐 KV 與 KV 預算，單位 MiB。 |
| `kv_written_total_mib` 或 `kv_written_mib` | 二擇一。前者是該輪累計 KV 寫入，後者是每次事件新增的 KV 寫入。 |
| `returning,ttft_ms,recomputed_tokens` | 回訪事件設 `returning=1`，填入首 token 延遲和重算 token 數。 |
| `victim_p99_us` | 背景程式在該取樣窗的 p99 存取延遲，單位 µs。 |

KV 預算達 100% 會個別標示。整台 Mac 的記憶體狀況看系統壓力、swap 與壓縮器，空白欄位顯示為「—」。匯入系統取樣時，尚未輸出的 KV 使用與回訪欄位會保留空白。

## 執行

使用 kv-profiling 的虛擬環境（MLX 0.32.4、mlx-lm 0.32.0），在 `Mac_mzcache/` 下：

```bash
../kv-profiling/.venv/bin/python -m tests.test_policy
```

```bash
../kv-profiling/.venv/bin/python -m tests.test_engine
```

```bash
../kv-profiling/.venv/bin/python examples/demo_multictx.py
```

```bash
../kv-profiling/.venv/bin/python examples/mz_chat.py --q8 --weights
```

```bash
../kv-profiling/.venv/bin/python examples/mz_device_profile.py --model mlx-community/Llama-3.1-8B-Instruct-4bit
```

- `test_policy`：不需模型。`test_engine`：寫入約 100 MiB 暫存 KV 後刪除。
- `demo_multictx`：五個對話、模擬時鐘與注入的壓力訊號，比較四種策略。
- `mz_chat`：互動式；`/out 0.5` 釋放到常駐比例 0.5，`/table` 印狀態表，`/mem` 看記憶體。
- 引擎啟動時若找不到 device profile 會自動跑一個短版並存檔；正式實驗前請先跑 `mz_device_profile`。

## 檔案對照

| mzCache (C++ / Android) | 這裡 | 內容 |
|---|---|---|
| `mzcache_types.h` | `mzmac/types.py` | `KVState`、`ChunkEntry` |
| `mzcache_kv_state.{h,cpp}` | `mzmac/kv_state.py` | **狀態表**與所有狀態轉移 |
| `mzcache_core.{h,cpp}` | `mzmac/core.py` | swap-out 階梯、與 prefill 重疊的 swap-in |
| `kernels/compress.cpp` | `mzmac/kernels.py` | 8-bit 量化（FLEXGEN_8BIT） |
| `mzcache_threadpool.h`, `LayerSync` | `mzmac/threadpool.py` | QoS 取代 core affinity |
| `mzcache_profile.*`, `mz_device_profile` | `mzmac/profile.py` | 裝置 profile、成本模型 |
| `mzcache_weight*.cpp` | `mzmac/weights.py` | 權重層卸載／重載（未驗證） |
| llama.cpp hooks, `mz_chat` | `mzmac/engine.py` | 模型、多對話、safe point |
| （無） | `mzmac/thrift/` | **我們的 methodology** |

## mzCache 的狀態是怎麼寫的

原版每層有 `KVstate states[chunk]`（Raw / Compressed / Stored）。這裡是
`Column.entries[layer].state`，在 `kv_state.py`：

- **Column** = 一段 ≤256 個連續 token，跨所有層（mzCache 的 chunk index）。
- **ChunkEntry** = 表中一格 (layer, column)，K 與 V 同狀態。

| 狀態 | 意義 | 來源 |
|---|---|---|
| `RAW` | FP16 在 unified memory | mzCache Raw |
| `COMPRESSED` | 8-bit 在主記憶體（有損） | mzCache Compressed |
| `STORED` | 只在 SSD（FP16 或 q8） | mzCache Stored |
| `DROPPED` | 不保存，回訪時重算 | KVThrift 新增 |

轉移函式：`compress_chunk`、`store_chunk`、`drop_column`、`read_job` / `decomp_job` + `materialize`。
`eng.state_table(ctx_id)` 可印出整張表（`*` 表示該格有 SSD 副本）。

與原版的差異（原因都寫在 `kv_state.py` 檔頭）：

1. **joined 與 chunk 兩種形式**：MLX 的 attention 需要每層一個連續陣列，使用中的對話以 mlx_lm `KVCache` 保存；要釋放時才 `split_layer` 切成獨立配置的 chunk。MLX 的 slice 是 view，必須用 `mx.contiguous` 複製才能單獨歸還記憶體（已實測）。
2. **column 不可變、長度可變**：SSD 副本不會過期。
3. **`backup` 旗標**：還原後保留檔案，再次釋放不需寫入（原版會刪檔）。
4. **多對話與共享前綴**：column 以整段 token 前綴的雜湊為 key，`refs` 計數。

`core.py` 保留的 mzCache 機制：後層先釋放、前層先還原；prefill 執行緒在計算第 i 層前等該層的 `LayerSync`，SSD 讀取與 GPU 計算重疊；`derive_swapout_plan` 的 `chunk_bound` 與三階段 `swapout`。

## Methodology 加在哪裡

| 期中報告 | 檔案 | 內容 |
|---|---|---|
| §3.1 成本 profile | `mzmac/profile.py` | 量測 α、β（式 6）、SSD 讀寫、q8 速度 |
| §3.2 壓力感知預算 | `thrift/pressure.py` | `PressureMonitor` 自行輪詢 OS；`BudgetController` 乘性削減、加性恢復、hysteresis |
| §3.3 式 2–3 | `thrift/survival.py` | S(x)、p_c；q_c 用貝氏後驗（報告未定義，這是我的選擇） |
| §3.3 式 1、4 | `thrift/value.py` | V_k = p_k(c_k − r_k) − W_k |
| RQ3 寫入預算 | `thrift/write_budget.py` | token bucket；shadow price λ 進入 W_k |
| 整合與 baseline | `thrift/policy.py` | `ThriftPolicy`；`MzFixedStepPolicy`（固定 15/25 pp） |
| DROPPED 重算 | `core.py` `swapin_prefill` | 洞由前往後重算後再 prefill 新 token |

`ThriftPolicy` 的 `budget` / `victim_order` / `admission` 參數對應 §3.4 的三組 ablation。

## 已驗證（Llama-3.2-1B-4bit，M1 16 GB，各一次執行）

`tests/test_engine.py` 的九項：

| # | 檢查 | 結果 |
|---|---|---|
| 1 | 無釋放 | 輸出與原生 mlx_lm 完全相同 |
| 2 | 全部寫入 SSD 再還原 | MLX active memory 下降 24.0 MiB（寫入 22.2 MiB）；輸出相同；TTFT 72–89 ms |
| 3 | 再次釋放、部分階梯 | 24 格零寫入；前 8 層 RAW、後 8 層 STORED；輸出相同 |
| 4 | 丟棄兩個 column 後重算 | 重算 282 tokens；12/12 greedy token 相同 |
| 5 | 共享前綴 | 新對話重用 512 tokens |
| 6 | q8 壓縮、再寫入 SSD | 12 格 COMPRESSED；還原後 12/12 greedy token 與 FP16 相同（僅此一例，非品質評估） |
| 7 | 權重層卸載／重載 | 16 層，釋放 546 MiB；輸出相同；TTFT 約 190 ms |
| 8 | ThriftPolicy | 預算減半後先釋放閒置最久的對話；丟棄 3 個 column、寫入 8.6 MiB |
| 9 | index 存檔／載入 | 完整備份的 column 回到 STORED |

`examples/demo_multictx.py`（5 個對話 × 1024 tokens，KV 共 154 MiB；壓力為注入訊號，不是實測）：

| 策略 | 第一次壓力後常駐 | 第一次寫入 | 第二次寫入 | 回訪 TTFT |
|---|---|---|---|---|
| thrift | 38.5 MiB | 58.9 MiB | 85.7 MiB | 還原約 70 ms；被丟棄的 c0、c1 重算 1.0–1.3 s |
| lru + write-through | 38.5 MiB | 115.9 MiB | 42.5 MiB | 全部約 70 ms |
| discard-only | 32.5 MiB | 0 | 0 | 四個對話各約 1.27 s |
| mz-fixed-step | 61.0 MiB | 93.3 MiB | 59.3 MiB | 全部約 75 ms |

解讀：第一次壓力時 thrift 的寫入約為 write-through 的一半，代價是兩個閒置 1–8 小時的對話回訪時要重算。第二次壓力時 thrift 反而寫得較多：剛重算回來的 c0、c1 沒有 SSD 副本，而且所有對話都剛被用過，回訪機率都高。這是單次、合成文字、1B 模型的結果，只能說明機制運作，不能當作效能結論。

## 方法論的演進（期中報告之後新增）

| 修改 | 檔案 | 內容 | 狀態 |
|---|---|---|---|
| 三個價格的統一公式 | `thrift/price.py` | 每個 block 比較「留著 θ×bytes」「寫入 p·r+W」「丟棄 p·c」；壓力控制器改為調整記憶體價格 θ，不再設定預算 | 完成 |
| 權重納入同一公式 | `thrift/price.py` | 權重層視為 block：不可重算、寫入成本 0、p 為「任何請求在 H 內到來」的機率 | 完成 |
| 重算時間上限 | `thrift/policy.py` `max_recompute_s` | 每個對話因丟棄而累積的重算時間不得超過上限，超過就改為寫入 | 完成 |
| 延後重寫 | `thrift/policy.py` `probation` | 剛重算回來的 column 在對話再次回訪前不寫入 | 完成，但實驗中無效果 |
| 還原成本考慮重疊 | `profile.py` `restore_stall_frac` | 參數已加入，尚未用量測值回填 | 部分 |
| 用真實間隔擬合 | `experiments/common.py` | WildChat 的間隔擬合存活模型；未依類別分開 | 部分 |

### 回訪預測加入對話自身的歷史（reuse 與 eviction）

存活函數只知道對話「平均」的行為。新增兩個計數器記錄「這一個」對話的行為，在 `thrift/survival.py` 的 `p_return` 中使用，預設關閉，設定 `reuse_k`／`evict_c` 才啟用：

| 計數 | 意義 | 在哪裡更新 | 怎麼用 |
|---|---|---|---|
| R（`ctx.reuse`） | 對話在第一輪之後又被使用的次數 | `core.swapin_prefill` | `π0 = floor + (first − floor) × k / (k + R)`，取代全體共用的 π0 |
| E（`ctx.evict_returns`） | 有 KV 被釋放之後又回來的次數 | 釋放時在 `core.apply` 標記，回來時在 `swapin_prefill` 計數 | `p ← (c × p + E) / (c + E)` |

每個 column 也有對應的 `reuse` 與 `evict` 計數。R、E 的角色對應 SARIA 的 request-reuse count 與跨 residency 的 eviction count，但這裡是調整機率，不是當准入門檻。

`experiments/exp8_history_fit.py` 在 WildChat 上擬合 R 項（不需模型）：

- π0 隨 R 下降後持平：R=0 是 0.488，R=1 是 0.339，R≥4 約 0.22–0.25。擬合值 `reuse_k=0.90`、`pi0_first=0.488`、`pi0_floor=0.195`。
- 在保留的另一半資料上，依 R 分組的校準誤差在閒置 1 分鐘時由 0.095 降到 0.011，5 分鐘時由 0.059 降到 0.025。
- 分辨力仍然有限：AUC 0.58–0.61；釋放機率較低的一半會失去 33–41% 的回訪者（不用 R 是 50%）。

E 項無法用 WildChat 驗證（沒有釋放事件），`evict_c=2` 是未經擬合的設定：1B 上的檢查顯示閒置 20 分鐘時，一個 R=2、E=2 的對話機率由 0.085 升到 0.554，幅度很大。要看它對寫入量與延遲的影響，執行 `python -m experiments.exp5_probation`（其中的 `value+history`）。

### 讀取其他程式的訊號（`thrift/background.py`）

`pressure.py` 讀的是全系統的計數，只知道機器有壓力，不知道是誰在付代價。`BackgroundMonitor` 不需 root，直接讀其他行程：

| 訊號 | 來源 | 意義 |
|---|---|---|
| 每個行程的 footprint、常駐量、累計 page-in | `proc_pid_rusage` | page-in 上升表示該行程正在從壓縮器或 swap 讀回自己的頁面，也就是正在被拖慢 |
| 前景應用程式 | `lsappinfo` | 使用者正在看的那個程式；它的 page-in 是使用者感受得到的傷害 |

兩次取樣相減得到速率，再合成 0 到 1 的分數（前景程式的 page-in 權重較高）。用 `PressureMonitor(background=BackgroundMonitor())` 啟用後，這個分數會和系統分數取較大者。

實測：在這台機器上可看到 382 個行程、一次取樣約 30–37 ms。分數的兩個門檻（前景 200、其他 2,000 pages/s）尚未校準；看不到其他使用者與系統的行程，也看不到某個行程被壓縮了多少。瀏覽器這類程式的記憶體多半在子行程，前景訊號目前只看主行程。

### 閒置時也會對壓力反應，並把解壓速率納入分數

- `MzEngine.idle(duration_s, interval_s)`：在沒有請求時定期呼叫 `maintain()`。先前只有請求結束時才檢查壓力，對話閒置後即使系統壓力升高也不會釋放。它在呼叫端的執行緒上執行，因為 MLX 不能由兩個執行緒同時操作。
- `pressure_score` 新增解壓速率一項：受害程式的記憶體被壓縮時 page-in 不會增加（page-in 只計磁碟讀取），全系統的解壓速率是從外部能看到這種傷害的唯一訊號。門檻（每秒 8,000 頁得 0.8 分）是依一次短測試設的，尚未校準。

1B 上的檢查：注入分數 0.8 時，3 次閒置檢查在沒有任何請求的情況下釋放了 96 MiB 中的 84 MiB；改用真實的系統訊號（當時壓力等級 2、分數 0.70）時，8 秒內預算由 96 降到 30 MiB，行程實體佔用下降 127 MiB、寫入 66 MiB。這是第一次由真實訊號驅動釋放。壓力等級持續為 2 時控制器會每兩次取樣削減一次，沒有回饋，會一路降到接近 0。

### 對壓力的反應：流量為主、有回饋、先可逆（`thrift/pressure.py`、`thrift/policy.py`）

先前的控制器在壓力等級持續為 2 時會每兩次取樣砍一次，一路降到接近 0，即使壓力不是我們造成的。三項修改：

1. **分數以流量為主**（`flow_score`、`pressure_score`）：壓力等級 2 單獨出現只給 0.5 分，低於釋放門檻；搭配流量（換出、壓縮、解壓速率）才觸發。等級 4 仍直接觸發。
2. **回饋與退避**（`FeedbackController`）：每次削減後觀察 3 次取樣。流量的相對降幅達到「這次釋放佔我們常駐量比例的一半」（至少 5%）才算有效；無效就等待並加倍間隔，連續 3 次無效判定壓力不是我們造成的而停止，直到壓力解除或流量升到 1.5 倍。
3. **先可逆**（`ThriftPolicy.release(reversible_only=True)`）：每次壓力事件的第一階段只釋放已有 SSD 副本的格，其餘就地壓縮成 8-bit，不寫入也不丟棄；削減被判定有效後才進入可寫入、可丟棄的階段。8-bit 是有損的。

`experiments/exp10_feedback.py`（1B，3 個閒置對話共 96 MiB，注入的訊號形成閉迴路，各一次）：

![](results/figs/fig10_feedback.png)

| 情境 | 控制器 | 最後常駐 | 寫入 SSD | 各格狀態（壓縮／SSD／丟棄） |
|---|---|---|---|---|
| 偏緊但穩定 | 舊、新 | 96 MiB | 0 | 都沒有動作 |
| 壓力是我們造成的 | 舊：固定削減 | 30.0 MiB | 66.0 MiB | 0／132／0 |
| 壓力是我們造成的 | 新：回饋 | 29.9 MiB | 42.0 MiB | 96／85／0 |
| 壓力不是我們造成的 | 舊：固定削減 | 0 MiB | 96.0 MiB | 0／192／0 |
| 壓力不是我們造成的 | 新：回饋 | 48.8 MiB | 0 | 192／0／0，3 次無效後停止 |

回訪 TTFT 在所有情況都是 78–89 ms。訊號是注入的；「壓力是我們造成的」假設流量與我們的常駐量成正比。觀察視窗、降幅門檻與退避間隔都還沒有用真實壓力校準。

未實作：預先備份、預先還原、依工作負載類別分開的存活曲線。

## 既有實驗結果

以下保留原型的機制與先導結果。舊圖 2、8、9 的單次壓力實驗先抽下一輪間隔，再依該間隔抽目前閒置時間，且結束標籤完整。策略效益以新版重播和公平的 q8 對照為準。

全部是 Llama-3.2-1B-4bit、16 GB M1。執行時機器已處於 memory pressure warning、約 3.8 GB swap 使用中，所以絕對數字偏保守且有雜訊。重現方式：

```bash
../kv-profiling/.venv/bin/python -m experiments.exp1_restore
```

```bash
../kv-profiling/.venv/bin/python -m experiments.plots
```

其餘腳本為 `exp2_policies`、`exp3_calibration`、`exp4_price_timeline`、`exp5_probation`、`exp6_q8_quality`，原始資料在 `results/*.csv`，圖在 `results/figs/`。

### 1. 還原對重算、重疊對不重疊（5 次重複，中位數）

![](results/figs/fig1a_restore_vs_recompute_1b.png)

| 已有 tokens | 常駐 | SSD 還原（重疊） | SSD 還原（不重疊） | 重算 | 還原 + 權重（重疊） | 還原 + 權重（不重疊） |
|---|---|---|---|---|---|---|
| 512 | 71 ms | 65 | 81 | 628 | 176 | 291 |
| 1,024 | 76 | 71 | 91 | 1,271 | 197 | 325 |
| 2,048 | 78 | 80 | 147 | 2,463 | 208 | 354 |
| 4,096 | 85 | 138 | 199 | 5,315 | 344 | 553 |

![](results/figs/fig1b_overlap_1b.png)

- 還原比重算快 10–38 倍；2,048 tokens 以下，還原與常駐幾乎沒有差別。
- 重疊讓 TTFT 減少 20–45%（只有 KV）與約 40%（含權重）。
- 重算時間幾乎與 token 數成正比（512 → 4,096 是 8.5 倍），位置造成的超線性在 1B 上很小。

### 2. 相同釋放量下的策略比較（3 個 seed × 5 種情境，共 53 次回訪）

![](results/figs/fig2_policies.png)

| 策略 | 總寫入 | 回訪平均 TTFT | 最壞 TTFT |
|---|---|---|---|
| LRU + 全部寫入 | 1,732 MiB | 76 ms | 122 ms |
| KVThrift（價值） | 400 MiB | 158 ms | 1,090 ms |
| KVThrift + 重算上限 0.5 s | 1,265 MiB | 105 ms | 389 ms |
| 全部丟棄 | 0 | 449 ms | 1,081 ms |
| Oracle（已知誰回來） | 501 MiB | 84 ms | 121 ms |

- KVThrift 的寫入量是全部寫入的 23%，平均回訪延遲是它的 2.1 倍，而且會出現約 1 秒的最壞情況。
- Oracle 用 29% 的寫入量就達到接近全部寫入的延遲，表示差距來自回訪預測錯誤。
- 重算上限把最壞延遲壓到 0.39 秒，但寫入量回到全部寫入的 73%。
- 結束比例達 75% 以上時，KVThrift 零寫入且延遲與全部寫入相同。

### 3. 存活模型校準（WildChat，不需模型）

![](results/figs/fig3_survival_calibration.png)

- 間隔中位數 98 秒，90% 在 1,233 秒內；34.9% 的回合是對話的最後一輪。
- 擬合後預測與實際的加權平均誤差 0.002，內建假設分佈為 0.034。
- 兩半資料來自同一資料集，這驗證的是式 3 與 q_c 的形式一致，不是跨工作負載的泛化。

### 4. 預算式對價格式（單次，壓力為注入訊號）

![](results/figs/fig4_price_timeline.png)

- 預算式只管 KV：最多釋放 116 MiB，522 MiB 權重始終常駐。
- 價格式在壓力持續後連權重一起釋放到 0；剛用過的對話回訪 346 ms（預算式 95 ms）。
- 權重比熱門對話的 KV 更早被釋放，因為卸載權重不需寫入。這個順序是否恰當尚未驗證。

### 5. 延後重寫（3 次重複）

![](results/figs/fig5_probation.png)

- 加不加沒有差別：寫入量與延遲都相同。用 WildChat 擬合後，策略在第二次壓力時選擇再次丟棄而不是寫入，規則沒有被觸發。
- 同一實驗中所有對話都回訪，KVThrift 的平均 TTFT 約 780–810 ms，全部寫入約 80–100 ms；寫入量是 24 對 122 MiB。

### 6. 8-bit 還原品質（40 個 WildChat 樣本）

![](results/figs/fig6_q8_quality_1b.png)

- Perplexity 6.504 → 6.507（比值 1.0004），top-1 一致率 99.3%，最差樣本 96.1%。
- 只測 1B、512-token 前綴、後續 128 tokens；未測下游任務。

### 7. 哪些訊號能分辨會回來的對話（WildChat，不需模型）

![](results/figs/fig7_features.png)

- 第一輪就停的對話最不常回來：閒置 1 分鐘時回訪率 36%，第 5–8 輪是 63%。
- 但整體分辨力弱：單一特徵 AUC 0.52–0.61，輪數 × 回覆長度的查表模型在保留資料上是 0.61（0.5 是只看閒置時間，1.0 是 Oracle）。
- 換算成決策：若丟掉預測機率較低的一半，會失去 30–41% 的回訪者；不用特徵是 50%。

### 8. 增加動作與訊號後的取捨（與第 2 項相同的 53 次回訪）

![](results/figs/fig8_tradeoff.png)

| 策略 | 總寫入 | 回訪平均 TTFT | 最壞 TTFT |
|---|---|---|---|
| LRU + 全部寫入 | 1,732 MiB | 76 ms | 122 ms |
| LRU + 全部寫入，8-bit | 880 MiB | 71 ms | 100 ms |
| KVThrift | 400 MiB | 158 ms | 1,090 ms |
| KVThrift，8-bit | 230 MiB | 138 ms | 1,084 ms |
| KVThrift + 應用層訊號 | 525 MiB | 81 ms | 119 ms |
| KVThrift + 應用層訊號，8-bit | 267 MiB | 72 ms | 111 ms |
| Oracle | 501 MiB | 84 ms | 121 ms |

- 8-bit 寫入（`store_fmt="q8"`）讓任何策略的寫入量約減半，延遲不變；它不能消除丟錯對話造成的 1 秒尖峰。
- 在這批完整結束標籤的先導案例中，通知與 q8 合計為 FP16 全保存寫入量的約 15%，或 q8 全保存的約 30%。用相同標籤先丟棄已結束對話，再用 q8 保存其餘 KV，可以重現十五個配置的寫入帳目。兩種做法是否有同樣的實機延遲需要直接量測。
- 8-bit 是有損的，品質只在第 6 項的設定下驗證過。

### 9. 壓力事件持續多久（kv-profiling 既有的取樣紀錄）

- 68 個 run、共 2.8 小時的取樣中，有 62 次壓力等級升到 warning 以上後回落：持續時間中位數 6.5 秒，90% 在 25.6 秒內，最長 119 秒。另有 31 次到 run 結束時仍未解除。
- 這些 run 是刻意製造壓力的 benchmark，不是日常使用；只能說明短暫的壓力事件確實常見，支持「先做可逆動作、壓力持續才丟棄」的方向，不能當作真實分佈。

### 10. 結論有多穩固：策略模擬（不需模型）

真實實驗每個設定只有 3 個 seed。`experiments/sim_policies.py` 用與 `thrift/policy.py` 相同的決策規則，配上 1B 實測的成本（基礎 TTFT 77 ms、每還原 1 MiB 多 0.31 ms、重算每 token 1.08 ms），每個情境跑 2,000 次。這是模型，不是量測。

**模擬器的可信度**：重放真實實驗的亂數後，120 個設定的對話命運完全相同；各策略的總寫入量與實測相差 4–8%（KVThrift 8-bit 為 19%），平均 TTFT 相差 20 ms 以內。

![](results/figs/fig9_robustness.png)

| 情境 | KVThrift 寫入 | KVThrift 明顯變慢的回訪 | KVThrift 8-bit | 加結束訊號、8-bit |
|---|---|---|---|---|
| 1B WildChat | 約 41% | 3.6–3.8% | 23%，1.7–1.9% | 22%，0% |
| 成本模型誤差約 1.6 倍 | 42% | 5.0% | 24%，2.5% | 23%，0% |
| Agent 型間隔 | 92% | 0.1% | 47%，0.1% | 47%，0% |
| 雙峰間隔，模型吻合 | 55% | 8.8% | 44%，0.6% | 31%，0% |
| 雙峰間隔，模型用 WildChat 擬合 | 29% | 16.6% | 19%，13.8% | 31%，0% |
| 8B，3,072 tokens（成本部分為假設） | 39% | 4.7%，平均 TTFT 902 對 296 ms | 22%，2.5% | 22%，0% |

寫入量是相對於「全部以 FP16 寫入」；「全部以 8-bit 寫入」固定是 50.8%、沒有變慢的回訪。

- **最大的出錯來源是工作負載與模型不符**：存活模型用 WildChat 擬合、實際是雙峰間隔時，明顯變慢的回訪由約 4% 升到 16.6%。
- **成本模型的誤差影響不大**：1.6 倍的誤差只讓變慢的比例由約 4% 升到 5%。
- **Agent 型工作負載下預測沒有作用**：幾乎所有對話都會回來，KVThrift 寫入 92%，Oracle 也是 92%；節省完全來自 8-bit。
- **猜錯的代價隨模型與長度放大**：8B、3,072 tokens 時變慢的比例仍約 5%，但平均 TTFT 是全部寫入的 3 倍。
- **加結束訊號與 8-bit 的組合在所有情境都沒有變慢的回訪**，寫入量 10–47%；但訊號假設為完美。
- **單靠 KVThrift 從未同時勝過「全部以 8-bit 寫入」**：它寫得較少或相當，但總有一部分回訪變慢。

另外 `experiments/make_profile.py` 量測 5 次取中位數並固定為共用的 device profile：同一台機器上 SSD 寫入速度在各次之間相差 3.25 倍、讀取 2.24 倍，這是先前同一實驗兩次結果不同（寫入 24 對 56 MiB）的原因。

### 先導結果的解讀

- 可以支持：機制正確、還原遠快於重算、重疊有效、8-bit 在此設定下幾乎無損、存活模型在同分佈下校準良好。
- 不能支持：KVThrift 全面優於全部寫入。它用回訪延遲（平均 2 倍、偶發 1 秒）換取約四分之一的寫入量，是否值得取決於寫入的重要性。
- 同分片固定閒置時間的校準與 AUC 約 0.61，描述的是原先定義的預測樣本。策略效益改用新版決策點及配對的 q8 對照評估。

## 限制與未完成

- 只在 Llama-3.2-1B 上跑過；8B、Qwen 未測（實驗時機器已有記憶體壓力，載入 8B 的量測不可信）。壓力只用 `ScriptedMonitor` 注入，`PressureMonitor` 與 `PriceController` 的門檻值未經校準。
- 釋放量以 `mx.get_active_memory()` 驗證；沒有量 `phys_footprint` 或受害程式的改善。
- 重算與 q8 都不是逐位元相同；q8 的品質未評估。
- 使用中的對話是 joined 形式，split／join 時該層會短暫有兩份。共享 column 在 joined 與 chunk 各有一份，`resident_bytes` 只計一次。
- SSD 讀取失敗時直接拋錯，沒有退回重算。
- 引擎預設的存活模型在累積 200 筆間隔前使用內建的假設分佈；實驗改用 WildChat 擬合，但 WildChat 的間隔含下一輪的生成時間。
- 未實作 prefetch（預算回升時主動還原）。未接上 vllm-metal。

## 建議

1. 式 1 允許任意位置的洞，不只是 suffix：前段 column 重算便宜，可丟前段、留後段。摘要寫的「cut point」是特例，報告可考慮改寫。
2. 若 W_k 只算寫入時間，V_k 幾乎恆為正；必須有 λ（每 GiB 寫入要換回幾秒 TTFT）才會有准入效果。
3. `backup` 保留副本是最便宜的省寫入手段，建議列為獨立 ablation。
4. 正式系統應改在 vllm-metal 的 paged block 上做，可省去 joined/split 的複製。
