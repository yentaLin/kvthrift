# prototype：mzCache 架構的 macOS / MLX 移植 + KVThrift 策略

> **探索性質（EXPLORATORY）**：這是獨立於 vllm-metal 的原型，直接使用 mlx_lm。除了 8B 的正確性測試外，所有數字都來自 Llama-3.2-1B。依本 repo 的規則，7B 以下模型的結果只供除錯與驗證機制，不可當作成本模型引用。這些腳本也沒有遵循 harness 的 preflight、`--max-write-gb` 與 `results/<timestamp>_<name>/` 慣例；`prototype/results/` 是以 `git add -f` 加入的。

> 狀態：可執行。策略單元測試通過；9 項端到端正確性測試在 Llama-3.2-1B 與 Llama-3.1-8B 上通過。效能與策略實驗只有 1B 的結果；真實記憶體壓力與 vllm-metal 整合尚未驗證，見最後一節。

## 執行

使用本 repo 的虛擬環境（MLX 0.32.4、mlx-lm 0.32.0），在 `prototype/` 下：

```bash
../.venv/bin/python -m tests.test_policy
```

```bash
../.venv/bin/python -m tests.test_engine
```

```bash
../.venv/bin/python examples/demo_multictx.py
```

```bash
../.venv/bin/python examples/mz_chat.py --q8 --weights
```

```bash
../.venv/bin/python examples/mz_device_profile.py --model mlx-community/Llama-3.1-8B-Instruct-4bit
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

未實作：預先備份、預先還原、依工作負載類別分開的存活曲線。

## 實驗結果

全部是 Llama-3.2-1B-4bit、16 GB M1。執行時機器已處於 memory pressure warning、約 3.8 GB swap 使用中，所以絕對數字偏保守且有雜訊。重現方式：

```bash
../.venv/bin/python -m experiments.exp1_restore
```

```bash
../.venv/bin/python -m experiments.plots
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
- 應用層訊號（引擎被告知哪些對話已結束）消除了尖峰，結果與 Oracle 幾乎相同。
- 兩者合用：寫入量是全部寫入的 15%，延遲與它相同。
- 限制：訊號在這裡是完美的（所有已結束的對話都被告知）；實際應用只能提供一部分。8-bit 是有損的，品質只在第 6 項的設定下驗證過。

### 9. 壓力事件持續多久（kv-profiling 既有的取樣紀錄）

- 68 個 run、共 2.8 小時的取樣中，有 62 次壓力等級升到 warning 以上後回落：持續時間中位數 6.5 秒，90% 在 25.6 秒內，最長 119 秒。另有 31 次到 run 結束時仍未解除。
- 這些 run 是刻意製造壓力的 benchmark，不是日常使用；只能說明短暫的壓力事件確實常見，支持「先做可逆動作、壓力持續才丟棄」的方向，不能當作真實分佈。

### 目前的結論

- 可以支持：機制正確、還原遠快於重算、重疊有效、8-bit 在此設定下幾乎無損、存活模型在同分佈下校準良好。
- 不能支持：KVThrift 全面優於全部寫入。它用回訪延遲（平均 2 倍、偶發 1 秒）換取約四分之一的寫入量，是否值得取決於寫入的重要性。
- 統計特徵對回訪預測的幫助有限（AUC 約 0.61）；真正有效的是應用層的結束訊號與 8-bit 寫入，兩者合用時寫入量為全部寫入的 15% 而延遲相同，但前提是訊號完整。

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
