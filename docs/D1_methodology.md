# D1 量測方法說明（Methodology）

本文件描述 `kv-profiling` 目前**實際實作**的量測方法，對應 commit 見各節。程式碼是最終依據：
計時邏輯在 `harness/measure.py`，有效性判定在 `harness/validity.py`，preflight 在
`harness/preflight.py`，Phase 1 主程式為 `bench/phase1_recompute_vs_restore.py`。

---

## 1. 研究問題與目前量測範圍

D1 要回答三個假設與三個可行性問題，並產出 D3–D5 所需的 cost model：

| 編號 | 問題 | 目前狀態 |
|---|---|---|
| H1 | Wired 的 LLM 記憶體是否把其他 app 推入 compression 與 swap | 未開始（Phase 2） |
| H2 | 在本機上，從 SSD restore 長 prefix 是否比 recompute 快；何處（若有）recompute 較快；memory pressure 如何改變結果 | **進行中**：contiguous mlx_lm cache、FP16 KV、8B；formal pilot r3 完成，N = 16…2048 cost-model sweep 待執行 |
| H3 | 對話重用是否偏斜，write admission control 能否省 SSD 寫入 | 未開始（Phase 4，離線） |
| F1 | `mx.set_wired_limit()` 能否在執行期調低，wired memory 是否真的下降 | 未開始（Phase 3） |
| F2 | MLX 釋放的頁面（`clear_cache`, `set_cache_limit`）是否回到 macOS | 未開始（Phase 3） |
| F3 | macOS memory-pressure 訊號觸發頻率與延遲 | 未開始（Phase 3） |

**目前範圍**：Phase 0（preflight 與逐列有效性）與 Phase 1 的單一 model（Llama-3.1-8B、FP16 KV）。
早期 pilot（r1、r2）為 `run_class = forced`，**不得用於結論**。第一個 formal run 為
`results/20261019_231936_pilot_8b_16bit_clean_r3`（N = 256、1024，3 reps，24/24 valid）。
兩個 N 無法擬合 cost model，因此 r3 不產生擬合係數。
**下一步順序（2026-10-25 決定）**：(1) 受控 memory pressure 實驗：目前的 validity 規則會排除
pressure ≠ 1 的列，所以閒置機器的數據無法回答 H2 中「pressure 如何改變結果」，需要把 pressure
當成自變數；(2) N = 16、64、128、256、512、1024、2048，5 reps 的 cost-model sweep（閒置 baseline）；
(3) Phase 1b paged 模擬與寫入成本；(4) Phase 1 其餘部分。

---

## 2. 硬體、軟體與模型

| 項目 | 值 | 來源 |
|---|---|---|
| 機器 | Apple M1，16 GB unified memory（`memory_size` 17179869184） | `meta.device_info` |
| GPU working set | `max_recommended_working_set_size` 12713115648 B | `meta.device_info` |
| OS | macOS 26.6.2，page size 16 KiB | `meta.macos`, `meta.page_size` |
| Python | 3.12.13（uv 管理，`uv.lock` 鎖定版本） | `meta.python` |
| MLX / mlx_lm | 0.32.4 / 0.32.0（commit `a733235` 起；r3 與更早的 run 為 0.32.1） | `meta.mlx`, `meta.mlx_lm` |
| vllm-metal | `dafa052`（0.32.0，editable，`../vllm-metal`） | `uv.lock` |
| Wired limit | `--wired-limit`：`max_recommended`（預設，同 vllm-metal）或 `0`（MLX 預設；2026-10-25 前的所有 run） | `meta.wired_limit` |
| 環境變數 | 只記錄 allowlist（如 `HF_HUB_OFFLINE`、MLX 實際讀取的 `MLX_*`） | `meta.env` |

**模型**（mlx-community，4-bit 權重）：

| 用途 | Repo | Revision | 權重格式 | KV dtype | KV bytes/token |
|---|---|---|---|---|---|
| Pilot（最終模型之一） | `mlx-community/Llama-3.1-8B-Instruct-4bit` | `90215b22ec18e72f623dde2ea7af4097025160e2` | 4-bit, group_size 64（config `torch_dtype` bfloat16） | `float16`（實測） | 131072（128 KiB） |
| Debug（不可作為 cost model） | `mlx-community/Llama-3.2-1B-Instruct-4bit` | `08231374…` | 4-bit | `float16`（實測） | 32768（32 KiB） |
| 最終模型（尚未下載權重） | `mlx-community/Qwen2.5-7B-Instruct-4bit` | – | 4-bit | – | 預期 57344（56 KiB） |

KV dtype 取自 reference pass 中 `cache.state` 的實際 dtype（`meta.reference[N].kv_dtype`），
不是假設。Assertion (a) 要求實測 bytes/token 等於由 `config.json` 計算的值
（2 × layers × kv_heads × head_dim × 2 bytes）。版本、`uv.lock` 或 git SHA 不同的 run 不可直接比較。

---

## 3. 各 mode 的準備與執行

每個 N 先做一次 **reference pass**（不計時）：

1. 以 `mx.random.seed(0)` 產生長度 N 的隨機 token。
2. 從空 cache prefill（`prefill_step` = 2048，N ≤ 2048 時為單一 chunk），檢查 assertion (a)。
3. 以 `F_NOCACHE` 寫入、`F_FULLFSYNC` 落盤，存成 safetensors（與 `mlx_lm.save_prompt_cache`
   相同格式），寫入量計入 `--max-write-gb` 預算；寫完後記錄 `resident_after_write`。
4. 計算固定的 continuation：`tok1` = prefill 最後位置的 argmax；`tok2` = 以 `tok1` decode
   後的 argmax。同時保存兩步的 reference logits。

KV 檔放在暫存目錄（含 `.metadata_never_index` 以避免 Spotlight 讀取），run 結束即刪除。

| mode | `condition` 標籤 | 準備（不計時） | 計時內容 |
|---|---|---|---|
| `recompute` | `recompute` | 無 | 從空 cache prefill N tokens |
| `warm` | `warm_page_cache` | 先以 `load_prompt_cache` + eval 完整讀一次 KV 檔；檢查 `resident_before == 1.0` | 從檔案 restore |
| `cold` | `cold_after_global_purge` | `sudo -n /usr/sbin/purge`，記錄 `purge_rc`、`purge_ms`；以 `mincore` 檢查 `resident_before == 0.0` | 從檔案 restore |
| `recompute_postpurge` | `recompute_after_global_purge` | 同樣 purge，記錄 `purge_rc` | 從空 cache prefill |
| `warm_idle`（僅 `bench/diag_cold_decode.py`） | – | warm 準備後 sleep，時間等於同一 rep 的 purge_ms | 從檔案 restore |

Restore 路徑：`load_prompt_cache` → `mx.load`。依 MLX 0.32.1 與 0.32.4 的標頭（`mlx/io/load.h`）與執行期 `lsof` 探測（0.32.4：
`results/20261025_113157_plumb_diag_lsof_FORCED`），
`mx.load` 建立 lazy 的 `Load` primitive，透過 `ParallelFileReader`（fd + pread，32 MiB 批次）
讀取；檔案**不是** mmap，eval 後 fd 即關閉。每列 restore 後另記錄 `resident_after`（不計時）。

---

## 4. 計時邊界

所有時間戳為 `time.perf_counter_ns()`（macOS 上為 system-wide 的 `mach_absolute_time`，
可與 sampler 的時間戳對齊）。除特別註明外，每個時間點都在 `mx.eval` + `mx.synchronize()` 之後取得。
每列開始前先 `mx.clear_cache()`、`mx.reset_peak_memory()`（記錄 `mlx_cache_bytes_before`）。

| 時間點 | 定義 |
|---|---|
| `t0` | 計時起點（cache 與 MLX buffer cache 已清空） |
| `t_ret` | 僅 restore：`load_prompt_cache` 回傳（**不 sync**；`mx.load` 為 lazy，尚未 I/O） |
| `t_kv` | N 個 token 的所有 K/V array 已 materialize（顯式 eval，屬於 restore 成本） |
| `t_tok1` | decode1（輸入 `tok1`）的 logits 與 argmax 已 eval，且 token 已以 `.item()` 讀回 host |
| `t_tok2` | decode2（輸入 `tok2`）同上 |

| 指標 | 公式 | 意義 |
|---|---|---|
| `load_returned_ms` | `t_ret − t0` | 開檔、解析 header（restore 限定） |
| `kv_eval_ms` | `t_kv − t_ret` | 實際讀檔與 materialize（restore 限定） |
| `kv_ready_ms` | `t_kv − t0` | KV 可用的時間（recompute 時即 prefill 時間） |
| `decode1_ms` | `t_tok1 − t_kv` | 第一個 decode step，含 argmax 與讀回 host |
| `decode2_ms` | `t_tok2 − t_tok1` | 第二個 decode step |
| `e2e_first_token_ms` | `t_tok1 − t0` | 從開始 restore/recompute 到第一個新 token 在 host 上可用 |

**等價端點**：所有 mode 都從「cache 內含 N 個 prompt token」出發，以相同的 `tok1`、`tok2`
進行 decode，`tok1`/`tok2` 取自 reference pass 而非該列自己的輸出；assertion (b) 要求兩步
logits 與 reference 位元完全相同。Process fault 計數（`getrusage`，每次約 0.4 µs）在各時間點後讀取；
system 邊界計數（約 5 µs）在 `t0` 之前與 `t_tok2` 之後讀取，不在計時區內。

**彙總**：中位數與 p90 皆對**逐列數值**計算（線性內插）；各分量的中位數**不相加**。
就單列而言 `e2e_first_token_ms == kv_ready_ms + decode1_ms`（同一組時間戳），但跨列的中位數不具此關係。

---

### 4.1 額外 mode 與選項（2026-10-25 起，`--extra-modes`、`--kv-bits`）

| mode / 選項 | 定義 | 計時 |
|---|---|---|
| `recompute_last` | prefill 時以 `model.model` 取 hidden states，只對最後位置呼叫 lm_head（`measure.prefill(logits="last")`）；KV 與 decode 不變 | 與 `recompute` 相同的端點 |
| `raw_warm` / `raw_cold` | 不經 safetensors / MLX：一般 fd，單執行緒 `preadv` 每次 32 MiB 讀進預先配置的 bytearray（`measure.raw_read`）；warm 先讀一次檔案，cold 先 global purge，residency 規則同 warm / cold | `raw_read_ms`；沒有 decode |
| `--kv-bits 8\|4` | reference、KV 檔與每列 recompute 都使用 `to_quantized(group_size=64, bits)`；recompute 的量化在 `t_kv` 之前；assertion (a) 使用量化後的 bytes/token；精度（首步 logits 最大差、64 步 top-1 一致率）在 reference pass 不計時量測 | 同上 |
| `--long-n` / `--long-reps` | N ≥ long-n（預設 4096）只跑 long-reps（預設 3）次 | – |

Cost model（`analysis/phase1_costmodel.py`）的主擬合只使用 N ≤ `prefill_step`；更長的 N 屬於多 chunk
的 prefill，另外列在 `long_segment`。

## 5. Warmup、repetitions 與執行順序

- 每個 N：reference pass → warmup（`--warmup`，預設 1 次：一次未計時 recompute、一次 warm 讀取、
  一次未計時 warm restore）→ `--reps` 次計時 repetitions。
- 每個 rep 內 mode **交錯執行**。預設 `--mode-order shuffled`：每個 (N, rep) 各自隨機排列
  `recompute, warm, cold, recompute_postpurge`（`--no-cold` 時只有前兩者），順序在計時開始前以
  `random.Random(--seed)` 一次產生，記錄於 `meta.mode_orders`，每列另記 `order_in_rep`。
  目的是避免固定的前後關係（例如 warm 永遠緊接在數秒的 recompute 之後）與溫度漂移固定偏向某個 mode。
  `--mode-order fixed` 保留上述固定順序（2026-10-24 之前的 run 皆為固定順序）。
  N 依命令列順序依序處理；warmup 順序固定。
- Pilot 使用 3 reps；規格要求正式量測為 5 reps。p90 在 3 筆資料下意義有限。

---

## 6. Preflight、逐列有效性、prep_ok 與 run 分類

**Preflight**（`scripts/preflight.sh`，只觀察、不執行 purge）的阻擋性檢查：git tree 乾淨、
AC 電源、swap used < 500 MiB、`kern.memorystatus_vm_pressure_level == 1`、所需 model 在 HF cache
完整（含 index 中所有 shard、config、tokenizer）、repo 與 `$TMPDIR` 所在磁碟各 > 20 GB。
`purge_available`（`sudo -n -l`，不執行任何東西）只在含 cold 讀取的 run 中才是阻擋條件。
結果完整寫入 `meta.json["preflight"]`。

**Run 分類**：preflight 全部通過 → `run_class = formal`；未通過但加 `--force` → `run_class = forced`，
結果目錄加 `_FORCED` 後綴，summary、report 與每張圖都標示 **EXPLORATORY**，不得用於結論。

**逐列有效性**（`runs_validated.csv` 的 `validity`）：

| 結果 | 條件 |
|---|---|
| `invalid` | 觀察到違規：計時區內 swap-in（邊界計數差 > 0）、pressure ≠ 1（邊界或取樣）、電池供電、cold 列 `purge_rc ≠ 0` 或 `resident_before ≠ 0` |
| `unknown` | 未觀察到違規，但涵蓋不足：缺邊界計數、sampler 未在兩側各有一筆、取樣間隔 > 3 個週期（10 Hz 時 300 ms）、電源未知。**unknown 永不視為 valid** |
| `valid` | 其餘 |

**prep_ok**（獨立欄位，不屬於 validity）：warm 需 `resident_before == 1.0`；cold 需
`resident_before == 0.0` 且 `purge_rc == 0`；`recompute_postpurge` 需 `purge_rc == 0`。

彙總只使用 `validity == valid` 且 `prep_ok` 的列；原始列（含 invalid）一律保留，
`runs.csv` 為即時寫入的原始紀錄，分析一律讀 `runs_validated.csv`。

---

## 7. System 與 process 計數器及其限制

| 範圍 | 指標 | 來源 | 限制 |
|---|---|---|---|
| System | `swapins`, `swapouts`, `pageins`, `decompressions`, `compressor_pages`, `wired_pages` | Mach `host_statistics64`（與 `vm_stat` 相同） | 全系統累計，**無法歸屬到特定 process** |
| System | `swap_used` | `sysctl vm.swapusage` | swap 檔可能在壓力解除後仍保持配置 |
| System | `pressure_level` | `kern.memorystatus_vm_pressure_level`（1/2/4） | 10 Hz 取樣可能漏掉短暫變化 |
| Process | `load_/kv_eval_/decode1_/decode2_{min,maj}flt` | `getrusage` | 僅診斷用；`read()` 進 user buffer 不產生 fault，**major fault = 0 不代表沒有檔案 I/O** |
| Process | `pid_footprint` | `proc_pid_rusage` `phys_footprint`（含 MLX/Metal buffer） | commit `099ac6b` 起才記錄 |
| Process | `pid_rss` | psutil | **不含** MLX/Metal buffer，不可代表模型記憶體 |
| Process | `pid_pageins`, `pid_diskio_read` | `proc_pid_rusage` | commit `099ac6b` 起才記錄 |
| System | `thermal_pressure_{start,end}` | notify key `com.apple.system.thermalpressurelevel`（0 nominal、1 moderate、2 heavy、3 trapping、4 sleeping） | 逐列在計時區外讀取；是 OS 的降頻等級，不是溫度；sampler 也以 10 Hz 記錄 |
| System | `thermal_state_{start,end}` | `NSProcessInfo.thermalState`（0 nominal、1 fair、2 serious、3 critical） | 同上；較粗 |
| MLX | `mlx_peak_bytes` | `mx.get_peak_memory()`，每列重設 | 只有逐列峰值，沒有時間序列 |

注意：psutil 在 macOS 上的 `swap_memory().sin/.sout` 其實是 file pageins/pageouts，不是 swap；
本專案改用 Mach 的 `swapins/swapouts`。System 與 process 指標在圖表中分開呈現，不相加。

由於 swap-in 計數是全系統的，**計時視窗越長，越容易碰到背景 swap-in**。8B pilot 中 recompute
視窗約 2.2–8.2 s、restore 約 0.16–0.24 s，因此各 mode 的有效率不可互相比較，也不代表速度差異。

---

## 8. Global purge 的影響範圍

`purge` 清空**整個** unified buffer cache，而不只是 KV 檔：其他 app 的 file-backed 頁面、
dylib、metallib 等也可能被逐出。因此 cold mode 的正式名稱為 **`cold_after_global_purge`**，
它比真實引擎中「只有 KV 檔是冷的」情境更嚴苛。

已觀察到的現象（1B 診斷，`results/20261018_193546_diag_cold_decode_FORCED`，exploratory）：
cold 的 decode1 為 30.8–34.6 ms，高於 idle 時間與 purge 相同的 `warm_idle`（20.0–22.3 ms）
與 warm（18.5 ms）；decode2 在各 mode 皆為 13.9–14.6 ms；cold decode1 期間 process major faults
為 102–110（其他 mode 為 0）。結論：存在超出 idle 效果的首次使用懲罰。
**這些 fault 未歸屬到任何特定檔案**，且 KV 檔本身經 `lsof` 證實未被 mmap。
`recompute_postpurge` 用來量測 purge 本身對 recompute 的影響。

---

## 9. 目前限制與尚未實作的實驗

**已知限制**

- Pilot r1、r2 為 forced/exploratory：swap used 遠高於 500 MiB 門檻，且有 pressure 2/4，
  recompute 列全部 invalid（長視窗內有背景 swap-in）。Formal pilot r3（N = 256、1024，3 reps）
  24/24 valid，是目前唯一可用於結論的 8B 數據；兩個 N 不足以擬合 cost model。
- r3 與更早的 run 使用固定 mode 順序，且沒有逐列 thermal 紀錄。
- Prefill 對全部 N 個位置計算 lm_head logits（`meta.logits_policy`），最後位置的 slice 會讓
  (1, N, vocab) buffer 存活到 decode 結束（8B、N=1024 約 263 MB）；估計佔 N=1024 prefill FLOPs
  約 6–7%（未實測）。Phase 1 cost model 刻意保留此行為：**cost model 描述的是這個 mlx_lm 實作**，
  與 serving engine（vllm-metal）的比對驗證尚未進行。
- **Cache 擴充的不對稱**（mlx_lm `KVCache`，`step` = 256）：prefill 一次配置
  `ceil(N/256)*256` 格，restore 的 cache 恰好 N 格。decode1 需要第 N+1 格時，若容量不足就會
  concatenate（複製 N 格並新增 256 格）。因此 N = 16、64、128 時只有 restore 在 decode1 擴充；
  N 為 256 的倍數時兩者都在 decode1 擴充。兩種成本都在計時區內：recompute 的 padding 算在
  `kv_ready_ms`，restore 的擴充算在 `decode1_ms`，所以 `e2e_first_token_ms` 包含完整成本，
  而 restore 的 `kv_ready_ms` 在 N < 256 時不含這次擴充。每列記錄 `kv_capacity_ready`（依規則推導）、
  `kv_capacity_end`（t_tok2 後實測，計時區外）與 `decode1_expands_cache`；assertion (d) 檢查實測值
  符合規則。1B 實測（`results/20261019_234028_grid_1b_check_FORCED`）與規則完全一致。
- 輸入為隨機 token，而非真實對話文字。
- Thermal 只記錄、不作為 validity 規則：逐列的開始/結束值與 sampler 時間序列；
  `summary.json` 的 `thermal_nonnominal_rows` 計算開始或結束高於 nominal 的列數。
  OS 等級是粗略的，等級為 0 不代表時脈沒有變化。
- 單一機器、單一 macOS 版本；結果不代表其他 Apple Silicon 世代。

**尚未實作**

- Phase 1 其餘部分：N = 4096、8192（8B 視記憶體加 16384）、raw pread baseline、
  8-bit KV（max abs logit diff、64 步 top-1 一致率、檔案大小比）、第二個最終模型（Qwen2.5-7B）。
  目前 sweep 範圍為 8B、FP16 KV、N = 16…2048、5 reps。
- Phase 1b：依 vllm-metal block size 的 paged 模擬（單檔 pread 與每 block 一檔）。
- Phase 1c：vllm-metal #740 branch 內的 TTFT 驗證。
- Phase 2（H1）、Phase 3（F1–F3）、Phase 4（H3）。

---

## 10. 分析流程

每個 run 結束後的標準分析步驟：

```
uv run python -m analysis.report results/<run_dir>
```

輸出 `results/<run_dir>/report.md` 與 `figures/`：

- `A_e2e_first_token.png`：`e2e_first_token_ms` 對 N，依 condition 分組，只用 valid + prep_ok
  的列，顯示每筆觀測、中位數與 n used/total；沒有可用資料時明確標示，不以 0 代替。
- `B_memory_timeseries.png`：process（footprint、RSS、逐列 MLX peak）與 system（compressor、
  swap used、swap-in/out 速率、pressure）分開的對齊時間序列，標示 model load 與各計時視窗。
- `C_validity_counts.png`：依 N 與 mode 的 valid/invalid/unknown 列數，另列 prep 失敗數。

腳本不修改任何原始檔案；forced run 一律標示 EXPLORATORY；只有兩個 condition 都有可用列時
才計算中位數比值；`analysis.report` 不擬合 cost model。舊 schema（commit `7422d3f` 之前，
沒有 `e2e_first_token_ms`）的 run 會被明確拒絕。

### Cost model（`analysis/phase1_costmodel.py`）

```
uv run python -m analysis.phase1_costmodel results/<run_dir>
```

- 只用 `validity == valid` 且 `prep_ok` 的**個別列**做 OLS（不是對中位數擬合）；被排除的列數與
  每個 N 的 used/total 都會列出。
- 對每個 condition 與每個指標（`kv_ready_ms`、`e2e_first_token_ms`）分別擬合：
  recompute 類為 `a + b*N + c*N²`（ms、ms/token、ms/token²），restore 類為 `d + e*N`（ms、ms/token）。
- `costmodel.json` 記錄係數與 SE、單位、量測範圍、R²、MAE、RMSE、最大殘差、每個 N 的中位數殘差。
- 需要至少「參數數 + 2」個不同的 N。以下情況會標記：非物理（斜率為負、範圍內遞減或 ≤ 0）、
  係數不確定（|係數| < 2 SE）、每個 N 的中位數相對殘差 > 15%。R² < 0.98 與負的二次項只列為 note。
  `reliable` 另外要求 formal run 與 ≥ 7B 模型。
- Crossover：**觀測**依據為各量測 N 的中位數正負號是否改變；**擬合**的交點只在量測範圍內以
  interpolation 回報，不外推。
- 保留 `cold_after_global_purge` 的 caveat；reference pass 的 KV 寫入時間不計入 restore 的回傳延遲
  （僅列出供參考）。
- 輸出 `costmodel.json`、`costmodel.md`、`figures/D_costmodel_kv_ready.png`、
  `E_costmodel_e2e.png`、`F_costmodel_residuals.png`，並重新產生 `report.md`（含 cost model 連結）。

### 論文版圖表（`analysis/paper.py`）

```
uv run python -m analysis.paper results/<run_dir> [--width single|double|both] [--yscale log|linear|both]
```

與診斷報表分開，輸出到 run 目錄下的 `paper_figures/`，不修改原始資料：

- `latency_<width>_<yscale>.{pdf,png}`：x 軸 Prefix length (tokens)，y 軸 Time to first
  generated token (ms)，指標為 `e2e_first_token_ms`。只畫 valid + prep_ok 的個別觀測（小 marker）
  與中位數（短橫線）；缺資料不畫成零，圖內以文字註明「No valid samples」。只有在某 condition 有足夠的
  不同 N 且沒有阻擋性 flag 時才畫擬合虛線（只在量測範圍內）；r3 只有兩個 N，因此不擬合、不推論 crossover。
  log 軸不顯示次要刻度與次要格線。
- `memory_<width>.{pdf,png}`：同一時間軸上的 operations（每個 condition 一列，短操作以最小可見寬度
  繪製）、process footprint（連續取樣）與 MLX per-row peak（每列一個值，不連線、不與 footprint 相加）、
  system compressor occupancy、system memory pressure；灰色區塊為 model load。整個 run 的 swap-in/out
  皆為零時改以 caption 註記，不占 panel。此圖不作為其他 app 受影響的因果證據。
- `captions.md`：每張圖的 caption（模型、snapshot、權重與 KV 精度、硬體、版本、reps 都放在 caption，
  不放在標題）、valid／total 樣本表與排除原因。
- 尺寸預設：單欄約 3.25 in、雙欄約 6.75 in（排版預設，非任何會議的官方規格）。PDF 為向量並嵌入
  TrueType 字型；PNG 為 300 dpi。條件名稱固定為 Recompute、Warm restore、Restore after global purge、
  Recompute after global purge，配色與 marker 固定對應 condition。
- forced run 的每張圖與 caption 都標示 EXPLORATORY。每點只有 3–5 次重複時不報 tail latency。

