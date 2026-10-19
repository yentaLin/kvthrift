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
| H2 | 在本機上，從 SSD restore 長 prefix 是否比 recompute 快；何處（若有）recompute 較快；memory pressure 如何改變結果 | **進行中**：僅 contiguous mlx_lm cache、FP16 KV、8B 探索性 pilot |
| H3 | 對話重用是否偏斜，write admission control 能否省 SSD 寫入 | 未開始（Phase 4，離線） |
| F1 | `mx.set_wired_limit()` 能否在執行期調低，wired memory 是否真的下降 | 未開始（Phase 3） |
| F2 | MLX 釋放的頁面（`clear_cache`, `set_cache_limit`）是否回到 macOS | 未開始（Phase 3） |
| F3 | macOS memory-pressure 訊號觸發頻率與延遲 | 未開始（Phase 3） |

**目前範圍**：Phase 0（preflight 與逐列有效性）與 Phase 1 的單一 model、兩個 prefix 長度
（N = 256, 1024）、3 repetitions 的 **exploratory pilot**。所有 pilot 都是 `run_class = forced`
（preflight 未通過），**不得用於結論**，也不擬合 cost model、不外推 crossover N*。

---

## 2. 硬體、軟體與模型

| 項目 | 值 | 來源 |
|---|---|---|
| 機器 | Apple M1，16 GB unified memory（`memory_size` 17179869184） | `meta.device_info` |
| GPU working set | `max_recommended_working_set_size` 12713115648 B | `meta.device_info` |
| OS | macOS 26.6.2，page size 16 KiB | `meta.macos`, `meta.page_size` |
| Python | 3.12.13（uv 管理，`uv.lock` 鎖定版本） | `meta.python` |
| MLX / mlx_lm | 0.32.1 / 0.32.0 | `meta.mlx`, `meta.mlx_lm` |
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

Restore 路徑：`load_prompt_cache` → `mx.load`。依 MLX 0.32.1 標頭與執行期 `lsof` 探測，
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

## 5. Warmup、repetitions 與執行順序

- 每個 N：reference pass → warmup（`--warmup`，預設 1 次：一次未計時 recompute、一次 warm 讀取、
  一次未計時 warm restore）→ `--reps` 次計時 repetitions。
- 每個 rep 內 mode **交錯執行**，順序為 `recompute, warm, cold, recompute_postpurge`
  （`--no-cold` 時只有前兩者）；N 依命令列順序依序處理。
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

- 所有 pilot 皆為 forced/exploratory：swap used 遠高於 500 MiB 門檻，且有 pressure 2/4。
- 8B pilot 的 recompute 列全部 invalid（長視窗內有背景 swap-in），因此**沒有可用的 recompute
  數據**，也不計算 speedup。
- Prefill 對全部 N 個位置計算 lm_head logits，最後位置的 slice 會讓 (1, N, vocab) buffer 存活到
  decode 結束（8B、N=1024 約 263 MB）；估計佔 N=1024 prefill FLOPs 約 6–7%（未實測）。
  是否改為只算最後一個位置屬於方法論決策，尚未改動。
- N 不是 `KVCache.step`（256）的倍數時，prefill 產生的 cache 有 padding，restore 的則沒有，
  因此 restore 後的 decode1 會多一次 concatenate；N=16、64 的結果需注意此不對稱。
- 輸入為隨機 token，而非真實對話文字。
- Thermal 狀態只在開始（meta）與結束（`summary.json` end_state）記錄。
- 單一機器、單一 macOS 版本；結果不代表其他 Apple Silicon 世代。

**尚未實作**

- Phase 1 完整網格：N = 16…8192（8B 視記憶體加 16384）、5 reps、raw pread baseline、
  8-bit KV（max abs logit diff、64 步 top-1 一致率、檔案大小比）、cost model 擬合與 crossover N*。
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
才計算中位數比值；不擬合 cost model，也不外推 crossover。舊 schema（commit `7422d3f` 之前，
沒有 `e2e_first_token_ms`）的 run 會被明確拒絕。
