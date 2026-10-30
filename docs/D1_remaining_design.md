# D1 其餘階段設計（草案，待一次確認）

狀態：**第 8 節全部照預設確認，程式已實作**（2026-10-25，branch `impl-remaining`）；
2026-10-25 已 merge 回 main，環境升到 MLX 0.32.4，1B plumbing 完成（見第 10 節）。實作與本文的差異見第 9 節。

---

## 0. 影響設計的已確認事實

**vllm-metal（main @ 2b142a1）已有原生 KV offload**（`vllm_metal/v1/kv_offload/`），不需要 #740 branch：

| 項目 | 實作 | 來源 |
|---|---|---|
| 結構 | host pool（staging，預設兩個 `max_model_len` request 的 KV）+ 可選的 `fs` 磁碟 tier | `config.py:default_host_pool_bytes`、`spec.py` |
| 檔案配置 | **每個 chunk 一個檔**（`blocks_per_chunk` 個 block），`<root>/<hhh>/<hh>_g<group>/<hash>.bin` | upstream `tiering/fs/manager.py` |
| 寫入 | 寫入 `.tmp` 再 `os.replace`；**macOS 沒有 `O_DIRECT`，所以是 buffered I/O**（寫入的資料會進 page cache） | upstream `fs/io.py:probe_o_direct` |
| 讀取 | `os.readv` 直接讀進 host buffer，由 thread pool 執行 | upstream `fs/manager.py` |
| 磁碟上限 | 有 cap 與 eviction（`fs_tier.py:_evict_to`） | vllm-metal |
| 啟動檢查 | `probe_commit`：開機時強制常駐一段樣本，量 compressed + swapout bytes | `utils.py` |
| Wired limit | worker 啟動時設成 `max_recommended`（約 11.8 GiB） | `utils.py:set_wired_limit` |

**對設計的影響**：
1. Phase 1b 的「每個 block 一個檔」實際上要改成「每個 chunk 一個檔」，chunk 大小設為參數。
2. 引擎的寫入是 buffered I/O，offload 寫出的 KV 會**留在 page cache 佔用記憶體**。這和我們目前
   用 F_NOCACHE 寫入的做法不同，必須當成一個因子。
3. Phase 1c 可以直接在 main 上驗證（`--kv-offloading-size` + fs tier）。

其他：mlx_lm 0.32.0 有 `QuantizedKVCache` 與 `KVCache.to_quantized(group_size=64, bits=4)`；
Qwen2.5-7B-Instruct-4bit 在 HF cache 中**只有 config.json**（權重尚未下載）；本機有 `clang` 與 `swiftc`。

---

## 1. Phase 1 其餘部分（cost model 完整化）

### 1.1 長 N
- N = 4096、8192（8B 的 KV：8192 × 128 KiB = 1 GiB）。N = 16384 只在 N = 8192 沒有 swap 時才加。
- prefill_step = 2048，所以 N > 2048 會分 chunk；cost model 依 chunk 分段擬合，不跨段外推。
- 時間：8B 的 recompute 在 N = 8192 約 65 s/列。**N ≥ 4096 只跑 3 reps**（決定 R1）。
  單一 run 約 15 分鐘，由你啟動。

### 1.2 Raw pread baseline
- 新 mode `raw_read`：用與 restore 相同的檔案，F_NOCACHE fd、8 MiB `pread` 循序讀進預先配置的
  bytearray，不經 safetensors / MLX。cold（purge 後）與 warm 兩種。
- 這樣 `kv_ready_ms(restore) − raw_read_ms` 就是 safetensors 解析 + MLX materialize 的開銷；
  cold 約 17 ms 的固定成本可以拆成 SSD 延遲與軟體開銷。

### 1.3 Recompute 對照：只算最後一個 token 的 logits
- 新增 `--logits last`：prefill 時只把最後位置送進 lm_head（呼叫 `model.model(...)` 取 hidden states，
  再對最後位置呼叫 lm_head）。預設仍是 `all`，cost model 維持描述目前的實作。
- 目的：回應「recompute baseline 偏弱」的質疑，並解釋 8B recompute decode1 比 warm 多約 40 ms 的原因。
  需要先 introspect 各模型的 `model.model` / `lm_head` 結構（規則 5）。

### 1.4 8-bit KV
- 用 `KVCache.to_quantized(group_size=64, bits=8)`，restore 與 reference 都是量化後的 cache；
  assertion (b) 改成「與量化 reference 位元相同」。
- 另外記錄：檔案大小比、量化 cache 對 FP16 reference 的最大 logit 絕對差，以及 64 步 greedy decode
  的 top-1 一致率（不計時）。
- 4-bit KV 列為可選（決定 R3）。

### 1.5 第二個模型
- Qwen2.5-7B-Instruct-4bit（56 KiB/token，GQA 比例不同）。需要下載權重，約 4.3 GB，由你執行（決定 R4）。
- `Meta-Llama-3.1-8B-Instruct-4bit` 與 `Llama-3.1-8B-Instruct-4bit` 兩個 repo 都在 cache；只用 r3 用過的
  `Llama-3.1-8B-Instruct-4bit @ 90215b22`。

---

## 2. Phase 1b：paged restore 與寫入成本（依 vllm-metal 實作重新設計）

### 2.1 自變數

| 因子 | 水準 | 說明 |
|---|---|---|
| 檔案配置 | `single`（一個檔，`preadv` 依 offset 讀每個 chunk）/ `per_chunk`（每 chunk 一個檔，同 fs tier） | |
| `blocks_per_chunk` | 1、4、16（block = 16 tokens） | 執行前先 introspect vllm-metal 對該模型實際使用的 block size（`model_runner._paged_block_size`） |
| 寫入方式 | `buffered`（同引擎：write + `os.replace`，不 fsync）/ `nocache_fsync`（目前 harness 的作法） | buffered 會讓檔案留在 page cache |
| 讀取狀態 | warm / cold（purge + 所有檔案 mincore == 0）/ natural（沿用 pressure 實驗的 hold） | |
| 讀取順序 | 循序 / 隨機 | 同一個 prefix 的 chunk 在磁碟上不一定連續 |
| I/O threads | 1 / 4 | fs tier 用 thread pool。**threads 只做檔案 I/O、不碰 MLX**（規則 4），讀進 bytearray 後由主執行緒轉成 MLX array |
| N | 256、1024、2048 | |

### 2.2 量測

- **讀取路徑**（計時）：開檔 → 讀出所有 chunk → 主執行緒組成每層 K/V（`mx.array` from buffer）→
  `mx.eval` → decode1 / decode2（沿用 `harness.measure` 的端點）。另外分開記錄 `io_ms` 與 `assemble_ms`。
- **寫入路徑**（計時，新增）：從已 eval 的 cache 寫出所有 chunk 的時間；每列記錄 `proc_rusage`
  的 `diskio_byteswritten` 差值（實際 SSD 寫入量）、寫完後的 page-cache residency，以及寫入前後的
  system free / compressor（buffered 寫入對記憶體的影響）。
- Assertion (b)：重組後的 cache 的 decode logits 與 reference 位元相同。
- 寫入預算：每個寫入的檔案都計入 `--max-write-gb`；N = 2048、`blocks_per_chunk` = 1 時是 128 個檔案。
  KV 檔一律放在 `KVTempDir` 內，run 結束刪除。

### 2.3 時間
因子組合多，**不做完整因子設計**（決定B2）：先固定 threads = 1、循序，掃 配置 × chunk × 寫入方式 ×
warm/cold（12 組 × 3 N × 5 reps，restore 每列 < 1 s，約 5 分鐘）；再針對最接近引擎的組合
（`per_chunk`、buffered）掃 threads 與順序。

---

## 3. Phase 1c：vllm-metal 端到端 TTFT 驗證

- 用 main 上的原生 offload（不需要 #740）。`vllm serve` 8B，`--kv-offloading-size`，加 fs tier（root 放在
  `KVTempDir` 同一磁碟，設 disk cap）。
- 情境：同一個長 prefix（N = 1024、2048）的請求 → 用其他請求把 GPU prefix cache 擠掉 → 再送原 prefix。
  量 TTFT（client 端，streaming 第一個 token）：
  1. offload 關閉（必須 recompute）
  2. offload 開啟、資料在 host pool
  3. offload 開啟、只在 fs tier（host pool 也被擠掉）
- 比較第 3 種 TTFT 與 Phase 1 / 1b cost model 的預測（restore cold/warm + scatter），差距即引擎額外開銷。
- 每次 server 啟動都記錄 vllm / vllm-metal 的 git SHA 與完整 CLI。server 由你啟動（超過 2 分鐘）。
- 需要確認的事：`blocks_per_chunk` 與 fs tier 的 CLI 參數名稱（實作前從程式碼 introspect，不猜）。

---

## 4. Phase 2：H1——wired 的 LLM 記憶體是否把其他 app 推入 compression 與 swap

### 4.1 設計
- **受害者 process**：沿用 `harness/hog.py` 的 `active` 模式，模擬一個有固定 working set W 的 app，
  以速率 R 持續 touch。**新增**：每個 tick 記錄 touch 一批 page 的延遲（p50 / p99），以及自己的
  `phys_footprint`、`pageins`（`proc_rusage`），因此 compression / swap 可以歸屬到受害者本身。
- **LLM process**：載入 model → 重複 recompute（N = 2048）一段時間 → 釋放。
- 因子：wired limit {0, max_recommended} × model {1B, Qwen3-4B, 8B} × 受害者 W {2, 4 GiB}
  （R 固定 64 MiB/s，決定 H1-2）。
- 階段標記（同一時間軸）：idle → model load → 推論迴圈 → model 釋放 → idle。

### 4.2 量測與判定
- 主要結果：受害者 touch 延遲 p99、受害者被壓縮 / swap 的量（由受害者 footprint 的變化與
  system 計數器推算），按階段比較。
- 對照：wired = 0 時，同樣的負載是否改成 LLM 自己被 page out（LLM 的 `pid_pageins`、decode 延遲）。
- 「H1 成立」的事先定義：wired = max_recommended 時，受害者在推論階段的 p99 延遲比 idle 階段高 ≥ 2 倍，
  且受害者被逐出的 bytes 超過 W 的 10%；wired = 0 時差距明顯較小。
- **修訂（2026-10-30，依規則 7 明確列出）**：第一版程式用「受害者 footprint 下降」代表被逐出的
  bytes，但 phys_footprint 也算進被壓縮的頁面，只有 swap 才會讓它下降，看不到壓縮。改為直接量：
  受害者每個 tick 以 `task_info(TASK_VM_INFO)` 讀自己的 `compressed`（不需 root），
  被逐出 = 推論階段 compressed 最大值 − idle 結束時的值 + footprint 下降（swap）。延遲門檻（p99 ≥ 2×）
  不變。另外報告 p50 比值、卸載後 p50 比值、系統 decompression 速率比值作為輔助證據。
  10/30 的兩個 run（`20261030_000319`、`20261030_001117`）沒有 compressed 欄位：已用
  `--reanalyze` 重算，判定為 None（無法評估），舊的 summary 保留為 `summary_v1.*`。
  輔助證據：max_recommended p50 17.7×、p99 14.2×、卸載後 p50 仍 21×；wired 0 p50 5.7×、
  p99 1.3×、卸載後恢復；兩者 decompression 速率約 4×，皆無 swapout。

---

## 5. Phase 3：可行性 F1–F3

### F1：`mx.set_wired_limit()` 能否在執行期調低？wired memory 是否真的下降？
- 用 max_recommended 載入 8B，跑幾步推論；接著依序把 limit 降到 50%、25%、0，每一步之後：
  (a) 不做事等 10 s；(b) 再跑一步推論。
- 量測：system `wire_count`（sampler，10 Hz）與 process `wired_size`（`proc_rusage` 已有此欄位），
  下降的延遲（設定後到 wired 下降的時間）與下降量；以及調低後 decode 延遲的變化。
- 預期但未驗證：MLX 的 residency set 可能要到下一次 GPU 工作才更新——所以 (a) (b) 分開量。

### F2：MLX 釋放的頁面（`clear_cache`、`set_cache_limit`）是否回到 macOS？
- 配置 X GiB 的 KV array（X = 1、2、4）→ eval → `del` → 量 `mx.get_cache_memory()`、process
  footprint、system free → `mx.clear_cache()` → 再量；另一組改用 `mx.set_cache_limit(0)`。
- 每個步驟之後等 2 s 再量，記錄回收延遲。
- 在 L0 與 L2（pressure 實驗的負載）下各跑一次：有壓力時 macOS 是否更快收回。

### F3：macOS memory-pressure 訊號的觸發頻率與延遲
- 寫一個小的 Swift helper（`swiftc` 編譯，放 `tools/pressure_events.swift`），用
  `DispatchSource.makeMemoryPressureSource(eventMask: [.warning, .critical, .normal])` 訂閱，
  每個事件印出 `mach_absolute_time`（與 `perf_counter_ns` 同一時鐘）。Python 端以獨立 process 啟動。
- 用 `harness/hog.py` 的 staircase 製造壓力；同時以 100 Hz 輪詢 `kern.memorystatus_vm_pressure_level`。
- 量測：事件延遲 = sysctl level 改變到事件送達的時間；每分鐘事件數；是否有 level 改變但沒有事件（遺漏）。
- 安全：staircase 預設不進 critical（同 pressure 實驗）。
- **第一次正式 run（2026-10-29，`20261029_235457_phase3_f3`）**：poll 看到 2 次轉換
  （normal→warning→normal），helper 0 個事件。假設：kernel 不廣播壓力通知，而是挑選部分 process
  （例如 footprint 大的）。修訂：`--helper-hold-mib`（預設 0 與 2048）同時跑一個小的與一個持有
  2 GiB 不可壓縮記憶體的 helper，比較兩者收到的事件。

### F4：macOS 壓縮器能把 KV 頁面壓多小？（2026-10-29 新增）
- 目的：若 OS 壓縮器壓不動 KV，server 在壓力下「持有」的 KV 會以接近原大小的 swap 寫出；
  而 server 自己可以丟掉或寫 8-bit。mzCache 報告 Android zRAM 對 KV 只省 0.2–9.3%。
- `bench/phase3_f4_kv_compress.py`：(A) 8B prefill N 個 WildChat 真實 token，取 FP16 KV
  （vllm fs tier 的 block 版面）與 8-bit 量化後的全部 state；random 為不可壓縮對照。
  (B) 離線：每個 16 KiB 頁面過 libcompression 的 LZ4 / LZFSE / ZLIB（`harness/pagecomp.py`；
  kernel 的 WKdm 不對外開放，這是代理）。(C) 現場：payload 寫成暫存檔（計入 `--max-write-gb`，
  用完刪除），`harness.hog --payload` 以 idle 模式持有 `--hold-gib`，另一個 hog 爬 staircase 到
  warning 後釋放；釋放後 `--after-s` 讀計數器：壓力 hog 的頁面已離開壓縮器，持有者的閒置頁面
  仍在，所以 Δuncompressed / Δcompressor 主要是持有者的壓縮率。計數器是全系統的，因此
  random 對照在同一個 run 內一起量。
- 1B plumbing（不可報告，CLAUDE.md）：FP16 KV 的 LZ4 省 0.4%、LZFSE / ZLIB 省 6–8%。

### 量測方法的新增（依規則 7 明確列出，2026-10-29）
- `harness/sampler.py` 新增三欄：`disk_read_bytes` / `disk_write_bytes`（全系統寫到實體磁碟的
  累計 bytes，psutil 讀 IOKit IOBlockStorageDriver Statistics，與 `ioreg` 相同、不需 sudo；
  含 swap，不含 SSD 內部 WAF）與 `pid_diskio_written`（被量測 process 自己寫的 bytes）。
  既有欄位不變；之前的 run 沒有這三欄。
- `analysis/writes.py`：裝置寫入、本 process 寫入、swapout、其他 = 裝置 − 本 process − swapout。
  `analysis/report.py` 的報告多一節「SSD writes over the sampled span」。
- H1（`bench/phase2_h1_victim.py`）每個 phase 多記 `disk_write_bytes`，summary 多一欄 disk writes。

---

## 6. Phase 4：H3——對話重用是否偏斜，write admission control 能否省 SSD 寫入（離線）

- **資料**：公開的多輪對話資料（預設 WildChat，不需要申請；LMSYS-Chat-1M 需要同意條款，列為可選，
  決定 H3-1）。只下載、不修改；下載由你執行。
- **處理**：用 Llama 3 tokenizer 把每輪的完整上下文 tokenize，依 block = 16 tokens 計算 block hash
  （prefix chain hash，同 vLLM 的作法）。
- **模擬**：一個有磁碟上限的 fs tier（LRU，同 `fs_tier.py` 的 eviction），比較以下寫入政策的
  「SSD 寫入 bytes」與「restore 命中率」：
  1. 全部寫入（引擎目前的行為）
  2. 第二次出現才寫入（second-hit admission）
  3. 只寫入長度 ≥ T 個 token 的 prefix
  4. 依 Phase 1 cost model：只在「預期 restore 省下的時間 × 重用機率 > 寫入成本」時寫入
- **偏斜**：各 prefix 的重用次數分布（Zipf 擬合、前 10% prefix 佔的重用比例）、重用間隔分布。
- 全部離線、純 Python，不 import MLX；SSD 不會有實際寫入。

---

## 7. 建議的執行順序與時間

| 順序 | 項目 | 需要你做的事 | 估計時間（你啟動的部分） |
|---|---|---|---|
| 1 | Pressure 實驗：校準 + L0/L1/L2 × 2 wired（8B） | 重開機、啟動 | 約 45 分鐘 |
| 2 | 8B FP16 sweep（N ≤ 2048）× 2 wired | 啟動 | 約 16 分鐘 |
| 3 | Phase 1 其餘：raw_read、`--logits last`、長 N、8-bit KV | 啟動 | 約 40 分鐘 |
| 4 | Phase 1b paged + 寫入成本 | 啟動 | 約 10 分鐘 |
| 5 | Phase 3 F1、F2（短，可與 4 同一天） | 啟動 | 約 10 分鐘 |
| 6 | Phase 2 H1 | 啟動 | 約 30 分鐘 |
| 7 | Phase 3 F3（需編譯 Swift helper） | 啟動 | 約 10 分鐘 |
| 8 | Phase 1c vllm-metal TTFT | 啟動 server | 約 30 分鐘 |
| 9 | Phase 4 H3（離線） | 下載資料 | 不需要機器保持乾淨 |
| – | Qwen2.5-7B 重做第 2–4 項 | 下載權重 | 約 1 小時 |

---

## 8. 需要確認的決定（全部照預設時回覆「照預設」即可）

| # | 問題 | 預設建議 |
|---|---|---|
| R1 | N ≥ 4096 的 reps | 3 reps（recompute 每列 30–65 s） |
| R2 | 新增 `--logits last` recompute 對照 | 加，預設仍為 `all` |
| R3 | KV 量化 | 8-bit 必做；4-bit 可選，之後再加 |
| R4 | 第二個模型 | Qwen2.5-7B，等第 1–4 項完成後再下載與重跑 |
| B1 | Phase 1b 檔案配置 | 依 vllm-metal：`single` 與 `per_chunk`，`blocks_per_chunk` ∈ {1, 4, 16} |
| B2 | Phase 1b 因子設計 | 不做完整因子；先固定 threads = 1、循序，再對最接近引擎的組合掃 threads 與順序 |
| B3 | 寫入方式 | buffered（同引擎）與 nocache_fsync 都量 |
| C1 | Phase 1c 的基準 | 直接用 vllm-metal main 的原生 offload，放棄 #740 branch |
| H1-1 | 受害者 process | 沿用 `hog.py` active 模式，新增每 tick 的 touch 延遲紀錄 |
| H1-2 | Phase 2 因子 | wired {0, max_rec} × model {1B, Qwen3-4B, 8B} × W {2, 4 GiB}；R = 64 MiB/s |
| F-1 | F3 的訊號來源 | Swift helper + `DispatchSource` memory pressure source |
| F-2 | F1、F2 是否在壓力下也跑 | F2 在 L0 與 L2 各跑一次；F1 只在 L0 |
| H3-1 | 對話資料 | WildChat；LMSYS-Chat-1M 可選 |
| H3-2 | Admission 政策 | 上述 4 種；磁碟上限 {5, 20, 50 GB} |
| X1 | 實作順序 | 依第 7 節；每完成一項都先跑 1B plumbing、commit，再給你啟動指令 |

---

## 9. 實作與設計的差異（依規則 7 明確列出）

| 項目 | 設計 | 實作 | 原因 |
|---|---|---|---|
| R2 | `--logits last` 旗標 | Phase 1 bench 的額外 mode `recompute_last`（`--extra-modes`），與其他 mode 一起在每個 rep 隨機排序 | 同一個 run 內成對比較，不受跨 run 的漂移影響；`measure.prefill(logits="last")` 只對最後位置算 lm_head |
| 1.2 raw read | 「8 MiB pread」 | 單執行緒 `preadv`，32 MiB 一次（與 MLX 0.32.1 `ParallelFileReader` 的批次大小相同）；新增 `raw_warm`、`raw_cold` 兩個 mode | 與 restore 的讀取粒度一致；MLX 的 reader 可能用多執行緒，這點列為 caveat |
| 1.1 長 N | 依 chunk 分段擬合 | `phase1_costmodel` 主擬合只用 N ≤ prefill_step；N > prefill_step 另放在 `long_segment`（夠多 N 才擬合，否則只列中位數）；`raw_read` 另做線性擬合 | 不跨 regime 外推 |
| 1.4 8-bit KV | – | `--kv-bits 8`；assertion (a) 用量化後的 bytes/token（packed + 每 64 個元素一組 fp16 scale/bias）；recompute 的量化在計時區內 | 與 mlx_lm generate 一致 |
| 2 Phase 1b | 讀取狀態含 natural | 只有 `paged_warm`、`paged_cold`；natural 留給 pressure 實驗 | 1b 在閒置機器上跑，natural 沒有意義 |
| 2 Phase 1b | 寫入計時 | 每個 (N, 配置, 寫入方式) 一列，**沒有 reps** | 寫入預算：step 1 約 4.9 GB；讀取與寫入方式無關，讀取用最後寫入的檔案 |
| 2 Phase 1b | scatter 到 paged pool | 重組成 mlx_lm 的 contiguous `KVCache`（每層一個） | harness 的模型用 contiguous cache；真實的 paged scatter 由 Phase 1c 驗證 |
| 3 Phase 1c | – | client 以 `/metrics` 前後差值確認每次命中的來源；沒看到命中的列標 `no_cache_hit_counted`，不丟棄 | fs tier 參數（`type`/`root_dir`/`max_size_gib`）取自 `fs_tier.py` 的 constructor，第一次啟動時要從 server log 確認 |
| 4 H1 | 受害者被逐出的量 | 以受害者 `phys_footprint` 的下降當 proxy（只反映 swap，不含 compression），另外列 system compressions | macOS 沒有 per-process 的 compressed bytes |
| 5 F1 | process wired | 同時記錄 system `wire_count` 與 `proc_rusage.wired_size`；以 system 為主 | Metal residency 是否算進 process wired_size 未經驗證 |
| 5 F3 | – | 事件可以比 100 Hz 輪詢早最多 0.5 s 仍算 match | 輪詢本身有延遲 |
| 6 H3 | – | 每輪的時間 = 對話 timestamp + 輪次 × 60 s（WildChat 沒有每輪時間）；cost_model 政策的 P(reuse) 依輪次線上估計（Laplace prior）；讀 `.parquet` 需要 `pyarrow`（未安裝，`uv add pyarrow` 由你決定） | 資料限制 |

## 10. 驗證狀態與啟動指令

**1B plumbing（MLX 0.32.4，2026-10-25，全部 forced：機器當時 pressure 2、swap 5.5 GiB）**：

| 項目 | 結果目錄（`results/`） | 結果 |
|---|---|---|
| Phase 1 額外 mode | `20261025_113042_plumb_p1_extra_FORCED` | assertion 全過；`recompute_last` logits 位元相同；raw_warm 約 6.5 GB/s |
| 8-bit KV | `*_plumb_p1_kv8_FORCED` | 17408 B/token（FP16 的 53%）；(b) 通過；64 步 top-1 一致率 1.0 |
| 長 N / 多 chunk | `20261025_113130_plumb_p1_long_FORCED` | prefill_step 128 時多 chunk 的 logits 位元相同；costmodel 分段、paper 圖正常 |
| mmap 探測 | `20261025_113157_plumb_diag_lsof_FORCED` | 與 0.32.1 相同：lazy 時開 fd，eval 後不持有，不是 mmap |
| Pressure | `*_plumb_mlx0324_*` | L0、1 GiB、校準、跨 run 分析正常 |
| Phase 1b | `*_plumb_p1b_FORCED` | (b) 通過；buffered 寫入後 residency 1.0、nocache 為 0.0 |
| F1 / F2 | `*_plumb_f1_FORCED`、`*_plumb_f2_FORCED` | 正常；F2 修正：配置後先 `clear_cache` 再記錄基準（`mx.random.normal` 的暫存會被算進去） |
| H1 / F3 | `*_plumb_h1_FORCED`、`*_plumb_f3_FORCED` | 正常（F3 的小 staircase 沒有觸發 pressure 轉換） |
| H3 | 合成資料（scratchpad） | 修正：transformers 5 的 `apply_chat_template` 回傳 `BatchEncoding` |

**未由我驗證**：所有需要 `sudo -n purge` 的 cold 路徑（`cold`、`raw_cold`、`paged_cold`；CLAUDE.md 規則 1）、
Phase 1c（需要 server；`kv-profiling` 的環境沒有安裝 vLLM）。

**你跑完 pressure 量測後，我會先跑這些 1B plumbing（每個 < 2 分鐘），再 merge 回 main：**
Phase 1（`--extra-modes recompute_last raw_warm --kv-bits 8`、`--long-n` 小 N 版本）、Phase 1b（小 N、
兩種配置）、F1、F2（小 size）、H1（短 phase）、F3（小 staircase）。Phase 1c 需要 server，H3 需要資料，
這兩項只做了不連線的自測。

**正式量測（8B，你啟動；merge 之後）：**

```
# 第 2 項：8B sweep × 2 wired
uv run python -m bench.phase1_recompute_vs_restore --model mlx-community/Llama-3.1-8B-Instruct-4bit --n 16 64 128 256 512 1024 2048 --reps 5 --wired-limit max_recommended --name sweep_8b_16bit
uv run python -m bench.phase1_recompute_vs_restore --model mlx-community/Llama-3.1-8B-Instruct-4bit --n 16 64 128 256 512 1024 2048 --reps 5 --wired-limit 0 --name sweep_8b_16bit
# 第 3 項：Phase 1 其餘
uv run python -m bench.phase1_recompute_vs_restore --model mlx-community/Llama-3.1-8B-Instruct-4bit --n 256 1024 2048 4096 8192 --reps 5 --extra-modes recompute_last raw_warm raw_cold --name phase1_long_8b
uv run python -m bench.phase1_recompute_vs_restore --model mlx-community/Llama-3.1-8B-Instruct-4bit --n 16 64 128 256 512 1024 2048 --reps 5 --kv-bits 8 --name sweep_8b_kv8
# 第 4 項：Phase 1b（step 1，再 step 2）
uv run python -m bench.phase1b_paged_restore --model mlx-community/Llama-3.1-8B-Instruct-4bit --n 256 1024 2048 --reps 5 --max-write-gb 6
uv run python -m bench.phase1b_paged_restore --model mlx-community/Llama-3.1-8B-Instruct-4bit --layouts per_chunk --blocks-per-chunk 1 --write-modes buffered --threads 1 4 --orders seq shuffled
# 第 5 項：F1、F2（F2 在 L0 與 L2 各一次）
uv run python -m bench.phase3_mlx_memory --experiment f1 --model mlx-community/Llama-3.1-8B-Instruct-4bit
uv run python -m bench.phase3_mlx_memory --experiment f2
uv run python -m bench.phase3_mlx_memory --experiment f2 --hog-gib <L2>
# 第 6 項：H1（wired × model × W，共 12 個 run；示範一個）
uv run python -m bench.phase2_h1_victim --model mlx-community/Llama-3.1-8B-Instruct-4bit --wired-limit max_recommended --victim-gib 4
# 第 7 項：F3
uv run python -m bench.phase3_f3_pressure_events --staircase 0.5 5 12
# 第 8 項：Phase 1c（先依 bench/phase1c_vllm_ttft.py 的說明啟動 vllm serve）
uv run python -m bench.phase1c_vllm_ttft --offload on --gpu-flush-tokens <G> --host-flush-tokens <H> --server-cmd "<vllm serve ...>"
# 第 9 項：H3（先下載 WildChat 的 .jsonl 或 .parquet）
uv run python -m analysis.h3_reuse <data files> --costmodel results/<8B sweep>/costmodel.json
```

---

## 11. 對齊主流論文的三項補強（2026-10-26，使用者要求，預設值如下）

依期中報告的文獻對照（vLLM、FlexGen、CachedAttention、CacheGen、InfiniGen、Mooncake、CacheBlend、
HCache、IMPRESS、LMCache、Cake），主流 offloading 論文幾乎一定報告「負載下的 TTFT / throughput」與
「部分命中」，並以多次執行報告變異；本研究原本只有單一請求、完全命中、每條件一個 run。

### 11.1 部分命中（Phase 1，`--partial-fracs`）

- 新 mode `partial{P}_{warm|cold}`：restore 前 k = round(P × N / 16) × 16 個 token 的 KV（另存一個 k-token
  檔），再 prefill 剩下的 N − k 個 token，接著 decode1 / decode2（同一組 tok1 / tok2）。計時端點同
  `harness.measure`；`kv_ready_ms` = restore + 剩餘 prefill，另記 `partial_prefill_ms`。
- 參考值：reference pass 以相同方式（先 prefill k、再 prefill N − k，同一個 cache）產生 partial reference
  logits；assertion (b) 對 partial reference 位元比對，並記錄與完全 reference 的最大 logit 差與 argmax 是否相同
  （分段 prefill 的浮點數結果不保證與單次 prefill 位元相同）。
- 預設 P ∈ {0.25, 0.5, 0.75}、狀態 cold（SSD 是 offload 的實際來源；warm 可用 `--partial-states warm cold`）。
  與 recompute（P = 0）和 cold restore（P = 1）一起構成「命中比例 → 延遲」曲線。

### 11.2 負載下的端到端量測（Phase 1c，`bench/phase1c_load.py`）

- 以多輪對話 trace 重放到 `vllm serve`：**session** 依 Poisson 到達（速率 λ sessions/s），session 內各輪依序送出，
  上一輪回應完成後等 think time（指數分布，平均 `--think-s`，預設 5 s）再送下一輪；每輪送出到該輪為止的完整
  對話（trace 中的 user 與 assistant 文字），`max_tokens` = `--max-tokens`（預設 64）。這是 open-loop 的
  session 到達、closed-loop 的輪次，讓 prefix 自然重用。
- 每個請求記錄：送出時間、TTFT、TPOT（第一個 token 之後每 token 平均間隔）、E2E、prompt / completion token 數
  （取自 usage）、是否錯誤。每個 λ 持續 `--duration-s`（預設 180 s），之後等所有在途請求完成。
- 每個 λ 的前後 scrape `/metrics`（prefix cache、kv_offload、preemption 計數），差值記入摘要。
- 摘要：每個 λ 的 TTFT / TPOT p50、p90、p99，完成請求數 / s、output tokens / s，以及 goodput（TTFT ≤
  `--slo-ttft-ms` 且 TPOT ≤ `--slo-tpot-ms` 的請求比例）。比較 offload 開與關兩個 server（各一個 run）。
- 資料：WildChat 的 `.jsonl`（或 `.parquet`，需要 pyarrow）；沒有資料時 `--synthetic` 產生多輪隨機文字對話，
  只用於 plumbing。
- 不 import MLX；HTTP 用 httpx（已在環境中），I/O 執行緒不碰 MLX。

### 11.3 重複量測與變異

- 每個 run 的 `meta.json` 新增 `boot_time`（`kern.boottime`），同一次開機的 run 屬於同一個 session。
- 正式結論的每個條件至少 2 個 session；`analysis/pressure.py` 新增跨 run 彙總：同條件各 run 的中位數取平均，
  並列出 run 數、最小 / 最大值與 session 數；只有 1 個 run 的條件標示「單一 run」。
- 報告中跨 run 比較以這個彙總為準；同一 run 內的比值（recompute ÷ restore）仍是主要指標。

### 11.4 載入與計算重疊

不另做實驗：本研究的 restore 是同步、整檔載入，代表沒有 pipelining 時的上限成本；Phase 1c 量到的是
vllm-metal 實際的 offload 路徑。在報告限制一節說明。

### 11.5 Server 環境（2026-10-26）

Phase 1c 的 `vllm serve` 使用 `../vllm-metal/.venv-vllm-metal`：由 `../vllm-metal`（`dafa052`，與 harness 的
editable 依賴同一份原始碼）執行 `./install.sh` 建立，含 vLLM v0.32.0 的預編譯 wheel、editable 的 vllm-metal
與 native 元件。使用者自己的 fork（`~/Developer/vllm-metal`，`608bbdb`）不再使用、也未修改。
啟動前 `source ../vllm-metal/.venv-vllm-metal/bin/activate`；`bench/phase1c_*` 的 client 仍以 `uv run`
在 kv-profiling 的環境執行。

8B 的 Phase 1 run 一律加 `--swapin-rule record`（使用者決定，2026-10-26）。

### 11.6 S7 的 server 設定（2026-10-29，冒煙測試後定案）

依 `../vllm-metal/docs/kv_offloading.md`。offload 開、關兩個 server 除了 offload 參數外完全相同：

| 參數 | 值 | 理由 |
|---|---|---|
| `--max-model-len` | 4096 | client 只取最後一輪 ≤ 12000 字元的對話（約 3000 token）+ 64 個輸出 token |
| `--num-gpu-blocks-override` | 512（8192 token，約 1 GiB KV） | 讓 GPU 的 prefix cache 只容得下少數對話，被擠掉的 prefix 才會走 offload；不設時 GPU cache 會大到 offload 幾乎用不到 |
| `--kv-offloading-size` | 1（GiB host pool） | 小於 GPU 以外的可用記憶體，讓部分 block 只留在磁碟 tier |
| fs tier | `root_dir` = `~/kvprof_store`，`max_size_gib` = 20 | 每次 offload-on 的 server 啟動前先刪除（block 檔以內容 hash 命名，會跨重啟重用） |
| `ulimit -n` | 10240 | 預設 2048 時 server 會警告，磁碟 tier 在負載下會開很多 block 檔 |

冒煙測試（offload 開、1B 以外的正式 8B、2 個請求）：server 79 s 就緒；host pool 1.07 GB；磁碟 tier 為 buffered I/O
（macOS 沒有 O_DIRECT）；第一個約 2000 token 的請求 12.2 s 並寫出 134 MB 到 host pool，相同的第二個請求
0.93 s（GPU prefix 命中）。client 的 `/metrics` 解析保留 `transfer_type`（GPU_to_CPU = 寫出、CPU_to_GPU = 讀回）。

client：速率 0.05 / 0.1 / 0.2 sessions/s，各 180 s；`--max-turns 4`、`--think-s 5`、`--max-tokens 64`。

### 11.7 S7 結果（2026-10-29）

`results/20261029_172941_phase1c_load_offloadon` 與 `results/20261029_175749_phase1c_load_offloadoff`：兩組送出完全相同
的 117 個請求（同一亂數種子：相同對話、相同到達與 think 時間；prompt token 數逐一相同），0 錯誤。兩次是不同的開機
（offload 開：client 開始時 swap 0.54 GiB；offload 關：重開機後，swap 0）。

| sessions/s | 請求 | TTFT p50 開 / 關 | TTFT p99 開 / 關 | GPU prefix 命中 開 / 關 | 寫出 | 讀回 |
|---|---|---|---|---|---|---|
| 0.05 | 18 | 3.73 / 3.57 s | 12.1 / 17.5 s | 47.4% / 47.4% | 796 MiB | 0 |
| 0.1 | 25 | 3.92 / 4.04 s | 21.9 / 24.3 s | 43.5% / 43.5% | 962 MiB | 0 |
| 0.2 | 74 | 6.48 / 7.12 s | 27.9 / 28.7 s | 38.7% / 41.3% | 2402 MiB | 240 MiB（外部命中 1088 token） |

逐請求配對：offload 開 / 關的 TTFT 中位數比值，每個 session 第一輪（不可能命中 offload）為 1.16–1.25。0.05 與 0.1
兩個速率 offload 沒有讀回任何東西、GPU 命中率完全相同，卻仍有 9–18% 的差異：這是開機之間的差異（與 pressure
實驗的約 15–20% 一致）；offload 的寫出時間總計 0.45–1.62 s（每請求約 25 ms），不足以解釋。

結論：在這個設定與負載下，offload 的效果小於開機間的雜訊，**無法量出好處**；可確定的是寫出遠多於讀回
（共寫出約 4.1 GiB、讀回 240 MiB，磁碟上 3.9 GB）。要量出效果需要同一次開機內交替、或 ABBA 重複
（開／關／關／開，各一次開機），並提高到 offload 實際會被讀回的負載（≥ 0.2 sessions/s，或更小的 GPU cache）。

### 11.8 開機間 GPU 速度差異的診斷（2026-10-29）

現有數據：N = 2048 的 prefill（每 token 7.9–8.2 vs 9.2–9.5 ms，+16%）與 decode（74–81 vs 88–97 ms，+18%）
一起變慢，restore 的讀檔（kv_eval）不變，所以是 GPU 整體變慢，不是某個 kernel。S6 run（開機後 4.5 min 開始）
在開機後約 9 min 突然由慢轉快（decode 92 → 78 ms），同時 CPU 使用率低（2–18%）、thermal nominal：不是
CPU 負載或溫度。假設：背景程式佔用 GPU（媒體分析、Spotlight、或我們自己的 Claude app 在渲染輸出）。

工具：`harness/gpu_sampler.py`（ioreg 的 AGXDeviceUserClient `accumulatedGPUTime`，每個 process 的 GPU 時間，不需 sudo）
與 `bench/diag_gpu_speed.py`（開機後每 10 s 一組探測：prefill、decode、matmul、只讀頻寬，持續 20 min）。plumbing
時其他程式就佔了 32–37% 的 GPU 時間（iconservicesagent、Claude app、runningboardd）。GPU 時脈要用
`sudo powermetrics`，由使用者自行在另一個分頁執行（規則 1）。

第一次診斷（`results/20261029_184823_diag_gpu_speed`，開機後 1.5–21 min，Claude app 關閉，powermetrics 同步記錄）：
整段都是「快」的狀態（decode 中位數 76.5 ms，同 pressure 實驗中快的那群），沒有切換；探測期間 GPU 在
1277 MHz（M1 最高檔）、active 約 97%。per-process `accumulatedGPUTime` 中 TextInputSwitcher 佔 48%，但 powermetrics
的 GPU active residency 中位數只有 16%、該程式 CPU 為 0%：這個計數包含掛著等待的 command buffer，**不能當成實際
佔用**，只能看誰有提交 GPU 工作。假設：慢的開機中 GPU 被限制在較低一檔（1278 → 1128 / 1081 MHz 約差 13–18%）。
下一步：在更多次開機重複「powermetrics + diag」，直到抓到慢的狀態，比較兩者的 GPU active frequency。
`analysis/diag_gpu.py` 把 powermetrics 的時脈對齊到每次探測。

### 11.9 H1、F2、F3、F4、8-bit Phase 1 結果（2026-10-29 晚至 10-30）

每個 8B run 前都重開機（preflight 全部 PASS，formal）。

**H1（受害者 4 GiB，64 MiB/s）**：兩次 session 的 wiring 差異方向相反，只能下「LLM 會把受害者推進壓縮器」的結論，
不能下「哪種 wiring 比較糟」的結論。

| run | wiring | 推論時被壓縮 | p50 比值 | p99 比值 | swapout（推論） | 裝置寫入（推論） | 判定 |
|---|---|---|---|---|---|---|---|
| 10/30 00:03 | max_rec | 未記錄 | 17.7× | 14.2× | 0 | 208 MiB | None（無 compressed 欄位） |
| 10/30 00:11 | 0 | 未記錄 | 5.7× | 1.3× | 0 | 362 MiB | None |
| 10/30 09:43 | max_rec | 2.55 GiB（64%） | 8.2× | 0.77× | 0 | 39 MiB | False（idle p99 偏高：24 µs） |
| 10/30 09:47 | 0 | 3.59 GiB（90%） | 19.4× | 16.2× | 566 MiB | 1,761 MiB | True |

- LLM 自己不受影響：prefill 16.1 s、decode 81–83 ms（N = 2048）。
- 每個 tick 只 touch 約 410 頁，每 tick 的 p99 是第 5 大值，idle 時容易被背景活動拉高；p50 穩定得多。
- 09:47 的 wired 0 在 75 s 內寫了 1.76 GB 到 SSD，這是目前「壓力會變成 SSD 寫入」最直接的數據。

**F2**：MLX 釋放的記憶體立即回到 macOS（`clear_cache` 後 17–49 ms；`cache_limit 0` 時 `del` 當下）。4 GiB 那一步卡住，未查。

**F3**：兩次 run 共 4 次 pressure 轉換，訂閱者 0 個事件；第二次同時有 0 MiB 與 2048 MiB 的訂閱者，兩者都是 0。
「kernel 只通知大 footprint 的 process」不成立。helper 本身是否能收到事件尚未驗證（需要 `sudo memory_pressure -S -l warn` 模擬）。
對設計的影響：M(t) 用輪詢 `kern.memorystatus_vm_pressure_level`（100 Hz 輪詢抓到全部轉換）。

**F4（8B，N = 2048，WildChat 文字）**：離線 16 KiB 頁面壓縮：FP16 KV 的 LZ4 省 0.1%（98% 頁面不可壓），LZFSE 6.0%、
ZLIB 7.3%；8-bit KV 相同（0.5 / 5.5 / 7.1%）。現場：持有 2 GiB FP16 KV 的 process 在壓力下**整整 2.25 GiB 都被
放進壓縮器**（resident 只剩 0.01 GiB），swapout 只有 29 MiB。系統層級的壓縮比被其他 process 混入，無法單獨歸給 KV；
三個 payload 依序執行，swap 隨 session 累積（29 → 589 → 785 MiB），順序效應未排除。

**8-bit KV Phase 1**（75/75 valid）：檔案 53%（143 vs 268 MB），cold e2e 173 vs 222 ms，64 步 top-1 全部一致（隨機 token）；
`recompute_last` 比全位置 logits 快約 7%（15.09 vs 16.16 s）。
