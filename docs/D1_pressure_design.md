# 受控 memory pressure 實驗設計（草案，待確認）

狀態：**已實作**（2026-10-25；第 9 節全部採用預設建議）。實作與草案不同之處見第 12 節。
程式：`harness/hog.py`、`bench/pressure_recompute_vs_restore.py`、`analysis/pressure.py`、
`tests/test_pressure.py`。

---

## 1. 目的

回答 H2 的後半：**memory pressure 如何改變 recompute 與 restore 的相對成本**，並提供 D3–D5
policy 需要的輸入：在各壓力程度下，(a) 兩條路徑各自的 first-token 延遲，(b) 我們的 process
本身對系統造成多少額外 compression / swap。

目前的閒置量測（Phase 1）把 pressure ≠ 1 或計時區有 swap-in 的列判為 invalid，這對 baseline
是正確的，但也代表它在設計上**無法**回答這個問題。本實驗把 pressure 從「排除條件」改成「受控自變數」。

## 2. 已確認的事實（影響設計）

- **Wired limit 不同**：vllm-metal 在 worker 啟動時呼叫 `mx.set_wired_limit(max_recommended_working_set_size)`
  （`vllm_metal/utils.py:154`，本機約 11.8 GiB）；mlx_lm 的 `generate` 也會暫時設定。
  **我們的 harness 從未設定**（預設 0），所以目前的量測中 model weights 是可被壓縮 / swap 的。
  在閒置機器上沒差別，在壓力下差別可能很大，因此 wired limit 必須是一個因子（見 §3 D）。
- `kern.memorystatus_vm_pressure_level` 只有 1 / 2 / 4 三級，而且有遲滯，不適合當作「設定值」，
  只能當作觀測結果。
- MLX 0.32.1 有 `set_wired_limit`、`set_memory_limit`、`set_cache_limit`（已 introspect）。
- 本機 HF cache 已有：Llama-3.2-1B、Llama-3.1-8B、Qwen2.5-7B、Qwen3-4B（4-bit）。

## 3. 自變數

| 代號 | 因子 | 水準 | 說明 |
|---|---|---|---|
| A | 壓力負載 `hog_gib`（主要自變數） | L0 = 0；L1、L2、L3 由校準決定 | 另一個 process 常駐的匿名記憶體大小。pressure level 是**結果**，不是設定值 |
| B | 負載行為 | `idle`（預設）/ `active` | idle：寫一次後不再碰，模擬背景 app，會被壓縮或 swap；active：以固定速率重寫，模擬正在使用記憶體的 app |
| C | 內容可壓縮性 | 預設不可壓縮（random） | 若填 0 或重複內容，compressor 幾乎零成本吸收，壓力不會出現 |
| D | Wired limit | `0`（目前 harness）/ `max_recommended`（與 vllm-metal 相同） | 決定壓力落在 weights 上還是落在其他記憶體與 page cache 上 |
| E | N | 256、1024、2048 | 比 Phase 1 少，換取更多壓力條件 |

**壓力水準由校準決定**（不是寫死的 GiB 數），定義為：

- L1：pressure 仍為 1，但 compressor 明顯成長（已有 compression，尚無 swap）
- L2：pressure 持續為 2（warn），有 swapout
- L3（可選，預設不跑）：接近 critical (4)。可能觸發 jetsam 終止其他 app

## 4. Mode（每列）

| mode | 準備（不計時） | 與 Phase 1 的差別 |
|---|---|---|
| `recompute` | 無 | 相同 |
| `warm` | 讀一次 KV 檔 | 壓力下無法保證 `resident_before == 1.0`，改為**記錄 residency 當 covariate**，不當 prep_ok 條件 |
| `cold` | global purge，`resident_before == 0` | 相同（保留 prep_ok） |
| `restore_natural`（新增，待確認） | 不 purge、不預讀；KV 寫入後經過固定 hold 時間才 restore | 最接近真實引擎：residency 就是系統留下的狀態 |
| ~~`recompute_postpurge`~~ | – | 建議在本實驗中移除：r3 已顯示 purge 對 recompute 的影響約 1.00 |

順序沿用 b904a7d 的每 rep 隨機排列。

## 5. 依變數與每列 covariate

- 計時：沿用 `harness.measure`（`e2e_first_token_ms`、`kv_ready_ms`、`decode1/2_ms` 等），計時邊界不變。
- System（計時區邊界差值）：swapins、swapouts、pageins、decompressions，另**新增 compressions**；
  pressure 的開始 / 結束 / 取樣最大值。
- Process（自己）：每階段的 major faults、`pid_pageins`、`phys_footprint` 前後值。用來區分
  「是我們自己被 page out」和「是其他 process 在 swap」。
- 負載 process：自己的 `hog.csv`（時間戳、目標大小、已寫入大小、footprint），與 sampler 對齊。
- 所有 restore mode 都記錄 `resident_before` / `resident_after`。

## 6. 有效性（pressure run 專用規則）

新增 `run_kind = pressure`（與現有 `run_class` formal / forced 並存）。在這類 run 中：

| 結果 | 條件 |
|---|---|
| **不再判為 invalid** | 計時區有 swap-in、pressure ≠ 1（改為記錄的 covariate） |
| invalid | 電池供電；負載 process 不在或未達目標（footprint < 目標的 95%）；cold 的 purge / residency 失敗 |
| unknown | 沿用現有的涵蓋不足規則；另外：該壓力水準未達穩態（見下）的列 |

**穩態判定**：每個壓力水準開始計時前，等到 pressure level 連續 5 s 不變，且 swapout 速率
低於門檻（暫定 < 1 MiB/s），最多等 60 s；等待時間與是否達成都寫入 meta。

閒置 baseline（Phase 1）的規則**不變**。

## 7. 負載 process（`harness/hog.py`，新）

- 獨立 process，**不 import MLX**（規則 4）。
- `mmap` 匿名記憶體，每個 16 KiB page 寫入隨機內容。先產生一塊 64 MiB 的隨機資料再重複複製；
  假設 macOS compressor 逐頁壓縮、不做跨頁 dedup，這個假設會在校準時用 compressor 的壓縮比驗證。
- 參數：`--gib`、`--mode idle|active`、`--touch-mib-s`、`--ramp-gib-s`。
- **安全限制**（任一觸發就釋放記憶體並結束，原因寫入 CSV）：
  - pressure = 4 持續 > 2 s（除非 `--allow-critical`）
  - swap used > `--max-swap-gb`
  - 自 run 開始的 swapout bytes > `--max-swapout-gb`（**SSD 保護**：swap 寫入也是 SSD 寫入，
    精神同規則 3；預設待定，建議 10 GB）
  - 改用電池、parent process 結束、SIGTERM

## 8. 執行流程與時間

**Step 0 — 校準**（每個 wired 設定一次，你啟動）：載入 model 後不計時，`hog_gib` 從 0 以
0.5 GiB 為一階往上加，每階停 5 s，記錄 pressure、compressor、swap，找出 L1 / L2 對應的 GiB。
約 100 s。

**Step 1 — 量測**：一個壓力水準一次 invocation。

1. 在 L0 時做 reference pass（寫 KV 檔一次，assertion (a)）。
2. 啟動負載 → 等穩態 → warmup → reps × mode（隨機順序）。
3. 結束時釋放負載；記錄起始與結束時的 swap used。

**順序與遲滯**：swap 檔在壓力解除後不會縮小，前一個水準會影響下一個。建議水準由低到高依序執行，
每個 run 記錄起始 swap；如果需要嚴格獨立，就每個水準之間重開機（成本高，見 §9）。

**時間估計**（8B，5 reps，N = 256 / 1024 / 2048）：每 rep 的 recompute 約 26 s，加上 restore
與穩態等待，每個 (水準, wired) 約 4 分鐘；3 個水準 × 2 個 wired 設定約 25 分鐘。全部由你啟動（規則 2）。

**模型**：plumbing 用 1B；開發用 Qwen3-4B（已在 cache，但不在 CLAUDE.md 列表中，見 §9）；
最終結果只用 8B。小於 7B 的結果只用於 debug。

## 9. 需要你決定的項目

| # | 問題 | 我的預設建議 |
|---|---|---|
| 1 | 是否包含接近 critical 的 L3 | 不包含（jetsam 可能終止你的其他 app） |
| 2 | 負載行為 | 先只做 `idle`；`active` 之後再加 |
| 3 | Wired limit 因子 | 兩種都做：`max_recommended` 對應 vllm-metal，`0` 對應現有 baseline |
| 4 | 新增 `restore_natural` mode | 加（最貼近真實引擎）；hold 時間暫定 30 s |
| 5 | 在本實驗中移除 `recompute_postpurge` | 移除 |
| 6 | Swap 寫入預算 `--max-swapout-gb` | 10 GB / run |
| 7 | 水準之間是否重開機 | 不重開機，由低到高依序執行並記錄起始 swap |
| 8 | 開發用模型 | 1B 做 plumbing；Qwen3-4B 或另下載 Llama-3.2-3B（CLAUDE.md 列的是 3B） |
| 9 | 閒置 baseline 的 wired limit | 8B sweep 也應記錄並固定 wired limit；建議 sweep 跑兩種，或至少改成與 vllm-metal 相同 |

## 10. 實作範圍（確認後）

1. `harness/hog.py` + 安全限制 + `hog.csv`；`harness/vmstat.py` 新增 compressions 計數。
2. `harness/validity.py`：`run_kind = pressure` 的規則與穩態判定。
3. `bench/pressure_recompute_vs_restore.py`：校準模式與量測模式；`--wired-limit`。
4. `harness/measure.py`：新增 `restore_natural`；計時邊界不變。
5. Self-tests：hog 安全限制（不實際配置大量記憶體）、pressure validity 規則。
6. `analysis/`：依 (水準, wired, N) 分組的延遲、recompute / restore 比值、e2e 對 swapins 的散佈圖，
   以及 self / other 的歸屬。
7. 更新 `docs/D1_methodology.md`。

## 11. 預期（事先寫下，用來檢驗）

- recompute 的計時視窗較長，暴露在背景 swap 的時間也較長；wired = 0 時，weights 本身被壓縮，
  recompute 受影響最大。
- 壓力提高時，warm 的 residency 下降，warm 會逐漸接近 cold。
- restore 會在很短時間內配置 N × 128 KiB（N = 2048 時約 256 MiB），可能引發短暫的 compression。
- 若 wired = `max_recommended`，壓力主要落在 page cache 與其他 app，restore（cold）受影響可能大於 recompute。

## 12. 實作與草案的差異（2026-10-25，依規則 7 明確列出）

1. **迴圈順序**：rep 在最外層，每個 rep 內所有 (N, mode) 單位一起隨機排列（Phase 1 是 N 在外層）。
   目的是讓 `restore_natural` 的 hold 可以共用，並讓各 N 在同一段時間內交錯量測。
2. **`restore_natural` 的定義**：草案寫「KV 寫入後經過固定 hold 時間」。實作為每個 rep 一個
   block：先讀一次每個 N 的 natural 檔（讓它進 page cache），sleep `--natural-hold-s`（30 s）一次，
   再依隨機的 N 順序逐一 restore；block 內沒有 purge。每列記錄 `age_s`（讀取到 restore 的實際秒數）
   與 `resident_before`。原因：cold 列的 global purge 會清掉所有 page cache，若 natural 與 cold 交錯，
   natural 永遠等於 cold。natural 使用另一份以 F_NOCACHE 複製的檔案（計入寫入預算），
   因此 warm / cold 列不會改變它的 residency。
3. **Assertion (c)**（cold > warm）在 pressure run 中不檢查：壓力下 warm 可能合理地失去 page cache。
4. **Preflight**：swap 只在校準與 `--hog-gib 0` 的 run 中是阻擋條件；之後的水準會繼承前一個水準
   留下的 swap（決定 #7），改為 INFO，並記錄在 `meta.start_state`。
5. **校準的壓縮比是全系統的**（`uncompressed_in_compressor_pages / compressor_pages`），
   無法單獨驗證負載本身不可壓縮。負載的 `footprint` 另有記錄。
6. **Phase 1 bench 新增 `--wired-limit`**，預設 `max_recommended`（決定 #9）；r3 與更早的 run 等於 `0`。

## 13. Plumbing 檢查中發現的問題（待決定）

1B、`--natural-hold-s 2` 的 plumbing run（`results/20261025_002225_plumb_P0_*`，exploratory）中，
`restore_natural` 在 N = 16 的 decode1 為 27–41 ms，warm 為 16–17 ms；N = 64 則沒有差異。
N = 16 剛好是 block 中 sleep 之後的第一列，這與 1B 診斷中 `warm_idle` 觀察到的閒置懲罰一致
（GPU 閒置後的首次使用）。也就是說，**natural 的結果目前混合了「page cache 老化」與「閒置懲罰」**。

**已決定並實作 (a)**（2026-10-25）：`measure.gpu_wake` 在 hold 之後、第一列 natural 之前，
對拋棄式 cache 做 16-token prefill + 1 decode（不碰任何 KV 檔）。它同時會把 hold 期間被系統
逐出的 weights 讀回，因此 natural 列量的是**KV 檔老化**；weights 被逐出的程度改由每列的
`wake_ms` 與 `wake_pid_pageins` 記錄。原本列出的選項：
- (a) hold 之後、第一列 natural 之前，執行一次不計時、不碰 KV 檔的小型 GPU 運算（例如對拋棄式
  cache 做 1-token prefill），把閒置懲罰移出計時區；
- (b) 不修改，但新增 matched 的 `warm_idle` 對照列（warm 讀取後 sleep 同樣時間），在分析時相減；
- (c) 只用 block 中第二列以後的 natural 列。

## 14. 校準不再以 swap 為阻擋條件（2026-10-25，經確認的方法變更）

**觀察**（`results/20261025_132532_pressure_L0_wiredmax_recommended`，formal，60/60 valid）：
重開機後 swap 為 0；載入 8B（wired = max_recommended）後 2.5 s 內 pressure 到 2、compressor 由
2.7 GiB 增至 5.0 GiB，reference pass 與 settle 期間其他 process 被 swap out 約 810 MiB（計時開始後
沒有新的 swapout）。因此每個 8B run 結束後 swap 約 750 MiB，超過 preflight 的 500 MiB 門檻。

**變更**：`bench/pressure_recompute_vs_restore.py` 的校準不再以 swap 為阻擋條件，只記錄
`meta.pre_load_state`（載入 model 前）與 `meta.start_state`（載入後）。只有 `--hog-gib 0`（L0）仍要求
swap < 500 MiB。理由：校準不量延遲，只決定 L1 / L2 的負載大小，而 L1 / L2 本來就繼承先前 run 的 swap
（決定 #7），在同樣的狀態下校準較一致。

**執行順序**（兩段，各從重開機開始，兩次校準都緊接在一個 8B L0 run 之後）：

1. 重開機 → L0（wired 0）→ 校準（max_recommended）→ L1（max_recommended）→ L2（max_recommended）
2. 重開機 → L0（max_recommended，第二次，作為重開機後的重現性檢查）→ 校準（wired 0）→ L1（wired 0）→ L2（wired 0）

剩下的不對稱：兩次校準之前的 L0 使用的 wired 設定不同，`pre_load_state` 會記錄實際的 swap 與 compressor。

**留待第 2 項（閒置 sweep）決定**：同一個 L0 run 中 15 列 recompute 有 11 列在計時區內有 swap-in
（其他 process 讀回頁面，單列最多 976 pages）。閒置規則下這些列都會是 invalid。

### 14.1 實際執行紀錄與順序調整（2026-10-26）

- 第一段完成：`20261025_134128_pressure_L0_wired0`（60/60 valid；結束時 swap 2.9 GiB，遠高於
  max_recommended L0 的 0.75 GiB）、`20261025_134936_pressure_calibration`（max_recommended，
  建議 L1 = 3.5 GiB、L2 = 4.5 GiB）。
- `20261025_135400_pressure_L1_wiredmax_recommended` **中斷**：開始 110 s 後停止（rep 1 的 7 列），
  沒有 summary / runs_validated；負載 process 以 SIGTERM 正常釋放（reason = stopped），不是安全限制觸發。
  不納入分析。L2（max_recommended）沒有執行。
- 因為 wired 0 的 L0 留下的 swap 比 max_recommended 多約 4 倍，**每段都改成以 L0（wired 0）開頭**，
  讓每次校準的起點都是「剛跑完一個 wired 0 的 L0」：
  1. 第二段（進行中）：L0（wired 0，第二次，作為重現性檢查）→ 校準（wired 0）→ L1（wired 0）→ L2（wired 0）
  2. 第三段（重開機）：L0（wired 0，第三次）→ 校準（max_recommended，重做）→ L1（max_recommended）→
     L2（max_recommended）
  L0（max_recommended）已有 `20261025_132532`；它的重現性檢查改在第 2 項 sweep 中進行。

### 14.2 第二段實際紀錄（2026-10-26）

順序與原計畫不同（手動輸入的數值與佔位符造成），以實際執行為準：
1. `20261026_221755_pressure_L0_wired0`：60/60 valid；與 10/25 的 L0（wired 0）相比 recompute 快 13–16%，
   與 max_recommended 的 L0 只差 3–5%（跨開機的變異大於 wired 設定的差異）。
2. `20261026_223207_pressure_calibration`：誤用 **max_recommended**（計畫為 wired 0），因此本段改為
   max_recommended 段；建議 L1 = 3.0、L2 = 3.5 GiB（起始 swap 230 MiB，10/25 為 2.9 GiB）。
3. `20261026_223344_pressure_L2_wiredmax_recommended`：負載 **4.5 GiB**（10/25 校準的 L2 值，超出本次校準
   範圍），60/60 valid，計時期間 pressure 皆為 2。分析時標為 **L2+**，依實際負載大小分組，不與本段 L2 混用。
4. 本段 L1（3.0 GiB）與 L2（3.5 GiB）在 L2+ 之後執行，會繼承它留下的 swap（記錄於 start_state）。
   自 `d20e58b` 起以 `--hog-from-calibration` 取值，不再手動輸入。

### 14.3 第三到第五段與 S6 的實際紀錄（2026-10-28／29）

| 段 | 開機 | run | 結果 |
|---|---|---|---|
| 3（wired 0） | 10/28 23:09 | L0、校準（3.0 / 3.5）、L1 3.0、L2 3.5 | L0、L1 60/60；L2 57 valid，最後幾列 pressure 達 critical，負載安全限制觸發（`critical`）而停止 |
| 3 之後 | 同上 | 校準（max_recommended，`20261028_234446`） | 未重開機即執行，起始 swap 2.7 GiB、wired 6.4 GiB；建議 L1 = None、L2 = 5.5，**不使用** |
| 4（max_recommended） | 10/28 23:5x | L0、校準（2.5 / 3.0）、L1 2.5、L2 3.0 | 全部 60/60 |
| 5（wired 0） | 10/29 15:5x | 校準（重開機後立即，前面沒有 L0：0.5 / 1.0）、L1 0.5、L2 1.0 | L1：系統 swapout 超過 10 GB，負載的 SSD 保護觸發（`swapout`），46 valid；L2：重開機時尚未跑完（51 列、無 summary），**排除** |
| S6 | 10/29 16:0x | `20261029_160924_phase1_partial_8b`（部分命中，swapin-rule record） | 105/105 valid，assertion 全過 |

觀察（寫入期中報告）：
- 校準的 L1（pressure 1）在量測時多半變成 pressure 2：量測時 bench 本身多佔記憶體（reference KV、KV 檔的 page cache）。只有第五段（重開機後立即校準）的 L1、L2 真正在 pressure 1。
- 校準結果高度依賴起始狀態：同為 wired 0，L0 之後校準得 3.0 / 3.5 GiB，重開機後立即校準得 0.5 / 1.0 GiB。
- N = 2048 的 recompute 依開機分成兩群：16.2–16.8 s（10/25、10/26、10/29 下午）與 19.4–19.7 s（10/25 wired 0、10/28 兩次開機），與 wired 設定和壓力水準無關；同一次開機內不同水準的差異 < 2%。restore 相對穩定（cold 213–237 ms）。原因未知（thermal 皆為 nominal）。
- 第五段 L1（wired 0、0.5 GiB）計時期間 swapout 9.3 GiB、swapin 3.3 GiB，但延遲與同期 run 相同：代價落在 SSD 寫入，而非延遲。
