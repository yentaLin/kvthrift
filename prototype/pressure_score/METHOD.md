# 目前的方法：Watermark + KVThrift

**放多少、什麼時候放**由 watermark 決定（依 MiB 缺口分批釋放，②③）；**放哪一塊、存到 SSD 還是丟掉**由 KVThrift 的 block 評分決定（④）。執行參數：`--policy watermark --victim-order value --admission value`。只用 watermark、LRU、一律存 SSD 的版本（`--policy watermark`）稱為 **Watermark only**，是消融對照。

版本：branch `exp1-pressure-score`（2026-11-30）。這份取代 main（`67c770e`）上「score + 預算控制器 + 價值排序」的流程說明。那套程式（`ThriftPolicy` 的 maintain、`FeedbackController`、`pressure_score()`、回訪機率與價值模型）**仍在 repo 裡，但不屬於目前的方法**：1a 顯示手訂的 score 提前預警只有 2/28（avail 9/28、系統壓力等級 0/28），11-24 的 agent 先導也顯示回饋控制器在腳本壓力下無法判斷「放了有沒有用」。

證據與每一輪的設計、事先寫好的判定都在 `real.md`；下面每個參數都標了**目前值**與**狀態**（量測／設定／暫定）。

---

## 總覽：每一次檢查做什麼

controller 只在**安全點**檢查（引擎沒有在跑請求、MLX 的 buffer cache 剛清掉）：
- 每一輪請求**開始前**；
- 所有對話都在思考時，每 `check_s`（1 秒）一次的**閒置檢查**。

```
① 讀 sampler 最後一列 → avail
② 算這一輪需要的空間 N 與離水位的距離 M
③ M ≤ 0 → 要放 ceil(−M / Q) 批；M > 0 → 不動
④ 依 KVThrift 評分挑 block：值得留的寫到 SSD，不值得的直接丟掉（不含這一輪要用的對話）
⑤ 這一輪照常執行；回來的對話由引擎自動從 SSD 讀回
```

一輪結束後一律清 MLX 的 buffer cache（所有策略都一樣，`--clear-cache`），讓量到的 avail 不含 MLX 留著的舊 buffer（real.md 7.7）。

---

## ⓪ 資料單位：column 與 cell（沿用 mzCache）

- **column**：一段對話裡連續最多 **256 個 token**（`TOKENS_PER_CHUNK`），跨所有層。
- **cell**：（某一層，某個 column）。

Llama-3.1-8B（8 個 KV head、head_dim 128、32 層）、FP16：一個 cell = 1 MiB，一個 column = 32 MiB，每個 token 128 KiB。

目前的方法只用兩種狀態：

```
RAW ──store──> STORED（SSD 上的 FP16；已經有備份的就不再寫）
STORED ──讀回──> RAW（對話回來時）
```

不做 8-bit 壓縮（引擎 compression 為 none），也不丟掉（admission always，所以不會重算）。

---

## ① 壓力訊號：avail（`sampler.py`、`run_control.SamplerTail`）

```
avail = (free_count + inactive_count) × 頁大小
```

- sampler 是**獨立的程序**，每 0.25 秒讀一次 `host_statistics64`，是唯一呼叫它的程式（第二個呼叫者會讀到舊值）；controller 只讀 sampler 寫好的最後一列。
- XNU 的 `free_count` 已經包含 speculative，所以不再加 speculative（舊版重複計算，2026-11-27 修正）。
- 頁大小 16 KiB。

| 參數 | 值 | 狀態 |
|---|---|---|
| sampler 間隔 | 0.25 秒 | 量測（間隔 0.25 秒的讀數從未重複；0.1 秒時一半是舊值） |
| 頁大小 | 16 KiB | 量測 |

---

## ② 需要的空間與水位（`batch_rule.py`）

```
n_new = 這一輪的 prompt 減去這段對話已經在 KV 裡的前綴（最長共同前綴）
N     = n_new × b_KV + T                 閒置檢查時 n_new = 0
M     = avail − F − R − N                離水位還有多少
```

| 參數 | 值 | 狀態 |
|---|---|---|
| b_KV | 128 KiB / token（8B FP16） | 由 config 計算 |
| F（下限） | 總記憶體的 10%（16 GB 機器約 1.6 GiB） | 暫定 |
| R（預留給其他程式） | 1024 MiB | 暫定；第二輪與正式輪 swap 都在 avail ≈ F + R 附近開始 |
| T（一輪的暫存緩衝區） | 512 MiB 固定 | 暫定；已知對長 prompt 不夠（prompt > 3000 token 時一輪內 avail 多掉中位數 641 MiB，real.md 7.1、7.12） |

---

## ③ 放多少

```
M ≤ 0  →  release = ceil(−M / Q) × Q
M > 0  →  不放
```

| 參數 | 值 | 狀態 |
|---|---|---|
| Q（一批） | 192 MiB（6 個 column） | 設定；8B 實測一批 0.22–0.31 秒放完，放得進 1 秒的檢查間隔（real.md 7.7） |
| 檢查間隔（閒置時） | 1 秒 | 暫定 |

---

## ④ 先放誰、怎麼放：KVThrift 的 block 評分（`ThriftPolicy.release`，`--victim-order value --admission value`，real.md 7.17）

放多少、什麼時候放仍是 ②③ 的 watermark；每個 block 的處理：

    V = p × (c − r) − W            p：block 被用到的機率（存活模型，依重播的思考時間擬合，H = 180 秒）
                                   c：重算成本   r：讀回成本   W：寫入時間 + λ × bytes（λ 隨寫入額度用完而上升）
    V > 0 寫 SSD，V ≤ 0 丟掉（回來時重算），依「每釋放 1 byte 的預期損失」由小到大排序

| 參數 | 值 | 狀態 |
|---|---|---|
| α、β、讀寫速度 | 裝置 profile | 量測 |
| 存活模型 S(x)、π0 | WildChat 回覆間隔 × 0.1，限制在 2–60 秒 | 擬合 |
| H | 180 秒（1800 × 0.1） | 暫定 |
| λ0、寫入額度 | 4 秒/GiB、每次執行 5 GB | 暫定 |

**消融：Watermark only**（`--policy watermark`，admission always、LRU）：

- **順序**：最久沒用的對話的 column 先放（`victim_order="lru"`；共用的 column 以使用它的對話中最近的時間為準）。
- **排除**：這一輪要用的那段對話的所有 column。
- **每個 column**：從**最後一層往前**逐個 cell 寫到 SSD（FP16，同步寫在主執行緒），寫完放掉 RAM 那份；已經有完整 SSD 備份的直接放掉、不再寫。
- 放夠 `release` 就停，整批結束後清一次 MLX cache。

| 參數 | 值 | 狀態 |
|---|---|---|
| 寫入格式 | FP16 | 設定 |
| 每次執行的 SSD 寫入上限 | 5 GB（`--max-write-gb`，超過時引擎停止） | 設定（保護 SSD） |

---


## ⑤ 還原（對話回來時，引擎 `swapin_prefill`）

從**第一層往後**還原：STORED 的 cell 由 READ 執行緒從 SSD 讀進 numpy，主執行緒轉成 MLX 陣列；讀取與 prefill 重疊，一層讀完就算那一層。量測：192 MiB 讀回、等待約 0.004 秒（real.md 7.7）；正式輪每次執行的讀回等待合計 0.05–0.18 秒，沒有重算。

---

## 對照組

**A. 不釋放（none）**：同一個引擎、同樣清 cache，只記錄缺口、不放。

**B. MLX 上的 mzCache 式固定比例釋放（mzcache，`MzFixedStepPolicy`，real.md 7.13）**
- 觸發：macOS 壓力等級在這段壓力中**升到新高**時（warning 或 critical），欠下全部 KV 大小的 15%（warning）或 25%（critical）；回到 normal 重新計算。等級讀 sampler 的那一列。
- 順序：最久沒用的對話先放，每段對話從後面的層開始。
- 執行時間點：每一輪結束後（引擎做 maintenance 的時間點），以及閒置檢查。
- 與原始 mzCache 的差異：FP16 寫 SSD（不先做 8-bit 壓縮）、權重常駐（不卸載）。這兩點和我們的方法相同，所以比較的是「什麼時候放、放多少」。

---

## 試過、但不屬於目前方法的延伸（都可用參數開啟，預設關閉）

| 延伸 | 參數 | 結果 |
|---|---|---|
| TTX 提早一批 | `--policy ttx` | 正式輪每次只提早 0–1 次，沒有測到效果（7.9） |
| 動態預留（多留 min(Q, r × H)） | `--policy dynamic` | 機制測試中壓力不夠或來源是權重，無法判斷（7.10–7.11） |
| 三級釋放 + 卸載權重 | `--tiers --allow-weights` | 正式輪設定下第 3 級佔 40–64% 的檢查，但服務中沒有閒置時間可卸載權重（7.12、7.14） |
| 保護最近用過的對話 | `--protect-s` | 5 秒擋不住反覆釋放（30 秒內又讀回 3–4 GB，7.14） |
| T 依對話長度 | `--transient-per-token-mib 0.25` | 離線回看多抓到 4/32 次 swap 的請求（7.12）；與其他延伸一起測時沒有改善（7.14） |

---

## 結果摘要（細節見 real.md）

| 比較 | 結果 |
|---|---|
| 訊號（1a） | 提前 2 秒預警：avail 9/28、手訂 score 2/28、系統壓力等級 0/28 |
| watermark vs none（正式輪） | swap 減少 64–85%，低於水位的時間約減半，另一個 app 變快，恢復期慢存取 1681 / 686 → 348 / 296；首 token 延遲變化 −1% 到 +6% |
| watermark vs mzCache 式（7.13） | app 開啟後低於水位 49.5 → 18.0、37.3 → 16.5 秒；swap 2050 → 1277、2057 → 318 MiB |
| 我們的方法 vs Watermark only（正式輪，7.18） | SSD 寫入少 5–8%，撐到 545–553 秒沒碰到寫入上限（watermark only 481–496 秒碰到）；seed 1 swap 為 127% |
| 壓力解除後回訪（7.21） | 我們的方法回訪 TTFT 2.45–4.89 秒（讀回；一段部分重算），直接丟掉 34–35 秒；壓力中 swap 706 / 0 MiB，丟掉 716 / 144 MiB |
| 已知限制 | 其他程式需要的記憶體長時間超過可放的 KV 時，會反覆釋放並碰到 5 GB 寫入上限；閒置時 avail 會漏掉壓力（inactive 約 2.6–2.7 GiB 沒有被回收）；服務時的 swap 38/40 次發生在長 prompt 的請求中 |
