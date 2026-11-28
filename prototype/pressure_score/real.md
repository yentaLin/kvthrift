# 1a 真實組：用公開資料的真實工作負載驗證凍結的分數（2026-11-28 第一版）

## 1. 目的

控制組（stress-ng 換成亂數 hog、計時程式、四種人工型態、剛重開機）能不能代表實際情況，目前沒有證據。凍結的公式和門檻都來自這台機器上的人工壓力，如果換成真實的工作負載就失效，這些參數就沒有意義。真實組在**不重新擬合**的情況下，把凍結的分數（`frozen/candidates.json`）套到真實負載上，看兩件事：

1. 真實負載下，S1（Z4）在受害程式變慢之前多早發出警報（如果有變慢的話）；
2. 平常的時候誤報有多少：控制組的閒置機器跟「載入了 LLM 的機器」狀態很不一樣。

## 2. 第一版的設定

| | 控制組 | 真實組（第一版） |
|---|---|---|
| 壓力來源 | 亂數 hog，四種人工型態 | **我們自己的 MLX 引擎**（Llama-3.1-8B-Instruct-4bit）服務 **WildChat** 對話 |
| 資料 | 亂數 | WildChat（allenai/WildChat，公開資料集）：非 toxic、≥ 3 輪、≥ 8000 字元的對話，依 `--seed` 抽樣與排序 |
| 受害程式 | 計時程式 1 GiB mixed | 同左，傷害定義不變（1 秒 p99 > 1 ms），所以凍結的標籤規則直接適用 |
| 時間 | 基準 20 s、施壓 60 s、恢復 20 s | 載入模型（不計時）→ 基準 20 s → 施壓 480 s → 恢復 20 s |
| 安全機制 | level critical、累計 swap-out > 1 GiB、記錄器 2 s 沒有新列 | 同左，觸發時立刻 SIGKILL 引擎 |

引擎做的事（`llm_load.py`）：不掛任何釋放政策，所以每個對話的 KV 都留在記憶體裡。同時交錯 4 個對話（`--active`），一個結束就開始下一個。每一輪把到目前為止的對話（真實的使用者與助理文字，套 chat template）送進引擎，再生成 16 個 token；KV 裡存的是真實的回覆，不是生成的。每個對話最多 8192 token。

依第 0 階段前的估計：8B 權重約 4.5 GB，KV 每 token 128 KiB，prefill 約每秒 120 token；480 秒約 6 萬 token、7 GB 的 KV，加上受害程式 1 GiB，會超過 16 GB，所以應該會在施壓後段出現真實的壓力。

## 3. 和實際使用的差異（第一版刻意接受的）

- **時間被壓縮**：輪與輪之間沒有思考時間，為了在一次執行內累積壓力。實際使用時 KV 的成長慢很多。
- **只有一個壓力來源**：沒有瀏覽器、IDE 等其他 app。
- **受害程式仍是計時程式**：Speedometer 3 需要瀏覽器自動化，留到第二版。
- **沒有釋放政策**：這是「不做任何事」的基準，正好是分數要預警的情況。

## 4. 執行與分析

```
python -m pressure_score.run_real --rep 1 --seed 1          # 約 10 分鐘，由使用者啟動
python -m pressure_score.confirm pressure_score/results/real --primary llm
```

每次執行前：重新開機、接上電源、只開 Terminal。輸出與控制組相同的檔案（`shape` = `llm`），另外有 `llm.csv`（每一輪：對話、token 數、KV 大小、引擎 footprint、TTFT）。KV 存放目錄放在執行資料夾裡，結束時刪除。

`confirm.py --primary llm` 讓真實組成為主要族群；確認輪的判定規則（H1a、H1b、H2）照用，但結果要另外報告，不和控制組的確認輪合併。建議先跑 3 次（seed 1、2、3，各自重開機），看是否出現傷害、警報在什麼時候出現，再決定要不要增加次數或改設定。

## 6. 第二輪：MiB 缺口規則的配對實測（2026-11-28 定，執行前寫下）

第一輪的結論：凍結的 Z4 在載入 8B 的機器上誤報 49%；一直在動的受害程式不會受傷；離線重播顯示 MiB 缺口規則能守住預留空間，釋放的 KV 存 SSD 時讀回只要 1–2 秒。這一輪把規則放進引擎實際執行，和不釋放的情況配對比較。

**規則**（`llm_load.DeficitRule`，每一輪開始前，引擎沒有請求在執行時）：

    need    = 新 token 數 × 每 token 的 KV bytes + T          T = 512 MiB（暫存緩衝區）
    deficit = need + R − (avail − F)                           R = 1024 MiB，F = 0.10 × 總記憶體
    release = deficit，從閒置的對話（不是這一輪要用的那段）最久沒用的先，寫到 SSD

avail 讀 sampler 剛寫的那一列，sampler 仍是唯一呼叫 `host_statistics64` 的程式。`--policy none` 只記錄缺口，不釋放。釋放用既有的 `ThriftPolicy.release`（admission `always`、LRU），已有 SSD 副本的不重寫，回來時由引擎自動讀回。ttx 這一輪只在分析時計算，不參與動作。

**受害程式**改成 `--victim idle-return`：64 MiB 一直存取，另外 1 GiB 平常不碰、每 10 秒回來隨機存取 2000 頁（`returns.csv`）。傷害規則不變（1 秒 p99 > 1 ms）。

**配對與順序**：每次執行都會寫出約 1 GiB 的 swap，所以每次都要重開機。不同開機之間 GPU 速度可以差 16–18%，所以用 ABBA：

| 開機 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|
| 執行 | none, seed 1 | deficit, seed 1 | deficit, seed 2 | none, seed 2 |

其他設定都是預設：8B、施壓 480 秒、swap 寫入上限 1 GiB、SSD 寫入上限 5 GB。

**判定（以兩段都還在跑的共同時間比較）**：
1. **有效**：兩組配對裡，deficit 的「低於 F + R 的秒數」都比 none 少至少一半，而且受害程式回來時 p99 > 1 ms 的次數不比 none 多。
2. **代價可接受**：LLM 首 token 延遲的中位數增加不超過 20%，每次執行的 SSD 寫入不超過 5 GB。
3. 只有一組符合，或結果互相矛盾：資料不足，加跑 seed 3 的一組（none、deficit 各一次）。

**分析**：`python -m pressure_score.compare_policy`（`results/policy/` 底下的所有執行；輸出每次執行與配對的指標、圖）。

Plumbing（1B、施壓 30 秒、R 故意設成 20000 MiB 強迫每輪都釋放）：33 輪全部有釋放，共 1395 MiB；已有副本的不重寫，所以只寫 499 MiB；回來時讀回 952 MiB，沒有重算；受害程式記錄了 3 次回來；KV 存放目錄結束後已刪除。`compare_policy` 能正確配對並輸出所有指標。

## 5. Plumbing（2026-11-28）

1B 模型、基準 10 s、施壓 20 s：20 秒內 25 輪、KV 增加到 331 MiB，所有輸出檔都在，`dataset.load_run` 與 `confirm.py --primary llm` 都能讀。沒有傷害（預期中）。
