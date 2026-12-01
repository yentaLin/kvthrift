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

### 6.1 結果（2026-11-28，`results/20261128T221322Z_1a_policy_compare`）

四次都合格（起始 swap 0、各自一次開機、完整結束；KV 存放目錄都已刪除）。共同時間內的比較：

| | seed 1：none → deficit | seed 2：none → deficit |
|---|---|---|
| 共同時間 | 146.7 s | 129.4 s |
| 低於 F + R 的秒數 | 34.8 → **3.8**（−89%） | 25.5 → **0.3**（−99%） |
| swap 寫出 | 1036 → **0** MiB | 1038 → **0** MiB |
| 受害程式回來時 p99 > 1 ms 的次數 | 0 → 0 | 0 → 0 |
| 1a 傷害事件 | 0 → 0 | 3 → 0 |
| LLM 首 token 延遲中位數 | 4.23 → 4.30 s（+1.7%） | 4.54 → 4.67 s（+2.9%） |
| 釋放／寫入 SSD | 936 / 900 MiB | 913 / 703 MiB |
| 讀回時的等待 | 0.03 s | 0.04 s |

整次執行：沒有規則的兩次在施壓 101–109 秒開始 swap，128–146 秒碰到 1 GiB 上限停止；有規則的 seed 1 跑完 485 秒都沒有 swap，seed 2 到 172 秒才開始 swap、406 秒才碰到上限。有規則時整次寫入 SSD 3246 / 3069 MiB（< 5 GB），沒有重算任何 token。兩次 swap 開始時 avail 都約 2.5 GB，正好在 F + R（約 2.6 GB）附近。

**判定**：兩組都符合事先寫下的「有效」（低於 F + R 的秒數減少 89%、99%，慢回來的次數沒有增加）與「代價可接受」（首 token 延遲中位數 +1.7%、+2.9%，SSD 寫入 < 5 GB）。

**限制**：
- 受害程式在兩種情況下都**沒有受傷**（回來時 p99 最高約 0.2 ms）：沒有規則的執行在冷區被換出之前就碰到 swap 上限而停止。所以這一輪證明的是「守住空間、避免 swap、代價很小」，**還沒有證明其他程式因此變快**。
- 規則只在每一輪開始時檢查，一輪之內的暫存緩衝區仍會讓 avail 短暫跌到 F + R 以下（seed 1 最低 1923 MiB）。
- 只有兩組配對。

## 7. 第三輪（1b）：提早一批 vs 碰到水位才放（2026-11-29 定，執行前寫下）

第二輪證明了缺口規則能守住空間，但受害程式在兩種情況下都沒有受傷，而且只有 LLM 自己在吃記憶體。這一輪加入「另一個 app」，回答 1b 的問題：**知道還剩幾秒（TTX），能不能讓我們在對的時間釋放同一批 KV？**

### 7.1 離線檢查帶來的修正（`results/20261129T034949Z_1a_ttx_check`）

- 一輪請求進行中，avail 會隨 GPU 的 wired memory 上下擺動 1–1.5 GB；用任意 3 秒視窗算趨勢，預測 1 秒後的 avail 比「假設不變」還差（誤差中位數 441 vs 140 MiB）。扣掉引擎 footprint 也消不掉。
- 只在安全點讀 avail 就穩定：相鄰安全點的變化標準差約 150 MiB；用已知的自己 KV 成長預測下一個安全點，比假設不變好（76 vs 94 MiB）。
- 既有的 7 次執行沒有其他程式，外部下降速度中位數 4 MiB/s、p90 43 MiB/s，所以 TTX 的效果只能用另一個 app 測。
- 一輪之內 avail 會比開始時再往下掉：prompt > 3000 token 時中位數 641 MiB、p90 891 MiB，大於 T = 512 MiB。這一輪 T 不改，列為已知限制。

### 7.2 Controller（`batch_rule.py`，`llm_load.BatchController`）

只在安全點檢查：每一輪開始前，以及思考時間裡每 `--check-s` 秒（預設 1 秒）。

    M   = avail − F − R − (這一輪新 KV + T)
    r   = 兩個安全點之間 avail 的下降，扣掉自己 KV 的成長，除以間隔；< 50 MiB/s 視為 0
    TTX = M ÷ r
    L   = 到下一個安全點的時間 + Q ÷ u
    M ≤ 0              → 放 ceil(−M ÷ Q) 批（watermark 與 ttx 都有）
    ttx 且 TTX ≤ L     → 現在放一批 Q，下個安全點重測

Q = 192 MiB、u = 600 MiB/s（7.7 的釋放時間實測；原本暫用第二輪的 180 MiB/s）。兩種策略用同一個 Q、同一個 LRU 順序、同一條 SSD 路徑（admission always）。r > u 時記錄 `cannot_keep_up`，升級動作這一輪不做。每次檢查寫一列到 `checks.csv`。

### 7.3 設定

| | 設定 |
|---|---|
| 策略 | `none`、`watermark`、`ttx` |
| 工作負載 | WildChat，每段對話每輪後思考：WildChat 回覆間隔 × 0.1，限制在 2–60 秒（中位數約 10 秒）；`--active` 由校準決定 |
| 另一個 app | 施壓第 180 秒開啟，佔用不可壓縮記憶體並維持到結束（`app_load.py`，記錄自己的存取延遲） |
| 受害程式 | idle-return：64 MiB 一直存取，1 GiB 每 20 秒回來一次 |
| 時間 | 基準 20 s → 施壓 600 s → 恢復 30 s；每次重開機 |
| 安全機制 | 與前兩輪相同；swap 寫入上限維持 1 GiB，除非校準顯示 none 在傷害出現前就碰到上限 |

另一個 app 的四種型態：

| 型態 | 參數（大小由校準決定） | 要看什麼 |
|---|---|---|
| 慢 ramp | 50 MiB/s，長到會碰到水位 | 提早開始能不能減少低於水位的時間 |
| 平台 | 同樣 50 MiB/s，在碰到水位之前停住 | 提早開始多放了多少（誤報的代價） |
| 快 ramp | 800 MiB/s（> u = 600；原本寫 400，u 改為實測值後一併調整） | ttx 是否記錄到 `cannot_keep_up` |
| step | 一次開啟 | TTX 預測不了，兩種策略應該差不多 |

### 7.4 執行順序

1. **釋放時間**（約 90 s）：`python -m pressure_score.release_timing`。用實測的釋放速度和「RAM 多久回來」更新 u，並確認 192 MiB 一批能在 1 秒的檢查間隔內完成。
2. **校準**（none、慢 ramp，2–3 次）：調整 `--active` 和 `--app-mib`，直到 none 在 app 開啟後會碰到水位，受害程式回來時出現 p99 > 1 ms，但不會在 app 開啟前就碰到 swap 上限。平台的大小定為「慢 ramp 大小減去讓 none 碰到水位所需的量再少 1 GiB」。校準執行不列入結果。
3. **正式**（每次重開機，兩個 seed 順序相反以抵消開機差異）：

| | 主要（10 次） | 補充（4 次，只用 seed 1） |
|---|---|---|
| 慢 ramp | none、watermark、ttx × seed 1、2 | |
| 平台 | watermark、ttx × seed 1、2 | |
| 快 ramp | | watermark、ttx |
| step | | watermark、ttx |

seed 1 依 none → watermark → ttx，seed 2 依 ttx → watermark → none。

### 7.5 事先寫下的判定

以 `compare_policy` 的共同時間比較：

1. **提早有用**（慢 ramp）：兩個 seed 中，ttx 在 app 開啟後低於 F + R 的秒數都比 watermark 少至少一半，且受害程式回來時 p99 > 1 ms 的次數不比 watermark 多。
2. **提早的代價可接受**（平台）：兩個 seed 中，ttx 比 watermark 多釋放的量不超過 2 批（384 MiB），首 token 延遲中位數增加不超過 10%。
3. **兩種規則都比不釋放好**（慢 ramp）：watermark 與 ttx 的 swap 寫出、受害程式慢回來的次數都比 none 少。
4. **LLM 代價**：所有執行的首 token 延遲中位數比 none 增加不超過 20%，每次 SSD 寫入不超過 5 GB。
5. 補充的快 ramp 與 step 只描述，不判定：預期快 ramp 中 ttx 有 `cannot_keep_up` 紀錄，step 中兩者差異在雜訊內。
6. none 在校準時沒有出現傷害：不進正式輪，回到校準。只有一個 seed 符合：加跑 seed 3。

### 7.6 指令

    # 1. 釋放時間
    python -m pressure_score.release_timing
    # 2. 校準（例）
    python -m pressure_score.run_real --policy none --seed 1 --victim idle-return --cold-every-s 20 \
        --think wildchat --window-s 600 --recovery-s 30 --app ramp --app-mib 3072 --app-rate-mibps 50 \
        --app-start-s 180 --active 6 --out-root pressure_score/results/calib
    # 3. 正式（例：慢 ramp、ttx、seed 1）
    python -m pressure_score.run_real --policy ttx --seed 1 --victim idle-return --cold-every-s 20 \
        --think wildchat --window-s 600 --recovery-s 30 --app ramp --app-mib <校準值> --app-rate-mibps 50 \
        --app-start-s 180 --active <校準值> --reclaim-mibps <實測值> --out-root pressure_score/results/policy_1b
    # 分析
    python -m pressure_score.compare_policy pressure_score/results/policy_1b

### 7.7 釋放時間與第一次校準（2026-11-29）

**釋放時間**（`results/20261129T041410Z_1b_release_timing_Llama-3.1-8B`，8B，768 MiB KV，4 批 × 192 MiB，每批都拿到完整的 192 MiB）：

| 批 | 方式 | 呼叫時間 | 引擎端速度 | avail 回來 |
|---|---|---|---|---|
| 0 | 一批 | 0.23 s | 843 MiB/s | 0.32 s 內回來 201 MiB |
| 1 | 逐 block | 0.22 s | 881 MiB/s | 看不出來 |
| 2 | 一批 | 0.26 s | 739 MiB/s | 看不出來 |
| 3 | 逐 block | 0.31 s | 627 MiB/s | 看不出來 |

- 一批 192 MiB 的呼叫只要 0.22–0.31 秒，放得進 1 秒的檢查間隔。u 取最慢的一次往下取整：**600 MiB/s**。
- 閒置時 avail 本身就會移動 408 MiB，比一批還大，所以「RAM 多久回來」只有第 0 批看得出來（0.32 秒內）。一批與逐 block 的差別量不出來；維持一批（一次 clear_cache）。
- 第二輪的 180 MiB/s 慢很多，可能的原因見下面的 cache 問題：當時每次釋放都要順便把好幾 GB 的 MLX cache 還給系統。
- 還原 192 MiB：讀回 192 MiB，等待 0.004 秒，沒有重算。

**第一次校準**（`results/calib/20261129T041831Z_…_none_s1_…_appramp3072at50_thinkwildchat_r1`，none、`--active 6`、思考時間 WildChat、app 3 GiB ramp 50 MiB/s 在第 180 秒開啟）：

- **LLM 自己就碰到上限**：第 60 秒起每一輪的缺口都是正的，第 135 秒開始 swap，第 180.7 秒（app 開啟後 0.7 秒）swap 寫出超過 1 GiB，安全機制停止。app 沒有機會造成壓力，所以這次無法校準 app 的大小。
- 受害程式最慢的回來 p99 492 µs，沒有超過 1 ms；第 180 秒那次有 142 次 > 1 ms 的存取。
- **發現 cache 問題**：第 175 秒 KV 只有 1.4 GB，但引擎 footprint 已經 10.2 GB。footprint 減去 KV 從 5.5 GB 漲到 8.8 GB。原因是 `generate_from_prompt` 結束後沒有清 MLX 的 buffer cache，只有釋放 KV 時（`ThriftPolicy.release`）才會清。第二輪也有同樣情況：none 的非 KV footprint 從 5.5 GB 漲到 8.3 GB，deficit 只到 6.7 GB。**所以第二輪 deficit 的效果有一部分來自順便清 cache，不完全是釋放 KV。**

**修正（方法改變）**：`llm_load` 從這次開始，**所有策略**每一輪結束都清 MLX cache（`--clear-cache`，預設開啟，`llm.csv` 記錄 `clear_s`）。1B 對照（施壓 25 秒、30 輪）：清 cache 時非 KV footprint 只增加 107 MiB，不清時增加 1274 MiB；清一次 1.6 ms，首 token 延遲中位數不變（0.634 s）。這也讓 7.2 的「安全點在 clear_cache 之後」成立。第二輪的結果保留，但報告時要註明這個混淆。

**下一次校準**：同樣的設定、開啟清 cache。如果 LLM 在 app 開啟前仍然碰到水位，改成 `--active 4`；如果 app 開啟後 none 沒有碰到水位，把 app 加到 4 GiB。

**第二次校準**（`results/calib/20261129T044430Z_…`，同樣設定、開啟清 cache）：

- **清 cache 有效**：非 KV footprint 整段維持在 5.4–5.8 GB（第一次漲到 8.8 GB），清一次 0.00–0.07 秒。
- **app 開啟前**：沒有 swap，avail 低於 F + R（2662 MiB）只有 1.25 秒。但請求前的缺口（含 T 與新 KV）在 28 輪中有 14 輪是正的（中位數 28 MiB），所以 watermark 與 ttx 在 app 開啟前就會放幾批。這兩種策略在 app 開啟前的行為相同（沒有外部下降，r = 0），比較 ttx vs watermark 不受影響；不改 `--active`。
- **app 開啟後**：ramp 實際約 51 MiB/s。avail 低於 F + R 的時間 26 / 52 秒，最低 1938 MiB；第 205 秒（app 約 1.3 GB）開始 swap，第 232 秒（app 2.6 GB）swap 寫出超過 1 GiB 而停止。
- **仍然沒有傷害**：受害程式回來時 p99 最高 166 µs（第 201 秒，65 次 > 1 ms 的存取）；app 自己的存取 p99 最高 646 µs。
- 可能的原因：受害程式的冷區是 `mixed` 資料，會被壓縮而不是換到 SSD，解壓只要幾十到幾百 µs。1a 控制組也是「可壓縮的壓力不造成傷害」。

**依 7.3 事先寫下的條件調整**：none 在出現傷害之前就碰到 swap 上限，所以 **swap 寫入上限改為 2 GiB**（`--max-swapout-mib 2048`）。同時**受害程式改用不可壓縮的資料**（`--victim-data random`），冷區被擠出時會進 swap，回來才會真的變慢。兩項都在第三次校準確認；正式輪所有策略都用同樣設定。

**第三次校準**（`results/calib/20261129T142445Z_…_v64random_…`，swap 上限 2 GiB、受害程式不可壓縮）：

- app 開啟前：低於 F + R 9.5 / 180 秒，第 140 秒起有少量 swap（到第 180 秒共 138 MiB）。
- app 開啟後：0.2 秒內就低於 F + R（LLM 本來就貼近水位），app 長到約 770 MiB 時 swap 開始加速，第 233 秒 swap 寫出 2.17 GiB 而停止；低於 F + R 37.5 / 52 秒。
- **出現傷害**：第 201 秒的回來 p99 1074 µs（最慢一次 31 ms，49 次 > 1 ms）；app 自己有 2 / 51 輪 p99 > 1 ms。
- **恢復期的代價更明顯**：LLM 結束後，受害程式回來時有 1560 次 > 1 ms 的存取（窗口內只有 111 次），也就是被換出去的頁要讀回來。

**校準結束**。傷害雖然只有一次回來超過 1 ms，但已符合「none 會受傷」的條件；正式輪不再調整負載。

### 7.8 正式輪前的最後調整（執行前寫下）

1. **平台的大小改為 512 MiB**。7.4 的規則（慢 ramp 大小減去 none 碰到水位所需的量再少 1 GiB）在這個負載下無法使用：none 在 app 開啟前就貼近水位，app 一開就低於 F + R。改用「none 開始加速 swap 時 app 的大小（約 770 MiB）以下」的 512 MiB（50 MiB/s，約 10 秒長完）。平台要回答的問題不變：ramp 停住時，ttx 比 watermark 多放多少。
2. **新增兩個次要指標**（只描述，不改 7.5 的判定）：
   - `return_slow_touches`：窗口內受害程式回來時 > 1 ms 的存取次數，比「p99 > 1 ms 的回來次數」更敏感；
   - `recovery_return_slow_touches`、`recovery_returns_p99_over_1ms`：LLM 結束後的恢復期，受害程式還要付出多少（被換出的頁讀回）。
3. 7.5 判定 1 的「受害程式回來時 p99 > 1 ms 的次數」照用；因為校準中只有一次，這項多半只能確認「不變差」。

**正式輪**（每次重開機、接上電源、只開 Terminal；共 10 次）：

| 順序 | seed 1 | seed 2 |
|---|---|---|
| 1 | 慢 ramp、none | 平台、ttx |
| 2 | 慢 ramp、watermark | 平台、watermark |
| 3 | 慢 ramp、ttx | 慢 ramp、ttx |
| 4 | 平台、watermark | 慢 ramp、watermark |
| 5 | 平台、ttx | 慢 ramp、none |

共同參數：`--victim idle-return --victim-data random --cold-every-s 20 --think wildchat --window-s 600 --recovery-s 30 --app-start-s 180 --active 6 --max-swapout-mib 2048 --out-root pressure_score/results/policy_1b`
- 慢 ramp：`--app ramp --app-mib 3072 --app-rate-mibps 50`
- 平台：`--app ramp --app-mib 512 --app-rate-mibps 50`

分析：`python -m pressure_score.compare_policy pressure_score/results/policy_1b`

### 7.9 正式輪結果（2026-11-29，`results/20261129T191540Z_1a_policy_compare`）

10 次都有效（起始 swap 0），KV 存放目錄都已刪除。**但 8 次有策略的執行都沒有跑完 600 秒**：7 次在 SSD 寫入達到 5 GB 時引擎停止（`RuntimeError: KV write would exceed --max-write-gb`，約第 450–570 秒；meta 裡的「conversations used up?」是舊的錯誤說明，已改成記錄 stderr 最後一行），ttx seed 2 慢 ramp 在第 448 秒碰到 swap 上限。none 兩次在第 240、250 秒碰到 swap 上限。

**策略 vs none（慢 ramp，共同時間約 240 秒）**：

| | seed 1：none / watermark / ttx | seed 2：none / watermark / ttx |
|---|---|---|
| 低於 F + R 的秒數 | 36.5 / 12.3 / 14.5 | 42.5 / 23.8 / 25.5 |
| swap 寫出（MiB） | 2104 / 756 / 617 | 2063 / 318 / 410 |
| app 存取 p99 最高（µs） | 4748 / 1294 / 489 | 5240 / 462 / 400 |
| 受害程式回來時 > 1 ms 的存取 | 60 / 43 / 134 | 542 / 94 / 200 |
| 受害程式 p99 > 1 ms 的回來 | 0 / 0 / 0 | 0 / 1 / 0 |
| 首 token 延遲中位數（s） | 4.38 / 4.38 / 4.36 | 3.92 / 4.16 / 4.04 |

整次執行的恢復期（LLM 結束後）受害程式 > 1 ms 的存取：none 1681 / 686，watermark 348 / 296，ttx 23 / 49（none 在第 240 秒左右就停止，所以恢復發生的時間點不同）。

**ttx vs watermark：這一輪沒有測到。** 每次執行 ttx 只提早釋放 0–1 次（慢 ramp 1、0；平台 0、1）。兩個原因：
1. **系統一直在水位以下**：app 開啟後幾乎每次檢查都是 M ≤ 0，走的是水位規則（每次 61–66 次），TTX 只在 M > 0 時才有作用。
2. **速率幾乎量不到**：每次釋放後會清掉速率的歷史（7.2），而有一半的檢查都有釋放，所以每次執行只有 1–7 次檢查算得出 r > 0。

因此 ttx 與 watermark 的差異（例如慢 ramp 低於 F + R 的秒數 57.5 vs 43.0、91.3 vs 77.8）是兩次執行之間的雜訊，不是提早釋放造成的。

**KV 不夠守住水位，造成反覆釋放**：app 佔住 3 GiB 之後，常駐的 KV 只剩 0–466 MiB，但缺口仍有 500–1300 MiB。每一輪都把剛讀回的對話再放掉一次（例如 watermark seed 2 第 257–314 秒：讀回 384 MiB → 放掉 466 MiB），整次讀回 4–6.7 GB、寫入約 4.7 GB（約 9.5 MB/s，換算每小時 34 GB）。這就是「跟不上」的情況，但原因是容量不是速度：`cannot_keep_up`（r > u）一次都沒有記錄到。

**判定（7.5）**：
1. 提早有用：**無法判定**（ttx 幾乎沒有提早釋放）。
2. 提早的代價：**無法判定**（同上；平台多釋放 +1027 / −3154 MiB 也是雜訊）。
3. 兩種規則都比不釋放好：**swap 寫出、低於 F + R 的秒數、app 的存取延遲、恢復期的傷害都成立**。受害程式 p99 > 1 ms 的回來次數太少（0–1 次），無法判定。
4. LLM 代價：首 token 延遲中位數變化在 −1% 到 +6%，成立；**SSD 寫入不成立**：7 次碰到 5 GB 上限。

**要修正的地方**（下一輪前）：
- 不要在每次釋放後清掉速率歷史：7.7 顯示一批的 RAM 在 0.3 秒內回來，檢查間隔是 1 秒，所以只要求「至少隔 1 秒」就夠了。
- 讓 LLM 在 app 開啟前高於水位（例如 `--active 4`），TTX 才有 M > 0 的時間可以作用。
- 防止反覆釋放：最近用過的對話先不放（`ThriftPolicy` 已有 `protect_s`）；「已經沒有可以放的 KV」也要當成跟不上，進入升級。

### 7.10 動態預留第一版與快速篩選（2026-11-29，執行前寫下）

**流程改變**：之後的新想法先跑**快速篩選**（`screen.py`：短執行、不重開機、ABBA、標為探索性），通過事先寫好的篩選標準才做正式的深度測試。

**動態預留**（`batch_rule.py` 的 `dynamic`）：

    額外預留 = min(Q, r × H)          最多多一批；r = 0 時與 watermark 完全相同
    要放的量 = −M + 額外預留           > 0 時放 ceil(要放的量 ÷ Q) 批

在水位以下也有作用（ttx 只在 M > 0 時作用）。`extra_batches` 記錄趨勢讓這次多放了幾批。

**速度估計的修正**：保留歷史（不再每次釋放就清掉）；r = 最近 3 個安全點斜率的中位數；只排除「以我們真的放出 KV 開始」的那一個區間（什麼都沒放出時不排除）。1B plumbing（強迫一直在水位以下）：80 次檢查中 22 次量得到 r，趨勢多放了 14 批；修正前是 0 次。

**其他**：
- `--protect-s`：最近用過的對話不放，兩種策略用同一個值。
- 每次檢查記錄 `shortfall_mib`：預計要補的量 max(0, r × H − M)，減去下一個安全點前真的能放的 KV（扣掉執行中和受保護的部分，且不超過 u × H）。> 0 代表放光也守不住；這一版只記錄。
- 每一輪記錄 `since_release_s`；`compare_policy` 算「放掉後 30 秒內又讀回」的量（反覆釋放的指標）。
- 另一個 app 可以在一次執行裡開關多次（`--app-episodes`），`compare_policy` 會逐事件配對（`episode_pairs.csv`、`episode_summary.csv`）。

**第一次篩選的設定**（2026-11-29 依短測試修改，執行前寫下）：8B、`--active 4`、WildChat 思考時間；app 以 100 MiB/s 長到 2 GiB（明顯高於 r 的門檻 50 MiB/s）、維持 20 秒、關 40 秒，**從第 180 秒開始**共 4 次；受害程式 idle-return（不可壓縮、每 20 秒）；**`--protect-s 5`**；**施壓 460 秒**；swap 上限 2 GiB。watermark vs dynamic × seed 1、2，共 4 次，**每次都重開機**，約 50 分鐘。

為什麼改（短測試 `results/screen/20261129T203737Z_dynamic_quick`，探索性，不納入結果）：
- **不重開機連續跑行不通**：第一次執行留下 3.7 GB swap，第二次一開始就超過 1 GiB 而不合格。只要有壓力，每次都要重開機；`screen.py` 只適合不會造成 swap 的設定。
- **KV 太少**：第 75 秒時 KV 只有 124–209 MiB，所以 app 延到第 180 秒（第三次校準時 KV 約 1.4 GB）才開啟。
- **保護鎖住大部分 KV**：15 秒的保護下，受保護的 KV 最多 209 MiB，幾乎是全部；思考時間中位數約 10 秒，所以改成 5 秒。

**篩選標準**：
1. **機制有動作**：dynamic 在 app 開啟期間（每個事件從 start 到 free，`checks_open`，不含關閉的 40 秒）至少 20% 的檢查量得到 r（`checks_open_with_rate`），而且至少一半的事件**實際多放出** KV（`extra_released_mib` > 0，不是只有要求多放）。不符合就先修，不做深度測試。
2. **有壓力**：watermark 至少一半的事件會低於 F + R。不符合代表負載太輕，加大 app 再篩一次。
3. **值得深度測試**：在完整配對的事件中（最多 8 個），dynamic 低於 F + R 的秒數至少 6 個比較少、中位數差 < 0，而且每個事件的 SSD 寫入中位數不超過 watermark 的 120%。
4. 其他情況：記錄結果，不做深度測試。

**篩選前的修正（審查，2026-11-29）**：
- **最後一個事件**：每個事件長度 = 成長時間 + 維持 + 關閉；最後一個事件沒有下一個開始點，也用這個長度。執行在事件結束前停止（安全機制或引擎結束）就標為不完整，不進配對。原本最後一個事件永遠被算成完整。
- **實際多放 vs 要求多放**：`extra_batches` 只是規則要求多放的批數；KV 不夠時實際放不出來。新增 `base_release_mib`（水位規則本身要放的量）與 `extra_released_mib` = max(0, 實際放出 − 水位規則的量)。1B plumbing：要求多放 16 批，實際多放 0 MiB（KV 已放光）。篩選標準 1 改用實際多放。
- **起始 swap 不合格的執行**：`valid: false` 的執行仍列在 runs.csv，但不進配對與逐事件比較，並印出名單。
- **過時的下降率**：只採用結束時間在 10 秒內的斜率（`max_age_s`）。原本當之後的區間都因為我們的釋放而被排除時，app 關閉後仍會沿用成長期的斜率繼續要求多放。
- **讀不到的執行不讓整份報表失敗**：缺少施壓階段、檔案是空的等情況，該執行列在「skipped (cannot read)」與 meta.json 的 `skipped_unreadable`，其他執行照常分析。用改過的副本測試：一個沒有 pressure 階段、一個 llm.csv 是空檔，報表照樣完成。
- **機制門檻只算 app 開啟期間**：原本把每個事件 40 秒的關閉期也算進分母，會壓低比例。
- **事件完整性也檢查 app 本身**：除了時間，還要求該事件的 app 確實長滿（`full`）並在執行結束前關閉（`free`）；缺任何一個就不完整、不配對。測試：拿掉一個事件的 `full` 紀錄後，該事件被排除，其他事件照常配對。

### 7.11 方向檢查：單次機制測試（2026-11-29，執行前寫下）

每次篩選都要重開機、跑 4 次，太慢。在做任何完整實驗前，先用**一次約 6 分鐘的執行**確認「動態預留」的方向對不對（`mech_test.py`）：

- 不重播 WildChat、沒有思考時間。載入 8B 後先 prefill 6 段隨機 token 的對話，共約 1.5 GiB 的 KV（不計時）。
- 引擎保持閒置，controller 每 1 秒檢查一次（與正式執行同一份 `BatchController`）。
- 另一個 app 開關 4 次：以 100 MiB/s 長到 1 GiB（讓已建好的 KV 足以應付）、維持 15 秒、關閉 25 秒。
- **同一次執行內依 ABBA 切換規則**：watermark、dynamic、dynamic、watermark。同一次開機、同一個機器狀態，逐事件比較。
- app 關閉期間，每段對話各用一次（1 token），把被放掉的 KV 從 SSD 讀回，讓每個事件開始時記憶體裡的 KV 相同。
- 每個事件的計算區間：app 開啟到關閉後 10 秒。
- 安全機制：swap 寫出 > 1 GiB、critical、sampler 停止。開始時 swap > 1 GiB 標為不合格（建議重開機，至少關掉其他 app）。

1B plumbing：4 個事件都完整，每次 app 關閉後讀回 96 MiB（0.32 秒、等待 0.009 秒），每個事件都有釋放，`episodes.csv` 和 `summary.csv` 正常輸出。

**判定（只看這一次執行）**：
1. **有壓力**：兩個 watermark 事件都曾低於 F + R。不符合就加大 app（1.5 GiB），再跑一次。
2. **機制有動作**：兩個 dynamic 事件中，量得到 r 的檢查都至少佔 20%，而且都實際多放出 KV（`extra_released_mib` > 0）。不符合就先修機制。
3. **方向對**：dynamic 低於 F + R 的平均秒數比 watermark 少至少 30%，而且 SSD 寫入不超過 watermark 的 120%。符合才進行重開機的篩選或正式實驗；不符合就重新檢討動態預留。

這只是方向檢查：同一次執行內有前後事件的延續效應，ABBA 只能抵消一部分，結果不列入正式結論。

**第一次機制測試**（`results/20261129T205520Z_1b_mech_Llama-3.1-8B`，起始 swap 0，有效；之前一次 `…205237Z…` 起始 swap 2.2 GB、沒有建好 KV 就結束，不採用）：

| 事件 | 規則 | 低於 F + R（秒） | 最低 avail（MiB） | 量得到 r 的檢查 | 放出 / 實際多放 / 寫入 SSD（MiB） |
|---|---|---|---|---|---|
| 0 | watermark | 1.0 | 2116 | 10 / 31 | 1344 / 0 / 1152 |
| 1 | dynamic | 0.0 | 3002 | 0 / 33 | 192 / 0 / 0 |
| 2 | dynamic | 0.0 | 2810 | 3 / 33 | 384 / 192 / 1 |
| 3 | watermark | 0.0 | 2944 | 0 / 34 | 384 / 0 / 0 |

**判定 1 不符合**（watermark 事件 3 沒有低於 F + R），所以判定 2、3 不適用。原因有兩個，都是測試設計的問題：
1. **app 太小**：建好 KV 後離 controller 的水位還有約 1.8 GB（事件 0 開始時 M = 1810 MiB），1 GiB 的 app 只在事件 0 碰到一下。事件 0 的 ramp 期間量得到 r（51–537 MiB/s），代表在有壓力時速度是量得到的。
2. **讀回的時間點錯了**：app 一關就立刻讀回 KV，當時 app 的記憶體還沒還給系統，讀回的 1.15 GB 讓 avail 掉到水位以下，controller 又把它放掉，所以事件 1–3 開始時記憶體裡只剩約 385 MiB 的 KV，事件期間反而沒有壓力（事件 1 的 avail 從 5.4 GB 漲到 6.8 GB）。事件 0 與 3 的釋放大部分也是發生在讀回之後，不是 app 造成的。

**修正（第二次機制測試前寫下）**：
- **app 改為 2.5 GiB**（事先寫的規則是 1.5 GiB，但量到的餘裕約 1.8 GB，1.5 GiB 仍然碰不到；2.5 GiB 比餘裕多約 0.7 GB，又少於 KV 的 1.5 GB，KV 足以應付）。每個事件約 66 秒，整次約 7 分鐘。
- **讀回延到 app 關閉 5 秒後**（`--restore-delay-s 5`），讓 app 的記憶體先還給系統。
- **每個事件的計算區間改為 app 開啟到關閉後 3 秒**，不包含之後的讀回。
- 判定標準不變。1B plumbing：讀回在 app 關閉 2 秒後才發生，4 個事件都完整。

**第二次機制測試**（`results/20261129T211123Z_1b_mech_Llama-3.1-8B`，起始 swap 0，app 2.5 GiB；**執行前沒有重開機**，開始時 compressor 已有 1.6 GB、avail 7.7 GB）：事件 2 進行到一半時 swap 寫出超過 1 GiB，安全機制停止；事件 3（第二個 watermark）沒有跑到。

| 事件 | 規則 | 低於 F + R（秒） | 最低 avail（MiB） | swap 寫出（MiB） | 量得到 r 的檢查 | 放出 / 實際多放（MiB） |
|---|---|---|---|---|---|---|
| 0 | watermark | 0 | 2746 | 172 | 17 / 42 | 1344 / 0 |
| 1 | dynamic | 0 | 2702 | 474 | 7 / 42 | 769 / 193 |
| 2（不完整） | dynamic | 0 | 2726 | 440 | 5 / 24 | 576 / 192 |

**判定 1 仍不符合**：三個事件 avail 都沒有低於 F + R，所以無法比較兩種規則。可以確認的是：controller 守住了自己的水位（每次 M < 0 都放到回到水位附近）；dynamic 在 app 成長期間量得到 r（612–933 MiB/s），也**實際多放了**一批（193、192 MiB）。

**新發現：avail 在水位以上時仍然 swap**。三次 swap 都發生在 compressor 於約 2 秒內從 2 GB 跳到 8 GB 的時候（第 5–7、83–85、153–155 秒），當時 free 只剩 28–130 MiB，但 inactive 還有約 2.7 GB，所以 avail（free + inactive）仍在 F + R 以上。被壓縮、換出去的很可能是**閒置引擎的模型權重**：每次讀回 KV（GPU 開始工作）時，wired 從 1.4 GB 跳到 7 GB，同時 compressor 從 7.9 GB 掉到 2.8 GB（第 47–49、113–115 秒），約 5 GB 正好是 8B 權重的大小。這個測試讓引擎長時間閒置，權重就成了最冷、最先被擠出去的頁；實際服務時權重每一輪都會被用到。

**對方向的影響**：
1. 這個機制測試不夠接近實際：要讓引擎保持在用（例如每 2 秒對一段很小的對話生成 1 個 token），權重才不會被當成冷頁。
2. 「avail ≥ F + R」不等於「不會 swap」：free 接近 0 時，macOS 會開始壓縮匿名記憶體，即使 inactive 還很多。這可能需要在水位裡另外看 free（1a 中 free 也是有資訊的訊號），要用保持引擎在用的測試再確認。

### 7.12 三級釋放與卸載權重（2026-11-29，執行前寫下）

**目的**：解決問題 1（KV 不夠時 controller 不知道停，正式輪反覆釋放、7 次碰到 SSD 寫入上限），同時處理 7.11 的發現（閒置時 macOS 自己把權重壓縮、換出）。

**規則**（`batch_rule.py`，`tiers=True`；`allow_weights=True` 才會卸載權重）：

    需要的量 = max(0, 缺口 + r × H)          （不設上限）
    能放的 KV = 記憶體裡、沒在執行、沒被保護的 KV

| 等級 | 條件 | 動作 |
|---|---|---|
| 0 | 需要的量 = 0 | 依原本的規則 |
| 1 | ≤ 一批（192 MiB） | 依原本的規則，一批一批放 |
| 2 | 一批 < 需要的量 ≤ 能放的 KV | 放 `需要的量`，以整段對話為單位（最久沒用的先）；最後一段只在「放完後剩下 ≤ 一批」時才整段放 |
| 3 | 需要的量 > 能放的 KV | 放掉所有 KV（受保護的也放，只留正在執行的），剩下的缺口卸載權重（從最後幾層開始，不超過已載入的量） |

- **卸載權重不寫 SSD**：權重從模型檔重新讀（約 3.1 GB/s），下一輪生成時引擎逐層自動讀回。macOS 自己換出權重則要寫 swap。
- **卸載後先等空間**：下一輪（或機制測試的讀回）前，等到 avail − F − R ≥ 卸載的權重 + T，最多等 `--resume-wait-s`，避免一回來又被擠出去。
- **速度估計**：「自己的記憶體」= KV + 已載入的權重，所以卸載、讀回權重都不會被誤算成外部下降；卸載後的那個區間同樣排除。
- 單元測試：17 個（含等級界線、權重不超過已載入量、恢復條件）。

**機制測試**（`mech_test.py --compare tiers`，預設）：dynamic vs dynamic + 三級 + 卸載權重，依 ABBA（dynamic、tiers、tiers、dynamic）。其他設定同 7.11 的第二次（KV 1.5 GiB、app 2.5 GiB、讀回在 app 關閉 5 秒後），讀回前最多等 20 秒。每個事件結束、讀回後，controller 就改用**下一個事件**的規則，避免卸載權重的規則在讀回後又卸載，讓下一個事件（另一種規則）一開始就沒有權重。1B plumbing（強迫第 3 級）：卸載 16 層（522 MiB，0.02 秒），讀回時自動重新載入 16 層；修正前，dynamic 事件會在權重被卸載的狀態下開始，修正後不會。

**判定（只看這一次執行）**：
1. **機制有動作**：兩個 tiers 事件都進入第 3 級並卸載過權重（`checks_level3` > 0、`weights_out_max_mib` > 0）。不符合代表壓力不夠，無法判斷。
2. **方向對**：tiers 事件的 swap 寫出平均比 dynamic 少至少 50%，而且 KV 寫入 SSD 不比 dynamic 多。
3. **代價**：記錄讀回時重新載入權重的時間與等待時間；等待碰到 20 秒上限的次數要列出。

**三級機制測試**（`results/20261129T214218Z_1b_mech_Llama-3.1-8B`，commit a353b61；起始 swap 974 MiB，在 1 GiB 門檻內但沒有重開機）：

| 事件 | 規則 | 低於 F + R | swap 寫出（MiB） | 最高等級 | 放出 KV / 寫入 SSD（MiB） | 卸載權重（MiB） |
|---|---|---|---|---|---|---|
| 0 | dynamic | 0 | 56 | 0 | 576 / 576 | 0 |
| 1 | tiers | 0 | **0** | 3 | 961 / 961 | **819** |
| 2 | tiers | 0 | 151 | 2 | 1282 / 1 | 0 |
| 3 | dynamic | 0 | 244 | 0 | 386 / 0 | 0 |

讀回時重新載入 7 層權重，整個讀回 2.69 秒，等待 0 秒。

**判定 1 不符合**：只有事件 1 進入第 3 級（r = 1123 MiB/s，需要 1703 MiB > 可放的 961 MiB），事件 2 最高只到第 2 級，所以依事先寫的規則無法判斷方向。唯一進入第 3 級的事件 swap 是 0，與「swap 主要來自權重」一致，但只有一個事件。

**更重要的發現：avail 高估了可用空間約 2.7 GB**。這次 5 次 swap 寫出，全都發生在 free 只剩 30–120 MiB、compressor 約 8 GB 的時候；當時 inactive 一直停在約 2.7 GB 沒有被回收，所以 avail（free + inactive）仍有 2.8 GB，看起來在水位以上。也就是說，macOS 寧可壓縮、換出匿名記憶體，也沒有先回收這 2.7 GB 的 inactive。施壓期間 20% 的時間 free < 150 MiB。

這讓問題 2（水位的定義）成為目前的瓶頸：controller 的缺口和等級都是用 avail 算的，avail 說還有空間，三級規則就不會啟動。在改規則之前，先用已有的資料（第三次校準、正式輪、三次機制測試）離線比較「swap 寫出前，free < 某個值」和「avail < F + R」哪一個比較早、比較準地出現，不需要新的執行。

**審查後的修正（2026-11-29）**：
- **第 3 級只搬需要的量**：原本第 3 級放「所有可放 + 受保護的 KV」，例如缺 200 MiB、可放 50 MiB、受保護 1024 MiB 時會要求搬走約 1 GiB。改成 KV 只放 min(需要的量, 可放 + 受保護)（受保護的是最近用過的，LRU 會最後才放到），權重只補 KV 不夠的部分。上面的例子現在只放水位規則本身的 2 批（384 MiB），不卸載權重。
- **權重讀回後的冷卻**：等空間等到上限後，下一輪仍會讀回權重；如果壓力還在，原本可能馬上又被卸載。改成權重讀回後 60 秒內不再卸載（`weights_cooldown_s`），只放 KV；記錄 `weights_reloaded_mib`、`weights_blocked`、`resumed_without_room`。
- **ABBA 兩輪之間不升級**：讀回之後、下一個 app 開啟之前，controller 只用下一個事件的基本規則（不啟用第 2、3 級），兩種規則都在權重完整、KV 相同的狀態下開始。機制測試的讀回是重設場景、不是真的有請求，所以不會啟動冷卻。1B（強迫第 3 級）：兩輪之間卸載 0 MiB，兩個 dynamic 事件開始時權重都在。
- 單元測試 19 個通過（新增「第 3 級只搬需要的量」與「冷卻」）。

**水位的離線比較**（第三次校準、正式輪 10 次、三次機制測試，共 14 次；相隔 ≤ 2 秒的 swap 寫出合為一個事件，只算累計 ≥ 32 MiB 的事件）。我重算後與另一份分析一致，但結果取決於「事件前 2 秒」的定義：

| | 事件前 2 秒**那一刻**亮著 | 事件前 2 秒內**任何時候**亮過 |
|---|---|---|
| 校準：avail < F+R / avail < F+R+512 / free < 256 | 2/7、3/7、7/7 | 3/7、6/7、7/7 |
| 正式輪 | 19/40、29/40、33/40 | 29/40、40/40、40/40 |
| 機制測試 | 0/6、0/6、6/6 | 0/6、6/6、6/6 |

正式輪中 app 開啟前、距離 swap 超過 10 秒的平常時段，三條線亮著的比例：0.2%、6.8%、58.8%。

解讀：
- **free < 256 MiB 比 avail 早至少 2 秒**；avail（包括 controller 用的 F+R+T）通常要到 swap 前 2 秒內才掉下來，也就是幾乎和 swap 同時，不是預警。
- **但 free 平常就很低**：WildChat 服務時有 59% 的時間 free < 256 MiB，直接用來觸發釋放會一直搬 KV。
- 所以：**avail 繼續用來算要補多少 MiB；free 當輔助警戒**，free 持續偏低時提高檢查頻率，同時看 compressor 或 swap-out 是否在增加，才介入。這需要另一個快速測試確認，先記錄，不在這一輪改規則。
- 現有計數器無法分辨每次有多少 inactive 能及時回收，也無法分辨被換出的頁有多少屬於權重；「avail 高估 2.7 GB」應寫成：在閒置測試的 swap 起點，約 2.6–2.7 GiB 的 inactive 仍被算進 avail。

**free 警戒能不能多一次介入機會（離線，2026-11-29）**：同樣 14 次執行、同樣的事件定義。「有安全點」= 警戒開始後、swap 開始前，controller 有一次檢查（正式輪的 none 用每一輪的開始）。

| 警戒條件 | 正式輪：前 2 秒亮著 / 之後有安全點 | 平常時段亮著 | 機制測試：亮著 / 有安全點 |
|---|---|---|---|
| free < 256 MiB | 33/40、10/40 | 58.8% | 6/6、6/6 |
| 持續 1 秒 | 30/40、8/40 | 53.5% | 4/6、4/6 |
| 加上壓縮速率 > 50 MiB/s | 19/40、1/40 | 10.7% | 2/6、2/6 |
| 加上 compressor 1 秒內增加 > 100 MiB | 10/40、0/40 | 5.4% | 3/6、3/6 |

（「持續 1 秒」的計法與另一份分析略有不同，它得到 27/40、51.0%、4/6。）

- **WildChat 服務時，free 警戒幾乎沒有帶來可用的介入機會**：就算亮了，40 次中只有 10 次在 swap 前還有安全點；加上 compressor 條件誤報降到 5–11%，但安全點也剩 0–1 次。
- 原因：**40 次 swap 中 38 次是在一輪請求進行中開始的**，那些請求的 prompt 中位數 3131 token（四分位 2313–3717）。7.1 已量到 prompt > 3000 token 時，一輪之內 avail 會再掉 641 MiB（中位數，p90 891 MiB），超過 T = 512 MiB。
- 所以服務時剩下的 swap 主要是**我們自己這一輪的暫存緩衝區**造成的，要在請求開始前處理：T 依 prompt 長度估計，而不是更早的 free 警戒。閒置時（機制測試）每次都有安全點，free 警戒才有用。

**兩項修改（2026-11-29）**：

1. **T 依對話長度估計**：T = max(512 MiB, 0.25 MiB × 這一輪對話的 token 數)（`--transient-per-token-mib`，預設 0.25；設 0 回到固定 T）。依據正式輪 780 輪：一輪之內 avail 比開始時多掉的量（扣掉新 KV）隨長度增加，prompt 3000–4000 token 時 p90 為 1087 MiB；prompt > 1500 token 的 p90 每 token 為 0.288（seed 1）、0.231（seed 2）MiB，取中間的 0.25。離線回看（同一批資料，不是獨立驗證）：請求前的檢查會要求釋放的「後來 swap 的請求」從 27/32 增加到 31/32，代價是要求釋放的請求從 41% 增加到 48%。27/32 也說明：大部分 swap 的請求在開始前其實已經被要求釋放，問題還包括放不夠（KV 不夠或反覆釋放），不只是估得太小。
2. **權重只在閒置時卸載**：請求前的檢查不卸載權重（這一輪馬上要用到全部權重，卸載只會讓它立刻讀回），只放 KV，原本要卸載的量記在 `weights_deferred_mib`。1B plumbing（強迫第 3 級）：請求前檢查延後 2088 MiB、卸載 0；閒置檢查卸載 522 MiB；讀回後的 60 秒冷卻擋下了 45 次閒置檢查的再次卸載。

另外：
- 機制測試的 `episodes.csv` 加上每個事件開始時的 KV 與已卸載的權重（`kv_at_start_mib`、`weights_out_at_start_mib`，取該事件第一次檢查動作之前的狀態），用來確認兩種規則的起點相同。
- 修正一個偶發錯誤：機制測試讀 app 的事件檔時，可能讀到寫到一半的行而中止（`KeyError: 'episode'`）。現在只讀完整的行，讀不到時沿用上一次的結果。

### 7.13 mzCache 式對照（2026-11-29，執行前寫下）

**策略名稱**：MLX 上的 mzCache 式固定比例釋放（`--policy mzcache`，`llm_load.MzController`）。沿用 repo 既有的 `MzFixedStepPolicy`（舊的 agent replay 也用它當 baseline），接到與正式輪相同的 WildChat + 另一個 app 入口：
- **觸發**：macOS 壓力等級升到 warning（2）時，欠下全部 KV 大小的 15%；升到 critical（4）時欠 25%。同一段壓力只觸發一次，等級回到 normal 才重新計算。對應 mzCache 收到 `onTrimMemory` 時的反應。壓力等級讀 sampler 寫好的那一列，sampler 仍是唯一呼叫系統計數器的程式。
- **放誰**：最久沒用的對話先放，每段對話內從後面的層開始放。
- **在哪裡執行**：引擎本身做 maintenance 的時間點（每一輪結束後），以及思考時間裡每 `--check-s` 秒的閒置檢查，和我們的 controller 相同。
- **與原始 mzCache 的差異**（報告要交代）：KV 以 **FP16** 寫入 SSD（引擎 compression 為 none，不先做 8-bit 壓縮）；**權重常駐**（不卸載）。這兩點和 watermark／dynamic 相同，所以比較的是「什麼時候放、放多少」。

1B 驗證：全部 KV 96 MiB 時，等級 1 不動作；升到 2 放出 14.5 MiB（預期 14.4，15%）並寫入 SSD；維持在 2 不再觸發；升到 4 放出 24.0 MiB（25%）；之後該對話回來時讀回 32 MiB。`run_real` 與 `compare_policy` 都能讀這個策略的輸出。

**執行**：與正式輪（7.8）完全相同的設定（慢 ramp、`--active 6`、WildChat 思考時間、受害程式不可壓縮、swap 上限 2 GiB），mzcache × seed 1、2，各自重開機，輸出到 `results/policy_1b`，與正式輪已跑完的 none、watermark、ttx 自動配對（`compare_policy` 依 seed 與設定分組）。和正式輪之間只差執行日期；正式輪之後改的程式（動態預留、三級、T 依長度）都只作用在 batch controller，不影響 none 與 mzcache。

**事先寫下的判定**（共同時間比較）：
1. **watermark 比 mzCache 式好**：兩個 seed 中，watermark 在 app 開啟後低於 F + R 的秒數，以及 swap 寫出，都比 mzcache 少。
2. 其他指標（另一個 app 與受害程式的延遲、恢復期的慢存取、SSD 寫入、首 token 延遲、mzcache 觸發的次數與時間點）只描述，不判定。
3. 預期（依 1a：系統壓力等級提前預警 0/28）：mzcache 反應比較晚，低於水位的時間和 swap 比較多。

**審查後補充（執行前）**：
- **報表**：`compare_policy` 原本只建立「各策略 vs none」與「ttx vs watermark」，不會產生 mzcache vs watermark。改成**每個策略都和 watermark 比**（同 seed、共同時間），並新增 app 開啟後的 swap 寫出（`swap_written_after_app_mib`）。判定 1 用 `s_below_reserve_after_app` 與 `swap_written_after_app_mib`。
- **critical 的 25% 可能不會發生**：run_real 每 0.25 秒檢查，看到 critical 就安全停止；mzcache 要等一輪結束或閒置檢查才會動作。正式輪 6 場 3 GiB 慢 ramp 都只出現等級 1 和 2（已重算確認），所以這一輪預期只有 warning 的 15% 釋放。安全停止照原設定；報表記錄 mzcache 每次觸發的等級與時間（`mz_events`、`mz_levels`、`mz_first_event_s`）與窗口內最高壓力等級（`max_pressure_level`）。
- **檢查時機不同**：watermark 在每一輪開始前與閒置時檢查，mzcache 在每一輪結束後與閒置時檢查（引擎本身做 maintenance 的時間點）。所以這一輪比較的是**兩套 controller 的整體行為**（看到訊號的時機加上每次放多少），報告不把差異全部歸給 avail 或固定比例。
- **釋放的時間成本**：`ttft_s` 是引擎內的首 token 計時，不包含同步釋放的時間。新增 `release_s_turn`（一輪前／後的檢查花在釋放的秒數，會延遲 LLM）與 `release_s_idle`（閒置時，不延遲）。整次執行另列停止原因與完成的輪數。

**結果**（`results/20261129T231005Z_1a_policy_compare`；兩次都起始 swap 0、commit 2305dc4、KV 存放目錄已刪除）：

兩次 mzcache 都在 swap 寫出超過 2 GiB 時停止（第 263、242 秒），和 none（第 240、250 秒）差不多；watermark 跑到約 480–500 秒。mzcache 每次各觸發 3 次，**全部是 warning（等級 2）**，每次放出全部 KV 的 15%（180–274 MiB），因為等級在 1 和 2 之間來回，所以會重新觸發。第一次觸發在第 145、167 秒（app 在第 180 秒開啟，所以第一次是 LLM 自己累積的壓力），最後一次在第 201、212 秒。critical 一次都沒有出現。

與 watermark 比（同 seed、共同時間約 240–263 秒）：

| | seed 1：mzcache / watermark | seed 2：mzcache / watermark |
|---|---|---|
| **app 開啟後低於 F + R（秒）** | **49.5 / 18.0** | **37.3 / 16.5** |
| **app 開啟後 swap 寫出（MiB）** | **2050 / 1277** | **2057 / 318** |
| 受害程式回來時 > 1 ms 的存取 | 1805 / 793 | 1153 / 94 |
| 另一個 app 最慢的存取 p99（µs） | 494 / 5049 | 1204 / 462 |
| 放出 KV（MiB） | 648 / 5165 | 745 / 4015 |
| 寫入 SSD（MiB） | 584 / 2427 | 745 / 2362 |
| 釋放花在每一輪前後的時間（秒） | 0.64 / 3.58 | 0.85 / 3.13 |
| 首 token 延遲中位數（秒） | 4.73 / 4.38 | 4.27 / 4.20 |

與 none 比：mzcache 低於 F + R 的秒數 35.0 vs 36.5、52.0 vs 36.0；swap 寫出 1709 vs 2104、2057 vs 1910。整次執行的恢復期，受害程式 > 1 ms 的存取：none 1681 / 686，**mzcache 868 / 980**，watermark 348 / 296。

**判定 1 成立**：兩個 seed 中，watermark 在 app 開啟後低於 F + R 的秒數與 swap 寫出都比 mzcache 少（49.5→18.0、37.3→16.5 秒；2050→1277、2057→318 MiB）。

解讀（照 7.13 的補充，比較的是兩套 controller 的整體行為）：
- **mzCache 式放得太少**：同一段時間內只放了 648–745 MiB，watermark 放了 4015–5165 MiB。固定 15% 不管缺多少，而且只在等級升上去時才放。
- **它幾乎沒有比不釋放好**：低於水位的時間和 swap 跟 none 差不多，一樣在約 240–260 秒碰到 swap 上限。
- **代價小**：SSD 寫入、釋放花的時間都比 watermark 少很多；首 token 延遲差異在 −2% 到 +8%。這是放得少的另一面。
- 另一個 app 的延遲兩邊各有勝負（seed 1 mzcache 好、seed 2 watermark 好），不判定。
- 限制：每組只有 2 個 seed；critical 沒有出現，所以只測到 warning 的 15%；檢查時機不同（7.13 補充）。

### 7.14 新 controller 在正式輪設定下（2026-11-30）

**設定**：`--policy dynamic --tiers --allow-weights --protect-s 5`，T 依對話長度（每 token 0.25 MiB），其他與正式輪（7.8）相同；seed 1、2 各一次，各自重開機，起始 swap 0，commit 98960fe，KV 存放目錄已刪除。與正式輪已跑完的 none、watermark、mzcache 逐對比較（同 seed、共同時間）。分析：`results/20261130T021500Z_1b_v2_compare/`（`compare_v2.py`、whole.csv、paired.csv、controller.csv）。這組改動是一起上的，只能回答「整體有沒有比 watermark 好」。

**整次執行**：seed 1 在第 475 秒**仍然碰到 5 GB SSD 寫入上限**（watermark 是第 481 秒）；seed 2 在第 347 秒碰到 swap 上限（watermark 跑到第 496 秒）。

**與 watermark 比**（共同時間 475、347 秒）：

| | seed 1：新 / watermark | seed 2：新 / watermark |
|---|---|---|
| app 開啟後低於 F + R（秒） | 64.3 / 42.8 | 56.8 / 57.8 |
| swap 寫出（MiB） | 1735 / 1313 | 2218 / 1392 |
| 寫入 SSD（MiB） | 4746 / 4667 | 3626 / 3297 |
| 放掉後 30 秒內又讀回（MiB） | 4064 / — | 3022 / — |
| 首 token 延遲中位數（秒） | 3.83 / 3.20 | 3.92 / 3.90 |

與 none、mzcache 比（共同時間約 240–263 秒），新 controller 仍然比較好：低於 F + R 的秒數 10.5 vs 35.0、22.0 vs 42.5（none）；swap 524 vs 2104、586 vs 2063（none）。

**controller 本身**：
- 第 3 級（需要的量 > 可放的 KV）佔了 48 / 114、44 / 69 次檢查：**大部分時間 KV 根本不夠**。
- 權重幾乎沒有卸載：請求前想卸載的量累計 18–23 GB 都被延後（請求前不卸載權重），真正卸載只有 351 MiB（seed 1）、0（seed 2）。`--active 6` 下引擎幾乎沒有閒置時間，所以只在閒置時卸載權重的設計沒有機會動作。
- 保護 5 秒擋不住反覆釋放：30 秒內又讀回 3–4 GB。
- T 依長度估計最大到約 920 MiB。

**結論**：新 controller **沒有解決問題 1**，在 swap 和執行時間上甚至不如 watermark（各只有一次，執行間差異也可能很大）。原因是這個負載下，其他程式需要的記憶體長時間超過我們能放的 KV，而服務中的引擎幾乎沒有閒置時間可以卸載權重；放 KV、卸載權重這兩個手段都只能在安全點做，跟不上。要真正處理問題 1，需要的是**限制 LLM 本身**（暫停接新對話、延後下一輪、減少同時進行的對話），也就是之前延後實作的升級手段。報告的主要結論維持 watermark，新 controller 寫成「嘗試過但沒有改善」與原因。

### 7.15 純 vllm-metal 對照（2026-11-30，執行前寫下）

**目的**：三方比較「純 vllm-metal、mzCache 式、我們的方法」。mzCache 式與我們的方法只能在我們的 MLX 引擎（mzmac）上跑，所以比較分兩層：vllm-metal vs 我們的引擎（none）看的是**引擎本身**的差別；none vs mzCache 式 vs watermark 看的是**釋放策略**的差別（7.8、7.13 已完成）。

**做法**：`run_real --engine vllm`。run_real 啟動 `vllm serve`（vllm-metal 的 `.venv-vllm-metal`，獨立的 process group），`vllm_load.py` 當 client，重播**完全相同**的 WildChat 回合：同樣的對話、順序、`--active` 交錯、思考時間、每輪生成 16 個 token；chat template 在 client 端用同一個 tokenizer 套用，把 token id 送到 `/v1/completions`，一次一個請求（我們的引擎也是一次一輪）。受害程式、另一個 app、sampler、安全機制都和其他策略相同；安全停止或結束時整個 server process group 一起關掉。引擎 footprint 取 server 與所有子程序的總和（vllm 的 EngineCore 在子程序）。

**vllm-metal 的 KV**：一開始就保留一個固定大小的 paged KV pool，有 prefix caching，pool 滿了才淘汰快取的 block（之後要重算），**不會因為記憶體壓力而釋放**。注意：vllm-metal 不採用 `--kv-cache-memory-bytes`，預設依 `--gpu-memory-utilization 0.92` 配置（1B smoke test 中原本要 10.1 GB，因為機器空間不夠自動縮到 4.05 GB）。這一輪用 `--num-gpu-blocks-override` 固定為 **16384 token（1024 個 block，8B 約 2 GiB）**，與我們的引擎在正式輪中的 KV 量級相當；`--vllm-kv-tokens 0` 可改回 vllm-metal 的預設。

**計時差異**：vllm 的 TTFT 在 client 端量（送出請求到第一個 token，含 HTTP 與排隊），我們的引擎在引擎內量。報表新增兩者都用同樣方式計算的 `tpot_median_ms`（每輪 decode 時間 ÷ 生成 token 數 − 1）與 `e2e_median_s`。

**1B smoke test**：第一次發現兩個問題並修正：(1) 新版 transformers 的 `apply_chat_template` 回傳 dict，client 原本把兩個 key 當成兩個 prompt 送出（prompt 6 token、生成 32 token），改成取 `input_ids`；修正後第一輪 prompt 234 token，與我們的引擎相同，每輪生成 16 個 token。(2) KV pool 改用 block 數固定，server log 確認 `num_gpu_blocks_override=1024`、16384 token。結束後沒有殘留的 vllm 程序；`compare_policy` 能讀這個策略的輸出。

**執行**：與正式輪（7.8）完全相同的設定，`--engine vllm --think-draw sequence` × seed 1、2，各自重開機，輸出到 `results/policy_1b`，與 none、watermark、mzcache 自動配對（見下方審查後的修正 1）。

**事先寫下的判定**：
1. **watermark 比純 vllm-metal 好**：兩個 seed 中，watermark 在 app 開啟後低於 F + R 的秒數與 swap 寫出都比 vllm-metal 少。
2. **引擎差別**：vllm-metal vs none 的首 token 延遲、TPOT、完成的輪數，只描述，不判定。
3. 其他指標（受害程式與另一個 app 的延遲、恢復期的慢存取）只描述。

**審查後的修正（執行前，2026-11-30）**：
1. **相同 seed 的工作量**：思考時間原本是一條依「回合結束的先後」抽的亂數序列，所以同一輪拿到的思考時間取決於順序，而順序取決於引擎的服務時間。新增 `--think-draw per-turn`（新的預設）：每個（seed、對話、回合）的思考時間固定，不論哪個引擎或策略都一樣。這仍是閉迴路的工作量（思考時間從上一輪結束才開始算），所以引擎快慢仍會改變交錯順序與窗口內完成的輪數；報表在共同時間內比較，並列出完成的輪數與處理的 prompt token 數（`prompt_tokens_served`）。正式輪（7.8）與 mzcache（7.13）都是舊的 `sequence` 方式，所以**這一輪 vllm-metal 用 `--think-draw sequence`**，才能和它們配對；之後的新一輪都用 per-turn。
2. **失敗的請求**：vllm client 的請求失敗時，原本仍被算進完成的輪數與延遲。現在只算 `error` 為空的列，另外列出 `failed_requests`。
3. **計時邊界**：兩個引擎的 `ttft_s` 量法不同（引擎內 vs client 端），`total_s` 也不同。新增兩個引擎邊界一致的欄位：`e2e = t_mono − t_start`（從回合在重播迴圈開始，包含我們的 controller 在請求前的釋放，到最後一個 token 之後）、`ttft_user = e2e − (total_s − ttft_s)`；TPOT 一律是第一個到最後一個 token 的時間 ÷（生成 token 數 − 1），vllm 用串流量到的值。各引擎原本的 `ttft_s` 保留，但標明不能跨引擎比較。
4. **配對鍵**：原本只用 seed 與一段設定文字，可能把不同模型、不同受害程式設定的執行配在一起，同一組裡相同策略的第二次執行還會被默默覆蓋。現在以完整的工作量（模型、對話數、思考時間與抽法、app、受害程式、窗口、swap 上限、是否清 cache 等）分組；策略標籤包含它自己的參數（例如 `dynamic[tiers,weights,protect 5 s,T 0.25/token]`、`vllm-metal[kv 16384 tok]`），只在 app 開關多次時才把維持與關閉時間算進工作量；同一組重複的執行只保留第一次並列出。重跑全部既有執行：7.13 的 mzcache vs watermark 數字不變，新 controller（7.14）現在也會自動和正式輪配對。
5. **server 子程序**：關閉時對整個 process group 送 SIGTERM，之後用 `pgrep -g` 確認，殘留的逐一 SIGKILL，結果記在 meta 的 `server_left_running`（應為空）；run_real 收到 SIGTERM 也會走到清理；啟動前若 port 已被佔用（上一次留下的 server）就拒絕執行。1B smoke：`server_left_running: []`，結束後沒有 vllm 程序。

**第一次 8B 執行失敗（2026-11-30，`…045706Z…vllm-metal_s1…`）**：沒有網路時，`vllm serve` 啟動後一直重試向 Hugging Face 查模型的檔案列表，600 秒內沒有開始載入模型，client 等不到 `/health` 而結束（沒有 llm.csv，`compare_policy` 不會讀到它；server 已被正確關掉）。修正：run_real 啟動的所有程序都設 `HF_HUB_OFFLINE=1`、`TRANSFORMERS_OFFLINE=1`（模型都已在本機快取）。1B smoke：server log 中 0 次連線 Hugging Face，正常完成。

### 7.16 LLM 服務指標（2026-11-30，用既有的執行重算，沒有新實驗）

報表（`compare_policy`）新增 LLM 服務端的指標，兩個引擎用同樣的邊界計算（7.15 審查修正 3）：

| 指標 | 定義 |
|---|---|
| `ttft_user` | 回合開始（含我們的 controller 在請求前的釋放）到第一個 token |
| `tpot` | 第一個到最後一個 token 的時間 ÷（生成 token 數 − 1） |
| `e2e` | 回合開始到最後一個 token |
| throughput | 每分鐘完成的輪數、每秒生成的 token、每秒新的 prompt token（`n_new` = 這一輪的 prompt 減去同一段對話上一輪的 prompt，也就是任何引擎都不可能快取的部分；第一輪為整個 prompt） |
| **goodput** | 每分鐘**符合 SLO** 的輪數；`slo_attainment` = 符合的比例 |
| 讀回的回合 | 我們的引擎中，這一輪有沒有從 SSD 讀回被放掉的 KV；分別列出兩者的 `ttft_user` 中位數（mzCache 論文的主要指標是「被釋放後回來的 TTFT」） |

**SLO**（依 Mooncake 的做法，以「沒有干擾時」的倍數訂定，參考值與引擎無關）：
- TTFT_ref = α × n_new + 0.5 秒，α = 該模型 prefill 每 token 的時間（裝置 profile，8B 為 7.84 ms）；
- 一輪符合 SLO ⇔ `ttft_user` ≤ 2 × TTFT_ref，且 TPOT ≤ 160 ms；
- 倍數的依據：兩次 none 在 app 開啟前的 59 輪（沒有另一個 app），`ttft_user` / TTFT_ref 中位數 1.13、p90 1.61；TPOT 中位數 78 ms、p95 94 ms。所以 2 倍大約是「沒有干擾時的 p90 再多一點餘裕」。
- 另外列出 D1 vllm-metal 實驗用過的絕對 SLO（TTFT ≤ 2 秒、TPOT ≤ 200 ms）；這個負載的 prompt 很長，絕對 SLO 下所有策略都只有 16–31% 的輪數合格，參考用。
- 倍數可用 `--slo-k-ttft`、`--slo-base-s`、`--slo-tpot-ms` 改變。

**結果**（正式輪設定，慢 ramp；`results/20261130T044929Z_1b_llm_metrics/`）：

| 策略 | TPOT 中位數（ms） | ttft_user 中位數（s） | SLO 達成率 | goodput（輪/分） |
|---|---|---|---|---|
| none | 79.1 / 79.3 | 4.40 / 3.93 | 0.947 / 0.902 | 9.00 / 8.89 |
| watermark | 79.5 / 79.3 | 3.30 / 3.63 | 0.915 / 0.933 | 9.35 / 10.05 |
| mzcache | 81.3 / 82.3 | 4.75 / 4.30 | 0.900 / 0.973 | 8.20 / 8.94 |
| 新 controller | 80.0 / 81.3 | 3.92 / 3.93 | 0.921 / 0.934 | 8.84 / 9.85 |

（seed 1 / seed 2，整次執行；跨策略比較時用共同時間的 paired.csv。）

- **TPOT 幾乎不受影響**：所有策略都在 79–82 ms，釋放 KV 不會拖慢 decode。
- **與 none 比**（共同時間）：watermark 的 `ttft_user` 中位數多 0.17、0.25 秒，goodput 9.00 → 9.00、8.89 → 9.38 輪/分，SLO 達成率 0.947 → 0.947、0.902 → 0.951。**保護其他程式的代價，在 LLM 服務指標上幾乎看不出來。**
- **讀回的回合比較慢**：watermark 中需要從 SSD 讀回 KV 的回合，`ttft_user` 中位數 4.06 / 3.88 秒，沒有讀回的 2.68 / 3.49 秒。但讀回的多半是比較久沒用、也比較長的對話，兩者的 prompt 長度不同，這個差距不能全部歸給讀回。
- 能撐多久仍是最大的差別：none 和 mzcache 在約 240–263 秒就因 swap 上限停止，watermark 約 480–500 秒（7.9、7.13）。

### 7.17 我們的量 + KVThrift 的 block 評分（2026-11-30，執行前寫下）

**分工**：
- **放多少、什麼時候放**：我們的 watermark（M = avail − F − R − N ≤ 0 就放 ceil(−M ÷ Q) 批，只在安全點檢查），不變。
- **放哪個 block、放成什麼**：改用 KVThrift 的 block 評分（`--victim-order value --admission value`）。到目前為止都是 LRU、一律寫 SSD。

**KVThrift 的評分**（`ThriftPolicy.candidates`，沿用 main 的程式）：

    V = p × (c − r) − W
    p：這個 block 被用到的機率 = 1 − ∏(1 − p_c)，p_c = 對話 c 在 H 秒內回來的機率（存活模型）
    c：重算成本 = α × n + β × n × (start + n/2)          （裝置 profile）
    r：讀回成本 = 讀 SSD 的時間                          （裝置 profile）
    W：寫入成本 = 寫入時間 + λ × 要寫的 bytes，λ = 4 秒/GiB ÷ 剩餘寫入額度比例
    V > 0 → 寫 SSD（損失 p × r + W）；V ≤ 0 → 直接丟掉（損失 p × c，回來時重算）；已有完整 SSD 備份 → 直接放掉
    排序：每釋放 1 byte 的預期損失（損失 ÷ 常駐 bytes）由小到大

**和這個負載對齊的兩個調整**（記錄在 `llm_load.kvthrift_parts`）：
- **存活模型**用這次重播實際使用的思考時間分布擬合：WildChat 回覆間隔（eval 那一半）× 0.1、限制在 2–60 秒；結束的比例 π0 來自同一份資料。視窗 H = KVThrift 預設的 1800 秒 × 0.1 = 180 秒。原本的模型是用真實的間隔，和我們縮短 10 倍的思考時間不一致。
- **寫入額度** = 這次執行的 `--max-write-gb`（5 GB，agent replay 也這樣設）：越接近 SSD 寫入上限，寫入越貴，越傾向丟掉而不是寫入。

KV 格式仍是 FP16（引擎 compression 為 none，沒有 q8 壓縮）；保護、三級、T 依長度都不開，其他與正式輪相同。

**預期**：在這個負載下，對話閒置越久、已經結束的機率越高，所以依回訪機率的排序大致會接近 LRU；8B 的重算成本（256 token 約 2 秒）遠大於讀回（約 0.03 秒），所以一開始幾乎都會寫 SSD。最可能出現差別的是**接近寫入上限時**：寫入變貴，開始改成丟掉，SSD 寫入減少，但回來時要重算。正式輪 watermark 的兩次都在約 480 秒碰到 5 GB 寫入上限，這正是要測的地方。

**1B plumbing**（強迫一直在水位以下）：70 次檢查都有釋放，寫入 240 個 cell、96 個已有備份直接放掉、0 個丟掉，寫入價格最高 4.07 秒/GiB；回來時讀回 48 MiB，沒有重算。

**執行**：與正式輪（7.8）完全相同的設定，`--policy watermark --victim-order value --admission value --think-draw sequence` × seed 1、2，各自重開機，輸出到 `results/policy_1b`，報表會自動和 watermark（LRU）、none、mzcache、vllm-metal 配對（標籤為 `watermark[order value,admission value]`）。

**事先寫下的判定**（與 watermark 比，共同時間）：
1. **主要**：兩個 seed 中，SSD 寫入（`ssd_written_mib`）比 watermark 少，而且 app 開啟後低於 F + R 的秒數與 swap 寫出不超過 watermark 的 120%。
2. **代價**：記錄重算的 token 數、`ttft_user` 中位數、goodput；整次執行是否撐過 watermark 碰到寫入上限的時間（約 480 秒）。
3. 「放掉後 30 秒內又讀回」的量（反覆釋放）只描述。

### 7.18 結果：KVThrift 評分（7.17）與純 vllm-metal（7.15）（2026-11-30，`results/20261130T061248Z_1a_policy_compare`）

報表修正：新的執行在設定文字中多了「(sequence)」，所以雖然工作量雜湊相同，卻被分到另一組、沒有配對。改成**只依工作量雜湊配對**，設定文字只用來顯示（per-turn 抽法才標註）。

執行（都起始 swap 0、commit 乾淨）：watermark + KVThrift 評分 seed 1、2（f6f916e）；vllm-metal seed 1（1d11500，`server_left_running: []`）。**vllm-metal seed 2 還沒有跑**。另外有一個沒有 meta.json 的 `…060832Z…watermark_s2…` 資料夾，是啟動時中止的執行，報表不會讀到它。

**A. watermark + KVThrift 評分 vs watermark（LRU、一律寫 SSD）**，共同時間 481、496 秒：

| | seed 1：KVThrift / LRU | seed 2：KVThrift / LRU |
|---|---|---|
| SSD 寫入（MiB） | **4485 / 4739**（−5%） | **4385 / 4757**（−8%） |
| app 開啟後低於 F + R（秒） | 36.5 / 43.0 | 62.8 / 77.8 |
| app 開啟後 swap 寫出（MiB） | 1667 / 1313（**127%**） | 1661 / 1646（101%） |
| 重算的 token | 0 / 0 | 1024 / 0 |
| ttft_user 中位數（秒） | 3.36 / 3.30 | 3.71 / 3.63 |
| TPOT 中位數（ms） | 78.1 / 79.5 | 78.6 / 79.3 |
| goodput（輪/分） | 9.10 / 9.35 | 9.93 / 10.05 |

整次執行：KVThrift 評分兩次都撐到 553、545 秒才因 swap 上限停止，**沒有碰到 5 GB SSD 寫入上限**（整次寫入 4485、4385 MiB）；LRU 的 watermark 在 481、496 秒碰到寫入上限。整次重算 2022、2304 個 token。

**判定（7.17）**：
1. 主要：SSD 寫入兩個 seed 都比較少 ✓；低於 F + R 的秒數兩個都比較少 ✓；**swap 寫出 seed 1 為 watermark 的 127%，超過 120%** ✗。所以**判定 1 不成立**（只差在 seed 1 的 swap）。
2. 代價：ttft_user 中位數多 0.06、0.08 秒，goodput 少 0.25、0.12 輪/分，TPOT 不變；用少量重算換到撐過寫入上限。

**B. 純 vllm-metal（KV pool 16384 token）**，只有 seed 1：第 207 秒就因 swap 寫出 2378 MiB 而停止，是所有策略中最早的（none 240 秒、mzcache 263 秒、watermark 481 秒）。共同時間 207 秒（app 在第 180 秒開啟，所以 app 開啟後只有約 27 秒可比）：

| | vllm-metal | 我們的引擎 none | watermark |
|---|---|---|---|
| app 開啟後低於 F + R（秒） | 26.5 | 10.7 | 2.5 |
| app 開啟後 swap 寫出（MiB） | 859 | 450 | 0 |
| 另一個 app 最慢存取 p99（µs） | 5330 | 40 | 33 |
| 受害程式 > 1 ms 的存取 | 330 | 4 | 43 |
| TPOT 中位數（ms） | 103.6 | 78.2 | 80.3 |
| ttft_user 中位數（秒） | 4.20 | 4.18 | 4.06 |
| goodput（輪/分） | 9.28 | 9.28 | 9.28 |

- vllm-metal 一開始就保留固定的 KV pool，也不會因為壓力釋放，所以在同樣的負載下最早被擠到 swap 上限；另一個 app 和受害程式受到的影響也最大。
- 它的 TPOT 比我們的引擎慢約 25 ms（client 端串流量測，包含 HTTP），TTFT 與 goodput 在這段時間內相近。
- **判定（7.15）**：seed 1 中 watermark 低於 F + R 的秒數與 swap 都比 vllm-metal 少；**需要 seed 2 才能判定**。

**vllm-metal seed 2**（`…063024Z…vllm-metal_s2…`，起始 swap 0，commit 5689603，`server_left_running: []`）：第 233 秒因 swap 寫出 2118 MiB 停止。共同時間 233 秒內與 watermark 比：app 開啟後低於 F + R 52.7 vs 8.0 秒，swap 寫出 1970 vs 136 MiB，TPOT 104.4 vs 80.6 ms，ttft_user 中位數 4.05 vs 4.27 秒，goodput 10.29 vs 9.01 輪/分。**判定（7.15）成立**：兩個 seed 中 watermark 低於 F + R 的秒數與 swap 寫出都比純 vllm-metal 少（26.5 → 2.5、52.7 → 8.0 秒；859 → 0、1970 → 136 MiB）。

**圖**（`pressure_score/fig_compare4.py`，`results/20261130T145756Z_1b_fig_compare4/`，每張圖的數字都在同一資料夾的 CSV）：
- `fig1_llm_serving.png`：四種策略的 TTFT、TPOT、throughput、goodput（長條 = 兩個 seed 的平均，點 = 各 seed，各自整次執行）。
- `fig2_memory_seed1.png`、`fig2_memory_seed2.png`：avail 與累計 swap 隨時間的變化（x–y），標出 F + R、app 開啟、各次停止。swap 從 sampler 的第一列算起（和安全機制相同，包含基準期）；watermark 在停止時 avail 跳高，是引擎結束、記憶體還給系統。
- `fig3_time_to_stop.png`：每次執行在第幾秒、因為什麼停止。watermark 的停止原因從 llm_stderr.log 讀出（舊版 meta 的結束訊息寫的是錯的「conversations used up?」）。

圖上看得到的一點：**純 vllm-metal 在 app 開啟前 avail 就只有約 1.3–2 GB，一直低於 F + R**，而且在基準期就寫了 150–660 MiB 的 swap。它在開始服務前就保留了固定的 KV pool，加上自己的程序負擔，所以同樣的負載一開始就比其他策略緊。

### 7.19 論文式的圖與補充實驗（2026-11-30，執行前寫下）

**圖的風格**（`paper_figs.py`，`results/20261130T150654Z_1b_paper_figs/`）：依 NeurIPS / ICML 的慣例，圖內不放標題或說明文字，說明寫在 `captions.md` 與本文；Times 字體、8 pt、單欄 3.25 吋與雙欄 6.75 吋、細線、灰色淺格線、圖例放在圖外上方；輸出向量 PDF 與 300 dpi PNG，每張圖的數字都有 CSV。四種策略的顏色固定（藍 = watermark、橘 = watermark + KVThrift、綠 = mzCache-style、黃 = vLLM-Metal），配色經 dataviz 驗證器檢查。
- `stop.pdf`：每次執行撐了多久、因為什麼停止（單欄）。
- `memory.pdf`：avail 與累計 swap 隨時間（seed 1、2，雙欄）。
- `serving.pdf`：TTFT、TPOT、throughput、goodput（長條 = 兩個 seed 平均，誤差線 = 兩個 seed）。
- `cdf.pdf`：所有回合的 TTFT（對數座標）與 TPOT 分布，對應 Mooncake 的 CDF 圖。

**補充實驗 A：被釋放後回來的 TTFT（對應 mzCache 的主要實驗，Fig. 9）**，`restore_sweep.py`：
- 8B，對話長度 2048、4096、8192 token（mzCache 用 8k–32k，但它的模型是 0.6–1.2B；8B 的 KV 每 token 128 KiB，8192 token = 1 GiB）。
- 每段對話先 prefill，然後依「留在記憶體的比例」100%、75%、50%、25%、0% 釋放（後面的 block 先、block 內後面的層先，對應 mzCache 的 backward-out），清 MLX cache，再送 8 個 token 的問題並生成 1 個 token，量 TTFT 與它的組成（讀回的量、等待、重算的 token）。
- 兩種釋放方式：**store**（寫 SSD、回來時讀回，與 prefill 重疊；我們的方法）與 **drop**（丟掉、回來時重算）。drop 只做到 4096 token（8192 token 每次重算約 1 分鐘）。每點重複 3 次。每種方式用一段新的對話，因為已有 SSD 副本的 block 在 drop 模式下會被免費放掉並讀回，看不到重算。
- 已知限制：每次回來會在對話後面加 9 個 token（8 個問題 + 1 個生成），所以後面幾次的釋放會先放到這些新的小 block。1B plumbing 中 drop 在 75%、50% 留存時重算 0 個 token，可能就是這個原因，8B 結果要檢查 `recomputed_tokens` 是否隨釋放量增加。
- 這不是記憶體壓力實驗：機器只有這個程式，量的是「把 KV 拿回來」的代價。

**補充實驗 B：goodput 隨負載的變化（對應 Mooncake 的 throughput / goodput vs RPS 曲線）**：
- 負載的旋鈕是同時進行的對話數 `--active`：2、4、6（已有）、8；其他設定與正式輪相同（另一個 app、受害程式、`--think-draw sequence`，才能用上已有的 active 6）。
- 時間有限，先比 **watermark vs vLLM-Metal**，各 1 個 seed（seed 1），共 6 次新的執行（active 2、4、8 × 2 種策略）。每次約 12 分鐘。
- 每個負載點報告：goodput、SLO 達成率、TTFT／TPOT 中位數，以及對其他程式的影響（app 開啟後低於 F + R 的秒數、swap）與停止時間。
- 判定（只描述）：Mooncake 的形式是「在符合 SLO 的前提下能承受的最大負載」；我們同時看兩條曲線：LLM 的 goodput，以及其他程式的傷害。

### 7.20 壓力解除後把 KV 拿回來：時間軸實驗（2026-11-30，執行前寫下）

**問題**：offload 到 SSD 最該證明的價值，是**壓力解除之後 KV 能很快拿回來，LLM 很快恢復正常回覆**；丟掉 KV 也能釋放記憶體，但回來時要重算。正式輪沒有測到這件事：另一個 app 開啟後一直佔著記憶體，執行在安全機制停止時就結束了。

**情境**（一次執行裡走完整個過程）：

    0-180 s     只有 LLM 與受害程式，KV 累積                         壓力前
    180 s       另一個 app 以 50 MiB/s 長到 2 GiB，維持 60 秒         壓力中（LLM 放 KV）
    約 281 s    app 關閉、記憶體還給系統（--app-close）               壓力解除
    之後        LLM 繼續服務，對話陸續回來（拿回 KV）                  恢復期
    施壓窗口 480 秒；其他設定同正式輪（8B、--active 6、受害程式不可壓縮、swap 上限 2 GiB），思考時間用 --think-draw per-turn

**策略**：
| 策略 | 參數 | 回來時怎麼拿回 KV |
|---|---|---|
| Watermark（ours） | `--policy watermark` | 從 SSD 讀回 |
| **Watermark, drop**（新的對照） | `--policy watermark --admission never` | 重算：放的量與時間點完全相同，只差在丟掉而不是存 SSD |
| Watermark + KVThrift | `--victim-order value --admission value` | 大多讀回，少數重算 |
| vLLM-Metal | `--engine vllm` | 被淘汰的 prefix cache 重算 |
| mzCache-style | `--policy mzcache` | 從 SSD 讀回 |

優先順序：watermark vs watermark-drop（最直接回答「能把 KV 拿回來快多少」），再加 vLLM-Metal，最後 mzCache-style 與 KVThrift。

**量測**（新增）：每一輪與每次檢查都記錄 KV 在哪裡：在記憶體、只在 SSD（STORED）、被丟掉（DROPPED）（`llm.csv`、`checks.csv` 的 `kv_*_mib`）。`timeline.py` 把同一條時間軸上的四列畫在一起：記憶體（available 與另一個 app）、KV 的位置（堆疊面積）、每一輪的 TTFT（依「KV 都在記憶體／從 SSD 讀回／部分重算」區分）與 TPOT，加上 5 輪的移動中位數；app 開啟期間加底色。`phases.csv` 依「壓力前／壓力中／解除後」三段算回合數、TTFT 中位數與 p90、TPOT、goodput、讀回量、重算的 token，以及**恢復時間**：app 關閉後，TTFT 移動中位數回到壓力前中位數 1.2 倍以內所需的秒數。

**事先寫下的判定**（watermark vs watermark-drop，兩個 seed）：
1. **讀回比重算快**：解除後 TTFT 中位數與壓力前的比值，watermark 比 drop 小；恢復時間比較短（drop 一直沒恢復也算）。
2. **保護不變差**：壓力中低於 F + R 的秒數與 swap，watermark 不超過 drop 的 120%（兩者放的量相同，預期差不多）。
3. 其他策略只描述。

**校準**：先跑一次 watermark（seed 1），確認 (a) 壓力中確實有 KV 放到 SSD、(b) 解除後有讀回、(c) 沒有在解除前碰到 swap 上限。不符合就調整 app 大小或維持時間。

**1B plumbing**（強迫一直在水位以下，app 256 MiB、維持 8 秒後關閉）：watermark 與 watermark-drop 都完整跑完；KV 的位置分別顯示為「在 SSD」與「被丟掉」，app 依序長滿、維持、關閉；`timeline.py` 產生圖與三段的指標。

**正式比較前的量測修正（2026-11-30，任何正式執行之前）**：
- 回合依**送出請求的時間**（t_start）分段，不再用完成時間；圖上的點也畫在送出時間。原本一個在 app 開啟前送出、開啟後才完成的長回合會被算進「壓力中」。恢復時間也以送出時間計。
- vLLM-Metal 的回合標成「來源未知」（unknown），不再標成「KV 都在記憶體」：client 看不到 vLLM 有沒有保留、驅逐或重算。
- phases.csv 每段加上：釋放次數、要求釋放量、**實際釋放量**、其中寫入 SSD 的量、卸載的權重、低於 F + R 的秒數、該段 swap 寫出。watermark 與 drop 共用同一個規則，但 store 可以逐 cell 停在目標附近，drop 以整個 column 為單位，所以實際放的量可能不同；判定 2 要對照實際釋放量一起讀。
- `compare_policy` 的配對鍵加入 `app_close`，單次開啟且會關閉時也納入維持時間：「一直開著」和「維持 60 秒後關閉」不再被配成同一組。

**Plumbing**（1B、施壓 40 秒、app 第 10 秒開啟、思考時間 WildChat、Q = 48 MiB）：ttx + 512 MiB ramp（100 MiB/s）與 watermark + 512 MiB step 都完整跑完；app.csv 記錄 grow → hold 與存取延遲，checks.csv 有 75 次閒置檢查與 5 次請求前檢查，`compare_policy` 能讀 checks.csv 與 app.csv。1B 機器有充足空間，所以沒有觸發釋放（預期中）；另一次 watermark plumbing（R = 20000 MiB 強迫釋放）確認閒置檢查會釋放、回來時讀回、沒有重算。

### 7.21 指定回訪：確定被釋放的 KV 之後會被拿回來（2026-11-30，執行前寫下）

**問題**：7.20 的 1B plumbing 中，app 關閉後回來的都是新的 WildChat 對話，沒有任何回合讀回 KV。WildChat 隨機抽到的回訪不一定是被釋放過的對話，所以「存到 SSD 再拿回來」可能根本沒被量到。

**設計**（`returns.py`，`run_real --return-convs N --return-tokens L --return-delay-s 5`，兩種引擎都支援）：
- 施壓一開始，先建立 N 段 L-Eval 長文件問答對話（narrative / legal / financial / scientific QA、natural question），第一個 prompt 截到最多 L tokens，之後閒置。它們是最久沒用的 KV，LRU 會先釋放它們。
- app 的 `free` 事件後 5 秒，N 段對話依序回訪，排在任何 WildChat 回合之前。回訪的 prompt = 原 prompt + L-Eval 對第一題的參考答案 + 第二題；原 prompt 是它的前綴，所以建立時的 KV 可以重用。新增的 token 只有約 25–40 個，回訪的 TTFT 幾乎全是「把 KV 拿回來」的成本。
- llm.csv 新增 `role`（chat / prefill / return）。`compare_policy` 的延遲指標只算 chat；`timeline.py` 的分段指標也只算 chat，回訪另寫 returns.csv（TTFT、讀回量、重算 tokens、app 關閉後幾秒、同一段對話建立時的 TTFT），圖上以星號標出。
- 配對鍵加入 return_convs / return_tokens / return_delay_s。

**正式設定**：8B，N = 2，L = 4096（每段約 512 MiB KV，建立約 32 秒）。

**事先寫下的判定**（watermark vs watermark-drop，seed 1、2）：
1. **讀回比重算快**：watermark 的回訪 `restore_read_mib > 0`，drop 的 `recomputed_tokens > 0`；watermark 的回訪 TTFT 中位數低於 drop 的一半。
2. 7.20 的判定 1、2 照舊（只用 chat 回合）。
3. 前提不成立就不判定：若某組回訪既沒有讀回也沒有重算（KV 從沒被釋放），或在回訪前就碰到 swap 上限，記錄下來、調整設定，不算結果。
4. No release 與 vLLM-Metal 只描述：No release 的長對話留在記憶體，回訪成本來自 macOS 壓縮或 swap；vLLM-Metal 看不到 KV 去向，只看 TTFT。

**1B plumbing**（app 256 MiB、R = 7000 MiB 強迫釋放、N = 2、L = 1024）：兩段對話在開頭建立，app 關閉後 5.4、6.2 秒回訪，兩者都從 SSD 讀回 24 MiB、沒有重算，TTFT 0.57、0.42 秒（建立時 1.2 秒）。

**補上的觀測（2026-11-30，校準前）**：
- **逐對話釋放歷程** `releases.csv`：包住策略的釋放呼叫（watermark 系列包 `release`，mzCache 式包 `maintain`），每次釋放對每段被改動的對話寫一列：時間、對話、這次釋放的量（其中寫入 SSD、丟棄各多少），以及之後的常駐／SSD／丟棄／全部 KV。只有 MLX 引擎有；vLLM-Metal 看不到。
- **每個回合開始前，這段對話的 KV 狀態**（llm.csv 的 `conv_resident_mib`、`conv_stored_mib`、`conv_dropped_mib`、`conv_full_mib`）：回訪要從 SSD 讀回或重算的量。
- returns.csv 加上：app 開啟前、開啟期間、關閉後各被釋放多少，app 開啟時還常駐多少，回訪時在 SSD／被丟掉多少；以及回訪期間（第一個回訪送出到最後一個結束後 10 秒）的最低可用記憶體、低於 F + R 的秒數、swap 寫出。
- **已知限制，先量不改**：watermark 在請求前只把新 token 的 KV 加 T 算進需求，沒有算回訪要放回 RAM 的舊 KV（讀回或重算都一樣）。8B 每段最多約 512 MiB。這次先用上面的回訪期間指標看它會不會造成第二次掉到水位以下；若會，再考慮把 `conv_stored_mib + conv_dropped_mib` 加進需求（屬於方法變更，另外預先登記）。
- **校準判定補充**：兩段長對話的 `resident_at_open_mib` 要接近全部（app 開啟前沒被放出去），`released_while_open_mib > 0`。否則「是外部 app 造成這次 offload」不成立，要調整設定（例如 `--active` 調低）。
- 1B plumbing（drop、強迫釋放）：兩段長對話在建立後就被整段丟掉（31.9、31.2 MiB），回訪各重算 768 tokens，TTFT 1.41、1.25 秒；store 那次是讀回 24 MiB、TTFT 0.57、0.42 秒。

**8B 校準第 1 次**（watermark、seed 1、長對話在施壓一開始建立；`20261130T154913Z_…_ret2x4096`）：
- 有效執行，沒有安全停止、swap 起始 0。
- ✅ 回訪從 SSD 讀回：兩段各讀回 480 MiB、沒有重算，TTFT 2.47、2.99 秒；同一段對話建立時是 37.5、34.0 秒。
- ✅ 回訪沒有造成第二次掉水位：回訪期間最低可用 2662 MiB（水位 2662），低於水位 0.2 秒，swap 0。
- ✅ 解除前沒有碰到 swap 上限（app 開啟期間 swap 寫出 564 MiB）。
- ❌ **不是 app 造成這次 offload**：兩段長對話在施壓第 40、75 秒就整段寫到 SSD（app 第 180 秒才開啟），`resident_at_open_mib` = 0。原因：8B 載入後可用約 3.7 GiB，水位 F + R = 2.66 GiB，只剩約 1 GiB 餘裕；建好第一段（512 MiB）後，下一段的建立需求（新 KV + T）就讓 M < 0。這時只有長對話有 KV，LRU 只能放它們。
- 其他觀察：app 開啟期間，記憶體中的 KV 幾乎全被放到 SSD（約第 220–280 秒），關閉後回到約 0.8 GiB；TTFT 中位數在壓力前 3.94 秒、壓力中 4.73 秒、解除後 2.27 秒，恢復時間 16.9 秒；TPOT 中位數在壓力中由 76 升到 83 ms。

**修正**：新增 `--return-build-s`，長對話在施壓視窗的第幾秒才建立。改成第 100 秒建立（兩段約 70 秒，約第 170 秒建好）。建立時若需要釋放，LRU 會先放 WildChat 對話（最後使用在第 100 秒以前）；app 開啟後 WildChat 回合持續進行，長對話會變成最久沒用的，在壓力中被放出去。判定不變，重跑校準。

**8B 校準第 2 次**（`--return-build-s 100`；`20261130T161206Z_…_ret2x4096b100`）：
- 有效執行，沒有安全停止，swap 起始 0。
- ✅ 回訪讀回：兩段各讀回 480 MiB、沒有重算，TTFT 2.48、3.10 秒（建立時 35.6、35.0 秒）。
- ✅ 回訪期間：最低可用 2736 MiB，沒有低於水位，swap 0。
- ✅ 解除前沒有碰到 swap 上限。
- ⚠️ 長對話 A（第 100 秒建立）在第 138 秒、B 開始建立時就整段寫到 SSD；B 在第 175 秒放了 192 MiB、app 開啟後第 207 秒放了其餘 320 MiB。也就是一段在 app 之前、一段大部分在 app 期間。原因同第 1 次：app 開啟前機器已經在水位附近（壓力前已釋放 2295 MiB、低於水位 8 秒、swap 290 MiB），WildChat 的 KV 多半已在 SSD，LRU 輪到長對話。
- 分段：TTFT 中位數 4.09 → 4.80 → 2.46 秒，恢復 22.4 秒；TPOT 78 → 82 → 77 ms；swap 290 / 573 / 32 MiB。

**決定**：「放出去的時間點」受整體負載影響，不是只有 app。watermark 和 drop 用同一個規則，長對話在同樣的時機被釋放，所以兩組的回訪比較仍然成立（判定 1）。正式執行照此設定進行，報告中說明：這台 16 GB 機器上的 8B 在 app 開啟前就已在水位附近，app 增加壓力，但不是唯一觸發。

### 7.21 結果（2026-11-30，A1–A12，8B，seed 1、2）

全部 12 次有效（開始時 swap 0）。開始時壓縮器多半在 90–250 MiB，但 drop seed 2 是 573、No release seed 1 是 682、vLLM-Metal seed 2 是 537 MiB，高於其他次（沒有重開機）。圖：`results/relief_figs/20261130T185932Z_1b_timeline`（seed 1）、`…185934Z…`（seed 2）、`…185937Z…`（兩個 seed 的 returns.csv、returns.pdf）。

**存活**（安全停止：swap 寫出超過 2 GiB）：

| 策略 | seed 1 | seed 2 |
|---|---|---|
| No release | app 開啟後 1.9 秒停止（app 開啟前已寫出 1851 MiB swap） | app 開啟後 72 秒停止 |
| vLLM-Metal | app 開啟後 52 秒停止 | app 開啟後 46 秒停止 |
| mzCache 式 | app 開啟後 83 秒停止 | 跑完 |
| watermark、drop、watermark + KVThrift | 跑完 | 跑完 |

**回訪 TTFT**（兩段長對話，約 4100 tokens，新增 23–41 tokens；建立時約 34–37 秒）：

| 策略 | seed 1 | seed 2 | 拿回的方式 |
|---|---|---|---|
| watermark | 2.48、3.10 | 2.88、2.85 | 各從 SSD 讀回 480 MiB |
| drop | 34.9、34.2 | 35.2、34.1 | 各重算 3840 tokens |
| watermark + KVThrift | 2.45、4.89 | 2.71、2.97 | 讀回；seed 1 有一段被丟掉 32 MiB、重算 256 tokens |
| mzCache 式 | 停止，無資料 | 2.70（讀回 357 MiB）、2.83（還在記憶體） | |

- **讀回幾乎沒有額外成本**：mzCache 式 seed 2 中 KV 還在記憶體的那段回訪是 2.83 秒，和讀回的 2.5–3.1 秒相同。讀回時的 stall 只有 7–9 ms（讀取和 prefill 重疊）。2.5–3 秒是我們的引擎接續一段 4k-token 對話的基本成本，原因待查。
- 回訪期間：watermark 最低可用 2736 / 2742 MiB、沒有低於水位、swap 0；drop 最低 1862 / 2217 MiB、低於水位 3.2 / 3.0 秒、swap 195 / 142 MiB（重算本身也要記憶體）。
- 長對話被放出去的時間：watermark 兩個 seed 都是一段在 app 開啟前、一段在 app 開啟期間；drop 兩段都在 app 開啟前。

**分段**（只算 WildChat 回合；壓力前 → 壓力中 → 解除後）：

| | TTFT 中位數 (s) | goodput (回合/分) | 壓力中低於水位 (s) | 壓力中 swap (MiB) | 恢復 (s) |
|---|---|---|---|---|---|
| watermark s1 | 4.09 → 4.80 → 2.46 | 6.3 → 10.1 → 9.5 | 6.3 | 573 | 22.4 |
| drop s1 | 4.80 → 13.77 → 4.83 | 4.3 → 1.2 → 1.5 | 7.0 | 716 | 187.0 |
| watermark s2 | 3.79 → 3.68 → 3.83 | 6.7 → 11.3 → 10.4 | 7.0 | 0 | 19.6 |
| drop s2 | 3.78 → 12.03 → 11.08 | 6.7 → 1.2 → 1.2 | 4.0 | 144 | 96.4 |
| KVThrift s1 / s2 | 3.95 → 4.42 → 3.18 / 3.86 → 3.71 → 4.29 | 6.0 → 9.5 → 9.2 / 6.7 → 11.3 → 8.8 | 4.2 / 8.0 | 706 / 0 | 26.5 / 22.5 |
| mzCache s2 | 3.86 → 3.65 → 4.05 | 6.7 → 11.3 → 10.1 | 10.0 | 182 | 24.2 |

TPOT 中位數在所有存活的策略都是 77–82 ms；vLLM-Metal 是 102–112 ms。

**判定**：
1. **讀回比重算快：成立（兩個 seed）。** watermark 回訪 TTFT 中位數 2.87 秒，drop 34.6 秒（約 12 倍）；watermark 都是讀回、drop 都是重算。7.20 判定 1 也成立：解除後與壓力前 TTFT 的比值 watermark 0.60 / 1.01、drop 1.01 / 2.93；恢復時間 watermark 22.4 / 19.6 秒，drop 187 / 96 秒。
2. **保護不變差：部分成立。** 壓力中 swap：watermark 573 / 0 MiB，drop 716 / 144 MiB（成立）。低於水位秒數：seed 1 6.3 vs 7.0 秒（成立），seed 2 7.0 vs 4.0 秒（175%，不成立）。壓力中實際釋放量：watermark 3753 / 3120 MiB，drop 1146 / 1387 MiB；drop 的引擎大部分時間在重算（壓力中只完成 6–8 個回合，watermark 17–19 個），KV 長得慢。
3. 描述：沒有釋放 KV 的 No release 和 vLLM-Metal 都在 app 關閉前碰到 swap 上限；mzCache 式 seed 1 也是。我們的三種 watermark 變體在兩個 seed 都撐過壓力並在解除後恢復。

**以「我們的方法 = Watermark + KVThrift」重讀 7.21**（2026-11-30，命名更正；判定原本以 watermark only 對 drop 寫下，下面是同一批資料對我們的方法的比較，屬於事後比較）：
- **回訪**：我們的方法 2.45、4.89 / 2.71、2.97 秒，drop 34.9、34.2 / 35.2、34.1 秒。seed 1 有一段被 KVThrift 判定丟掉 32 MiB（V ≤ 0），回訪重算 256 tokens，TTFT 4.89 秒，仍比整段重算快 7 倍。
- **恢復**：26.5 / 22.5 秒；drop 187 / 96 秒；watermark only 22.4 / 19.6 秒。
- **壓力中保護**：低於水位 4.2 / 8.0 秒（drop 7.0 / 4.0，watermark only 6.3 / 7.0）；swap 706 / 0 MiB（drop 716 / 144，watermark only 573 / 0）。seed 2 的低於水位秒數同樣比 drop 多。
- **SSD 寫入**（整場）：seed 1 2294 MiB、seed 2 4237 MiB；watermark only 3637、4712 MiB，少 37%、10%。
- 圖表與文件的命名已改：`Ours (Watermark + KVThrift)`、`Watermark only`（消融）、`Watermark, drop`（消融）。

### 7.22 Agentic 測試：所有請求跑完要多久（2026-11-30，執行前寫下）

**問題**：聊天的請求跟著時間走，所以用固定時間比；agent 的一個任務是一串前後相依的 LLM 步驟（LLM 決定動作 → 執行工具 → 結果加進 context → 下一步），使用者在乎的是**任務多久做完**。所以這組固定一批任務、跑到全部完成，比完成時間。

**工作負載**（`agent_trace.py`，`run_real --workload swe-agent`）：
- 資料：`data/swe_agent` 分片中由 **swe-agent-llama-8b** 產生的 511 條 SWE-agent 軌跡（tokenizer 與我們的模型相同）。挑 8–12 個 LLM 步驟、最後的 prompt 不超過 6,144 tokens 者，依 instance id 排序後用 seed 洗牌，每個 issue 只取一條，取前 `--agents` 條（預設 4）。
- 第 k 步的 prompt = 系統提示 + issue + 前 k−1 步的回覆與工具輸出（chat template），每一步都延伸前一步；KV 裡是錄下的回覆（和 WildChat 重播相同）。生成 min(錄下的回覆長度, `--gen-cap` 64) 個 token。
- 工具時間：資料沒有時間戳，**依指令類型估計**（`TOOL_S`：檢視 0.3 s、編輯 1 s、搜尋 1.5 s、執行腳本 4 s、pytest 20 s、pip 25 s、網路 5 s、submit 0；對數常態 σ = 0.5，限制在 0.2–60 s，每個 (seed, agent, 步驟) 固定）。這是模型，不是量測。
- 所有 agent 同時開始；引擎一次處理一個請求，哪個 agent 的工具先回來就先處理；全部 agent 做完最後一步，引擎結束，這次執行就結束（meta `agents_done`）。
- 所有 agent 的開頭是同一份 SWE-agent 系統提示（約 2k tokens），前幾個 column 是共用前綴，和真實伺服器的 prefix caching 一樣。
- KVThrift 的回訪模型改用這次執行的工具時間擬合（每個 agent 結束一次，H = 180 s），而不是 WildChat 的回覆間隔。

**規模**（8B）：每個 seed 4 個 agent，每個 8–12 步、2.0–2.5k → 3.9–5.9k tokens（KV 490–730 MiB），合計約 2.6 GiB。工具時間合計每個 agent 10–21 s，引擎時間是主要部分；預估每次 6–8 分鐘。

**壓力**：另一個 app 從第 120 秒以 50 MiB/s 長到 2 GiB，維持 60 秒後關閉；`--window-s 900` 只是上限，正常情況下 agent 做完就結束；swap 安全停止 2 GiB。

**指標**（`agent_report.py`）：每個 agent 的完成時間（第一個請求送出 → 最後一步的最後一個 token），拆成引擎服務時間、排隊時間、工具時間；makespan（四個都做完）；讀回量、重算 tokens、swap、SSD 寫入。圖：每次執行一列、每個 agent 一條的關鍵路徑圖（每一步一段，依讀回／重算上色），以及 makespan 圖。

**事先寫下的判定**（seed 1、2）：
1. **我們的方法 vs 全部丟掉**：makespan 比 drop all 短，兩個 seed 都成立；drop all 的重算 tokens > 0。
2. **我們的方法 vs No release、vLLM-Metal**：兩個 seed 都要做完（`agents_done`）。對方若因 swap 安全停止而沒做完，記為「沒做完」，我們的方法做完就算這一項成立；兩邊都做完就比 makespan 和 swap。
3. **KVThrift vs 全部存 SSD**：makespan 相差不超過 10%（agent 幾乎一定會回來，預期 KVThrift 幾乎全部存起來，兩者接近）。SSD 寫入只描述。
4. mzCache 式只描述。

**報表的合格條件（2026-11-30，第二次審查，任何 8B 執行之前）**：
- `agent_report` 分開記錄：`all_steps_ok`（每個 agent 的每一步都成功、沒有安全停止）、`gen_exact`（每一步實際生成數**等於**計畫，多或少都算不符）、`valid`（起始狀態合格，例如 swap < 1 GiB）。三者都成立才是 `comparable`；只有 comparable 的執行給 `makespan_s` 和平均完成時間，並畫進圖。其他執行保留 `raw_makespan_s` 與 `excluded_because`，只當接線證據；關鍵路徑圖預設不畫，`--include-excluded` 才畫並在標題標 `[EXCLUDED]`。驗證：起始 swap 2.7 GiB 的 1B 執行被排除（invalid start）；把一步的生成數加 1，`gen_exact = False` 並被排除。
- **一份凍結的回訪模型**：KVThrift 的回訪模型排除 seed 1、2 所有測試 issue（`--return-model-seeds 1 2`，5 個 issue），用 seed 0 的工具時間抽樣，在其餘 333 條 swe-agent-llama-8b 軌跡（11,267 個工具間隔）上擬合；兩個 seed 用的是同一份模型（已核對擬合資料完全相同）。注意：兩個 seed 選到的 issue 有 3 個重疊（同一個 issue 的不同軌跡），因為 8–12 步、≤ 6,144 tokens 的候選不多。

**8B 校準第 1 次**（我們的方法、seed 1；`agent/20261201T005108Z_…_agents4_r1`，commit df85bf6）：
- ✅ 起始 swap 0；✅ app（第 120–221 秒）開啟時 4 個 agent 都在執行；✅ 有讀回（共 6.9 GiB，沒有重算）；✅ 每一步生成數都等於計畫。
- ❌ **沒做完**：第 340 秒 swap 寫出 2,167 MiB 碰到安全停止（app 已在第 221 秒關閉）；完成 34/42 步，只有 1/4 個 agent 做完；不可比較（`comparable = False`）。
- **發現：agent 輪流執行時 KV 一直被搬進搬出。** 4 個 agent 輪流使用引擎，一個 agent 的兩步之間，其他 3 個 agent 各跑一步，它就變成最久沒用的而被放出去；下一步再把它讀回。34 步共讀回 6.9 GiB（每步中位數 176 MiB，約是該 agent KV 的 58%）。
- **watermark 要不到記憶體**：34 次釋放共要求 19.8 GiB，實際只放出 8.4 GiB。記憶體中可放的 KV 最多只有約 1.2 GiB（4 個 agent 的 KV，扣掉正在跑的），遠小於 app 的 2 GiB；不足的部分只能由 macOS swap。
- **app 關閉後 swap 仍在增加**（第 280–345 秒由 948 增到 2,167 MiB）：context 長到 4.4–5.7k tokens 後，每一步的暫存記憶體和讀回的舊 KV 都沒有算進 N（已知限制：T 固定 512 MiB，讀回的量不在 N 裡），行程 footprint 由約 6.4 升到 7.6 GiB。
- 結論：照原設定，連我們的方法都做不完，無法做固定工作量的比較。要改設定（降低負載或放寬 swap 上限）後重新校準，這屬於設定變更，判定不變。

**設定變更（2026-11-30，看過校準第 1 次之後、任何其他策略執行之前）**：swap 安全停止由 2 GiB 放寬到 **8 GiB**（`--max-swapout-mib 8192`），其他設定不變（4 個 agent、context ≤ 6,144 tokens、app 2 GiB）。理由：校準第 1 次顯示，在這個負載下可釋放的 KV（約 1.2 GiB）補不了 app 的 2 GiB，2 GiB 的上限讓連我們的方法都做不完，無法做固定工作量的比較。判定 2、3 不變；swap 寫出量照常記錄，作為對整台機器影響的指標。critical 壓力與取樣中斷的安全停止保留。每次執行後都要重開機（swap 可能寫到數 GiB）。

**8B 校準第 2 次**（我們的方法、seed 1、swap 上限 8 GiB；`agent/20261201T012418Z_…_agents4_r1`，commit 2eb7f9b）：**通過，可比較**。起始 swap 0；app 第 120–221 秒，4 個 agent 都在執行；42/42 步全部成功，生成數全部等於計畫。makespan **430.8 s**、平均完成 389.5 s；4 個 agent 的排隊時間 227–302 s，遠大於工具時間 10–21 s。讀回 6.6 GiB、重算 2,304 tokens（agent 1 有 KV 被 KVThrift 丟掉）；SSD 寫入 1.8 GiB；swap 寫出 2,565 MiB，其中 1.6 GiB 是 app 關閉後（第 300–400 秒，context 長到 5–6k tokens 時）寫出的。

**Seed 1 配對：全部存 SSD**（`agent/20261201T020912Z_…`，commit c3ac2ab，起始 swap 0，42/42 步、生成數全部相符，可比較）：

| | 我們的方法 | 全部存 SSD |
|---|---|---|
| makespan | 430.8 s | 408.6 s |
| 平均完成時間 | 389.5 s | 372.9 s |
| 讀回 | 6.6 GiB | 7.0 GiB |
| 重算 tokens | 2,304 | 0 |
| SSD 寫入 | 1.8 GiB | 2.5 GiB（我們少 27%） |
| swap 寫出 | 2,565 MiB | 2,284 MiB（我們多 12%） |

- 判定 3（seed 1）**成立**：makespan 差 +5.4%，在 10% 以內。
- 差距幾乎全來自 agent 1：KVThrift 丟掉它的部分 KV，回訪時重算 2,304 tokens，服務時間 137.5 vs 111.6 s，完成時間慢 22 s；其他 3 個 agent 的完成時間差在 1–23 s 內，且來自排隊順序。
- agent 幾乎一定會回來，丟掉 KV 只會付出重算的代價；KVThrift 省下 27% 的 SSD 寫入，代價是 5% 的 makespan。

**修訂（2026-11-30，任何 8B 執行之前）**：不跑「全部丟掉」，判定 1 取消。理由：存 SSD vs 丟掉在壓力解除實驗（7.21）已經量過（回訪讀回 2.8 s vs 重算 34.6 s）；agent 的 context 是 4–6k tokens，依 α = 7.84 ms/token，每次重算約 30–45 s，結果可以預期，不值得佔用執行時間。這組只比我們的方法、全部存 SSD、No release、vLLM-Metal（mzCache 式選做）。

**1B plumbing**（2 個 agent、R = 7000 MiB 強迫釋放、app 256 MiB）：第一次開始時 swap 只有 78.9 MiB，是執行中新寫出 1,084 MiB swap 才碰到 1 GiB 上限而停止（更正：先前寫成「機器已有 2.8 GB swap」有誤）。放寬到 8 GiB 後的兩次，開始時 swap 是 2.8 / 2.7 GiB，被標為 `valid: false`，只能當接線證據。兩個 agent 分別 10、9 步都做完；讀回約 1.4 GiB、沒有重算；第二個 agent 的第一步讀回了第一個 agent 已放出的共用系統提示。

**正式執行前的修正（2026-11-30，審查意見）**：
- **完成的判準**：`run_real` 只記 `client_finished`（client 沒有工作了）；「做完」改由 `agent_report` 判斷：`agents_plan.csv`（workload 寫下每個 agent 的預定步驟、工具時間、要生成的 token 數）裡每一步都成功服務，才算這個 agent 完成。vLLM 的請求失敗後，該 agent 停止（下一步依賴這一步），不再往下推進。模擬刪掉最後一步：報表正確顯示 1/2 完成、不給 makespan。
- **時間的起點**：四個 agent 同時到達；完成時間從共同到達（這次執行的第一個請求）算到最後一步的最後一個 token，第一步之前的排隊也計入。工具時間加總每一步之前的工具等待（先前漏掉最後一步之前那段）。1B 重跑：第二個 agent 完成 46.14 s = 服務 17.12 + 排隊 11.46 + 工具 17.56 s。
- **生成長度一致**：MLX 生成時不在 EOS 停止（`stop=False`），vLLM 送 `ignore_eos`；報表逐步核對實際生成數與預定數（`short_gens`，1B 為 0）。
- **回訪模型不偷看測試資料**：KVThrift 的回訪模型改用**沒有被重播的其他 swe-agent-llama-8b 軌跡**的工具時間擬合（同一張工具時間表、同一個 seed），不再用這次測試的 agent 自己的工具時間。工具時間表本身是同一個模型，所以這仍是「已知工作負載類型」的結果；要主張能推廣到新的 agent 框架，需要用不同來源的軌跡擬合、凍結後再測。

### 7.22 結果（2026-12-01，8B、swap 上限 8 GiB、seed 1、2）

報表：`results/agent_reports/20261201T142521Z_1b_agent_report`。10 次執行起始 swap 皆為 0、`valid`；除 vLLM-Metal seed 1 外都是 42/42 步、生成數全部相符（`comparable`）。

| 策略 | makespan s1 / s2 (s) | 平均完成 s1 / s2 (s) | 讀回 (GiB) | 重算 tokens | swap 寫出 (MiB) | SSD 寫入 (GiB) |
|---|---|---|---|---|---|---|
| 我們的方法 | 430.8 / 435.9 | 389.5 / 423.8 | 6.5 / 8.9 | 2,304 / 2,816 | 2,565 / 2,507 | 1.8 / 2.7 |
| 全部存 SSD | 408.6 / 412.2 | 372.9 / 400.8 | 6.8 / 8.5 | 0 / 0 | 2,284 / 1,424 | 2.4 / 2.9 |
| No release | **402.6 / 406.5** | 367.7 / 396.0 | 0 | 0 | 2,651 / 2,196 | 0 |
| vLLM-Metal | 未完成 / 548.5 | — / 523.2 | — | — | 1,390（停止）/ 2,034 | 0 |
| mzCache 式 | 408.6 / 411.7 | 371.9 / 401.2 | 0.5 / 1.6 | 0 | 1,661 / 2,768 | 0.6 / 0.8 |

vLLM-Metal seed 1 在第 13 步（0/4 個 agent 完成）因系統壓力到 critical 而停止。

**判定**：
- 判定 3（KVThrift vs 全部存 SSD，makespan 差 ≤ 10%）：**成立**（+5.4%、+5.7%）。差距來自 KVThrift 丟掉部分 KV 後的重算（2,304 / 2,816 tokens）；SSD 寫入少 27% / 7%，swap 多 12% / 76%。
- 判定 2（我們的方法要做完）：**成立**，兩個 seed 都 4/4。vLLM-Metal seed 1 沒做完；seed 2 做完但 makespan 548.5 s，我們的方法快 21%。**No release 在 8 GiB 上限下也做完，而且 makespan 最短**：我們的方法慢 7.0% / 7.2%，swap 相差 −3% / +14%。
- 描述：mzCache 式的 makespan 與全部存 SSD 相同，釋放少、讀回少。

**解讀**：agent 負載下，KV 幾乎一直在用（4 個 agent 輪流，每個 agent 每 30–40 秒就回來），而且可釋放的 KV（約 1–1.5 GiB）比 app 的 2 GiB 少。主動釋放只換來讀回（6.5–8.9 GiB）的額外時間，沒有減少 swap；不釋放、讓 macOS 處理反而最快。這和聊天負載相反（7.21：KV 閒置久、壓力解除後回來，讀回比重算快 12 倍）。**主動 offload 的效益取決於 KV 閒置多久**：KV 很快就會再用時，釋放它沒有好處。改進方向：依引擎佇列決定放誰（已在排隊的 agent 不放）。

**保護其他程式的指標（app 開啟期間，事後分析）**：

| 策略 | 低於 F + R 的秒數 s1 / s2 | app 開啟期間 swap (MiB) | 整場 swap (MiB) | app 開啟前已釋放 (MiB) | 釋放次數 |
|---|---|---|---|---|---|
| 全部存 SSD | **39.8 / 24.8** | **597 / 516** | 2,284 / 1,424 | 1,611 / 1,948 | 19 / 25 |
| 我們的方法 | 63.5 / 52.8 | 867 / 1,007 | 2,565 / 2,507 | 2,246 / 2,311 | 28 / 33 |
| mzCache 式 | 68.0 / 55.0 | 980 / 1,270 | 1,661 / 2,768 | 0 / 0 | 3 / 8 |
| No release | 83.8 / 56.2 | 2,146 / 1,945 | 2,651 / 2,196 | 0 | 0 |

- 和 mzCache 式比，我們的方法在 makespan（+5–6%）、讀回（6.5–8.9 vs 0.5–1.6 GiB）、SSD 寫入（1.8–2.7 vs 0.6–0.9 GiB）都比較差；app 開啟期間的保護只略好（swap −12% / −21%，低於水位的秒數 −7% / −4%）。mzCache 式只在 macOS 壓力等級升高時釋放（全場 3–8 次），行為接近 No release。
- **watermark 本身有保護效果，KVThrift 的評分在 agent 負載下反而變差**：同一個 watermark 的全部存 SSD，app 開啟期間 swap 只有 597 / 516 MiB、低於水位 40 / 25 s，是所有策略中最好的。
- **我們的方法在 app 開啟前就已釋放 2.2–2.3 GiB**：8B 加 4 個 agent 時，機器本來就在水位附近，watermark 一直要求釋放，造成 KV 反覆搬進搬出。
- 整場 swap 各策略都在 1.4–2.8 GiB，大部分發生在 app 關閉後 context 變長時（prefill 暫存與讀回的 KV 沒有算進 N）。

**為什麼我們的方法只在最後重算一次**（seed 1，事後分析）：整場只有一次丟棄，在第 342 秒。
- KVThrift 只對「還沒有 SSD 副本」的 KV 決定存或丟。已讀回過的 KV 仍保留 SSD 副本，再放出時不用寫入（W = 0），一定存著，所以前面幾乎都是讀回。釋放依每 byte 預期損失由小到大，這些有副本的 KV 會先被放。
- 第 342 秒那次要求釋放 1,345 MiB（全場最大，context 已長到 5–6k tokens），有副本的 KV 不夠，輪到 agent 1 最近幾步新長出、還沒寫過的 column。
- agent 1 當時已閒置 26 秒（其實是在佇列中等引擎）。回訪模型用工具時間擬合（中位數 1.1 s、90% 在 3.9 s 內），閒置 26 秒時 p = 0.05，模型認為它多半已經結束；寫入價格也已升到 6.45 s/GiB。V = p(c − r) − W < 0，丟掉 305 MiB（11 個 column），下一步（第 357 秒）重算 2,304 tokens。
- 根本原因：回訪模型把「在佇列中等引擎」當成閒置，不知道 agent 已經準備好、只是在排隊。

### 7.24 對其他程式的實際影響（2026-12-01，事後分析，沒有新執行）

swap 寫出量和低於水位的時間只是代理指標。直接量到的傷害有兩種：另一個 app 每秒隨機存取自己 500 個頁面的延遲（`app.csv`），以及閒置的受害程式每 20 秒回來存取 2,000 個頁面的延遲（`returns.csv`；它還有 1 GiB 冷資料，`victim.csv` 記錄被壓縮的量）。「慢」= 單次存取 > 1 ms。

| 實驗 | app 的回合中 p99 > 1 ms | app 的慢存取 | 受害程式回來時的慢存取 | 受害程式被壓縮的記憶體 |
|---|---|---|---|---|
| 壓力解除（聊天），app 開啟期間 | 所有策略 0 | 0–52（store all s1 有一次 70 ms 的尖峰），各策略沒有一致的高低 | 0–3,025，同一策略兩個 seed 就差到上千（我們的方法 1,455 / 5；mzCache 式 1,910 / 3,025；No release 951 / 1,541） | 所有策略都約 0.8–1.1 GiB |
| Agent，app 開啟期間（排除第一次 2 GiB 上限的校準） | 0–2 | 1–73 | 2–1,896 | 所有策略都約 1.0–1.1 GiB |

- **直接量到的傷害很小，也分不出策略**：app 的存取幾乎從不超過 1 ms；受害程式的慢存取雜訊太大（同一策略兩個 seed 相差上千次），兩個 seed 無法做結論。
- **受害程式的冷資料在每個策略下都被壓縮了約 1 GiB**：macOS 會壓縮閒置記憶體，不管我們放不放 KV；解壓縮只要幾微秒，所以很少超過 1 ms。真正的毫秒級停頓只在讀到被 swap 出去的頁面時發生。
- 目前唯一較清楚的直接證據在正式輪（app 長到 3 GiB、一直開著）：恢復期受害程式 > 1 ms 的存取 none 1,681 / 686 → watermark 348 / 296（7.9）；mzCache 式 868 / 980（7.13）。
- **報告的說法**：我們減少了 macOS swap 和低於水位的時間；在這些實驗設定下，另一個 app 與閒置程式量到的延遲傷害都很小，策略之間沒有穩定的差別。要證明對使用者有感的好處，需要對延遲敏感、而且在壓力期間大量存取記憶體的程式（例如瀏覽器跑 Speedometer、app 啟動時間），以及更多 seed。

### 7.23 Test B：拿回 KV 的成本（restore sweep，2026-12-01）

`results/20261201T141353Z_1b_restore_sweep_Llama-3.1-8B`（8B、起始 swap 0、commit 686e7ed、每點 3 次、中位數）。

| context | 0% 留在記憶體：讀回 / 重算 | 25%：讀回 / 重算 | 50%：讀回 / 重算 | 全部在記憶體 |
|---|---|---|---|---|
| 2,048 | 0.42 s（271 MiB）/ 18.0 s（2,165 tokens） | 0.42 / 13.7 s | 0.41 / 9.3 s | 0.33 s |
| 4,096 | 0.46 s（527 MiB）/ 35.8 s（4,213 tokens） | 0.46 / 27.6 s | 0.47 / 19.2 s | 0.36 s |
| 8,192 | 0.58 s（1,039 MiB）/ 未測 | 0.59 s | 0.61 s | 0.43 s |

- **讀回幾乎不隨讀回量增加**：讀 1 GiB 只比全部在記憶體多 0.15 s，讀取和 prefill 重疊，stall 只有 1–4 ms。
- **重算和要重算的 token 數成正比**：每 token 約 8.5 ms，4,096 tokens 全部重算要 35.8 s，和 7.21 的回訪重算（34.6 s）一致。
- **75% 這個點無效**：雖然放出了約 25% 的 KV（4,096 時約 130 MiB），下一輪在 drop 的 3 次和 store 的 2/3 次都沒有讀回、也沒有重算，表示放出去的那部分不在下一輪的路徑上；原因待查，這個點不採用。全部在記憶體的第 1 次包含暖機（1.4–1.6 s），中位數不受影響。

## 5. Plumbing（2026-11-28）

1B 模型、基準 10 s、施壓 20 s：20 秒內 25 輪、KV 增加到 331 MiB，所有輸出檔都在，`dataset.load_run` 與 `confirm.py --primary llm` 都能讀。沒有傷害（預期中）。
