# 實驗一：壓力分數的定義

這個資料夾專門記錄「壓力分數（pressure score）怎麼定義」的實驗：設計、決定、每次執行的紀錄。
程式放在這裡，每次執行的結果寫到 `results/<UTC 時間>_<名稱>/`（含 `meta.json` 與 CSV）。

## 為什麼要重做

目前的分數（`mzmac/thrift/pressure.py`）的分母與權重都是手訂的：

| 項目 | 目前寫法 | 來源 |
|---|---|---|
| swap-out | `min(1, swapout / 8 MiB/s)` | 手訂 |
| 壓縮 | `0.6 × min(1, compress / 20000 頁/s)` | 手訂 |
| 解壓 | `0.8 × min(1, decompress / 8000 頁/s)` | 一次 dry run 的猜測 |
| level | normal 0、warning 0.5（flow ≥ 0.3 時 0.7）、critical 1 | 手訂 |
| avail | `0.6 × min(1, 2 × max(0, (0.08 − avail) / 0.08))` | 手訂 |
| 背景 page-in | `max(min(1, 前景/200), 0.6 × min(1, 其他/2000))` | 程式註解：尚未校準 |
| 門檻 | 開始 0.6、解除 0.3 | 手訂 |

反證：`Mac_mzcache/results/exp9_signal_dryrun.csv`（沒有任何負載的基準期）裡，
機器停在 warning，壓縮 0–25,900 頁/s、解壓 480–10,900 頁/s，分數一直是 0.7，高於開始門檻 0.6。
也就是說，閒置的機器就會觸發釋放。

注意：裝置 profile 裡的 `comp_bps`／`decomp_bps`（8B：1.02／2.63 GB/s）是**我們自己 q8 kernel
的速度**，用在 policy 的還原成本，和分數裡 macOS 壓縮器的頁數速率是兩回事。

## 新定義

在時間 t，用當下（和過去幾秒）的訊號 x_t，預測另一個程式在接下來 T 秒內會不會被拖慢：

    H_t = 1  如果受害程式在 (t, t+T] 內出現傷害，否則 0
    score_t = P(H_t = 1 | x_t)

- **執行時**不知道未來，所以 score 是預測值。
- **實驗時**知道：受害程式自己記錄每一秒的延遲，事後就能替每個時間點標上 H_t。
  用「t 時的訊號」對「t 之後的傷害」做監督式學習，等同天氣預報用過去的觀測擬合「明天會不會下雨」。
- **傷害**：受害程式「卡住等記憶體」的程度超過門檻。對應 Linux PSI（pressure stall information）
  的想法，也就是以「程式因為記憶體而停住的時間」定義壓力。macOS 沒有 PSI，所以用一個受害程式從外面量。
  具體門檻（例如每秒 p99 存取延遲 > 自己基準值的 k 倍，或每秒停住的時間 > s ms）在 1a 決定。

## 量測方式（都不需要 sudo）

| 訊號 | 來源 | 單位 |
|---|---|---|
| level | `sysctl kern.memorystatus_vm_pressure_level` | 1／2／4 |
| swap-out、壓縮、解壓 | `host_statistics64` 累計值，取兩次差 | 頁/s（1 頁 16 KiB） |
| avail | `(free + inactive) × 頁大小 / 總記憶體`（2026-11-27 修正：原本多加了 speculative，但它已經算在 free 裡） | 比例 |
| swap 使用量 | `sysctl vm.swapusage` | bytes |
| 各程式 page-in | `proc_pid_rusage`（只看得到同一個使用者的程式） | 次/s |
| 受害程式自己 | 存取延遲、自己被壓縮的 bytes（`task_vm_info`） | µs、bytes |

實驗只記錄**原始值**；舊公式只在分析時當成一個對照組，不參與擬合。

## 子實驗

- **1a**：每個訊號對「未來 T 秒內的傷害」的預測能力與領先時間；在控制組（stress-ng＋計時程式）擬合機率模型，
  在真實組（WildChat 重播、編譯開源專案＋Speedometer 3）驗證。詳見 [1a_design.md](1a_design.md)。
  真實組第一版（MLX 8B 引擎服務公開的 WildChat 對話）見 [real.md](real.md)。
- **1b**：用 1a 的機率決定開始／解除門檻、需要連續幾次、取樣頻率；同時選 T。
- **1c**：其他程式的 page-in 什麼時候看得到（受害程式的記憶體被壓縮 vs 被 swap）。

## 程式與執行方式（控制組）

| 檔案 | 作用 |
|---|---|
| `sampler.py` | 每 0.25 秒記錄系統原始計數（唯一固定讀 `host_statistics64` 的程式） |
| `victim.py` | 計時程式：記錄每一次記憶體存取的延遲 |
| `pressure.py` | 依型態啟動／停止壓力程序（step、ramp、burst、saw、cpu、none） |
| `hog.py` | 不可壓縮的壓力：每個實例用亂數填 256 MiB 後閒置（`--method random`，預設） |
| `run_control.py` | 單次執行（約 105 秒）：前置檢查、三個階段、安全停止、`meta.json` |
| `labels.py`、`features.py` | 標記（首次變慢）與特徵（速率、水位、變化率、舊分數兩版） |
| `dataset.py`、`evaluate.py` | 讀入所有執行；以整次執行切分驗證、決策點的提早預警率 |
| `analyze.py` | 五項分析、新舊比較、最後的公式、圖表（每張圖旁邊都有 CSV） |

測試：`python -m tests.test_pressure_score`（不需要模型，約 2 秒）。

所有指令都在 `prototype/` 底下執行，Python 用 `../.venv/bin/python`。

1. **準備**：接電源、重新開機、只開 Terminal。swap 超過 1 GiB 的執行會被標成不合格。
2. **第一次（確認流程與壓力量）**：

       ../.venv/bin/python -m pressure_score.run_control --shape ramp --method random --target-frac 1.0 --victim-mib 1024 --victim-data mixed --rep 1

   看 `fig_timeline` 確認：壓力有上去、受害程式有變慢、沒有被安全機制提早停止。
   如果一直沒變慢就把 `--target-frac` 調高，太早被停就調低。
3. **對照組**（每天各 2 次）：`--shape none` 與 `--shape cpu`。
4. **全部組合**：4 型態 × 2 壓力資料 × 2 受害大小 × 2 受害資料 × 3 次，每次約 105 秒。
   **自動依序跑完**（2026-11-27 起建議用這個）：

       ../.venv/bin/python -m pressure_score.run_batch --dry-run     # 看計畫與進度
       ../.venv/bin/python -m pressure_score.run_batch               # 開始／接續

   計畫共 35 次（主實驗：random × 4 型態 × 受害程式 mixed／random × 3 次；對照組：none、cpu、random f0.8 各 3 次，lfsr32 step f1.2 兩次），以固定的亂數順序穿插，已經有合格結果的組合會自動略過。每次開始前檢查：swap 超過 4 GiB 就停下來請你重開機，重開後執行同一個指令會從停下的地方接著跑；沒接電源也會停。每次之間等 15 秒讓機器穩定。按 Ctrl-C 會乾淨地停掉目前這一次。
5. **分析**（可以隨時對目前已有的執行跑）：

       ../.venv/bin/python -m pressure_score.analyze pressure_score/results

注意：根目錄的 `.gitignore` 會忽略所有 `results/` 資料夾，所以執行結果預設不會進 git；要保存時用 `git add -f`。

## 確認輪（2026-11-28 起）

設計見 [confirm.md](confirm.md)。第一批只能算探索結果：它的合格門檻被批次程式放寬成 4 GiB，而且選訊號和評估用的是同一批資料。所以公式和規則先凍結在 `frozen/candidates.json`，新資料只套用、不重新擬合。主要候選是等權重的 Z4（S1：avail、free、free 的 1 秒與 3 秒變化，各自的 z 分數取平均，不擬合權重），次要是 Z6 與三個 logistic 分數（S2–S5），只用 avail 的 logistic 分數（B_avail）是 H1b 的比較基準（2026-11-28 改定兩次，原因見 confirm.md 第 2 節）。

```
python -m pressure_score.freeze --check
python -m pressure_score.run_batch --plan stage0
python -m pressure_score.stage0
python -m pressure_score.run_batch --plan confirm --sudden-frac F --gradual-frac G
python -m pressure_score.confirm
```

## 執行紀錄

| 日期 | 執行 | commit | 結果 | 備註 |
|---|---|---|---|---|
| 2026-11-27 | ramp × zero-one × f1.0 × 1024 mixed（兩次）、none、cpu | ac6dcb7 | 四次都合格（開始時 swap 0）。zero-one 吃到 7.4／10 GB 仍然 level 1、swap-out 0：資料幾乎壓到零，壓力形同不存在。受害程式 1 GB 幾乎全被壓縮，但壓力期間 p99 反而下降；唯一的「首次變慢」出現在第 80 秒壓力解除時（大量解壓）。cpu 對照中受害程式 p99 從約 12 µs 降到 0.6 µs（推測是 CPU 維持高時脈） | 不能用來選訊號：只有 2 個事件，而且都不在壓力期間。下一步：改用 lfsr32 校準壓力量；傷害定義需要絕對下限（µs 等級的 p99 會隨 CPU 時脈變動 20 倍） |
| 2026-11-27 | ramp × lfsr32 × f0.8／1.0／1.2 × 1024 mixed | c176f4e | 三次都合格。stress-ng 吃到 5.7／9.6／11.4 GB，level 全程 1、swap-out 0。壓縮器在壓力結束時用 2.1／3.6／4.2 GB 裝了 5.2／9.8／12.0 GB（約 2.4–2.8 倍；zero-one 是 3.5–5.2 倍）：**lfsr32 也是可壓縮的**，連續的 LFSR 輸出很規律。受害程式 1 GB 幾乎全被壓縮，但沒有任何 1 秒視窗的 p99 超過 500 µs，也沒有任何一秒卡住超過 5 ms；最慢的單次存取 0.4／1.6／2.8 ms，隨壓力增加。恢復期 p99 約 52 µs（約為基準的 4 倍），是每次存取都要解壓的成本。free 降到 0.4%，avail（free + inactive）卻仍有 0.31–0.37，遠高於舊公式的 0.08 | 在這台 M1 上，可壓縮的壓力幾乎傷不到別的程式。要產生真正的傷害，需要不可壓縮的壓力，讓系統只能 swap。下一步：加入不可壓縮的壓力產生器；決定每次執行容許的 swap 寫入量；傷害定義加上絕對下限 |
| 2026-11-27 | ramp × random × f0.8／1.0／1.2 × 1024 mixed | e979280 | f0.8、f1.0 合格；f1.2 因開始時 swap 1130 MiB 不合格（f1.0 留下的）。f1.0、f1.2 在壓力期 53.5／44.8 秒時因累計 swap-out 超過 1 GiB 被安全停止。**第一次出現真實傷害**：f1.0 壓力期 17% 的 1 秒視窗 p99 > 1 ms，恢復期整段 p99 約 1.4 ms（受害程式的頁被換出到 swap）。f0.8 沒有 swap、沒有超過 1 ms 的視窗。f1.0 的順序：30–45 s free 從 0.28 降到 0.07 → 50 s free 到底（0.005）、開始壓縮、舊分數 0.23 → 52 s 壓縮 113k 頁/s、舊分數 0.6 → **54 s 受害程式開始變慢**、level 才變 2 → 55–56 s 開始 swap-out。受害程式自己的 page-in 全程 0（swap-in 經過壓縮器，不算 page-in，符合 1c 的假設）。壓縮比特徵受 swap 影響：被換出的壓縮片段仍算在壓縮器的原始頁數裡，比值跳到 7–13 倍 | 相對門檻（k=5）在沒有任何視窗超過 1 ms 的 f0.8 也找到 2 個「首次變慢」（解壓等級的變慢），建議改用絕對門檻。下一步：決定傷害定義與 swap 殘留的處理 |
| 2026-11-28 | 批次 31 次（random × step／ramp／burst／saw × 受害 mixed／random × 3；none、cpu、random f0.8 各 3；lfsr32 step f1.2 兩次），連同先前共 41 次 | c53912e | 40 次合格。分析 `20261128T020049Z_1a_analysis`（傷害 = 1 秒 p99 > 1 ms，31 個事件）與 `20261128T020133Z_1a_analysis`（相對 5 倍，45 個事件）。**絕對門檻**：巢狀驗證提早預警率 29%（誤報 9%），舊分數 9.7%（誤報 5%）；依型態 ramp 44%、saw 67%、burst 17%、step 0%（step／burst 在施壓後約 2 秒就變慢，2 秒前的決策點還沒有壓力）。free 在 6 輪外層驗證都被選中，是唯一拿掉後預警率下降的訊號（-0.10）；avail 與 free 相關 0.90；level、swap-out 的 AUC 0.29（在傷害之後才出現）；壓縮與解壓的 AUC < 0.5，拿掉壓縮反而提高預警率。none、cpu 沒有任何事件、也沒有誤報。**相對門檻**：每輪選的訊號都不同、AUC 約 0.55。lfsr32 step（突然的可壓縮壓力）也在約 1 秒後造成短暫傷害。**SSD**：41 次共寫 57.9 GiB swap；step／burst 每次 3.5–5 GB，超過 1 GiB 上限（停止太慢，已在 4ec0591 修正；突然施壓時執行程式本身也會被卡住，檢查會延遲） | 舊公式的核心（流量）在預測上無效甚至有害；free 是唯一穩定的關鍵訊號，但預測力有限。swap_used、comp_ratio 可能受「前幾次留下的 swap」影響，需要排除後重做 |
| 2026-11-28 | 重新分析（沒有新執行）：`20261128T172502Z_1a_avail_plus_x`、`20261128T173236Z_1a_deck_recheck` | 2942aa5 | 上面那筆的數字用的是 c629a30 之前的標籤。安全停止之後的資料不算以後：事件 31 → 28（被拿掉的 3 個都在安全停止之後，原本也都沒被抓到），只用 avail 9/28、留出誤報 10.7%（原本 4.8%）。avail + X：avail + free 11/28、誤報 8.3%；avail + compressor 9/28、誤報 4.6%；avail + swap_used 9/28、誤報 13.1%。拿掉測試裡已經沒有任何訊號拿掉後會變差（11 個全放只有 8/28，過度擬合）。舊標籤重算可完全重現組上簡報的數字 | 確認輪的候選改成 avail + free（主要）、avail + compressor、avail + free + compressor（次要），只用 avail 改當基準 |
| 2026-11-28 | 第 0 階段 12 次（4 型態 × 0.7／0.8／0.9），分析 `20261128T181914Z_1a_stage0` | b4d5373 | 漸進組 0.8 合格（ramp 649 MiB、45 s 變慢；saw 0 MiB、2 次變慢）。突發組依規則沒有合格的壓力量：step 只在 0.8 合格，burst 0.8 寫出 1137 MiB 在 23.8 s 安全停止（2.2 s 已變慢），只在 0.9 合格。壓力量會隨施壓前的可用記憶體浮動（burst 0.9 只開了 25 個實例） | 突發組也用 0.8，偏離規則的理由記在 confirm.md 3.1 |
| 2026-11-28 | 重新分析（沒有新執行）：等權重 z 分數 `20261128T194434Z_1a_simple_score` | 9f1e987 | 留出型態上：Z4（avail、free、free 的 1 秒與 3 秒變化）9/28、誤報 4.4%；Z6（6 個特徵）11/28、6.2%；logistic avail + free 11/28、8.3%；只看水位 1/28；只看速度 10/28、15.8%。Z4 在 ramp、saw 上誤報約 2–3%。free 用完之後 Z4 不會掉到 0 | 主要候選改成 Z4，logistic 版降為次要（S3） |
| 2026-11-28 | 真實組第二輪：MiB 缺口規則實測，8B 服務 WildChat，ABBA 4 次（none／deficit × seed 1、2），閒置後再回來的受害程式；分析 `20261128T221322Z_1a_policy_compare` | 8a47a3b | 共同時間內低於 F + R 的秒數 34.8 → 3.8、25.5 → 0.3；swap 寫出 1036 → 0、1038 → 0 MiB；首 token 延遲中位數 +1.7%、+2.9%；SSD 寫入 3.2 / 3.0 GiB；沒有重算。沒有規則的兩次在 128–146 秒碰到 swap 上限；有規則的 seed 1 跑完 485 秒沒有 swap。受害程式在兩種情況下都沒有受傷 | 符合 real.md 6 事先寫下的判定；其他程式是否因此變快仍未證明 |
