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
- **1b**：用 1a 的機率決定開始／解除門檻、需要連續幾次、取樣頻率；同時選 T。
- **1c**：其他程式的 page-in 什麼時候看得到（受害程式的記憶體被壓縮 vs 被 swap）。

## 執行紀錄

| 日期 | 執行 | commit | 結果 | 備註 |
|---|---|---|---|---|
