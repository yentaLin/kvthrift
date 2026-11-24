# D1 文獻核對、資料重算與後續政策設計

日期：2026-10-30（America/New_York）。本文件是設計提案，尚未實作政策模擬器，也未執行新的 MLX／壓力實驗。原有 H1 判定與量測有效性規則均未修改。

## 1. 建議的研究主張

在 16 GB 統一記憶體 Mac 上，KV 政策應在延遲與品質限制下，管理實際記憶體占用及整台裝置的寫入成本。值得驗證的機制是：**對閒置 KV 做選擇性保存與及時釋放，避免 LLM 快取的成本轉嫁給 OS 換頁與其他應用程式。**

這仍是待驗證假設。目前資料證明其他 app 受影響、部分情境有大量裝置寫入，尚未證明某個 KV 釋放政策能因果地減少這些成本。

不能把「壓力感知」「量化 KV」「預期重算收益／byte」「選擇性 SSD 寫入」各自當成新貢獻；以下文獻已有相關設計。可研究的差異是它們在多對話 Mac 上的組合、寫入歸屬與受害者保護，但不能據此宣稱文獻中完全沒有相近工作。

## 2. 核對的原始文獻

以下以連結指向的版本為準。SARIA、Gandalf 的來源是 2026-10-22 arXiv v1，不能直接視為已通過同儕審查的成果。

| 文獻與版本 | 核心方法及與我們的關係 | 可借用／不宜照搬 |
|---|---|---|
| [SARIA](https://arxiv.org/html/2610.31169v1)，§4.2 | 累積 DRAM eviction 與 request reuse 歷史，判斷是否值得持久化；不是單純第二次被請求才寫。 | 比較完整的 SARIA-style `E >= θE OR R >= θR` 基準。外部壓力會改變 eviction，但不代表此訊號必然無效，應用實驗判斷。 |
| [Gandalf](https://arxiv.org/html/2610.30791v1)，§3.3 | 用預期重算損失、SSD 寫入與替換成本決定 drop／move；依累積寫入預算調整成本。其重要優勢來自 full／linear attention 的不同重用型態。 | 借用決策架構。Llama-3.1-8B 是 full-attention，不能假設能得到混合模型上的同等改善；原文以閒置的 request 數估計 age，改成秒數需明列。 |
| [mzCache](https://arxiv.org/html/2609.01338v1)，§4–§7；MobiCom 2026 | 已研究多工外部壓力、彈性釋放與量化／儲存並行還原。釋放量由外部介面提供，Android 部署使用 callback 與固定百分點釋放。 | 最接近的多工文獻。可研究釋放量如何根據整體寫入與 app 干擾調整；不能聲稱先前方法全都只用固定記憶體預算。 |
| [JustFit](https://arxiv.org/html/2609.17475v1)，§2–§3 | MLX 上控制壓縮 KV、還原中間張量與元件同時存活的生命週期。 | 量化檔案縮小不等於執行期 peak footprint 同比縮小；需量真正釋放的記憶體與 staging peak。本文的常駐 pool 也提醒我們：歸還邏輯頁面不等於歸還 OS。 |
| [Marconi](https://arxiv.org/html/2411.19379v1)，§4 | 以重用可能性與省下的計算量相對記憶體成本，設計 admission／eviction。 | `expected saving / byte` 已有先例。對單一 dense 模型，需先確認這個分數是否真的比 recency／age 有更多區分力。 |
| [KVSwap](https://arxiv.org/html/2511.11907v1)，§3 | 磁碟保留完整 KV，以重要項目預測與 I/O 排程支援長上下文 decoding。 | 屬於 decode 期間的 token 級 KV 存取問題，與閒置對話的 prefix 保存不同。現在不優先改 attention／prefetch 路徑。 |
| [Dual-Blade](https://arxiv.org/html/2604.26557v1)，§III–IV | 邊緣裝置上的 page-cache／NVMe-direct 雙路徑，針對 page-cache thrashing 與儲存軟體成本。 | 必須正確歸類為 edge NVMe-direct offload。借用「page cache 本身有記憶體成本」的問題意識；不在 Mac 照搬 raw-LBA／kernel-bypass 路徑。 |
| [HCache](https://arxiv.org/html/2410.05004v1)，§3.2、§7；EuroSys 2025 | 存 intermediate hidden states，再投影重建 KV；論文原始分析以 MHA 為主。 | 先核對模型幾何。Llama-3.1-8B 的 GQA 讓原始 hidden state 不比 KV 小，不能直接套用論文的約減半結論。 |
| [Cake](https://arxiv.org/html/2410.03065v1)，§4 | 動態並行讀取既有 KV 與重新計算。 | 我們量到讀取已遠快於重算，初期優先處理保存／釋放決策；這是本平台的優先順序，不是證明 Cake 無效。 |

其他參考：[CHEOPS 2025 的 I/O characterization](https://research.vu.nl/en/publications/an-io-characterizing-study-of-offloading-llm-models-and-kv-caches/)可用於區分應用程式傳輸與 block-layer I/O；[Apple 的 LLM in a Flash](https://machinelearning.apple.com/research/efficient-large-language)主要針對權重串流，不宜列為直接的閒置 KV admission 基準。

工程基準也不能只放 write-all。[NVIDIA Dynamo v0.9.1 文件](https://docs.nvidia.com/dynamo/v-0-9-1/user-guides/kv-cache-offloading#ssd-lifespan-protection)已提供 CPU→disk frequency filter，並有 aging。這表示「第二次才寫」適合當基準，不足以單獨支撐新方法。

## 3. 本次重算的範圍與重現方式

程式：[analysis/d1_evidence.py](../analysis/d1_evidence.py)。輸出：[20261030_162258_d1_evidence](../results/20261030_162258_d1_evidence/)。

分析讀取既有 CSV／JSON，不 import MLX。計時資料只納入 `run_class == formal`、`validity == valid`、`prep_ok == true`。共產生 192 個 run／N／mode 分組；H1 四個 run 的 16 個 phase；端到端 117 對請求。缺少 `runs_validated.csv` 的兩個目錄明列於 `excluded_runs.csv`，未猜測有效性。

`meta.json` 記錄輸入檔 SHA-256 與口徑；`checks.csv` 記錄 H1 原始中位數和既有 summary 一致、117 對 prompt token 數一致。H1 沿用原先的 p99 判定；本文的 p50 是補充證據，並未替換預註冊門檻。

```bash
cd /Users/linyanda/Developer/CMU/llmsys/Project/profile/kv-profiling && uv run python -m analysis.d1_evidence
```

![D1 既有資料重算](../results/20261030_162258_d1_evidence/evidence.png)

## 4. 資料真正支持的設計判斷

### 4.1 Restore 的成本優勢很大，但不能省略固定成本

同一個正式 baseline（`20261025_132532_pressure_L0_wiredmax_recommended`），每格 5 次有效量測的中位數：

| N | Recompute TTFT | Cold restore TTFT | 加速比 |
|---|---|---|---|
| 256 | 2.050 s | 122.5 ms | 16.7× |
| 1024 | 8.019 s | 170.0 ms | 47.2× |
| 2048 | 16.227 s | 221.5 ms | 73.2× |

`kv_ready` 的 recompute 每 token 成本，N=256 約 7.68 ms，N=2048 約 7.87 ms，只差約 2.5%。對固定 bytes/token 的同一模型，重算收益／byte 因此近似常數。單純偏好較長對話不一定有效；age、真實重用、是否已由其他 tier 承接，更可能帶來區分力。

用同 run 的單次 reference write 成本除以 `recompute TTFT - cold TTFT`，粗略的純時間損益平衡重用率是 3.3%、1.9%、1.25%（N=256／1024／2048）。這不是已校準的政策門檻：write 只有單次、使用 nocache＋fullfsync，與引擎 buffered 路徑不同。它僅說明「一律 1.3%」省略了固定成本，也完全未計入記憶體干擾。

### 4.2 17× 寫讀比混合了不同 tier 的指標

`replay_summary.csv` 重算三個 rate 的 offload-on 計數：

| 計數 | 總量 | 意義 |
|---|---|---|
| GPU→CPU store | 4160 MiB | 引擎邏輯 offload 傳輸 |
| CPU→GPU load | 240 MiB | 回送 GPU，不保證來自檔案 tier |
| secondary tier write | 4160 MiB | 本設定唯一 secondary tier 是 fs；邏輯 job bytes |
| secondary tier read | 100 MiB | 檔案 tier 邏輯讀取；仍可能由 page cache 供應 |
| fs store gauge 的累計差值 | 3996 MiB | 淨占用變化，不是寫入累計值 |

4160/240 = 17.3；同 tier 邏輯 write/read 為 4160/100 = 41.6。兩者都不能稱為裝置實體寫讀比，也不能推成 94% 或 98% 寫入必然可以刪除。檔案寫入有去重，job bytes 未必等於實際 write syscall bytes。

已核對本機 vllm-metal `dafa052` 的 `fs_tier.py`，`vllm:kv_offload_fs_store_bytes` 明確是 gauge。上游 fs manager 用 block count × block size 回報 job bytes；`fs/io.py` 對既有檔案可跳過寫入。這次僅修正解讀，未改原始結果或引擎。

因此模擬器至少需要 active／resident KV、host pool、fs store 三個邏輯層，並記錄命中來自哪裡。GPU 與 CPU 的邏輯 pool 在 Mac 上共享實體 DRAM，不能當成互不相干的兩份容量。

### 4.3 Normal 與零 swapout 不代表其他 app 沒有受害

10/30 兩個有 compressed 欄位的 H1 run：

| Run | 推論時 victim p50／idle | p99／idle | 新增受害者 compressed | 推論期裝置寫入 | 壓力最高值 |
|---|---|---|---|---|---|
| 09:43 max_rec | 8.18× | 0.77× | 2.55 GiB | 38.9 MiB | normal |
| 09:47 wired 0 | 19.38× | 16.21× | 3.59 GiB | 1761.0 MiB | warning |

09:43 沒有 swapout，但已出現明顯 p50 增加。僅依 warning 或 swapout 啟動釋放，有可能漏掉這種干擾。可評估 compressor 成長／compression-decompression churn 作為額外訊號，但它們是全系統指標，尚未證明可可靠預測受害者延遲。

09:47 的 victim p50 在 model 卸載後仍是自身 idle 的 29.39×，與 00:11 run 的快速恢復不同。不能預設 model 卸載就代表所有 app 狀態已重設，也不能用這四個 run 判斷哪種 wiring 較好。

### 4.4 裝置寫入需要基準敏感度，不能直接做因果歸屬

09:47 的 idle、infer、unloaded 寫入速率分別是 13.22、23.41、0.42 MiB/s。若用前 idle 或後 unloaded 外推 75.23 s 的背景量，得到的「超額寫入」分別是約 766 與 1730 MiB。

這不是政策造成寫入的可信區間，而是背景選擇的敏感度。兩者差很大，支持實驗需有較穩定且前後都量的背景階段與交錯對照。現有 `device - pid - swapout` 的剩餘項也不應直接命名為已歸屬的「其他 app 寫入」：不同計數層、時間窗與 buffered I/O 都可能造成差異。

### 4.5 同一次開機也會變速

`20261029_160924_phase1_partial_8b` 中，N=1024 的 recompute `kv_ready` 在 rep 0／1 是 9.535／9.546 s，rep 3／4 是 7.976／7.979 s，下降約 16.4%；decode2 同時由約 95–98 ms 降到 77–78 ms。N=2048 的 rep 3 也有一次較慢觀測。

這些列仍保留原有效性；沒有以速度為由事後剔除。後續比較需要相鄰時間交錯與速度診斷；單靠同 boot 不足以保證速度相同。成本模型先用實測範圍的 lookup／插值，並帶快慢狀態敏感度，不從三個 N 擬合後外推到 16K。

### 4.6 量化可節省 byte，但品質、寫入路徑與執行期記憶體仍需驗證

N=2048 的檔案大小為 FP16 268,441,560 bytes、q8 142,624,166 bytes，約剩 53.1%。兩個不同 run 的 cold TTFT 分別為 221.5 與 173.2 ms，僅能視為跨 run 的參考，不能當成相鄰配對的因果加速結果。

q8 run 內，`recompute_last` 與一般 recompute 的 TTFT 是 15.188 與 16.259 s（約少 6.6%）。15.090 s 是前者的 `kv_ready`，不要混成 TTFT。64 步 top-1 一致率 100% 只涵蓋隨機輸入。

F4 每 16 KiB page 的 FP16 LZ4／LZFSE／ZLIB 空間節省是 0.10%／6.04%／7.29%。這支持測試應用程式量化，不足以推論 kernel WKdm 的精確壓縮率。Live 結果是系統層級且 payload 順序固定，不用來宣稱 q8 比 FP16 更容易引發 swap。

F2 在現有輪詢下觀察到 1–2 GiB array 經 clear_cache 約 18–49 ms 出現 footprint 下降；它不代表 vLLM 固定 pool 中釋放一個 slot 也會歸還相同實體記憶體。

### 4.7 WildChat 不是已知真實到達時間的 trace

抽查本機 shard 前 2048 筆對話，5830 則 user 訊息皆無時間戳，5830 則 assistant 訊息皆有。這是固定樣本的欄位檢查，不代表全資料統計。

[原始資料卡](https://huggingface.co/datasets/allenai/WildChat-1M#data-fields)確認：外層 timestamp 是最後一輪的時間；assistant timestamp 是後端收到完整回覆的時間。因此現有 `conversation.timestamp + turn * 60s` 既不是實際 session 起點，也不是真實請求到達時間。

assistant 完成時間之差包含使用者等待與下一輪服務時間，不能直接當 think time。可用來描述 completion-gap 分布，或在明列假設下做上下界敏感度。第一版政策評估建議使用真實文字／對話結構加可重現的合成排程，明確稱為 workload scenario。

既有線上 client 是 closed loop。117 對 prompt token 數雖一致，後續輪次的實際 send time 仍有差異：0.2 sessions/s 時絕對差中位數 1.66 s、最大 19.98 s；第一輪最大只約 5 ms。這會改變 cache 競爭，不可把兩組叫作完全相同的到達序列。

## 5. 建議方法：先驗證 PAR 的兩個決策

### 5.1 決定釋放多少實體記憶體

保留 active KV、prefill／restore 暫存空間及 in-flight write 所需空間；只從可回收的閒置 KV 釋放。以較快的壓力反應、較慢的恢復構成有遲滯的保留預算 M(t)。

第一版先比較固定 byte 上限、warning／swap 觸發，以及加入 compressor churn 的觸發方式，不同時加入一堆自適應參數。候選輪詢週期 100 ms 與滑動視窗 1–2 s 都是待確認值，不把 F3 的 100 Hz 檢查頻率當成已證明必要的控制頻率。

每次釋放必須驗證 footprint／resident memory 真的下降；若只回到 allocator／pool，記為邏輯釋放，不能宣稱已緩解 OS 壓力。F3 helper 尚未驗證，因此第一版不依賴 callback。

### 5.2 決定釋放哪些、以及是否寫出

候選動作是 drop、寫 q8、寫 FP16；先沿用 FP16 控制保存策略，再單獨加入量化，避免混淆。

對合法的連續 prefix i，設 p_i 為指定未來視窗內、其他 RAM tier 無法承接的重用機率；ΔT_i(q) 是保存成 q 後，相對 drop 省下的服務時間；B_i(q) 是需新增寫出的 byte。簡化的 write admission 可寫成：

`p_i * ΔT_i(q) > write_time_i(q) + λ * B_i(q) + replacement_cost_i(q)`

λ 的單位是時間／byte，代表寫入預算的代價。品質限制先決定 q 是否可用；不能用時間分數補償未通過品質門檻的量化。

這是借用現有成本式方法的提案，並非新公式的主張。Mac 特有的驗證問題是 holding 的額外成本：保留 anonymous KV 是否讓 OS 多寫、讓其他 app 變慢；此項目前沒有可識別的函數，不把全系統 swapout 全數歸因給 KV。

prefix 需維持依賴與共享關係。第一版只採完整對話或可連續恢復的 prefix，避免獨立挑出任意中間 blocks，造成記錄上的命中其實無法利用。同一個共享 prefix 的實體 byte 只算一次。

### 5.3 量化與部分保存的順序

品質通過後，優先比較完整 q8 prefix 與 FP16 的部分 prefix。例如 N=2048，完整 q8 約 136 MiB，比 FP16 75% prefix 的約 192 MiB 還小；但前者的真實文字品質尚未確認，也不能假設量化／還原過程不需額外記憶體。

在固定模型的 bytes/token 與重算成本近似線性時，先做粗粒度的對話／prefix 選擇，往往比做複雜 token importance 預測更符合目前證據。

## 6. 實驗順序與判讀條件（待確認）

### E0：離線空間上限與公平基準

用既有文字資料和 block hashing，建立 active／host／fs 三層邏輯 replay；區分 GPU hit、host hit、fs hit 及 recompute。先限定已量測的 N 範圍；較長請求列為另行校準或探索，不悄悄截斷成正式結果。

比較 write-all、frequency／second-offer、SARIA-style、Gandalf-style、PAR 與 clairvoyant policy。SARIA／Gandalf 以簡化版重現時明確標示 style，不宣稱重現原論文所有機制。`store_threshold=2` 統計的是 offer，不保證等於第二次 eviction 或第二次獨立請求的 reuse。

oracle 必須有相同容量、依賴、可用動作與延遲限制。若只是知道下一次使用時間的貪婪政策，標為 clairvoyant heuristic；只有已證明最優或可用求解器驗證的解，才稱最優界。無延遲限制的 drop-all 不是有意義的 oracle。

輸出寫入量／服務時間的 Pareto 曲線，再依事先確認的延遲容忍度比較。交接的「約 30%」只作原有 go/no-go 意向，需先定義相對哪個基準及延遲限制；本文件不自行增加 p99 或品質通過門檻。

用時間或對話群組分離 predictor 訓練、調參與評估，避免 prefix 洩漏。將有重用的 gap、單輪／終止比例與觀測尾端截尾分開處理；不要把樣本結束等同永不重用。

第一版只預測服務時間，不宣稱預測含排隊的線上 p99 TTFT。若要推估後者，需補排隊／batching 模型並獨立校準。

### E1：可回收 byte 與 OS 成本的最小實機驗證

用自己的 harness 比較 hold、drop-and-release、q8-write-and-release。固定模型狀態與真實 KV 對應的 payload，施加相同的外部壓力與 active victim。

量每次實際歸還的記憶體、staging peak、裝置寫入、swapout 計數、victim compressed 與 touch latency，並保留前後基準。先驗證等量記憶體釋放的效果，再增加預測型政策。

memory emulator 若只用 KV-sized payload、沒有真正 LLM 執行，明確標示其 TTFT 來自模型；它不能取代一次真 KV／推論的交叉檢查。

先做兩種政策的 ABBA／BAAB 交錯，檢查 carryover；後 unloaded 階段並非已知有效的 reset。狀態無法恢復時要記為跨 epoch 比較，不能硬說同 boot 就是公平對照。正式 reset／preflight 例外需另行確認。

### E2：現有 vllm-metal 的設定比較

品質先用固定的真實文字集比較 FP16、MLX q8 與引擎 TurboQuant 的實際設定，記錄 task score／teacher-forced NLL、logit 差異與 greedy 分歧。這些表示法不同，不能互相代替品質驗證。

再比較 default、threshold 2、TurboQuant、兩者一起；GPU cache、host pool 與 fs cap 以 byte 為主要公平資源限制。量化後自然容納更多 tokens 是系統收益；可另做固定 token 容量比較，拆解容量與單次傳輸成本。

本機程式已確認新候選先通過 CPU primary tier 的 `store_threshold`，成功 store 後才 cascade 至 fs。它會影響 SSD admission，但也會影響 host hit，因此不是純 SSD filter，更不是完整 SARIA。

vllm-metal 的配置比較不等於 PAR 已整合進引擎。若沒有執行期 pool shrink 介面，PAR 的實體釋放驗證留在自有 harness；不將其模擬數字包裝成 vllm-metal 端到端結果。

### E3：只有前面支持主張時才擴充

若純設定已接近相同延遲下的可達節省量，應縮小 PAR 複雜度。若控寫入讓 swap 增加、裝置總寫入沒有下降，則目前政策未達目的，需要改變保留量或寫入路徑。若 victim 改善但裝置寫入不變，可保留多工共存主張，但不能宣稱 SSD 寫入改善。

第二模型、長 N、F1 與多次 wiring 比較，依剩餘主張再安排；目前不先展開全因子 sweep。

## 7. 需要避免的兩個設計陷阱

**HCache 在本模型上沒有直接的容量優勢。** 本機 config 是 hidden_size=4096、32 layers、8 KV heads、head_dim=128。FP16 每層 hidden 為 4096×2=8192 bytes/token；K＋V 是 2×8×128×2=4096 bytes/token。若每層都存原始 hidden，總共約 256 KiB/token，比目前 FP16 KV 的 128 KiB/token 還大。這是根據本機模型幾何的推導，不是 HCache 實作的效能量測；投影後或量化的其他表示需要另外設計。

**裝置總寫入可當目標，不能直接做可控的硬預算。** 控制器無法阻止其他 app 自己寫入。先以原始裝置 bytes 作主結果、搭配背景敏感度及可控的 KV write budget；背景寫入升高時也不應無限升高 λ，讓系統陷入重算或反覆釋放。整體 λ 控制器留到簡單 memory／admission 規則有效後，再做獨立 ablation。

## 8. 執行邊界

所有超過兩分鐘的實機量測由使用者啟動；不自行 sudo，不修改 vllm-metal。寫 KV 的腳本需保留 `--max-write-gb`（預設 5）並清除暫存。MLX 只由主執行緒使用。調整預註冊判定或正式 preflight 方法前須先確認。

這次唯一新增的分析程式已執行完畢；未執行新的推論、壓力產生或 KV 寫入，也未修改原始結果。
