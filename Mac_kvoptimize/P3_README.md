# P3 KV Tiers 與檔案 I O

目的：在相同 synthetic trace 與配置 KV 記憶體預算下，驗證原生 pool、host offloading 與 file tier 的實際命中、寫入、恢復與延遲。此版先做單次 exploratory trace，驗證路徑與指標，尚不足以宣稱穩定的速度改善或 p95。

## 固定條件與比較範圍

沿用未修改的 dafa052、Llama 3.1 8B 4-bit、checkpoint revision 90215b22ec18e72f623dde2ea7af4097025160e2、BF16 KV 的 allocation 路徑。全程 1024 input／64 output、temperature=0、seed=0、concurrency=1，prefix caching 開啟，max-model-len=1088，block-size=16，uni executor，不使用 TurboQuant。

| Arm | 原生 pool | Host pool | File cap | 配置 KV 記憶體預算 |
| --- | --- | --- | --- | --- |
| gpu | 288 blocks，576 MiB | 0 | 無 | 576 MiB |
| host | 96 blocks，192 MiB | 384 MiB | 無 | 576 MiB |
| file | 96 blocks，192 MiB | 384 MiB | 1 GiB | 576 MiB |

原生 pool 各扣除一個 null block。即使較小的 96-block pool，也有 95×16=1520 個可用 token slots，足以容納 1088-token 請求。Host pool 額外指定 cpu_bytes_to_use，不使用自動 sizing，不傳 --kv-offloading-size 0。

這是配置 bytes 一致的 tier partition 比較，不是三組原生 pool 相同的實驗。Host 與原生 pool 可能保存重複 KV，所以不可把配置 bytes 當成 unique cache capacity。macOS file cache、runtime buffer、weights 與 metadata 不在這個 576 MiB 預算內，另以系統／程序快照觀察。M1 的 host 與 GPU 共享實體 RAM。

## 執行方式

先在舊 P2 server 終端機按 Ctrl+C。每個 arm 使用獨立 server、獨立結果目錄；file arm 使用全新 kv_store，不刪除既有結果。

在 fish 終端機 A 執行第一組：

```fish
cd /Users/linyanda/Developer/CMU/llmsys/Project/profile/Mac_kvoptimize
fish p3_server.fish gpu
```

看到 Application startup complete 後，在另一個 fish 終端機切到相同目錄，等待固定 10 秒，再執行畫面印出的 bench 指令：

```fish
sleep 10
../vllm-metal/.venv-vllm-metal/bin/python p3_tiers.py bench --run-dir "本輪完整結果目錄"
```

保存結果目錄，停止 gpu server 後依序測另外兩組，每次使用新印出的 bench 指令：

```fish
fish p3_server.fish host
```

```fish
fish p3_server.fish file
```

最後以三組實際目錄比較：

```fish
../vllm-metal/.venv-vllm-metal/bin/python p3_tiers.py compare "gpu 結果目錄" "host 結果目錄" "file 結果目錄"
```

保持同一 Boot、供電及背景負載條件一致，不同時送其他請求。Compare 會核對 workload checksum、配置 KV bytes、Boot ID，並印出每組狀態及與 gpu 的 greedy output 是否完全相同。此先導實驗採順序執行，不是正式隨機化／ABBA 重複比較；確認路徑有效後，才增加 repetitions 與交錯 arm 順序。

## Workload

各 arm 都使用同一份固定 seed trace，以 P0 已驗證的 token vocabulary 建構 1024-token prompts。不同 prompt 的第一個 block 不同，避免意外命中。

1. Warmup：一個獨立 prompt，保存原始資料但不納入統計。
2. No reuse：四個獨立 prompt，觀察無重用時的 store 成本。
3. Reuse fits：seed 同一 prompt 後立即 revisit，應以原生 prefix reuse 為主。
4. Short spill：A → B → A。兩個請求超過較小的 96-block pool，host 容量仍可保留，驗證 host restore；gpu arm 較大，通常仍有原生 hit，這是 partition 取捨的對照。
5. Spill revisit：六個獨立 prompt 後 revisit 第一個。超過三組的配置記憶體預算，驗證 file tier 是否保存並成功恢復原生／host 已無法保留的 KV。

不執行 global purge、不重新開機、不宣稱 OS file cache cold。每請求完成後等待 offload jobs／metrics 收斂，再送下一個請求；額外等待不計入 HTTP E2E，因此這份資料不是飽和吞吐量基準。

## 量測證據

- 保存原始 SSE、request、token IDs、usage、TTFT／TPOT／E2E，以及完整 before／after Prometheus metrics。
- 以 prompt_tokens_cached_by_source_total 核對 device／host／disk 的實際 cache-hit token 計數，另保存實際 prefill computed tokens、GPU↔host transfer bytes 與 fs tier transfer bytes／time。prompt_tokens_by_source_total 的 labels 是 local_compute／local_cache_hit／external_kv_transfer，不能用來直接讀取 host／disk。首次 transfer 才建立的 counter series，在 after 存在而 before 缺少時，以新 series 的增量計算；兩邊皆不存在仍保留 null。
- 原本 P0 的串流檢查只接受一個 event 一個 token；P3 使用新增的 allow_batched_chunks 選項，接受 HTTP 合併多個 token，但仍嚴格核對實際 1024／64 tokens 與完整結束。保存 largest_chunk_tokens；TPOT 是用戶端 token-event 平均間隔，不是 GPU kernel time。P0／P1 預設仍嚴格檢查；P2 也已修正為接受合法的合併事件，既有失敗結果保留。
- p3_startup/sitecustomize.py 只在本輪環境變數啟用時，安裝 p3_hooks.py。透過標準 import hook 包裝既有 fs batch IO 與 TieringOffloadingManager.complete_load，不修改套件檔案、不改 cache policy、不改配置或資料內容。所有 arm 都載入相同量測 hook；記錄本身有成本。
- Python fs IO 路徑記錄實際 os.write／os.readv 回傳的 bytes；檔案寫入可能由 OS 緩衝。若使用 native C IO，Python 看不到其 syscalls，application bytes 留為 null，狀態標記 application_bytes_incomplete，不以邏輯 payload 冒充實測 bytes。
- 分開記錄成功新建檔案的 payload keys、成功從檔案讀取的 keys，以及 worker 完成 GPU load 後的 keys 與 host／disk 來源。以同一 group+hash key 交叉比對，並要求對應 API 請求成功，計算 unique useful restore fraction：成功寫出且至少一次從 file 恢復到 GPU 的 keys／成功寫出的 unique keys。這是邏輯 chunk key，不是 OS page 或 NAND 寫入單位。
- 成功 FS→host promotion 不等於完成 GPU restore；useful 計數還需要 complete_load callback 的 disk provenance。無 restore 時明確標為 not_observed，不把功能已啟用當成成功。
- 比對 reuse、short、spill 三組 seed／probe 的 greedy output，以及跨 arm probe output。若任一同組配對不一致，標記 requires_correctness_validation；需完成正確性／數值檢查後才能用來主張效能改善。

## 解讀限制

File tier 的 read 可以命中 macOS file cache。Application bytes、tier transfer bytes、OS swapout pages 與 physical SSD／NAND bytes 不可相加，也不可互相替代。此版未直接量測 device I/O、file residency 或 NAND writes，因此回答的是 application／file-tier 成本，而非純 SSD latency。

結果主要位於 server_command.json、effective_config.json、workload.json、server.log、io_trace.jsonl、requests.csv、summary.json、bench_status.json，以及模型載入前後和量測前後的系統快照。每個失敗 run 保留獨立原始紀錄。

## 既有結果的 metrics 重分析

初版錯用 prompt_tokens_by_source_total，導致 run_20261102T194801Z_host_e7614665 雖已有 GPU-load hook 與 native transfer bytes，仍被標為 host_restore_not_observed。修正後可用下列指令從原始檔重建摘要，不送出模型請求、不需要 server 在線：

```fish
../vllm-metal/.venv-vllm-metal/bin/python p3_tiers.py reanalyze --run-dir "已完成的結果目錄"
```

程式先核對 trace 完整性，再備份 requests.csv、summary.json、bench_status.json，保存 audit 檔，重建 metrics delta 與狀態。原始 request、SSE、result、metrics、hook trace 不變；不修改 running／failed run。

## File restore 輸出差異診斷

run_20261102T201024Z_file_7fae5b8e 的 spill_probe 與同組 spill_fill_0 相比，64 個 output tokens 中第 3 個不同（0-based index=2，1268 → 907），其餘相同。三組冷算輸出相同，差異出現在 file restore 路徑；尚不能判定是數值誤差或 KV restore 問題。

保持該 file server 運行，執行下列診斷，另存到 parity_時間_UUID 目錄，不改動原 benchmark 結果：

```fish
../vllm-metal/.venv-vllm-metal/bin/python p3_parity.py --run-dir "file 結果目錄" --repetitions 2
```

每輪使用新 cache_salt，確認 cold reference 的 1024 tokens 全部重新計算，再送出五個 filler，確認 revisit 確實命中 disk。Cold／restore 都要求 top-5 logprobs，以相同生成前綴下的第一個差異位置，比較兩個候選 token 的排名與 logprob 差。EXACT 表示本次未重現；TOP_K_MATCH 是數值線索，不等於證明 KV payload 完全正確；FAIL 需要進一步追查。此診斷改變了 logprob 收集，結果不納入 latency 基準，仍需視結果決定是否補做 byte integrity 檢查。
