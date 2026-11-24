# P3 先導實驗結果與待驗證事項

目前已確認 host 與 file restore 路徑確實執行。File 的長距離回訪免除 prefill，但輸出與同組冷算不完全相同；正確性仍待驗證，不能把觀察到的延遲差直接當成有效最佳化。

三組使用相同 workload checksum、同一 Boot，配置 KV 記憶體預算皆為 576 MiB。Gpu arm 為 288-block 原生 pool；host／file 為 96-block pool 加 384 MiB host。File 另設 1 GiB 儲存容量上限。此為單次 exploratory trace，尚無重複實驗或 CI。

| 情境 | gpu TTFT 秒 | host TTFT 秒 | file TTFT 秒 |
| --- | --- | --- | --- |
| 立即重用 | 0.508 | 0.265 | 0.258 |
| A B A 短距離回訪 | 0.472 | 0.284 | 0.269 |
| 六個前綴後回訪 | 9.115 | 9.165 | 0.423 |

長距離回訪的直接證據：

- Gpu／host 命中數皆為 0，各重新計算 1024 tokens。
- File 的 1024 tokens 全部記為 disk cache hits，prefill computed tokens 為 0。
- FS tier 完成 128 MiB 讀取；相同 64 個 chunk keys 均有成功 file load 與 GPU load completion，對應 API 請求成功完成。
- FS tier 的累計 read-job time 約 0.0943 秒，不是完整 restore wall time，也不能當成純 SSD latency。
- E2E 為 gpu 16.540 秒、host 16.802 秒、file 8.094 秒。此處只列觀察值，正確性與統計驗證完成前不宣稱有效加速。

## 正確性待驗證

三組 spill_fill_0 的冷算輸出完全相同。Gpu 與 host 的 spill_probe 也與各自冷算完全相同。

File 的 spill_probe 與同組 spill_fill_0 使用相同 prompt、seed=0、temperature=0，但第 3 個 output token（0-based index=2）從 1268 變為 907；其餘 63 個 tokens 相同。立即重用與短距離回訪的配對輸出都相同。

目前無法判定是數值誤差、logit 接近造成的 greedy 選擇改變，或 KV restore 路徑問題。已增加三組 seed／probe 輸出檢查，file 狀態更新為 requires_correctness_validation，原摘要與狀態皆已備份，原始資料不變。

已完成 p3_parity.py 的兩輪診斷（parity_20261102T203719Z_15411d91），每輪使用新 cache salt，皆確認 disk hit=1024，結果均為 TOP_K_MATCH，差異也都只在第 3 個 token。Cold 的前兩名 logprob 差為 0.00139046，restore 的前兩名差為 0.0000133514；排名接近且翻轉，支持數值差異造成 greedy 選擇改變的推測。這仍不是 byte integrity 的證明，不能完全排除 restore 問題，狀態維持 requires_correctness_validation。診斷啟用 logprobs，不納入 latency 基準。

## 寫入與使用率

- 正式 trace 成功新建檔案的累計 payload 為 1.625 GiB，涵蓋 832 個 unique keys。
- 其中 64 keys 在本次觀察窗口至少一次成功從 file 恢復到 GPU，比例為 64／832＝7.69%。
- 此比例描述這份刻意包含無重用流量的有限 trace；尚未回訪的 keys 不能直接判為永遠無用。
- 累計 payload 不等於當下 store 大小。完成時實際有 512 個 block 檔案、合計 1 GiB，符合容量上限。

## I O 量測限制

此機使用 native C FS IO，Python 的 os.write／os.readv hook 無法觀察 C 內部 syscalls。因此 application_write_bytes／application_read_bytes 為 null，不能寫成 0。

目前仍有成功檔案 payload、native tier transfer metrics、successful file-load keys 與 GPU completion 的證據，但精確 application syscall bytes 尚待補齊。檔案讀取可能命中 OS file cache；沒有 physical SSD／NAND bytes、file residency 或冷讀證據，不宣稱純 SSD 效能。

## 原始結果位置

- Gpu：results/Phase 3 KV Tiers/run_20261102T034213Z_gpu_811eb6df
- Host：results/Phase 3 KV Tiers/run_20261102T194801Z_host_e7614665
- File：results/Phase 3 KV Tiers/run_20261102T201024Z_file_7fae5b8e

各目錄的 summary.json、bench_status.json 與 audit／backup 檔保存了重分析結果及先前判定；原始 request、SSE、result、metrics 與 io_trace.jsonl 保留。
