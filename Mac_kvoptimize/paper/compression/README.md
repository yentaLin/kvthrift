# Compression 論文素材

英文主文與附錄根據既有 F4 資料撰寫，未執行新模型或壓力實驗，也未修改原始結果。

## 放進 Overleaf

最簡單的方式是將同層的 `compression_overleaf.zip` 匯入 Overleaf，選擇 `main.tex`，使用 pdfLaTeX 編譯。此 ZIP 的最上層就是 `main.tex`。

若加入既有論文，將本資料夾的 `compression.tex`、`appendix_live.tex`、`tables/`、`output/pdf/` 與 `references.bib` 上傳至該專案根目錄，並在導言區確認已有：

```latex
\usepackage{booktabs,graphicx,amsmath}
\usepackage[hidelinks]{hyperref}
```

主文插入：

```latex
\input{compression}
```

OS 即時觀測建議放附錄；在既有 `\appendix` 後加入：

```latex
\input{appendix_live}
```

將 `references.bib` 的三筆紀錄合併至原本的 bibliography；不要重複加入第二個 bibliography 系統。若將素材放進子資料夾，需同步調整 `\input` 與 `\includegraphics` 路徑。`figure*` 為雙欄跨欄圖，既有模板可依版面需求改用 `figure` 與 `\linewidth`。

## 素材與主張

- `compression.tex`：研究問題、設定、指標、逐頁無損壓縮結果、8-bit 空間比較與限制。
- `appendix_live.tex`：匿名 holder 壓力實驗、kernel 計數與無法單獨歸屬 KV 的理由。
- `tables/`：從 CSV 產生的三張表。
- `output/pdf/kv_compression.pdf`：可縮放的向量圖。
- `data/`：F4 原始 CSV 副本與兩個 holder／pressure 記錄；原始來源未變動。
- `evidence/`：原量測的關鍵程式副本與來源雜湊。
- `build_assets.py`：僅離線重算與產生表格、圖；不載入模型。
- `verification.json`：數值、來源雜湊及 LaTeX 結構檢查。

目前可支持的主張：這一份 2048-token KV 的逐頁 LZ4／LZFSE／ZLIB 節省為 0.10%／6.04%／7.29%；8-bit payload（含 scales 與 biases）為原 FP16 payload 的 53.125%。

必須保留的限制：只有一份輸入、一個模型、每個 payload／codec 配對一次評估；page 數不是獨立工作負載重複。8-bit 是有損量化，這輪未量品質或轉換延遲。FP16 與 8-bit 的序列化布局不同。kernel 即時比值是全系統變化，不能當成 KV 專屬壓縮率，也不能宣稱「壓縮無效，所以一定會 swap」。此處的 FP16 來自先前 F4；不要與目前 P0–P3 的 BF16 KV 混為一談。

## 來源

原結果目錄：`/Users/linyanda/Developer/CMU/llmsys/Project/profile/kv-profiling/results/20261030_095411_phase3_f4`。

原量測 metadata 記錄 clean commit `4bf7558dc779b396ca8b1edbdfa775836da593fd`、snapshot `90215b22`、M1 16 GiB、macOS 26.6.2、MLX 0.32.4、MLX-LM 0.32.0。

程式副本是本次讀取的檔案，與原 run 記錄的 commit 分開標示，不假定所有目前程式皆與當時 commit 相同。原 KV payload 與輸入 token IDs 沒有保存在 F4 結果中；素材包能重現表格與圖，不能單靠這些 CSV 重新執行壓縮。原 dataset shard 的版本／雜湊未由 run 記錄。

## 離線重建

需 Python 3 與 ReportLab；不需要 MLX、Metal 或 vLLM。

```fish
cd paper/compression
python3 build_assets.py
```

驗證狀態：向量圖已渲染檢查；LaTeX 的來源依賴、引用與結構已離線檢查。本機沒有 LaTeX 編譯器，因此尚未完成實際 LaTeX 編譯；`main.tex` 是供 Overleaf 編譯的最小範例，並非特定會議模板。
