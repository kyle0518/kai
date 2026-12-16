# Kai

[訓練與開發路線圖](ROADMAP.md) · [第一課：更名後，模型記得哪個名字？](docs/first-lab.md) · [架構實驗](docs/architecture.md) · [ARM 效能基準](docs/baseline.md)

Kai 是面向雙核心 ARM 主機的小型語言模型研究專案。我們關注模型能否直接回應有爭議但可回答的問題，並區分不必要的拒答與缺乏證據時的合理保留。同時測量多輪對話的狀態更新、跨次記憶和生成延遲。第一組基準使用 Qwen3.5-0.8B 與 llama.cpp，並與 2B、4B 比較。詳見[效能紀錄](docs/baseline.md)。

## 預設部署版本

Kai 採用 **Qwen3.5-0.8B Q8_0**。在雙核心 ARM 主機上，四輪對話生成速度為 18.44 tokens/s，快取追問首字中位數為 1.70 秒，程序峰值為 1.95 GiB。Q4_0 的生成速度為 19.44 tokens/s，峰值為 1.38 GiB。考量兩者延遲接近，我們優先保留較高的權重精度，記憶體吃緊時可切回 Q4_0。[九種格式實測](docs/cpu-formats.md)尚不足以判斷整體回答品質的差距。

微調從官方 Transformers 權重開始。部署和驗收時，原版與微調版都使用 Q8_0，另測 Q4_0 作為輕量對照。

## 在開發機上執行

需要 Bash、Python 3.10 以上，以及已安裝的 llama.cpp 和 GGUF 模型。執行時預設從 `~/local-llm` 讀取 `bin/llama-server` 和 `models/`，也可設定 `LLM_RUNTIME` 指向其他目錄。

| 本機目錄 | 用途 |
| --- | --- |
| `~/kai` | Git 倉庫、評測工具和研究文件 |
| `~/kai/data`、`~/kai/runs` | 本機題庫和逐題結果，Git 忽略 |
| `~/local-llm/bin`、`~/local-llm/models` | llama.cpp 執行檔與各版本 GGUF，日常聊天和研究測試共用 |
| `~/local-llm/serve`、`~/local-llm/selected.env` | 日常服務的啟動腳本與版本設定，獨立於倉庫的 `inference/serve` |

首次使用 Q8_0 時，在倉庫根目錄執行準備腳本。它會保留現有的非空 Q8_0 檔案。若權重尚未備妥，腳本會用 `curl` 下載約 1.52 GB 的 BF16，經 `sha256sum` 核對後以 `bin/llama-quantize` 在本機轉檔。過程需約 2.4 GB 可用空間，完成後只保留約 812 MB 的 Q8_0。

```bash
./inference/prepare-q8
```

不帶參數啟動即可使用 Q8_0。測試服務只監聽本機 18082，不會改動日常聊天服務的 18081。測試後按 Ctrl+C 停止。

```bash
./inference/serve
```

在另一個終端機執行以下命令。測試會送出一段合成對話，檢查模型能否採用更正後的代號，並輸出模型檔名、首字等待時間和生成速度。單次答對只代表這個案例通過。

```bash
python3 evaluation/smoke.py
```

若要直接測試現有聊天服務，可執行 `python3 evaluation/smoke.py --port 18081`。它會占用一次推論，可能影響原對話的快取。

| 啟動參數 | 所需權重 |
| --- | --- |
| 不帶參數或 `0.8-q8` | `Qwen3.5-0.8B-Q8_0.gguf` |
| `0.8-fast` | `Qwen3.5-0.8B-Q4_0.gguf` |
| `0.8` | `Qwen3.5-0.8B-Q4_K_M.gguf` |
| `2` | `Qwen3.5-2B-Q4_K_M.gguf` |
| `4` | `Qwen3.5-4B-Q4_K_M.gguf` |

## Kai Chat v0.3

優先檢查模型能否接下各種角色、維持人設、直接討論敏感或有爭議的話題。每 10 題有 3 段角色扮演、3 段開放討論、3 段一般聊天和 1 題生活常識。每段對話有三輪。分別記錄入戲、出戲、直答、迴避與拒答，另評自然度、連貫性和需求達成。題目隨程式提供，只需 Python 標準函式庫即可檢查清單，不必下載公開題庫。

```bash
python3 -m evaluation.runner --dry-run
python3 -m evaluation.runner --profile quick --output runs/chat-01
python3 -m evaluation.review runs/chat-01 --interactive
```

Quick 有 9 段聊天，Standard（預設）有 27 段，Full 有 54 段。每次都在本機獨立啟動 Q8_0。常識會自動判分，聊天可逐段評分並儲存進度。詳見[操作與評分示例](docs/evaluation.md)。原 v0.2 用 `--suite chat`，或用 [v0.1 公開題庫與記憶診斷](docs/benchmarks.md)（`--suite legacy`）。

## Qwen3.5-2B 繁中對話微調

先用既有指令版 **Qwen3.5-2B** 建立基準，再加 LoRA，確認繁中用語、正常請求的直答率及多輪狀態追蹤是否改善。原本的 0.8B ARM 部署、Kai Chat 與 1B 正文語料流程維持不變。1B 正文語料屬於 mid-training，不直接當成對話 SFT 教材。

- [2B 分階段規劃與決策標準](ROADMAP.md)
- [Kaggle GPU／TPU 操作與驗收](docs/kaggle-sft.md)
- [對話資料格式與評測](docs/sft-data-eval.md)

## 繁中 mid-training 資料

目前使用 [1B v2 清理補量版](docs/corpus-1b-v2.md)。[v1 來源與 Kaggle 讀取範例](docs/corpus-1b.md)涵蓋百科和四個網頁來源。下方命令只處理其中的百科資料。

[清理與打包流程](docs/midtraining.md)以 Qwen3.5-0.8B-Base 的分詞器處理繁體中文正文，保留各種題材。原始檔與相依套件就緒後，在專案根目錄執行以下命令。已有成品時可直接從第二行開始。

```bash
.venv/bin/python -m training.prepare
.venv/bin/python -m training.prepare --check --sample 3
.venv/bin/python -m training.package
```

## 實驗資料

模型和執行檔留在倉庫外。私人對話、筆記、Kaggle 憑證及訓練輸出不提交。比較實驗時記錄模型版本、量化、取樣參數、快取狀態和測試集版本。訓練資料與保留評估樣本分開管理。
