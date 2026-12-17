# 舊版 0.8B 部署與實驗

[返回 2B 主線](../README.md) · 下列數字只適用於歷史 0.8B，不是 2B 的成績。

## 既有 ARM 部署：0.8B

Kai 採用 **Qwen3.5-0.8B Q8_0**。在雙核心 ARM 主機上，四輪對話生成速度為 18.44 tokens/s，快取追問首字中位數為 1.70 秒，程序峰值為 1.95 GiB。Q4_0 的生成速度為 19.44 tokens/s，峰值為 1.38 GiB。考量兩者延遲接近，我們優先保留較高的權重精度，記憶體吃緊時可切回 Q4_0。[九種格式實測](cpu-formats.md)尚不足以判斷整體回答品質的差距。

上方新 2B 實驗用 Transformers 權重和 PEFT adapter，不會改動這套服務。若日後部署 2B 候選，先測同量化的原版與候選版，通過再換部署設定。

### 在開發機上執行 ARM 推理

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

Quick 有 9 段聊天，Standard（預設）有 27 段，Full 有 54 段。每次都在本機獨立啟動 Q8_0。常識會自動判分，聊天可逐段評分並儲存進度。詳見[操作與評分示例](evaluation.md)。原 v0.2 用 `--suite chat`，或用 [v0.1 公開題庫與記憶診斷](benchmarks.md)（`--suite legacy`）。

## 實驗資料

模型和執行檔留在倉庫外。私人對話、筆記、Kaggle 憑證及訓練輸出不提交。比較實驗時記錄模型版本、量化、取樣參數、快取狀態和測試集版本。訓練資料與保留評估樣本分開管理。
