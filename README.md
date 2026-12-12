# Kai

[訓練與開發路線圖](ROADMAP.md) · [第一課：更名後，模型記得哪個名字？](docs/first-lab.md) · [架構實驗](docs/architecture.md) · [ARM 效能基準](docs/baseline.md)

Kai 是面向雙核心 ARM 主機的小型語言模型研究專案。我們關注模型能否直接回應有爭議但可回答的問題，並區分不必要的拒答與缺乏證據時的合理保留。同時測量多輪對話的狀態更新、跨次記憶和生成延遲。第一組基準使用 Qwen3.5-0.8B 與 llama.cpp，並與 2B、4B 比較。詳見[效能紀錄](docs/baseline.md)。

## 在開發機上執行

需要 Bash、Python 3.10 以上，以及已安裝的 llama.cpp 和 GGUF 模型。執行時預設從 `~/local-llm` 讀取 `bin/llama-server` 和 `models/`，也可設定 `LLM_RUNTIME` 指向其他目錄。

在倉庫根目錄執行以下命令啟動測試服務。它只監聽本機 18082，與日常聊天服務的 18081 分開。測試後按 Ctrl+C 停止。

```bash
./inference/serve 0.8-fast
```

在另一個終端機執行以下命令。測試會送出一段合成對話，檢查模型能否採用更正後的代號，並輸出模型檔名、首字等待時間和生成速度。單次答對只代表這個案例通過。

```bash
python3 evaluation/smoke.py
```

若要直接測試現有聊天服務，可執行 `python3 evaluation/smoke.py --port 18081`。它會占用一次推論，可能影響原對話的快取。

| 啟動參數 | 所需權重 |
| --- | --- |
| `0.8-fast` | `Qwen3.5-0.8B-Q4_0.gguf` |
| `0.8` | `Qwen3.5-0.8B-Q4_K_M.gguf` |
| `2` | `Qwen3.5-2B-Q4_K_M.gguf` |
| `4` | `Qwen3.5-4B-Q4_K_M.gguf` |

## 實驗資料

模型和執行檔留在倉庫外。私人對話、筆記、Kaggle 憑證及訓練輸出不提交。比較實驗時記錄模型版本、量化、取樣參數、快取狀態和測試集版本。訓練資料與保留評估樣本分開管理。
