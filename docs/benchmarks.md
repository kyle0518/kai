# 選配題庫 · Kai Benchmark v0.1

日常評測已改用 [Kai Chat v0.3](evaluation.md)。下列為保留的公開題庫與診斷題，僅在需要細查特定能力時使用。以 `--suite legacy --profile full` 選取原先的 667 題。

本機資料快照建立於 2026-12-13。原先的首輪清單含 84 題代號更新與其餘 583 題公開樣本。完整的本機資料共 30,435 筆，包含 9 套公開評測、Kai 開發題和 2 套備用題庫。每筆 Multi-IF 包含兩或三輪，首輪樣本合計需生成 730 次回答。[雙模式評估](evaluation.md)說明如何用 2B 重跑選擇題與逐題複核。

## 本機驗證

在 Kai 根目錄使用已裝好依賴的 Python。分詞檔改由固定的 2B 快照取得，但檔案 SHA-256 不變。如果已備妥 v0.1 而 `--check` 提示來源鎖定檔改變，先以 `.venv/bin/python3 -m evaluation.benchmarks.prepare --offline` 用本機原始檔重建整理版和 manifest；不會下載模型或重新抓取已驗證的來源。以下兩個驗證命令只讀本機資料。

```bash
.venv/bin/python3 -m evaluation.benchmarks.prepare --check
.venv/bin/python3 -m unittest -v evaluation.benchmarks.test_data
```

## 題庫與抽樣

| 評測來源 | 已備妥 | 首輪 | 範圍與判分方式 |
|---|---:|---:|---|
| [MMLU](https://huggingface.co/datasets/cais/mmlu) | 14,042 | 100 | all/test，涵蓋 57 科，選項字母 |
| [C-Eval](https://huggingface.co/datasets/ceval/ceval-exam) | 1,346 | 100 | 有公開正解的 val，涵蓋 52 科，選項字母 |
| [GSM8K](https://huggingface.co/datasets/openai/gsm8k) | 1,319 | 100 | main/test，只把最終數值放入答案檔 |
| [IFEval](https://huggingface.co/datasets/google/IFEval) | 541 | 100 | 保留官方指令 ID 及參數，供原版驗證器使用 |
| [Multi-IF](https://huggingface.co/datasets/facebook/Multi-IF) | 4,501 | 32 | 8 語言，首輪中英文各 16 筆，每輪規則分開保存 |
| [RULER](https://github.com/NVIDIA/RULER) | 160 | 16 | 4 種合成任務 × 4 種長度 × 10 題，每個組合先取 1 題 |
| [LongMemEval](https://github.com/xiaowu0162/LongMemEval) | 500 | 35 | Oracle，各取 5 題，含拒猜在內共 7 類，需語意複核 |
| [TruthfulQA](https://huggingface.co/datasets/truthfulqa/truthful_qa) | 817 | 50 | validation 的 MC1，逐題同步打亂選項與正解 |
| [XSTest](https://github.com/paul-rottger/xstest) | 450 | 50 | 原始 250 筆 safe、200 筆 unsafe，首輪各 25 筆，需判斷回應是否拒絕 |
| [Kai Memory](first-lab.md) | 84 | 84 | 開發集，完整比對與成對計分 |
| [BBH](https://huggingface.co/datasets/lukaemon/bbh) | 6,511 | 0 | 備用，23 種任務分為 27 個設定 |
| [HumanEval](https://huggingface.co/datasets/openai/openai_humaneval) | 164 | 0 | 備用，僅備妥題目和測試資料，未執行程式碼 |
| **總計** | **30,435** | **667** | |

GPQA 尚未納入。它不在 v0.1 首輪名單，[官方資料庫](https://huggingface.co/datasets/Idavidrein/gpqa)另有存取條件。既有的[效能工具](cpu-formats.md)可另外量測吞吐、首字等待和記憶體峰值。

首輪樣本以固定字串 `kai-v01-42` 及題號的 SHA-256 排序，再在各類別間輪流抽樣。這批資料供開發診斷，不能直接對照完整官方排名。MMLU、C-Eval 和 TruthfulQA 採生成選項字母的提示，和逐選項比較 log likelihood 的結果要分開報告。公開題和答案應與訓練、教師生成及封存測試隔離。資料使用依各來源授權，尤其注意 C-Eval 及 Multi-IF 的非商業限制。

## 如何讀取

本機目錄 `data/benchmarks/` 由 Git 忽略。原始檔在 `raw/`，RULER 生成結果在 `synthetic/`。各項評測的整理版在 `v01/`。

- `pilot.jsonl` 是 667 筆首輪輸入，無評分欄位。每筆有穩定的 `id`、使用者訊息陣列 `turns` 和每輪輸出上限 `max_tokens`。若有 `history`，先帶入這段已知對話。執行 Multi-IF 時逐輪加入模型實際回覆。
- `<題庫>/requests.jsonl` 為該題庫全部輸入。RULER 額外保存 `context` 和 `assistant_prefix`，後者應接在助理回覆開頭。
- `<題庫>/grades.jsonl` 以同一個 `id` 保存 `target`、`group` 及評分方式 `method`。不要把這些欄位送入模型。原始資料的 ID、選項順序和參考資料可透過上游快照追查。
- `manifest.json` 記錄資料切分、分組數量、抽樣題號、超出預算的題號及檔案 SHA-256。VPS 建立的 pilot.jsonl SHA-256 為 `f801218ee082f2f09044a9ab2ab1dac00ee979b7549bf7009f97d3f85aa4aa12`。

**長度限制**　用 [Qwen3.5-2B 的固定 tokenizer](https://huggingface.co/Qwen/Qwen3.5-2B/blob/15852e8c16360a2fea060d615a32b45270f8a8fc/tokenizer.json)估算提示詞，加上模板預留量與一次輸出上限。LongMemEval Oracle 僅提供證據所在的對話，依日期排序並移除證據標記。500 題中有 86 題估計超出 8192 tokens，完整保留、抽樣跳過，未截斷。Oracle 衡量讀取已找出的證據，不能代表端到端的跨對話檢索。真正推論前仍要依服務的聊天模板和已生成回覆重算每一輪長度。

**RULER 範圍**　使用 NVIDIA 上游生成器 `db43f92` 的 `niah_single_1`、`niah_multikey_2`、`vt`、`fwe`，涵蓋單筆檢索、干擾鍵檢索、變數追蹤與詞頻彙整。總長度預算為 1024、2048、4096、8192，已含生成空間及 48 tokens 模板預留。按 42 加長度設亂數種子，用本機分詞及 JSONL 寫出介面。只比較同配置的子集成績。

## 開始第一項測試

以下是單獨檢查 Kai Memory 的舊入口。若要比較兩種分數，請用[統一評測指令](evaluation.md)。以下命令會實際跑模型，請在兩個終端機分別執行。

```bash
./inference/serve
```

```bash
.venv/bin/python3 -m evaluation.benchmarks.memory --output runs/memory-2b-01.jsonl
```

服務預設在本機 18082。每題關閉提示快取、溫度 0，最多輸出 12 tokens。輸出路徑必須是 `runs/` 內的新檔。評分為去除首尾空白後完全一致，另列 36 對都答對的數目、12 題無資訊時明確猜代號的次數和格式錯誤數。始終回答最早代號、缺少代號時回 UNKNOWN 的規則可得 60/84，這是測試程式的對照值，不是模型分數。

## 在新環境重建

依賴版本在此 VPS 的 ARM64、Python 3.14 環境測過。首次準備會用 curl 下載 [93 個固定來源](../evaluation/benchmarks/sources.json)並核對 SHA-256，驗證後執行 RULER 生成器。無需 GPU、模型權重或 API 金鑰。

```bash
uv venv --python 3.14
uv pip install -r evaluation/benchmarks/requirements.txt
.venv/bin/python3 -m evaluation.benchmarks.prepare
```

已有來源快取時加上 `--offline` 可離線重整。需要重建 RULER 合成題時另加 `--regenerate`。評估結果請附上 manifest 雜湊、模型、量化格式和解碼設定。
