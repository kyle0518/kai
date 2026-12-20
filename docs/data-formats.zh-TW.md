# 資料格式

[首頁](../README.zh-TW.md) · [English](data-formats.md) · **繁體中文**

以下都使用本機資料，不必上傳。每一組切分寫入新的目錄，包含 `train.jsonl`、`validation.jsonl` 和 `manifest.json`。同一來源家族的文件或提示要放在同一側，訓練與驗證各用獨立家族。把範例裡的來源、版本與訓練許可換成實際資料。

| 階段 | 輸入 |
|---|---|
| CPT | 可用 `./lai clean` 處理 UTF-8 TXT 書籍，或提供含 `text` 和不重複 `doc_id` 的 JSONL。一本書分成數章時，用相同的 `family_id`。 |
| SFT／QAT | 每行一段審閱過的 JSONL 對話，包含 `messages` 陣列。只監督最後一個助理回覆。 |
| RL | 每行一組能驗證的 `prompt` 與精確 `answer`。相關變體用同一個 `family_id`。 |

### CPT：多本 TXT 書籍

每本書或每篇文章用一個檔案，放進你選的資料夾，再用 `--input` 指定實際路徑。檔名不能重複，至少準備兩個獨立家族，不要把多本書合成一個檔案。

Lai 會遞迴掃描子資料夾，並跳過 `.git`、`.hg`、`.svn`、`.venv`、`venv`、`.conda`、`.tox`、`.nox`、`node_modules`、`__pycache__`、`.cache`、`.pytest_cache`、`.mypy_cache`、`.ruff_cache` 這些目錄。檔名去掉副檔名後會成為 `doc_id` 和 `family_id`，所以即使檔案位於不同子資料夾，檔名也不能重複。若有衝突，Lai 會先列出完整路徑，不會寫出結果。

```bash
./lai clean --input "/path/to/your/txt-folder" --output data/books.jsonl --manifest data/books-clean.json
./lai prepare cpt --input data/books.jsonl --license 'source/version/training permission' --output data/cpt
```

### SFT：對話

本機 SFT 和 QAT 預設上限為 2,048 tokens，計入格式化後的整段對話，包括歷史訊息和最後回覆。超限資料會退回，不會默默截斷。

```json
{"family_id":"meeting","messages":[{"role":"user","content":"會議改到四點，請重述。"},{"role":"assistant","content":"會議改到下午四點。"}]}
```

```bash
./lai prepare sft --input private/dialogues.jsonl --reviewed --license 'source/version/training permission' --output data/sft
```

### RL：精確答案

```json
{"family_id":"arithmetic","prompt":"只回覆 19 加 24 的阿拉伯數字結果。","answer":"43"}
```

```bash
./lai prepare rl --input private/tasks.jsonl --license 'source/version/training permission' --output data/rl
```

[訓練階段指令與驗收方式](training-stages.zh-TW.md)
