# 資料格式

[首頁](../README.zh-TW.md) · [English](data-formats.md) · **繁體中文**

以下都使用本機資料，不必上傳。每一組切分目錄包含 `train.jsonl`、`validation.jsonl` 和 `manifest.json`。同一來源家族的文件或提示要放在同一側，訓練與驗證各用獨立家族。資料來源、版本與使用許可請自行另外記錄。

`--check` 只讀取既有產物，不會改寫。重跑清理或重建同階段的既有切分可加 `--overwrite`；工具會拒絕覆蓋含有無關檔案的目錄。若舊訓練還要續跑，請把原資料另存。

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
./lai prepare cpt --input data/books.jsonl --output data/cpt
```

### SFT：對話

本機 SFT 和 QAT 預設上限為 2,048 tokens，計入格式化後的整段對話，包括歷史訊息和最後回覆。超限資料會退回，不會默默截斷。

```json
{"family_id":"meeting","messages":[{"role":"user","content":"會議改到四點，請重述。"},{"role":"assistant","content":"會議改到下午四點。"}]}
```

```bash
./lai prepare sft --input private/dialogues.jsonl --reviewed --output data/sft
```

### RL：精確答案

```json
{"family_id":"arithmetic","prompt":"只回覆 19 加 24 的阿拉伯數字結果。","answer":"43"}
```

```bash
./lai prepare rl --input private/tasks.jsonl --output data/rl
```

### CPT：在備料時先分詞

底模分詞器確定後，可以在 CPU 上把整篇正文先分詞，不用等 GPU 開機：

```bash
./lai prepare cpt --input data/books.jsonl --output data/cpt \
  --tokenizer Qwen/Qwen3.5-2B-Base --revision b1485b2fa6dfa1287294f269f5fb618e03d52d7c
```

如果已經切分好，改用 `./lai prepare cpt --tokenize-existing --output data/cpt --tokenizer ... --revision ...`。只新增 `cpt-tokens/`，不會改寫 JSONL 或原本的 manifest。本機分詞器快照也可用，指定快照路徑時不要加 `--revision`。沒有指定 `--tokenizer` 時，原本只產生 JSONL 的流程仍可用。

分詞結果保留整篇文件及其邊界，不截斷、不補齊。訓練用同一分詞器，換 `--max-length` 或驗證視窗上限時只重新切視窗，不必重新分詞；這不代表既有 checkpoint 能以不同設定續跑。訓練仍會核對資料切分、分詞器及檔案雜湊。要刻意略過預分詞檔而讀 JSONL，可用 `--no-data-cache`。用 Kaggle 時，`stage-data --include-token-cache` 可將這些 CPT 檔案一併放進新的本機上傳資料夾。分詞檔的隱私等級與原語料相同。

### 多核心備料與重用分詞

資料較大時，`clean` 與 `prepare {cpt,sft,rl,qat}` 會依可用 CPU 核心及容器配額平行處理。可用 `--jobs N` 指定程序數，或用 `--jobs 1` 比較單核心。產物列序、來源分組與切分規則不變。Qwen fast tokenizer 也會分批使用多核心分詞；如需自行控制執行緒數，可設定 `RAYON_NUM_THREADS`。

清理好的 TXT 及分詞結果預設存在本機 `~/.cache/lai/data`（若有設定 `XDG_CACHE_HOME` 則用 `$XDG_CACHE_HOME/lai/data`）。可設定 `LAI_DATA_CACHE_DIR`，或在 `clean`、`train` 加 `--data-cache-dir`；要略過快取用 `--no-data-cache`。每次訓練仍會驗原始資料內容；資料、分詞器、視窗長度或不相容的處理程式有變才重建。DDP／FSDP2 共讀同一份快取，Kaggle 也不再於正式訓練前把整份資料額外分詞一次。

若會反覆啟動 Kaggle，或要換機續跑，可先在本機建立可攜快取。底模權重不會載入；第一次仍要有可用的分詞器：

```bash
./lai train cpt --dry-run --data data/cpt --model Qwen/Qwen3.5-2B-Base \
  --revision b1485b2fa6dfa1287294f269f5fb618e03d52d7c --max-length 2048 \
  --no-hf-upload --data-cache-dir data/cpt/token-cache
```

正式訓練用相同分詞器、程式與視窗長度。把準備好的資料掛載後，Lai 可直接讀裡面的 `token-cache/`，即使它是唯讀。如果用 Kaggle 的 `stage-data`，加入 `--include-token-cache` 並指定新的 staging 目錄，才會把快取一併帶上。找不到相符快取時，在可寫的本機建立，不會動掛載資料。快取可刪除後重建，內含正文或 token ID，隱私等級與原語料相同；Hugging Face checkpoint 備份不會上傳這些檔案。

[訓練階段指令與驗收方式](training-stages.zh-TW.md)
