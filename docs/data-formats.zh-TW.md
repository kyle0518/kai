# 資料格式

[首頁](../README.zh-TW.md) · [English](data-formats.md) · **繁體中文**

以下都使用本機資料，不必上傳。每一組切分目錄包含 `train.jsonl`、`validation.jsonl` 和 `manifest.json`。同一來源家族的文件或提示要放在同一側，訓練與驗證各用獨立家族。資料來源、版本與使用許可請自行另外記錄。

`--check` 只讀取既有產物，不會改寫。重跑清理或重建同階段的既有切分可加 `--overwrite`；工具會拒絕覆蓋含有無關檔案的目錄。若舊訓練還要續跑，請把原資料另存。

| 階段 | 輸入 |
|---|---|
| CPT | 可用 `./kai clean` 處理 UTF-8 TXT 書籍，或提供含 `text` 和不重複 `doc_id` 的 JSONL。一本書分成數章時，用相同的 `family_id`。 |
| SFT／QAT | 每行一段審閱過的 JSONL 對話，包含 `messages` 陣列。只監督最後一個助理回覆。 |
| RL | 每行一組能驗證的 `prompt` 與精確 `answer`。相關變體用同一個 `family_id`。 |

### CPT：多本 TXT 書籍

每本書或每篇文章用一個檔案，放進你選的資料夾，再用 `--input` 指定實際路徑。檔名不能重複，至少準備兩個獨立家族，不要把多本書合成一個檔案。

KAI 會遞迴掃描子資料夾，並跳過 `.git`、`.hg`、`.svn`、`.venv`、`venv`、`.conda`、`.tox`、`.nox`、`node_modules`、`__pycache__`、`.cache`、`.pytest_cache`、`.mypy_cache`、`.ruff_cache` 這些目錄。檔名去掉副檔名後會成為 `doc_id` 和 `family_id`，所以即使檔案位於不同子資料夾，檔名也不能重複。若有衝突，KAI 會先列出完整路徑，不會寫出結果。

```bash
./kai clean --input "/path/to/your/txt-folder" --output data/books.jsonl --manifest data/books-clean.json
./kai clean --check --output data/books.jsonl --manifest data/books-clean.json
./kai prepare cpt --input data/books.jsonl --output data/cpt
```

#### 跨文件包含偵測

`clean` 預設在終端機的 JSON 摘要和清理 manifest 中列出 `containment.matches`，保留所有通過單篇清理的文件。已有清理後的 JSONL 可用 `clean --check --output data/books.jsonl` 唯讀複查，附上原本的 `--manifest` 可重用規則並核對輸出雜湊。

工具逐段做 NFKC 正規化、忽略大小寫、標點與空白，再比對段落指紋。相同段落按兩份文件中較少的出現次數計算。至少有 3 種相同段落且重疊字元占較短文件的 20% 以上就會列出。正規化段落序列完全相同，或連續相同段落達 1,500 個正規化字元也會列出。改寫或重新分段的內容可能漏掉，共用序言或出版資訊也可能命中。

- `shorter` 和 `longer` 是按正規化字元數排序的文件 ID。`shorter_coverage` 和 `longer_coverage` 分別表示重疊字元占各自全文的比例。
- `shared_paragraphs` 是相同段落總數。`longest_run` 列出最長連續相同的段落數和兩份文件各自的起始段號，從清理後的第 1 段算起。
- 指紋索引使用的記憶體隨段落數增加。需要略過偵測時可加 `--no-containment`，此時 `containment` 為 `null`。

#### 自動去重與驗證集擴充

`--containment-mode auto` 只從新 JSONL 排除重複版本，原始 TXT 保持不變。除了正規化段落序列相同的文件，候選還須達到 `--containment-threshold`（預設 0.90，可設 0.90 至 1），且連續重疊達 100 字元和短文的半數。雙向都達門檻時優先保留原文替代字元較少、正文較長的版本，最後用文件 ID 決定順序。只有單向達標時，較長文件的替代字元數不多於短文才排除短文。每筆排除須直接匹配保留文件。核對清理 manifest 的 `dropped` 可查原因、保留版本與兩份原檔的 SHA-256。

`prepare cpt` 會合併有明確分冊標記（例如「書名. 上」「書名. 下」「書名. 2」）的家族。偵測到重疊占短文至少一半，或連續相同段落達 1,500 字元，也會綁在同一家族。`--check` 會重新比對跨集合重疊。系列名稱不同或正文改寫時，仍建議在輸入 JSONL 明確指定相同的 `family_id`。

以下範例保留舊驗證列，並避免舊訓練文件和偵測到的相關版本進入新驗證集。新版 CPT manifest 保留家族、文件、分冊系列的雜湊別名，包含後續輸入已移除的歷史訓練家族。舊版缺少家族資料的 manifest 仍可讀取；若舊訓練列未包含於新輸入，舊驗證列仍保留，但不允許擴大驗證集，以免洩漏。擴大前請以原始輸入重建參考切分。首次切分可省略 `--keep-validation`。

```bash
./kai clean --input data/zh-tw/raw --containment-mode auto \
  --output data/zh-tw/prepared/books-v2.jsonl --manifest data/zh-tw/prepared/books-v2.manifest.json
./kai prepare cpt --input data/zh-tw/prepared/books-v2.jsonl --output data/cpt-v2 \
  --tokenizer Qwen/Qwen3.5-2B --keep-validation data/cpt \
  --validation-families 10 --validation-tokens 550000
./kai prepare cpt --check --output data/cpt-v2 --keep-validation data/cpt
```

指定 `--tokenizer` 時，切分前先計算實際正文 tokens，寫入分詞檔後核對兩側總數。未指定時依漢字數估算。`--validation-families` 在預算內挑選接近平均長度的完整家族，保留舊驗證列後無法達標就停止。這只平衡長度，無法保證文體均衡。切分 manifest 的 `validation_family_tokens` 記錄各家族用量。訓練時另行指定 `--data data/cpt-v2`，續跑舊 checkpoint 時沿用舊切分。

### SFT：對話

本機 SFT 和 QAT 預設上限為 4,096 tokens，計入格式化後的整段對話，包括歷史訊息和最後回覆。超限資料會退回，不會默默截斷。

```json
{"family_id":"meeting","messages":[{"role":"user","content":"會議改到四點，請重述。"},{"role":"assistant","content":"會議改到下午四點。"}]}
```

```bash
./kai prepare sft --input private/dialogues.jsonl --reviewed --output data/sft
```

### RL：精確答案

```json
{"family_id":"arithmetic","prompt":"只回覆 19 加 24 的阿拉伯數字結果。","answer":"43"}
```

```bash
./kai prepare rl --input private/tasks.jsonl --output data/rl
```

### CPT：在備料時先分詞

底模分詞器確定後，可以在 CPU 上把整篇正文先分詞，不用等 GPU 開機：

```bash
./kai prepare cpt --input data/books.jsonl --output data/cpt \
  --tokenizer Qwen/Qwen3.5-2B
```

如果已切分好且尚未先分詞，改用 `./kai prepare cpt --tokenize-existing --output data/cpt --tokenizer Qwen/Qwen3.5-2B`。只新增 `cpt-tokens/`，不會改寫 JSONL 或原本的 manifest。要改用指令版的其他版本，或選 Base 等其他 Hub 分詞器，請指定 `--revision`；用本機快照時不要加。沒有指定 `--tokenizer` 時，原本只產生 JSONL 的流程仍可用。

分詞結果保留整篇文件及其邊界，不截斷、不補齊。訓練用同一分詞器，換 `--max-length` 或驗證視窗上限時只重新切視窗，不必重新分詞；這不代表既有 checkpoint 能以不同設定續跑。訓練仍會核對資料切分、分詞器及檔案雜湊。若既有產物是用 Base 分詞器製作，改用指令版訓練時，請從原 JSONL 用指令版分詞器重建到新資料夾，或在訓練時加 `--no-data-cache` 直接讀 JSONL。若還要接續 Base checkpoint，請保留舊資料。分詞檔的隱私等級與原語料相同。

### 多核心備料與重用分詞

資料較大時，`clean` 與 `prepare {cpt,sft,rl,qat}` 會依可用 CPU 核心及容器配額平行處理。可用 `--jobs N` 指定程序數，或用 `--jobs 1` 比較單核心。產物列序、來源分組與切分規則不變。Qwen fast tokenizer 也會分批使用多核心分詞；如需自行控制執行緒數，可設定 `RAYON_NUM_THREADS`。

清理好的 TXT 及分詞結果預設存在本機 `~/.cache/kai/data`（若有設定 `XDG_CACHE_HOME` 則用 `$XDG_CACHE_HOME/kai/data`）。可設定 `KAI_DATA_CACHE_DIR`，或在 `clean`、`train` 加 `--data-cache-dir`；要略過快取用 `--no-data-cache`。每次訓練仍會驗原始資料內容；資料、分詞器、視窗長度或不相容的處理程式有變才重建。DDP／FSDP2 共讀同一份快取。

若要換機使用同一份資料，可先建立可攜快取。底模權重不會載入；第一次仍要有可用的分詞器：

```bash
./kai train cpt --dry-run --data data/cpt --model Qwen/Qwen3.5-2B \
  --max-length 2048 \
  --no-hf-upload --data-cache-dir data/cpt/token-cache
```

正式訓練用相同分詞器、程式與視窗長度。把準備好的資料掛載後，KAI 可直接讀裡面的 `token-cache/`，即使它是唯讀。找不到相符快取時，在可寫的本機建立，不會動掛載資料。快取可刪除後重建，內含正文或 token ID，隱私等級與原語料相同；Hugging Face checkpoint 備份不會上傳這些檔案。

[訓練階段指令與驗收方式](guides/training-stages.zh-TW.md)
