# SFT Studio：外部 API、角色卡與 token 預算

`./kai sft-data` 是 KAI 的本機資料生成工具。它使用 Python 標準庫，支援 OpenAI、Mistral 與 Gemini，預設把密鑰、資料庫與生成資料放在 **Git checkout 外面**。生成結果必須經過人工審核才會匯出。

## 快速開始

```bash
cd /path/to/kai
./kai sft-data init
./kai sft-data doctor
./kai sft-data estimate --budget-tokens 50000
./kai sft-data generate --budget-tokens 50000 --limit 2 --concurrency 2
./kai sft-data status
./kai sft-data review
./kai sft-data export --output "$HOME/.local/share/kai/sft-studio/approved.jsonl"
```

預設路徑：

- 密鑰：`~/.config/kai/sft-studio.env`（或 `$XDG_CONFIG_HOME/kai/sft-studio.env`）
- 工作區與 SQLite：`~/.local/share/kai/sft-studio`（或 `$XDG_DATA_HOME/kai/sft-studio`）

`init` 不會覆蓋現有工作區或密鑰檔。密鑰檔必須是 mode `600`；工具會拒絕位於 KAI checkout 內的密鑰、工作區與匯出路徑，也會拒絕群組／其他使用者可讀取的密鑰檔。

## API 密鑰

編輯外部密鑰檔，不要把它複製進 repo：

```dotenv
OPENAI_API_KEY=your_openai_key
MISTRAL_API_KEY=your_mistral_key
GEMINI_API_KEY=your_gemini_key
# 也可使用 GOOGLE_API_KEY 作為 GEMINI_API_KEY 的別名。
```

也可以直接使用同名環境變數；環境變數優先於檔案。可用 `KAI_SFT_ENV_FILE` 或 `--env-file` 指定另一個**專案外**檔案。`config.json` 不接受 `api_key`、auth token、password 等憑證欄位（`max_tokens` 是生成上限，不受影響）。`.gitignore` 另外覆蓋常見憑證檔，`doctor` 會串流掃描 Git working tree、index 與 HEAD 是否包含目前設定的完整密鑰，只回報檔名，不印出密鑰；掃描失敗會直接報錯。這不是完整 Git history 掃描。

生成、快取寫入、review 與 export 還會對設定密鑰做精確全文比對，不只依賴 `sk-` 等格式；命中時內容會被遮蔽且不持久化／不匯出。review 和 export 可用 `--env-file` 指定同一份外部密鑰檔。

模型名稱只是範例，請改成你帳號實際可使用的型號。首次正式生成前先執行：

```bash
./kai sft-data generate --dry-run --limit 1
```

## Token 預估與預算

這一版的預算單位是 **token**（輸入＋輸出），不是美元。可在外部 `config.json` 設定：

```json
"budget": {
  "max_tokens_per_run": 50000,
  "estimate_safety_factor": 2.0
}
```

或在單次執行時覆蓋：

```bash
./kai sft-data estimate --budget-tokens 50000 --limit 4
./kai sft-data generate --budget-tokens 50000 --limit 4 --concurrency 2
# --budget 是 --budget-tokens 的別名。
```

`estimate` 與 `generate --dry-run` 都不讀取密鑰、不呼叫 API、不建立資料庫。每個場景會顯示：

- `estimated`：按目前 prompt、最大輪數與最大輸出估算的邏輯呼叫用量。
- `reserve`：較保守的執行保留量，包含輸入緩衝、最大輸出及可能的重試。
- `calls`／`max_attempts`：邏輯 API 呼叫數與含重試的最大 HTTP 嘗試數。

正式 `generate` 會先排除已完成的 sessions。全新或無相關快取的工作若保守保留量超過預算，會在第一次新 API 呼叫前停止；已有快取時，預估改為警告，因為快取可能覆蓋部分呼叫，實際是否收費由執行時 per-attempt 預算決定。`estimate` 與 `generate --dry-run` 不讀資料庫，因此仍是全新工作的保守估算。執行時使用執行緒安全的共享預算：每次 HTTP 嘗試分別保留額度並寫入 secret-safe ledger，成功使用 provider 的 `usage`，已送出或結果不明的失敗保守扣滿保留額，只有明確未送出才釋放。非法、負值、零或不一致的 usage 不會寫入快取，並保守記帳且發出警告；實際 usage 超過單次保留額時也會停止後續新請求並回報 `reserve_overrun`。相同 cache key 使用 thread＋interprocess singleflight（64 個固定 lock stripes），followers 等待後重讀快取，不重複發送付費請求；不同 key 仍可併發。達到上限後不再發出新請求，部分對話不會被存成可訓練資料，已完成的對話仍可審核。快取命中不消耗本次新請求預算。

**重要限制：**這是輕量啟發式估算，不是各家模型的精確 tokenizer。實際計費以 API 回傳 usage 及 provider 帳單為準；保守係數可提高（1.0–5.0），但不能把啟發式估算宣稱為絕對計費保證。若需要美元上限，之後要另外加入各模型的價格表與費用預算。

## SillyTavern 角色卡

```bash
./kai sft-data import-card /path/to/character.json
./kai sft-data import-card /path/to/character.png \
  --opening '使用者主動打招呼。' \
  --user-goal '使用者想了解角色的過去。' \
  --include-examples
```

支援 V2／V3 的 flat 或 `data` nested JSON（含 UTF-8 BOM），以及常見 PNG `tEXt`／`zTXt`／`iTXt` 內嵌的 `chara`（V2）與 `ccv3`（V3）；同時存在時優先讀取 V3。匯入目的地必須是專案外工作區，來源 SHA-256 用於擋下重複匯入。匯入使用 interprocess lock、候選全量驗證、fsync 備份與包含中斷的失敗回滾；整張 PNG 共享解壓預算並限制文字區塊數，避免 decompression bomb。回滾本身失敗時會明確要求人工恢復，保留備份供檢查。

| 角色卡欄位 | 工具中的用途 |
| --- | --- |
| `name`、`description`、`personality` | 角色名稱、背景與人格 |
| `scenario` | 生成場景 |
| `first_mes` | 保留為角色開場／風格資料，**不會**誤標成使用者訊息 |
| `mes_example` | 預設不匯入；有授權時用 `--include-examples` 加入風格參考 |
| `tags`、`creator`、`character_version` | 保留為角色卡 metadata |

為避免提示詞注入，匯入器刻意忽略 `system_prompt`、`post_history_instructions` 與 extensions 等可覆蓋指令的欄位。角色卡仍是不可信輸入，固定安全規則不可被卡片覆蓋，生成後仍需人工審核。進階 V3 assets／原生 lorebook 尚未完整相容，目前先支援上述核心欄位。

## 審核、匯出與接入訓練

`review` 提供 `a`（核准）、`r`（拒絕）、`s`（略過）、`q`（離開）。`export` 只匯出核准且重新驗證通過的唯一對話，輸出與 manifest 都必須位於 checkout 外，預設不覆蓋既有檔案；需要覆蓋時明確加 `--force`。

匯出格式沿用 KAI 的 `messages` JSONL，可接現有流程：

```bash
./kai prepare sft \
  --input "$HOME/.local/share/kai/sft-studio/approved.jsonl" \
  --reviewed --output data/sft-generated
```

現有 `prepare sft` 的繁體中文、角色順序、個資、長度與資料切分檢查仍會再次執行。Studio 的簡體檢查與整段 Han 存在性檢查也對齊該流程：混合中英文對話只要至少一段 assistant 回覆含漢字即可，不會因單輪英文而誤拒。

## 測試

```bash
python3 -m unittest tests.test_sft_studio tests.test_sft_cards -v
python3 -m unittest tests.test_cli tests.test_prepare_sft -v
```

測試使用假 transport，不消耗真實 API 額度。
