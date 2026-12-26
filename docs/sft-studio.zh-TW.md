# SFT Studio：外部 API、角色卡、品質與可追蹤發版流程

`./kai sft-data` 是 KAI 的本機資料生成工具。它使用 Python 標準庫，支援 OpenAI、Mistral 與 Gemini，預設把密鑰、資料庫與生成資料放在 **Git checkout 外面**。生成結果必須經過人工審核才會匯出。

## 快速開始

### 多輪對話記憶

**SFT 出題提醒**　設計一些多輪記憶題。讓使用者先說明偏好，隔幾輪再問「照我現在的習慣，會點哪杯飲料？」中間可穿插無關話題、他人的偏好、正式變更或撤回提議。最後一問別提示答案，讓模型必須從前文判斷哪項資訊仍然有效。請另編新題，保留 `kai_memory` 原題供評測。

### 生成與審核

```bash
cd /path/to/kai
./kai sft-data init
./kai sft-data doctor
./kai sft-data estimate
./kai sft-data generate --limit 2 --concurrency 2
./kai sft-data budget
./kai sft-data status
./kai sft-data quality
./kai sft-data review
./kai sft-data export \
  --output "$HOME/.local/share/kai/sft-studio/approved.jsonl" \
  --min-families 2 --max-family-share 0.5 \
  --max-repeated-assistant-turns 0

./kai prepare sft \
  --input "$HOME/.local/share/kai/sft-studio/approved.jsonl" \
  --reviewed --output "$D/data/sft-canary"
./kai prepare sft --check --output "$D/data/sft-canary"
```

預設路徑：

- 密鑰：`~/.config/kai/sft-studio.env`（或 `$XDG_CONFIG_HOME/kai/sft-studio.env`）
- 工作區與 SQLite：`~/.local/share/kai/sft-studio`（或 `$XDG_DATA_HOME/kai/sft-studio`）

以下範例中的 `$D` 指足以保存訓練資料與 run 產物的持久資料目錄。

`init` 可安全重複執行：工作區不存在時會建立；空目錄會寫入預設檔；完整且有效的工作區會保留現狀並成功結束，不覆蓋 `config.json`、角色卡、場景、SQLite、review 紀錄或既有密鑰。新工作區也會產生 `README.md`，列出可替換的 teacher、provider、密鑰與 reasoning 設定；`config.json` 本身必須維持有效 JSON，不支援註解。若工作區不完整或內容無效，`init` 會在寫入任何檔案前列出缺少或損毀的項目並以錯誤結束；請修正檔案，或用新的 `--workspace` 路徑建立另一套工作區。密鑰檔必須是 mode `600`，既有密鑰檔不會被覆寫；工具會拒絕位於 KAI checkout 內的密鑰、工作區與匯出路徑，也會拒絕群組／其他使用者可讀取的密鑰檔。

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

### OpenAI 與 Mistral reasoning 設定

OpenAI 與 Mistral 的角色區塊都接受 `reasoning_effort`；Gemini 目前不接受。KAI 會依 provider 套用對應的輸出上限欄位：

- OpenAI：使用 `max_completion_tokens`；當 `reasoning_effort` 不是 `none` 時省略 `temperature`，避免 GPT-6 reasoning 請求被拒絕。
- Mistral：使用 `max_tokens`；一般模型會傳送 `temperature`，Mistral 5 Flash／Nano 的 sampling 由 reasoning effort 控制，因此省略 `temperature`。

常用 teacher 的 Mistral／OpenAI API model ID：

| Teacher | Provider | API model ID | reasoning effort |
| --- | --- | --- | --- |
| Mistral 5 Flash | mistral | `mistral-5-flash` | `low` / `high` / `max` |
| DeepSeek V4.1 Flash 1214 | mistral | `deepseek-v4-1-flash-1214` | `low` / `high` / `max` |
| GLM 5.4 | mistral | `zai-glm-5-4` | `low` / `high` / `max` |
| Mistral Large 4 | mistral | `mistral-large-4` | `low` / `medium` / `high` |
| GPT-6.3 Astra | openai | `gpt-6.3-astra` | `low` / `medium` / `high` / `xhigh` |
| GPT-6.1 Terra | openai | `gpt-6.1-terra` | `none` / `low` / `medium` / `high` / `xhigh` / `max` |
| GPT-6 Luna | openai | `gpt-6-luna` | `none` / `low` / `medium` / `high` / `xhigh` / `max` |

Mistral 上的 DeepSeek V4.1 Flash 請使用 `1214`；`1017` 已棄用。前四個模型都由 Mistral 託管，因此共用 `MISTRAL_API_KEY`；OpenAI 模型使用 `OPENAI_API_KEY`。

KAI 的 OpenAI quota 採穩定的本機家族分組，不追隨官方 Data Sharing 名單即時變更；是否享有官方免費額度仍取決於 provider 帳號與當時政策。

Mistral Large 4 範例：

```json
"generator": {
  "provider": "mistral",
  "model": "mistral-large-4",
  "reasoning_effort": "high",
  "temperature": 0.7,
  "max_tokens": 4000
},
"user_simulator": {
  "provider": "mistral",
  "model": "mistral-5-flash",
  "reasoning_effort": "low",
  "temperature": 0.9,
  "max_tokens": 800
}
```

OpenAI GPT-6.3 Astra 範例：

```json
"generator": {
  "provider": "openai",
  "model": "gpt-6.3-astra",
  "reasoning_effort": "xhigh",
  "temperature": 0.7,
  "max_tokens": 8000
},
"user_simulator": {
  "provider": "openai",
  "model": "gpt-6-luna",
  "reasoning_effort": "none",
  "temperature": 0.9,
  "max_tokens": 800
}
```

`temperature` 欄位保留在設定中是為了 provider 相容性與既有設定相容；實際請求會依上方規則省略。Reasoning tokens 會計入 completion usage 與輸出上限，因此使用 reasoning models 時應提高角色 `max_tokens`。KAI 只會把最終文字 chunks 寫入對話；provider 暴露的 reasoning 文字／摘要與 reasoning token 數會另存到 SQLite `calls` ledger，**不進入 SFT `messages` 或匯出資料**。實際可用 effort 仍以 provider 回應為準；例如 GPT-6.3 Astra 的 Chat Completions 若拒絕 `max`，改用 `xhigh`。

#### Reasoning 稽核記錄

- OpenAI Chat Completions 通常不提供完整 raw chain-of-thought；若回應只有 `completion_tokens_details.reasoning_tokens`，KAI 只記錄 token 數。若 OpenAI 相容端點另存回 `reasoning_content`、`reasoning_details` 或 reasoning summary，文字會作為稽核內容保存。
- Mistral 的 thinking chunks 與 Gemini 的 `thought` parts 會與最終可見文字分開解析；不會被誤當成 KAI 或使用者回覆。
- 每次嘗試寫入 `calls.reasoning_text`、`calls.reasoning_tokens`、`cached`、角色、輪數、provider 與 model。舊資料庫會自動 migration；既有舊列保留空文字與 `NULL` token 數，無法回溯補出當時未記錄的內容。
- `review` 預設在對話後顯示 reasoning 稽核區塊；只想看對話時加 `--hide-reasoning`。
- `status` 與 `status --json` 會顯示 `reasoning_records`、`reasoning_text_records`、`reasoning_tokens`（未快取、實際 API 呼叫）與 `cached_reasoning_tokens`（快取命中重播的 token 數，避免誤計成新用量）。
- 本機快取命中會從原回應重新解析 reasoning，但不會新增 provider tokens。含設定密鑰、疑似個資或 control tokens 的 reasoning 文字會被遮蔽不寫入；reasoning token 數仍保留供稽核。

## 角色 policy

`policy` 可分別設定 KAI generator 與使用者模擬器的補充規則：

```json
"policy": {
  "generator": {
    "extra_rules": [
      "使用繁體中文，語氣自然且不過度諂媚。",
      "KAI 的回覆保持簡短，每次不超過三句話。",
      "不要使用表情符號或網路迷因。",
      "在自然對話的前提下適度推進情節，避免惡性循環。"
    ]
  },
  "user_simulator": {
    "extra_rules": [
      "使用繁體中文，只輸出使用者的下一句話。",
      "扮演自然、真實的使用者，不要刻意加碼或每次都製造衝突。",
      "避免重複提問；必要時可以簡短回應、情緒反應或暫時停頓。",
      "不要替 KAI 決定動作、感受或台詞。"
    ]
  }
}
```

- `policy.generator.extra_rules` 只進入 KAI 的 system prompt。
- `policy.user_simulator.extra_rules` 只進入使用者模擬器的 system prompt。
- 核心安全規則仍由兩者共用，policy 不能關閉或覆蓋它。
- 舊版 `policy.extra_rules` 仍相容，會作為共用規則先套用到雙方，再附加各自規則；新設定建議使用分離結構。

## OpenAI token 額度

額度管控只套用在 **OpenAI**，分為兩組共用額度；Mistral 與 Gemini 不受這項 quota 限制。預設值可在外部 `config.json` 調整：

```json
"budget": {
  "estimate_safety_factor": 2.0,
  "openai": {
    "astra_sol": 250000,
    "terra_luna": 2500000
  }
}
```

| Quota group | 模型家族 | 預設輸入＋輸出額度 |
| --- | --- | --- |
| `astra_sol` | Astra／Sol，含 GPT-6.3 Astra、GPT-6.2 Sol | 250,000 tokens |
| `terra_luna` | Terra／Luna，含 GPT-6 Luna、GPT-6.1 Terra | 2,500,000 tokens |

分組依 KAI 本機政策：`astra`／`sol` 家族歸入 `astra_sol`，`terra`／`luna` 家族歸入 `terra_luna`。因此 `gpt-6-luna` 屬於 `terra_luna`。這套分組刻意與官方名單解耦，避免官方列表更新不及時造成本地 teacher 無法使用。

額度以工作區的 SQLite ledger 持久化，**跨執行持續累計，不會每日或每月自動重置**；只有手動清零才會開始新的額度週期。OpenAI 官方 Data Sharing 免費額度實際上是每日 00:00 UTC 重置，而且單一請求若會超過當日剩餘額度，官方會將整筆請求正常計費後繼續；KAI 則在保留量超過剩餘額度時直接阻擋，因此比官方方案更保守。只計 `cached=0` 的實際 OpenAI API 呼叫，使用 provider 回報的 `total_tokens`，包含輸入、輸出與 reasoning tokens。**KAI 本機回應快取命中時完全不呼叫 API，因此沒有新的 provider tokens**；這不是 OpenAI Prompt Caching，後者的 cached input 通常仍是折價計費，而不是免費，其 tokens 仍包含在 `prompt_tokens`／`total_tokens` 中。Mistral／Gemini 呼叫不會消耗 OpenAI quota。

查看與手動清零：

```bash
./kai sft-data budget
./kai sft-data budget --json
./kai sft-data budget --reset astra_sol
./kai sft-data budget --reset terra_luna
./kai sft-data budget --reset all
```

若還有進行中的 quota reservation，清零會被拒絕。確認沒有生成工作正在執行後，才使用 `--reset all --force` 清除 active reservations。清零會保留 calls 帳本供稽核，但將該組重置時間點之後的用量納入新額度。

`estimate` 與 `generate --dry-run` 都不讀取密鑰、不呼叫 API、不寫入 sessions；若資料庫已存在，會讀取目前 quota 狀態。每個場景會顯示：

- `estimated`：按目前 prompt、最大輪數與最大輸出估算的邏輯呼叫用量。
- `reserve`：較保守的執行保留量，包含輸入緩衝、最大輸出及可能的重試。
- `calls`／`max_attempts`：邏輯 API 呼叫數與含重試的最大 HTTP 嘗試數。
- `OPENAI <group>`：該組的預估保留量、已用、保留中、剩餘與是否足夠。
- `openai_models`（JSON）：每個 OpenAI 角色的 model ID 與本機 quota group。

正式 `generate` 會先排除已完成的 sessions。全新或無相關快取的工作若保守保留量超過 OpenAI quota，會在第一次新 API 呼叫前停止；已有快取時，預估改為警告，因為快取可能覆蓋部分呼叫，實際是否收費由執行時 per-attempt quota 決定。執行時使用 SQLite＋interprocess lock：每次 OpenAI HTTP 嘗試分別持久化保留額度，成功使用 provider 的 `usage` 結算，已送出或結果不明的失敗保守扣滿保留額，只有明確未送出才釋放。非法、負值、零或不一致的 usage 不會寫入快取，並保守記帳；實際累計用量超過額度時會記錄 `overrun` 並阻擋後續新請求。相同 cache key 使用 thread＋interprocess singleflight（64 個固定 lock stripes），followers 等待後重讀快取，不重複發送付費請求；不同 key 仍可併發。達到額度後不再發出新的 OpenAI 請求，部分對話不會被存成可訓練資料，已完成的對話仍可審核。

**重要限制：**保留量是輕量啟發式估算，不是各家模型的精確 tokenizer，也不是美元上限。單次實際 usage 可能高於或低於保留額，成功後會依 provider 回報值結算；若實際累計用量超過額度，工具會記錄超額並停止後續新請求，但無法撤回已發生的用量。這份本機帳本只看得到 KAI 記錄的呼叫，看不到同一 API key 在工具外的用量；實際免費額度仍以 provider 帳單為準。若需要美元上限，之後要另外加入各模型的價格表與費用預算。

官方參考：[OpenAI Data Sharing 免費 token 說明](https://help.openai.com/en/articles/10306912-sharing-feedback-evaluation-and-fine-tuning-data-and-api-inputs-and-outputs-with-openai)、[OpenAI Prompt Caching 計費說明](https://developers.openai.com/api/docs/guides/prompt-caching)。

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

## 審核、品質、匯出與接入訓練

`review` 提供 `a`（核准）、`r`（拒絕）、`s`（略過）、`q`（離開），並預設顯示 provider 暴露的 reasoning 稽核記錄；可用 `--hide-reasoning` 隱藏。可用 `--reviewer NAME` 記錄人工審核者，並用 `--offset`／`--after` 分段處理佇列。生成資料不能自我核准；沒有明確人工決策的 session 不會進入 export。

`status` 顯示 session、call、快取、reasoning 與 run 計數；`quality` 顯示重複對話、家族集中度、場景集中度、品質旗標與拒絕原因；`runs` 顯示每次生成的設定、角色卡、場景、版本與程式碼 fingerprint。預設的 `runs --json` 不含完整 snapshot；確有需要時才用 `--include-snapshots`，因為 snapshot 可能包含原本的工作區文字。

`export` 只匯出核准且重新驗證通過的唯一對話，輸出與 manifest 都必須位於 checkout 外，預設不覆蓋既有檔案；需要覆蓋時明確加 `--force`。Export 會寫入 `kai_sft_export_v3` manifest，記錄 payload SHA-256、reviewer、run/card lineage、品質摘要與 gate 結果。Reasoning 不會進入匯出的 `messages`。

匯出 gate 預設是 `min_families=1`、`max_family_share=1.0`、`max_repeated_assistant_turns=0`。正式資料可依目標能力調整，但第一個真實 canary 固定使用：

```bash
./kai sft-data export \
  --output "$HOME/.local/share/kai/sft-studio/approved.jsonl" \
  --min-families 2 --max-family-share 0.5 \
  --max-repeated-assistant-turns 0
```

匯出格式沿用 KAI 的 `messages` JSONL，可接現有流程：

```bash
./kai prepare sft \
  --input "$HOME/.local/share/kai/sft-studio/approved.jsonl" \
  --reviewed --output "$D/data/sft-canary"
./kai prepare sft --check --output "$D/data/sft-canary"
```

現有 `prepare sft` 的繁體中文、角色順序、個資、長度與資料切分檢查仍會再次執行。Studio 的簡體檢查與整段 Han 存在性檢查也對齊該流程：混合中英文對話只要至少一段 assistant 回覆含漢字即可，不會因單輪英文而誤拒。已辨識的 v3 Studio sidecar 是訓練邊界：`prepare sft` 會重新驗證 payload checksum、列數、strict provenance、reviewer 與 quality gate，不允許把混合或未通過 gate 的匯出接進訓練。

### 兩段對話 canary 與人工 release

第一次真實訓練只使用 **2 段已人工核准的對話**，而且必須來自 2 個獨立 `family_id`。既有 splitter 會產生 1 筆 train、1 筆 validation；這是 canary 路徑，不是正式資料規模。若想要 2 筆 train 加獨立 validation，至少需要 3 段對話或另行設計 canary split 模式。

```bash
# 1. 離線預檢；不會載入模型或啟動訓練。
./kai train sft --dry-run --data "$D/data/sft-canary" \
  --model Qwen/Qwen3.5-2B --no-hf-upload

# 2. 實際訓練（需已完成的 GPU 環境）。
./kai train sft --data "$D/data/sft-canary" \
  --model Qwen/Qwen3.5-2B \
  --output "$D/runs/sft-canary" --max-length 2048 --epochs 1

# 3. 在推論前寫入不可覆寫的 evaluation protocol seal。
./kai eval --write-seal "$D/runs/eval-canary-seal.json" --profile quick

# 4. 使用同一個 seal、prepared manifest 與 training run 做配對評估。
./kai eval --device cuda --full-run "$D/runs/sft-canary" \
  --prepared-data "$D/data/sft-canary" \
  --seal "$D/runs/eval-canary-seal.json" --profile quick \
  --output "$D/runs/eval-sft-canary"

# 5. 人工填完 review.jsonl 的所有 A/B labels，再更新報表。
./kai eval --report-only --output "$D/runs/eval-sft-canary"
```

`training.run.json` 的 signature 會綁定 prepared manifest SHA-256 與 Studio export hashes；evaluation config 會記錄同一條 lineage。`release` verifier 離線重算並核對：

- 剛好 2 段對話、2 個獨立家族、strict v3 provenance、reviewer 與 quality gate；
- prepared train/validation manifest、training run/summary/checkpoint checksum；
- evaluation 的 `base/full` 配對、protocol seal、每個非 exact case 的完整人工 labels，以及重算後的 summary metrics。

```bash
./kai release verify \
  --export "$HOME/.local/share/kai/sft-studio/approved.jsonl" \
  --prepared "$D/data/sft-canary" \
  --training "$D/runs/sft-canary" \
  --evaluation "$D/runs/eval-sft-canary"

# 人工確認評估結果後才寫入新 receipt；既有 receipt 不可覆寫。
./kai release approve \
  --export "$HOME/.local/share/kai/sft-studio/approved.jsonl" \
  --prepared "$D/data/sft-canary" \
  --training "$D/runs/sft-canary" \
  --evaluation "$D/runs/eval-sft-canary" \
  --output "$D/runs/sft-canary-release.json" --reviewer YOUR_NAME

# 發版閘門：目前產物鏈必須與 approved receipt 完全一致。
./kai release check \
  --export "$HOME/.local/share/kai/sft-studio/approved.jsonl" \
  --prepared "$D/data/sft-canary" \
  --training "$D/runs/sft-canary" \
  --evaluation "$D/runs/eval-sft-canary" \
  --receipt "$D/runs/sft-canary-release.json"
```

Release receipt 是最後寫入的人工提交標記；它不會自動部署模型，也不會把訓練 loss 或自動指標當成人工審核。

## 測試

```bash
python3 -m unittest tests.test_sft_studio tests.test_sft_cards -v
python3 -m unittest tests.test_cli tests.test_prepare_sft tests.test_prepare_sft_studio_lineage -v
python3 -m unittest tests.test_sft_eval tests.test_sft_release -v
```

測試使用假 transport，不消耗真實 API 額度。
