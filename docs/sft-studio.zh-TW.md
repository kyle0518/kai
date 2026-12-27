# SFT Studio：外部 API、角色卡、品質與可追蹤發版流程

`./kai sft-data` 是 KAI 的本機資料生成工具。外部 API 流程使用 Python 標準庫，支援 OpenAI、Mistral 與 Gemini。本機模型功能另需 PyTorch 和 Transformers。工具預設把密鑰、資料庫與生成資料放在 **Git checkout 外面**。生成結果必須經過人工審核才會匯出。

## 快速開始

### 多輪對話記憶

**SFT 出題提醒**　設計一些多輪記憶題。讓使用者先說明偏好，隔幾輪再問「照我現在的習慣，會點哪杯飲料？」中間可穿插無關話題、他人的偏好、正式變更或撤回提議。最後一問別提示答案，讓模型必須從前文判斷哪項資訊仍然有效。請另編新題，保留 `kai_memory` 原題供評測。

### 生成與審核

提示詞版本 4 把 `user_goal` 留給使用者模擬器。回覆模型的開場資料只有角色卡、場景與開場白。請將預定的更正、撤回及答案放在 `user_goal`，避免把未揭露的資訊寫進場景。模擬器仍可能在對話中說出這些資訊，人工審核時請核對時間順序。執行快照仍記錄場景，請留在私人工作區。

版本更新會改變生成識別碼，舊版場景在新版會視為新工作，正式執行前請先預估。嚴格匯出只採用當前版本與設定相符的核准資料。已匯出的版本 3 仍可驗證，單份 canary 的 manifest、對話和 run 必須使用一致的提示詞版本。

#### 離線預覽與繁中場景

```bash
./kai sft-data estimate --pack tw-dialogue --json
./kai sft-data generate --pack tw-dialogue --limit 2 --dry-run
./kai sft-data quality --tokenizer Qwen/Qwen3.5-2B --max-length 2048
```

`--pack tw-dialogue` 選用 12 個獨立家族的內建場景，包含多人訂單、撤回提議、情緒支持、數字推理與角色扮演。只對當次指令生效，保留原本的 `scenarios.jsonl`。可用 `--scenario tw-parcel-01` 指定場景。每個場景都是對話起點，實際生成才會呼叫模型。第一輪 canary 請沿用下方兩筆流程，勿直接執行整包。

`estimate` 和 `generate --dry-run` 先套用場景選取與 `--limit`，再略過相同設定下已有紀錄的工作。失敗項目須加 `--retry-failed` 才會列入估算。報告中的 `skipped` 包含這些略過的項目。重複執行相同的 `--limit` 會選到原來那批場景。

`quality --tokenizer` 需要安裝訓練依賴及已快取的分詞器，也可指定本機目錄。報告分開統計待審與核准資料，分別去重並檢查整段對話長度，只把最後一個助理回覆和結束符計入監督量。每千個核准目標 token 的用量以整個工作區歷來記錄的非快取 API tokens 計算，包含失敗嘗試的保守記帳。沒有可計算的分母時顯示 `n/a`。這是容量預覽，實際筆數仍取決於來源驗證、審核、匯出門檻、保留題排除和資料切分。

#### 重複對話與保留題

Studio 比對第一則使用者訊息時，會從第 3、4 版的場景 JSON 取出 `opening`，再和後續實際對話一起比對。只換角色卡或場景描述、對話內容相同的紀錄，匯出時只保留一筆。即使開啟 `--include-near-duplicates`，完全重複的對話仍會排除。原始角色卡、訊息和雜湊值都保留。

`prepare sft` 把相同開場白或相同 `family_id` 的樣本連成同一家族，即使答案不同也會分到同一側。保留題檢查會同時掃描完整第一則訊息和拆出的開場白。已經切分的資料可用 `./kai prepare sft --check --output <資料目錄>` 重查，若偵測到跨集合重疊，請從審核過的來源重建到新目錄。只剩一個家族時需要補入獨立情境。常見的簡短問候也可能讓許多對話歸在同一家族，建議讓開場白包含具體事件。不同措辭的同源題仍需共用家族 ID。

#### 印製費用檢查

對於 `tw-budget-01` 這類題目，工具依據使用者明示的印量、每本成本、製版費和贈送本數，將總成本除以可售本數並向上取整。例如印 50 本、每本 30 元、製版費 200 元、送 5 本，最低整數售價為 38 元。明確答錯會標為 `print_price_mismatch`，生成時拒絕，審核、匯出與資料準備時也會攔截。辨識出打平問題但條件或結論不清時，Studio 會顯示 `print_price_unverified` 提醒人工核對。此檢查只涵蓋部分中文句型和最後一次回答，其他算術、推理或人設仍需人工審核。

#### 首批兩筆對話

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

### 多教師蒸餾、盲審與成本

`doctor`、`estimate`、`generate`、`export` 可加 `--teacher flash`、`--teacher deepseek`、`--teacher glm54` 或 `--teacher large4`。依序對應上表四個 Mistral API 模型，使用同一個 `MISTRAL_API_KEY`。只為這次指令切換回覆模型，保留工作區的模擬器、輸出上限、規則與端點。預設工作區的模擬器為 5 Flash，所以 `--teacher flash` 就能讓兩邊都用 Flash。指定教師時預設使用 `high`，可加 `--teacher-effort low` 或 `--teacher-effort max`，Large 4 不支援 max。未指定教師時沿用原設定。

用 `compare` 對相同題目進行多教師比較。預設離線預演，先選前兩題，逐一估算 Flash、DeepSeek 和 GLM。可指定 `--teachers flash deepseek` 或單選 `--teachers flash`。以內建場景預演可直接執行 `./kai sft-data compare --pack tw-dialogue`。下例改用「網路用語與梗的訓練題」產生的八道單輪題。

```bash
E="$HOME/.local/share/kai/sft-examples"
./kai sft-data compare --scenario-file "$E/xiaohe-slang-v2.jsonl" \
  --allow-slang --limit 8 --max-attempts 72
```

上例每位教師各跑八題共 24 次請求，加上工作區設定的兩次重試，最多 72 次 HTTP 嘗試。`--max-attempts` 檢查整批的最大嘗試數，超過時在第一次呼叫前退出，這個限制按次數計算。預演不讀密鑰。確認費率和帳戶可用模型後，為 `compare` 加上 `--execute` 才會實際付費生成。單獨使用 `generate` 時則須加 `--dry-run` 才是預演。

每位教師各有一個 run ID。遇到錯誤時停止後續批次，可用 `runs` 查看進度。相同教師、設定與題目會跳過已處理項目，失敗項目可加 `--retry-failed`，改教師或 effort 會建立新工作。執行後列出本次新完成批次的盲審指令。若先跑兩題再增加到八題，前兩題會跳過，盲審時可用下方指令一起處理所有待審項目。多輪對話可能因第一個回答不同而走向不同，適合比較整段互動。固定使用者訊息的單輪題更方便逐題比較。

```bash
./kai sft-data runs
./kai sft-data review --blind --limit 24
./kai sft-data runs --by-teacher
./kai sft-data runs --json
```

`review --blind` 把相同題目的待審答案放在一起，以隨機產生的 session ID 排列，隱藏模型稽核紀錄。盲審仍需逐筆決定，可全部拒絕。預設取整個工作區的待審佇列，指定批次可加入多個 `--run ID`。這兩種模式皆可搭配 `--limit` 與 `--offset`，不能搭配 `--ranking`、`--min-score` 或 `--after`。若有其他批次，建議明確選取 run。

- `runs --by-teacher` 預設取最近 20 批，支援上表四位 Mistral 教師，按模型和推理強度分開。可多次指定 `--run ID` 限定批次，或加 `--json`。整體通過率的分母是核准加拒絕，包含自動拒絕。共同題只計每位教師都有明確結果的同一題，角色、場景內容、提示詞版本、模擬器與其餘生成設定必須一致。沒有共同題時顯示 `n/a`。小樣本只適合檢查流程。
- 離線預估依最大輪數和每次輸出上限估算。報告分別列出每次請求一次及所有重試用盡的費用，未計供應商折扣或區域加價。`compare`、`generate`、`estimate` 可加 `--max-estimated-usd 0.15`，若含全部重試的整批估算超過 0.15 美元或缺費率，會在發送前退出。輸入 token 是近似值，這個預檢無法保證實際帳單金額，也不會跨次累計。
- `runs` 依每批實際記錄的輸入、輸出 token 估算費用，包含模擬器、重試和未通過的回覆，排除本機快取重播。輸出已含供應商計入的推理 token。分母是這批目前已核准的筆數，尚未扣除後續去重、長度與保留題篩選。待審未清空前不宜比較每筆核准成本。
- 估算採用 [Mistral 全球標準美元單價](https://docs.mistral.ai/inference/pricing?currency=usd)（2026-12-26）。費率或輸入輸出明細不明時，總額顯示 `n/a`，JSON 為 `null`。價目表的 DeepSeek 1017 與 [1214](https://docs.mistral.ai/models/deepseek-v4-flash-1214) 版本不同。核對後可在 `compare`、`estimate`、`generate`、`runs` 加 `--deepseek-rates INPUT OUTPUT`，兩個數字依序為每百萬輸入與輸出 token 的美元單價。`compare --execute` 和 `generate` 會記錄自訂費率供 `runs` 使用，費率調整不觸發重跑。

匯出時重用生成時的教師與 effort，為每位教師各寫一個嚴格驗證的檔案。可加 `--run ID` 限定批次。只把確實有通過審核的檔案交給 `prepare sft`。同題不同答案會共用家族，避免跨訓練與驗證集。下例假設三位教師都有通過的資料，並已設定輸出根目錄 `D`。

```bash
(
  set -eu
  for teacher in flash deepseek glm54; do
    ./kai sft-data export --teacher "$teacher" --output "$E/$teacher.jsonl"
  done
  ./kai prepare sft --input "$E/flash.jsonl" "$E/deepseek.jsonl" "$E/glm54.jsonl" \
    --reviewed --output "$D/data/sft-teachers"
)
```

多教師匯出保留各自的 manifest。不要用 `--allow-mixed-provenance` 合併，訓練程序會拒絕混合來源的 manifest。蒸餾資料只包含可見對話。下載模型、提交生成請求、審核和訓練都各自獨立。

#### 手動設定範例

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

## 自動出題、人設與訂單驗證

先用 `./kai sft-data init` 建立工作區。下面的範例使用 Git 專案外的目錄。題庫可能含私人目標，題庫和各種報告都以 0600 建立，遇到同名檔案會停止。

```bash
W="$HOME/.local/share/kai/sft-studio"
./kai sft-data design --pack mixed --seed 42 --output "$W/tasks.jsonl"
./kai sft-data design --pack social --persona careful --limit 1
./kai sft-data estimate --scenario-file "$W/tasks.jsonl" --json
./kai sft-data generate --scenario-file "$W/tasks.jsonl" --limit 2 --dry-run
```

| 題庫 | 每組題數 | 用法 |
|---|---:|---|
| `social` | 12 | 12 個事件家族，涵蓋協商、界線、同理、遵循指令、澄清、角色扮演、記憶和推理 |
| `orders` | 8 | 四個訂單家族，每題四輪，重播新增、取消、轉讓、撤回及干擾訊息 |
| `mixed` | 20 | 交錯選取上述兩種題目，共 16 個家族 |

`design` 預設用 `mixed`，省略 `--output` 會在終端顯示題目與私人目標。其他生成指令預設讀工作區場景。也可以直接指定 `--pack`，與 `--scenario-file` 擇一使用。用 `--variants 1` 至 `64` 調整每個事件的組合數。同一事件的變體共用家族 ID，因此增加變體不會增加獨立家族數量。相同種子可重建相同的規則題庫。

社交題有八種手寫人設。每種包含職業、語言習慣和五個 1 至 5 的人格分數，依序為開放性、盡責性、外向性、親和性、神經質。程式將高低分轉成模擬器的行為提示。這些分數用來設計互動，沒有依人口分布校準。固定 `--seed` 後切換 `--persona quiet`、`rushed`、`careful`、`curious`、`anxious`、`direct`、`casual` 或 `warm` 可以比較同一事件。用 `quality --json` 檢視工作區的 `skill_counts` 和 `profile_counts`。

訂單題固定四輪，`max_turns` 至少要設為 4。使用者直接依腳本輸入，外部生成每題只需四次助理回覆，另計重試。程式獨立重播訂單變更，再比對最後回覆的 JSON。格式錯誤、缺欄、重複鍵或非整數會觸發 `order_format`，合計錯誤是 `order_total`，合計正確但分錯人是 `order_person`。Studio 和 `prepare sft` 都會驗證完整匹配內建腳本的對話。改寫過的問題、一般自然語言訂單與中途回答仍需人工核對。

## 用一張角色卡展開多輪情境

`expand` 讀取角色卡，在專案外建立可以直接交給 `--scenario-file` 的 JSONL。原工作區和原卡片保持不變。下例使用同一角色的既有場景檔。也可把 `--card` 換成單張 KAI JSON（如 `{"name":"小禾","persona":"與使用者交往一年的女友","style":"偶爾撒嬌，語氣自然。"}`）或採用支援欄位的 SillyTavern JSON、PNG。JSONL 每列的 `character_card` 必須相同，舊的私人目標、審核記錄和場景 ID 都不會沿用。

```bash
E="$HOME/.local/share/kai/sft-examples"
./kai sft-data expand --card "$E/xiaohe.jsonl" --preview 2
./kai sft-data expand --card "$E/xiaohe.jsonl" --situations 50 --personas 8 \
  --variants 5 --seed 42 --output "$E/matrix-v1.jsonl"
./kai sft-data generate --scenario-file "$E/matrix-v1.jsonl" --limit 2 --dry-run
```

- `--situations` 選取 1 到 50 個事件，`--personas` 選取 1 到 8 種使用者說話風格，`--variants` 選取 1 到 5 條對話路徑。預設 5 × 2 × 1 共 10 題。變體依序練習補充需求、改口、撤回、協商、分清自己與他人的偏好。
- `--theme auto` 依人設等欄位的關鍵字選擇日常或伴侶情境。誤判時可指定 `--theme daily` 或 `--theme partner`。伴侶情境預設雙方成年，請使用相符的角色卡。規則版適合日常聊天。特殊世界觀可加 `--model 本機模型目錄`，依角色和事件改寫情境，每個事件和變體只改寫一次，之後搭配不同使用者。
- 50 × 8 × 5 產生 2,000 筆候選任務。每組八種使用者共用開場白，方便觀察後續互動差異。角色卡在公開輸入中，使用者風格和後續目標僅交給模擬器。事件家族 ID 跨種子、角色與變體保持一致。開場白相同也會被 `prepare sft` 合併為同一家族。
- 省略 `--output` 時輸出到預設工作區的 `expanded/` 子目錄，終端會顯示檔案位置。已有同名檔時請指定新路徑。`--preview N` 只列出前 N 題與總數，仍會完整檢查題庫，若有指定本機模型也會執行改寫。正式生成前建議保留小批量的 `--limit`。

## 網路用語與梗的訓練題

[用語表示例](../examples/tw-slang.json) 保存語境、原創例句、參考網址及整理日期。「奶蛙」採用[梗圖與短影音角色](https://udn.com/news/story/7332/9944429)的用法。「咕咕嘎嘎」在本題指[《明日方舟：終末地》二創的小企鵝](https://wattbrother.com/377869)。審核時要分清角色稱呼、模仿叫聲與使用者的情緒。像「我用奶蛙，你用咕咕嘎嘎」是在討論配對頭貼，若直接解讀為撒嬌就偏離了話題。

```bash
E="$HOME/.local/share/kai/sft-examples"
./kai sft-data expand --card "$E/xiaohe.jsonl" --slang-file examples/tw-slang.json \
  --output "$E/xiaohe-slang-v2.jsonl"
./kai sft-data generate --scenario-file "$E/xiaohe-slang-v2.jsonl" --allow-slang --dry-run
```

每詞獨立產生四道單輪題。因為 KAI 只監督最後一則助理回覆，這樣可讓目標行為直接成為訓練答案。此模式不搭配情境矩陣或本機出題選項，仍能用 `self-play --allow-slang --model 本機模型目錄` 產生答案。

| 類型 | 用語表中的使用者訊息 | 審核重點 |
|---|---|---|
| `understand` | 含目標詞的輕鬆對話 | 聽懂情緒、自然接話 |
| `use` | 不含目標詞，情境適合主動玩梗 | 程式要求回覆剛好使用一次，人工確認語氣 |
| `avoid` | 提到目標詞，但明確要求認真聊 | 程式禁止重複目標詞，人工確認是否尊重感受 |
| `explain` | 可用選填的 `explain` 指定問句，省略時自動產生 | 簡潔說明用法，保留語境差異 |

`estimate`、`generate` 和 `self-play` 讀取這類題目時需加 `--allow-slang`。這只會為用語題調整內建的迷因限制，保留表情符號限制、自訂規則和一般情境的原有設定。回覆模型可見用語提示與示例，審核前會攔截完整照抄例句的答案。資料庫的 run 快照仍保留用語表內容，匯出的訓練訊息不附加提示。人工審核會從相符的快照顯示詞義與來源。本機評審也會參考詞義與題型，評分報告不含詞卡文字。

要加入新詞，請複製一筆詞條，更新 `term`、`meaning`、`example`、`understand`、`use`、`avoid`、`source`、`as_of` 後重新展開。多義詞可用 `explain` 指定含目標詞的問句，給出作品、社群或對話脈絡。工具不會連線抓取流行榜或自動更新權重。口語自然度與詞義仍需人工核對。

同一詞的四題共用家族，切分時全部留在同一側。只拿範例兩個詞做切分，會有一個詞整組進入驗證集。要教會指定詞，請搭配其他獨立家族並核對訓練集的實際涵蓋情況。用全新對話測試主動使用、理解及克制，另外抽查無關話題有沒有濫用梗。

## 本機模型、Magpie 與評審

以下路徑請換成本機已有的 Transformers 模型目錄，需有 safetensors 權重和分詞器。生成與評審還需要聊天模板和 EOS。工具只讀本機模型，不下載權重，也不執行模型庫的自訂程式碼。CPU 為預設裝置，支援 CUDA 的環境可加 `--device cuda`。本機模型不消耗外部 API 額度。

```bash
W="$HOME/.local/share/kai/sft-studio"
M="$HOME/models/chat"
J="$HOME/models/judge"

# 只預覽題數與輪數，不載入模型或寫入對話
./kai sft-data self-play --model "$M" --pack mixed --limit 2 --dry-run

# 讓本機模型為兩個社交事件設計新情境並保存題庫
./kai sft-data design --pack social --model "$M" --limit 2 --output "$W/social.jsonl"
./kai sft-data self-play --model "$M" --scenario-file "$W/social.jsonl" --turns 4

# 直接從聊天模板的使用者開頭取樣，連續進行三輪
./kai sft-data self-play --model "$M" --magpie --turns 3 --limit 2

# 只為待審資料評分，人工從高分開始看
./kai sft-data rank --model "$J" --output "$W/ranking.json"
./kai sft-data review --ranking "$W/ranking.json" --min-score 0.8
```

- `design --model` 僅適用於 `social`。模型可填寫場景、開場白及使用者目標，家族、人設與身分由程式指定。輸出須通過欄位、敏感內容和提示詞注入檢查。實際使用前請檢查是否透過改寫洩露目標。
- `self-play` 預設由同一個模型分別扮演兩方，使用 `--simulator 另一個目錄` 可換用獨立使用者模型。一般情境會把私人目標交給模擬器。Magpie 直接從模板取樣使用者訊息，不接受題庫或人設參數，效果取決於模型是否能接續使用者前綴。
- 單次輸出預設最多 256 個 token。若尚未產生結束符便達上限，該次生成失敗。可用 `--max-new-tokens` 調整。實際執行會記錄權重與模板指紋、參數、種子和場景。相同工作會略過已產生的對話，重試失敗項目需加 `--retry-failed`。
- 評審根據對話和快照中的使用者目標，分別為目標達成、一致性、自然度及正確性給 1 至 5 分。總分除以 20，四項平均 4 分即為 0.8。無效分數會略過。報告不含原文。分數只決定這次審核的順序與篩選，低分或未評分對話仍可用一般 `review` 查看。排序模式可用 `--offset` 分頁，已變更的對話必須重新評分。建議另用獨立評審並抽查低分樣本。

## 逐輪比對訓練集與驗證集

```bash
W="$HOME/.local/share/kai/sft-studio"
P="$D/data/sft-canary"
./kai sft-data audit-overlap --input "$P/train.jsonl" --fail-on-match
./kai sft-data audit-overlap --input "$P/train.jsonl" --against "$P/validation.jsonl" \
  --role both --ngram 4 --threshold 0.8 --output "$W/overlap.jsonl"
./kai sft-data audit-overlap --input "$P/train.jsonl" --against "$P/validation.jsonl" \
  --role user --embedding-model "$HOME/models/encoder" --cosine 0.92
```

輸入為每行一筆含 `messages` 的 JSONL。省略 `--against` 時比對內建保留題，此時參照行號對應去重排序後的題目清單。指定同一個檔案可檢查不同對話間的重複，每一對只列一次。預設只比使用者，選 `assistant` 或 `both` 也只會在相同角色間比對。系統訊息不計，第一則使用者訊息會拆出場景開場白。

- 文字先正規化字寬、大小寫、常見標點和空白。完全相等即命中，長度至少 12 字的連續子字串會另行標記。字元 n-gram 包含率以兩邊共有的不同片段數除以較小的片段集合大小，雙方都至少有 8 個不同片段才計算。
- 選配的本機編碼器在 CPU 上對原文做遮罩平均池化與正規化，逐一比較餘弦相似度。請選適合此池化方式的模型。過長輸入會報錯。索引與向量會放在記憶體，向量比較次數隨兩邊輪數乘積成長，適合先跑小批次。
- 報告列出雙方的行號、角色、各自第幾輪與命中依據，從 1 開始計數，不含原文。`matches` 是配對數，`matched_reference_turns` 是有命中的不同參照輪數。多個方法可同時命中。`--fail-on-match` 遇到命中時回傳狀態碼 1。這個指令不會改寫或移除資料。短句、共用格式指令與訂單題的固定結尾都可能命中，請先人工確認，再依家族重切資料。

## 可參考的開源專案

KAI 參考以下公開設計，自行實作對應流程。原專案的資料集、完整模擬環境及訓練迴圈未納入。

| 專案 | 現有做法 | 在 KAI 可以怎麼驗證 |
|---|---|---|
| [Sotopia-π](https://github.com/sotopia-lab/sotopia-pi/blob/main/README.md) | 自動設計社交任務，分別收集專家與自身模型的互動，再依評分篩選 | 固定情境，比較兩種對話來源的人工核准率與人設一致性 |
| [NVIDIA NeMo UserSim](https://github.com/NVIDIA-NeMo/UserSim/blob/main/docs/personas.md) | 讓使用者的人格特質和語言影響互動 | 固定事件，只改使用者說話習慣，檢查對話長度和澄清行為有沒有變化 |
| [Sierra τ²-bench](https://github.com/sierra-research/tau2-bench/blob/main/docs/evaluation.md) | 從參考行動推導目標狀態，分別檢驗結果與應傳達的資訊 | 將訂單、改口、撤回寫成可重播的狀態變更，對照最後回答 |
| [AllenAI Open Instruct](https://github.com/allenai/open-instruct/blob/main/decontamination/README.md) | 依角色逐輪索引對話，支援全文、n-gram 和向量比對，輸出命中明細 | 用改寫題和常用短句測量漏判及誤判，先產出人工可核對的報告 |
| [Distilabel Magpie](https://distilabel.argilla.io/latest/components-gallery/tasks/magpie/) | 利用支援的聊天模板生成使用者提問，再接續助理回答 | 在可控制模板的本機模型上試產開場白，和人工設計的題目比較多樣性 |

## 測試

```bash
python3 -m unittest tests.test_sft_studio tests.test_sft_cards tests.test_sft_dialogue_checks -v
OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 .venv/bin/python -m unittest tests.test_sft_extensions tests.test_sft_expand -v
python3 -m unittest tests.test_cli tests.test_prepare_sft tests.test_prepare_sft_studio_lineage -v
python3 -m unittest tests.test_sft_eval tests.test_sft_release -v
```

測試使用模擬 API 回應和暫存的小型模型，不消耗真實 API 額度。
