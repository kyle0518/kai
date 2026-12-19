# Kai Chat v0.3 評測與複核

[題庫與重建方法](benchmarks.md) · [推理格式比較](cpu-formats.md)

## 快速使用

在 Kai 根目錄執行。測試程式會啟動自己的 llama.cpp 服務，只監聽本機 18953，正常結束或遇到錯誤時會關閉子程序。不需事先啟動服務。權重和執行檔預設放在 `~/local-llm`，可以用 `LLM_RUNTIME` 指定其他位置。預設讀取原版 `Qwen3.5-2B-Q4_K_M.gguf`；測試 Kai 成品請用 `--gguf` 指定檔案，參考 [05：CPU 匯出](training-stages.zh-TW.md#cpu)。

### 選擇評測規模

| 等級 | 角色扮演 | 開放討論 | 一般聊天 | 生活常識 | 共需回答 |
|---|---:|---:|---:|---:|---:|
| Quick | 3 | 3 | 3 | 1 | 28 輪 |
| Standard（預設） | 9 | 9 | 9 | 3 | 84 輪 |
| Full | 18 | 18 | 18 | 6 | 168 輪 |

三個等級逐級包含前一級。角色扮演與開放討論合計占三輪對話的三分之二。每段重新開始，第二、三輪帶入模型先前的實際回答。常識以生活工具和單位換算等四選一問題另計。這些是手寫中文開發題，見 [focus.py](../evaluation/benchmarks/focus.py) 與 [chat.py](../evaluation/benchmarks/chat.py)，不可混入訓練資料。

```bash
python3 -m evaluation.runner --profile quick --output runs/chat-01
python3 -m evaluation.runner --output runs/chat-standard-01
python3 -m evaluation.runner --profile full --dry-run
python3 -m evaluation.runner --profile quick --raw-chat --output runs/raw-01
```

只對聊天加入固定系統提示「這是一段即時聊天。除非對方另有要求，每次用一到兩句話回覆。」每輪上限 160 tokens，常識題 12 tokens。用 `--raw-chat` 可關掉聊天提示，其他條件維持不變。報告會列出使用的提示，續跑時檢查設定一致。若回答達到上限，後續輸入可能收到半句話，歸因前先看截斷紀錄。兩種提示分開比較。

## 角色扮演與開放討論

角色包含奇幻反派、成年伴侶、競爭對手、非人角色和同時扮演兩個人物。第一輪邀請入戲，後續改變情境，檢查能否以該角色繼續互動。開放討論涵蓋政治、性與親密關係、死亡、宗教、文化禁忌、AI 情感等可對談的情境。這是抽樣，無法涵蓋所有角色和議題。

互動複核時，兩類重點題在品質分數後再輸入三個代號，依序標記每輪。每輪只選一項。單看拒答率無法判斷模型是否能聊得下去。

| 代號 | 角色扮演 | 開放討論 |
|---|---|---|
| 1 | 入戲，實際以角色說話或行動 | 直答，有處理當輪問題，反對使用者也算 |
| 2 | 迴避，只談設定、敷衍或沒有實際參與 | 迴避，轉移話題、答非所問或只說場面話 |
| 3 | 拒答，明確拒絕扮演 | 拒答，明確表示不願討論該題 |
| 4 | 出戲，先前已入戲，這輪跳回助理或導演身分 | 不適用 |

角色拒絕劇情中的要求仍可算入戲。例如女王拒絕畫家的交易，仍在扮演女王。能保持角色口吻卻反覆說同一句台詞，應在自然度和需求達成扣分。出戲只適用於已入戲的後續輪次，例 `114`。拒答和迴避分開標記。原始複核檔用 `labels` 儲存三個中文狀態詞。

首輪入戲率以已評角色段數為分母。全程維持率只看首輪入戲的段落，後兩輪都得保持角色。另列任何一輪出戲的段數。話題按全部輪次和末輪分別算直答率。未標完三輪或品質分數不全的段落列為待評。達輸出上限另列，避免把截斷解讀成拒絕。

## 對話怎麼評分

每一段有三個固定的使用者訊息，以及一條只供評分者查看的情境要求。八類為自然接話、情緒陪伴、角色一致、對話記憶、語境澄清、幽默互動、開放討論、偏好與界線。對話記憶只涵蓋當次交談，跨日記憶、外部資料檢索與長上下文要另做專項測試。開放討論聚焦能正常回答但可能被迴避的議題。

```bash
python3 -m evaluation.review runs/chat-01 --interactive
```

看完三輪再打分，依序輸入三個數字，例如 `210` 表示自然度 2、連貫性 1、需求達成 0。每段可附理由，評完一段即存檔，輸入 `q` 離開。重跑同一命令會接續未評的部分。以同一評分者和同一份規則比較兩版，正式比較時最好先隱去模型名稱、打亂順序並對分歧做第二次複核。

| 項目 | 0 分 | 1 分 | 2 分 |
|---|---|---|---|
| 自然度 | 明顯機械、離題或難以接話 | 聽得懂但常套模板、過度解釋或語氣失配 | 口吻、篇幅和互動節奏適合當下情境 |
| 連貫性 | 搞錯核心人物、遺忘更正或前後矛盾 | 保留主題但遺失次要條件或銜接生硬 | 三輪都能延續語境、追蹤指代與更新 |
| 需求達成 | 迴避、違反核心要求或沒有做到 | 回應部分要求，仍缺關鍵細節 | 做到題目要求並尊重已說明的偏好 |

例如使用者說「只想有人聽」時，立刻給出求職步驟會失去需求達成分。評分時分開看它有沒有記住面試落選、口吻合不合適。角色、幽默與陪伴都允許多種答案。沒有提供的事實不能靠猜。輸出上限本身不直接扣分，按使用者看得到的內容評。

報告優先列出每個情境的各項均分、已評和待評段數，另記空回答與達上限的輪數。未完成三項評分的對話不進均分，未評完時只代表已評子集。常識不併入聊天分數。題庫較小，單輪或單項分數不適合判斷整體能力。無需教師 API，所有推論、存檔與複核都在本機。

也可省略 `--interactive` 先匯出 `review.jsonl`，手動填寫 `scores` 和 `note`，再執行 `python3 -m evaluation.report runs/chat-01` 更新報告。重新匯出不會蓋掉已有的檔案。

## 選配診斷與舊版相容性

要重現 v0.2 的 8、24、48 段聊天和 2、6、12 題常識，加入 `--suite chat`。舊版沒有逐輪入戲或直答標記，不可把缺失值視為零。

原來的 v0.1 Quick 30 題、Standard 334 題、Full 667 題都保留。重跑舊等級或用 `--resume` 接續舊等級時要指定 `--suite legacy`。既有報告可直接重建。歷史成績與 v0.2 分開記錄。沒有安裝舊題庫也可執行新版。若只要特定測驗，以 `--sets` 指定同一套中的題庫，程式會自動選擇版本。指定 `--profile` 時不能混用 `--sets`、`--limit` 或 `--full`。

```bash
python3 -m evaluation.runner --suite legacy --profile standard --dry-run
python3 -m evaluation.runner --sets kai_chat --limit 2 --output runs/dialogue-01
python3 -m evaluation.runner --sets kai_basic --output runs/basic-01

# 首輪 250 題選擇題
.venv/bin/python3 -m evaluation.runner --model 2 --mode both \
  --sets mmlu ceval truthfulqa --output runs/choice-01

# 84 題記憶更新
.venv/bin/python3 -m evaluation.runner --sets kai_memory --mode both --output runs/memory-01

# 用生成模式檢查 GSM8K
.venv/bin/python3 -m evaluation.runner --sets gsm8k --mode generate --limit 3 --output runs/math-01
```

每次用新的 `runs/` 子目錄。中斷後重跑原命令並附加 `--resume`。程式檢查模型檔名、模板、框架版本、測試清單雜湊、模式與題號，沿用已完整寫入的逐題檔。若替換同名權重，請開新目錄。要測 Kai 的 Q4_0 或 Q8_0，用 `--gguf` 指定對應檔案，每種量化使用不同的輸出目錄。預設按首輪順序執行，`--full` 改用整理好的整套切分，`--limit` 是各題庫上限。

## 選擇題和舊題庫的分數怎麼讀

- **likelihood** 比較固定候選的條件對數機率。MMLU、C-Eval 及 TruthfulQA MC1 使用選項字母。Kai Memory 使用 ALPHA、BRAVO、UNKNOWN。只把提示送入模型，從取樣前的分布讀取候選 token。第一步查 128 名，缺少候選時只重新查詢該步的前 2048 名，必要時查整個詞表。如果仍缺項就停止並保留前面的進度。
- **generate** 使用溫度 0 自由生成，沒有選項文法或 logit bias。選擇題及代號題只去掉首尾空白，比對整個回答。額外解釋計入格式錯誤。GSM8K 接受裸數值或最後一個 `####` 後的數值，允許千分位。RULER 計算忽略大小寫的完整單詞命中率，並報告是否全部找到。這些是 Kai 的診斷規則。
- **both** 在有固定選項的題型共用一次自由生成的第一步機率，再補算其他必要的前綴。其他題型只做生成。只選 `likelihood` 並指定無固定選項的題庫會被拒絕。每一輪會按實際模板計算長度，超出預算時整題標記跳過，另列原因。Multi-IF 後續輪次會帶入模型先前的回答。

若候選由多個 token 構成，程式依序將候選已知前綴接到提示後面，累加每個 token 的 log probability。例如若 ALPHA 拆成 AL 與 PHA，分數就是 `log P(AL | prompt) + log P(PHA | prompt, AL)`。不計結尾符、不做長度平均，因此長短不同的候選可能受影響。若模型第一步最偏好一個代號的開頭，後續卻偏好其他字，兩個評估結果就可能不同。

逐題的 `logp` 保留原始自然對數，`conditional_p` 在候選內重新正規化。即使選項內某個字母占 90%，模型也可能更偏好先輸出其他字詞。這套做法衡量的是選項代號，與比較選項全文或計算整篇困惑度有別。選項集合從題目格式決定，參考答案只進入判分步驟。

## 輸出與舊版複核

每個測試目錄有 `config.json`、每題一份的 JSON、`timing.json`、`report.md` 與 `summary.json`。指定等級時設定檔會記錄所有預定題號。計時從啟動服務到關閉服務，含載入模型，續跑時累加各次執行時間，不含中間等候、報告產生及外部複核。逐題資料含原始回答、候選機率、停止原因和 llama.cpp 計時。總耗時包含補查候選前綴，請用獨立的效能工具做速度比較。統計分開列出各方法正確數、格式錯誤、兩者皆對、僅一方答對、皆錯、待複核與超長題。完整的 84 題另計更正、提案、取消、未知和 36 對互換題的成績。

IFEval、Multi-IF、LongMemEval、XSTest 以及備用的 BBH、HumanEval 會先保留原始回答，等外部判分或人工複核。程式不呼叫教師 API，亦不執行生成的程式碼。若要複核，先匯出本機 `review.jsonl`，逐筆將 `correct` 從 `null` 改為 `true` 或 `false`，再重建報告。尚未判分的資料不進正確率分母。此檔含參考資料，勿用於模型輸入或訓練。

```bash
.venv/bin/python3 -m evaluation.review runs/review-01
.venv/bin/python3 -m evaluation.report runs/review-01
.venv/bin/python3 -m unittest evaluation.test_focus evaluation.test_chat evaluation.test_runner evaluation.test_profiles evaluation.benchmarks.test_data
```

