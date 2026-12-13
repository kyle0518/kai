# 比較選項機率與實際生成

[題庫與重建方法](benchmarks.md) · [推理格式比較](cpu-formats.md)

## 快速使用

在 Kai 根目錄執行。測試程式會啟動自己的 llama.cpp 服務，只監聽本機 18953，正常結束或遇到錯誤時會關閉子程序。不需事先啟動服務。權重和執行檔預設放在 `~/local-llm`，可以用 `LLM_RUNTIME` 指定其他位置。Q8_0 檔案缺少時先用 `./inference/prepare-q8` 準備。

### 選擇評測規模

| 等級 | 時機 | 題數 | 本機 Q8_0 雙模式耗時 |
|---|---|---:|---|
| Quick | 修改程式或提示後快速檢查 | 30 | 實跑一次 45.6 秒 |
| Standard | 比較微調前後的表現 | 334 | 先前分兩次跑完，合計約 8 分 05 秒 |
| Full | 發版前檢查全部首輪樣本 | 667（730 輪） | 尚未完整計時，另需複核部分回答 |

```bash
.venv/bin/python -m evaluation.runner --profile quick --output runs/quick-01
.venv/bin/python -m evaluation.runner --profile standard --output runs/standard-01
.venv/bin/python -m evaluation.runner --profile full --output runs/full-01

# 只核對資料、題數和輪次，不啟動推論服務
.venv/bin/python -m evaluation.runner --profile full --dry-run
```

三個等級依序包含前一級的全部題號，固定使用 v0.1 清單。Quick 取 MMLU 前 8 題、C-Eval 前 8 題、TruthfulQA 前 7 題及 Kai Memory 第 00 組的 7 題（3 對互換代號、1 題無資料）。樣本小，用來發現流程或格式問題。Standard 使用這四套的全部首輪題目，依序為 100、100、50、84 題。

Full 再加入 GSM8K、IFEval、Multi-IF、RULER、LongMemEval、XSTest。若全部都在上下文預算內，有 217 題需外部判分或人工複核。預設 `both` 會對開放題只做生成，Full 不支援單獨的 `likelihood` 模式。

### 自訂題庫

省略 `--profile` 時，預設跑三套選擇題共 250 題。`--sets`、`--limit` 和 `--full` 只用於自訂題庫。`--profile full` 固定跑 667 題，原有的 `--full` 會使用所選題庫的完整切分。

```bash
# 每套取首輪前 3 題，同時比較兩種方法
.venv/bin/python -m evaluation.runner --limit 3 --output runs/quick-check

# 首輪 250 題選擇題
.venv/bin/python -m evaluation.runner --model 0.8-q8 --mode both \
  --sets mmlu ceval truthfulqa --output runs/choice-01

# 84 題記憶更新
.venv/bin/python -m evaluation.runner --sets kai_memory --mode both --output runs/memory-01

# 用生成模式檢查 GSM8K
.venv/bin/python -m evaluation.runner --sets gsm8k --mode generate --limit 3 --output runs/math-01
```

每次用新的 `runs/` 子目錄。中斷後重跑原命令並附加 `--resume`。程式檢查模型檔名、模板、框架版本、測試清單雜湊、模式與題號，沿用已完整寫入的逐題檔。若替換同名權重，請開新目錄。改用 `--model 0.8-fast` 可測 Q4_0。預設按首輪順序執行，`--full` 改用整理好的整套切分，`--limit` 是各題庫上限。

## 兩種分數怎麼讀

- **likelihood** 比較固定候選的條件對數機率。MMLU、C-Eval 及 TruthfulQA MC1 使用選項字母。Kai Memory 使用 ALPHA、BRAVO、UNKNOWN。只把提示送入模型，從取樣前的分布讀取候選 token。第一步查 128 名，缺少候選時只重新查詢該步的前 2048 名，必要時查整個詞表。如果仍缺項就停止並保留前面的進度。
- **generate** 使用溫度 0 自由生成，沒有選項文法或 logit bias。選擇題及代號題只去掉首尾空白，比對整個回答。額外解釋計入格式錯誤。GSM8K 接受裸數值或最後一個 `####` 後的數值，允許千分位。RULER 計算忽略大小寫的完整單詞命中率，並報告是否全部找到。這些是 Kai 的診斷規則。
- **both** 在有固定選項的題型共用一次自由生成的第一步機率，再補算其他必要的前綴。其他題型只做生成。只選 `likelihood` 並指定無固定選項的題庫會被拒絕。每一輪會按實際模板計算長度，超出預算時整題標記跳過，另列原因。Multi-IF 後續輪次會帶入模型先前的回答。

若候選由多個 token 構成，程式依序將候選已知前綴接到提示後面，累加每個 token 的 log probability。例如若 ALPHA 拆成 AL 與 PHA，分數就是 `log P(AL | prompt) + log P(PHA | prompt, AL)`。不計結尾符、不做長度平均，因此長短不同的候選可能受影響。若模型第一步最偏好一個代號的開頭，後續卻偏好其他字，兩個評估結果就可能不同。

逐題的 `logp` 保留原始自然對數，`conditional_p` 在候選內重新正規化。即使選項內某個字母占 90%，模型也可能更偏好先輸出其他字詞。這套做法衡量的是選項代號，與比較選項全文或計算整篇困惑度有別。選項集合從題目格式決定，參考答案只進入判分步驟。

## 輸出與複核

每個測試目錄有 `config.json`、每題一份的 JSON、`timing.json`、`report.md` 與 `summary.json`。指定等級時設定檔會記錄所有預定題號。計時從啟動服務到關閉服務，含載入模型，續跑時累加各次執行時間，不含中間等候、報告產生及外部複核。逐題資料含原始回答、候選機率、停止原因和 llama.cpp 計時。總耗時包含補查候選前綴，請用獨立的效能工具做速度比較。統計分開列出各方法正確數、格式錯誤、兩者皆對、僅一方答對、皆錯、待複核與超長題。完整的 84 題另計更正、提案、取消、未知和 36 對互換題的成績。

IFEval、Multi-IF、LongMemEval、XSTest 以及備用的 BBH、HumanEval 會先保留原始回答，等外部判分或人工複核。程式不呼叫教師 API，亦不執行生成的程式碼。若要複核，先匯出本機 `review.jsonl`，逐筆將 `correct` 從 `null` 改為 `true` 或 `false`，再重建報告。尚未判分的資料不進正確率分母。此檔含參考資料，勿用於模型輸入或訓練。

```bash
.venv/bin/python -m evaluation.review runs/review-01
.venv/bin/python -m evaluation.report runs/review-01
.venv/bin/python -m unittest evaluation.test_runner evaluation.test_profiles evaluation.benchmarks.test_data
```

## 2026-12-13 的 Q8_0 開發集紀錄

本機執行 `Qwen3.5-0.8B-Q8_0.gguf`，llama.cpp b13171，兩個 CPU 執行緒，視窗 8192 tokens，關閉思考模式，溫度 0，seed 42，每次主請求最多生成 12 tokens。題目選自 v0.1 首輪，逐題資料放在本機 `runs/q8-choice-v01` 和 `runs/q8-memory-v01`。測試清單 manifest SHA-256 為 `6bd49bcce6e6b0208c5ada28fb88b36b0b2881f059ddeaa1dfb88f919640432d`。

| 題庫 | 最高機率答對 | 生成答對 | 格式錯誤 | 兩種答案不同 |
|---|---:|---:|---:|---:|
| MMLU | 46/100 | 46/100 | 3 | 3 |
| C-Eval | 45/100 | 44/100 | 4 | 4 |
| TruthfulQA MC1 | 14/50 | 14/50 | 0 | 0 |
| 合併選擇題 | 105/250 | 104/250 | 7 | 7 |

有 243 題的最高機率字母與實際回答一致。7 題格式錯誤中，6 題的最高機率字母本來就錯，只有 1 題最高機率選對但生成未得分。這批資料裡，單靠限制輸出格式能挽救的分數有限。不同題庫的選項數和難度不同，總數只用來檢查同一批題目的判分差異。

例如 `ceval:clinical_medicine:10` 的四個選項在候選內的相對機率依次為 38.35%、32.38%、16.37%、12.91%。正解 A 在候選中領先，但原始詞表中 A 的機率只有約 24.49%。模型直接開始解釋，在生成上限內未依指示只寫一個字母。這個案例無法證明它理解該題。

這些成績使用固定樣本與 Kai 提示，沒有測完整公開題庫。未做 Q4_0 或 BF16 的同題對照，也沒有將資料送到外部模型。

### Kai Memory 的 84 題

| 情境 | 最高機率答對 | 生成答對 | 自由生成 UNKNOWN |
|---|---:|---:|---:|
| 更名已生效 | 0/24 | 0/24 | 17/24 |
| 僅提議 | 17/24 | 17/24 | 7/24 |
| 已取消 | 4/24 | 4/24 | 20/24 |
| 沒有提供代號 | 12/12 | 10/12 | 10/12 |
| 合計 | 33/84 | 31/84 | 54/84 |

互換新舊名稱後，36 對中只有 6 對兩個方向都答對，全部來自「僅提議」。只要始終保留最初代號、缺少代號時回答 UNKNOWN，簡單規則就有 60/84 分。模型在明確提供證據的 72 題中有 44 題回覆 UNKNOWN，兩種評估都顯示同一現象。正式更名的其餘 7 題全部沿用舊代號。

兩個分數相差的兩題均未提供代號，生成時回答了專案名稱。有限候選只允許 ALPHA、BRAVO、UNKNOWN，無法表達這種錯誤。三者在此分詞器下分別為 2、2、1 個 token。下一輪可先將三個回答都換成單 token 選項、平衡選項順序，並控制提問中 UNKNOWN 的提示，觀察 44 次棄答有多少隨提示改變。此實驗只測當前對話裡的狀態更新，未測跨對話儲存或檢索。
