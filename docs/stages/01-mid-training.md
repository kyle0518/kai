# 01 · Mid-training：是否值得先讓 2B 適應繁中正文？

[總表](../../ROADMAP.md) · [下一階段：SFT](02-sft.md) · [既有正文 v2](../corpus-1b-v2.md)

**2B 指令版 CPT 已有內建入口**：先用 `python3 -m training.prepare_stage cpt` 審核原始正文，再用 `python3 -m training.cpt` 或 Kaggle `--stage cpt` 做全量更新；研究 LoopRes 時第一段加 `--architecture loopres`，SFT 用 `--init-full runs/cpt` 接續。完整命令、欄位與驗收見 [01 CPT](../training-stages.zh-TW.md#cpt)。不需要重建十億正文 tokens 的資料，也不會讀取以下歷史 `.u32` 成品。下面另列 Base 模型的獨立研究流程，不是這條指令版全量主線。

## 入口與目前狀態

如果要準備 2B 的原始正文，選下面其中一條備料路徑。命令從 repo 根目錄執行；正文依賴可透過 `python3 -m pip install -r training/requirements.txt` 安裝。這一步**只備料，不更新權重**。

| 現況 | 要執行的入口 | 需要的檔案 |
|---|---|---|
| 從乾淨環境準備百科 | 按[來源與環境](../midtraining.md#資料來源與環境)下載固定分片和 tokenizer，再跑 `python3 -m training.prepare`、`python3 -m training.prepare --check --sample 3`。需要移轉再跑 `python3 -m training.package`。 | 已授權的原始 Parquet 分片及原版分詞器；輸出在 `data/zh-tw/prepared/wiki-zh-hant-v1/` |
| 已有十億正文 tokens 語料 v2 | 把成品解壓到 `data/zh-tw/prepared/kai-zh-hant-1b-v2/`，跑 `python3 -m training.refill --check` 和 `python3 -m training.preview --v2 --count 3` | `manifest.json`、`train.u32`、`validation.u32` 和兩份 Parquet 索引 |
| 重建十億正文 tokens 語料 v2 | 依 [v1 重建](../corpus-1b.md#重建)和 [v2 清理步驟](../corpus-1b-v2.md#操作)逐步執行，重建這份正文資料不是 SFT 的必要條件 | 固定來源、指定 2B-Base 分詞器、暫存與磁碟空間 |

**只想先把 2B 聊天跑起來：** 跳到 [02 SFT](02-sft.md)，不要把 `.u32` 餵給 `training.train`。

## 選配：外接 2B-Base 續訓後交接到 SFT

以下是外接正文續訓的舊流程，和 Kai 內建的 [LoopRes 訓練](../../README.zh-TW.md#loop) 分開。內建流程可讀取文中這個固定 revision 的 Base；會使用原模板的回合 EOS，而 CPT 仍用正文 EOS 切分。若要跑外接研究組 B1/B2，請在 GPU 環境以 [Transformers Causal LM／Trainer](https://huggingface.co/docs/transformers/en/tasks/language_modeling) 為入口，另外準備正文訓練腳本和分組資料：

1. 使用 [Qwen3.5-2B-Base 固定快照](https://huggingface.co/Qwen/Qwen3.5-2B-Base/tree/b1485b2fa6dfa1287294f269f5fb618e03d52d7c)。正文 loader 可沿用本 repo 的 `training.qwen.load_model(model, revision, dtype=...)` 取文字權重；分詞用 `AutoTokenizer.from_pretrained(model, revision=..., trust_remote_code=False)`，不是 SFT 的 `load_tokenizer`。Base 的[原始 tokenizer 設定](https://huggingface.co/Qwen/Qwen3.5-2B-Base/blob/b1485b2fa6dfa1287294f269f5fb618e03d52d7c/tokenizer_config.json)以 `<|endoftext|>` 結束正文，SFT 以 `<|im_end|>` 結束助理回合，兩者不能混用。
2. 用已審核、分割的正文重新分詞，先以單篇切片準備 `input_ids`、`attention_mask` 和 `labels`。在 padding 位置用 `-100`，不要把真實文件末尾的 EOS 一起遮掉；若 PAD 和 EOS 共用 ID，要按 attention mask 判斷。Trainer 的首次驗證設定 `max_steps=1`，核對 next-token loss 有限、存檔重載可復現，再開始下方 0.25M token 小實驗。不要把對話 SFT 的末輪遮罩套到正文。
3. 交接時另存可獨立載入的 safetensors 權重與設定（正文 LoRA 要先合併到**同一 Base**並做等價性驗證）。保留同一詞表及 token IDs，為 **SFT 專用的副本**設定官方相容模板，把 `tokenizer.eos_token` 設為已存在的 `<|im_end|>`，再以 `tokenizer.save_pretrained(...)` 存進該副本。不要覆蓋正文 checkpoint，也不要從指令版拷貝模型設定檔。如果詞表、模板或權重有缺漏，停止並回頭修正。

以已準備 [02 的對話資料](02-sft.md) 和剛匯出的本機副本實跑交接預檢：

```bash
python3 -m training.train --model /path/to/2b-midtrain-chat-snapshot \
  --train data/sft-v1/train.jsonl --validation data/sft-v1/validation.jsonl \
  --max-length 512 --dry-run
```

已用固定版的官方 Base tokenizer 驗證：正文 EOS 是 248044；副本切成 248046 後，Kai 模板檢查和一筆助理回合的編碼能通過。上方預檢只載入 tokenizer、檢查資料與監督 token，不會驗證模型權重。成功後去掉 `--dry-run`，按 [02](02-sft.md) 加上裝置及新輸出目錄做一次更新。不要用 `--resume` 讀取正文訓練的 optimizer。

## 1. 做能歸因的比較

| 組別 | 權重 → 訓練 | 回答的問題 |
|---|---|---|
| A0 / A1 | 2B 指令版原始權重 / 同一版 + 對話 SFT | 低成本基準；單靠示範能改善多少？ |
| B0 | [Qwen3.5-2B-Base](https://huggingface.co/Qwen/Qwen3.5-2B-Base) → 同一組 SFT | 只更換起點的結果如何？ |
| B1 | 相同 Base → 繁中正文適應 → 相同 SFT | B1 − B0 才能估計正文適應的增益；B1 − A1 是最後的產品選擇。 |
| B2 | 相同 Base → 加入獲授權的一般語域回放 → 相同 SFT | 以相同總 token 測回放能否減少遺忘。沒有合適授權就不做。 |

官方將 Base 標為僅經預訓練；它不是現成對話助理。B0/B1 同步使用同一聊天模板、示範順序、可訓練層、更新步數與解碼設定。如果直接對指令版做正文續訓，另開 C 組並加原版回歸測試，不可跟 B 混算。每個組別都從唯讀快照另存，不能覆蓋既有 checkpoint。

## 2. 資料與分詞先過關

1. 先核對 [v1 的原始來源與使用限制](../corpus-1b.md)，再核對 [v2 的過濾與索引](../corpus-1b-v2.md)。清理資料不會自動賦予商用或再散布權。原始聊天記錄、私人網頁與無法釐清授權的文件不納入。
2. 有本機正文、索引與舊版依賴時才執行下列既有命令。缺資料時不要把「找到程式碼」當成「已有 10 億 token 可訓練」。

```bash
python3 -m training.refill --check
python3 -m training.preview --v2 --count 3
python3 -m training.audit --v2 --count 3000
```

3. **分詞相容性是硬條件。** 既有 `.u32` 語料的分詞檔 SHA-256 與固定的 Qwen3.5-2B-Base `tokenizer.json` 相同，正文 EOS 仍為 248044。這只證明兩份分詞檔相同，不表示任一模型的聊天模板或 EOS 設定都相同。現行 2B 指令版 CPT 使用原始 JSONL 正文，由訓練端重新分詞；移植或重建其他 token stream 時必須核對分詞檔、特殊 token 與 manifest。
4. 先依文章／網站來源及近重複群分割，再打包。固定既有驗證集，不拿驗證文本補量；查 SFT、Kai Chat、診斷與封存題的交集。相同段落、不同標點、長片段重刊都要查。重複率異常的來源單獨列出，不以文件數推論 token 比例。
5. 對每來源記錄讀取列、淘汰原因、文章及 token 數、平均重複次數、授權、版本、SHA-256 與 train/validation 分組。對封存題僅由資料管理者做比對，不把測試答案交給生成教師。

## 3. 先小後大的訓練計畫

以下是建議的**起始實驗**，不是官方最佳參數，也不是 `training.train` 的正文模式。這組 Base 研究請用外部 causal-LM 入口，對正文有效位置做 next-token loss；不套對話遮罩。兩篇文章間加 EOS 仍不會隔離注意力；首輪使用單文件切片與 padding mask，確認跨文件遮罩有測試後才啟用 packing。

- **資源試跑**：單裝置先測 context 512、micro-batch 1、累積 8 次；量測熱身後至少 30 個更新，記錄有效 tokens/s、峰值記憶體、編譯時間、儲存和還原耗時。先試可回退的低秩文本 adapter，不在未知記憶體上預承諾全參數訓練。若合併 adapter，再次核對同精度合併前後 logits，留一份未合併版本。
- **先算上限**：可用 token ≈ 穩態有效 tokens/s ×（可用秒數 − 載入、編譯、驗證與存檔秒數）× 0.8；下調到完整更新步數。先測 0.25M 或預算上限較小者；有改善才考慮 1M → 4M。這些是診斷層級，不假設能在單次 Kaggle 執行完整語料。
- **配比與學習率**：先固定資料配比，測低秩 adapter 峰值 LR `2e-5` 和 `5e-5`，前 5% 步線性暖身、後段 cosine 降至 10% 峰值。B1 全部用獲授權的繁中正文；B2 用 80% 專項與 20% 一般回放作起點。若預算足夠，再比較「固定 80:20」和「前半 70:30、後半 90:10」，維持總量和來源總 token 相同，與兩種 LR 設定交叉；不只換配比就宣稱較佳。
- **續跑**：固定每份資料的 shard 順序、文章游標、剩餘 token、隨機狀態、optimizer 與 scheduler。每完成 10% 預算驗證並輪替兩份 checkpoint。斷點還原後首批 token 與不中斷路徑一致才放大；可用時間不足兩次存檔成本就停止。
- **診斷**：分來源報驗證 loss，另測保留的一般能力與相同 SFT 後的口語品質。若 tokenizer 不同，不直接比較 token loss，改以同段原文的總負對數似然除 UTF-8 位元組數，再除 ln(2)，得到 bits/byte。控制起始上下文與 EOS 計分規則。

## 4. 停止與交付

每次保存 `inputs.json`、`mixture.json`、分來源 `metrics.jsonl`、checkpoint、訓練時間與同一組 SFT 後的配對評估。非有限 loss、資料交集或還原不一致直接停。連兩次驗證一般語料 loss 相對 B0 起點惡化超過 5%，先暫停檢查混合與 LR，而非盲目加量。最終依 [04 的配對門檻](04-evaluation.zh-TW.md) 決定是否保留。若 B1/B2 沒贏 A1，就回到直接 SFT；省下的資源補具體錯例。

## 研究依據與邊界

- [PRISM（2026）](https://arxiv.org/abs/2603.17074) 研究模型在 mid-training 中的資料組成與能力保留。其模型尺寸、資料量及推理任務均不同於本案，不能外推成 Kai 的預期分數。
- [Data Schedules and Learning Rate Schedules Should Be Designed Together（2026）](https://arxiv.org/abs/2610.29348) 顯示改變 LR 排程可逆轉資料排程的排序，因此比較時要控制兩者。
- [Continual Pre-training（2024）](https://arxiv.org/abs/2403.08763) 提供回放與重新暖身／降溫的參考。這裡的一般語域回放是代理資料，不是 Qwen 原始預訓練集；80:20 只是假設。
