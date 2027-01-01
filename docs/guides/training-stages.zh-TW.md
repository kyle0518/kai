# 訓練階段與驗收

[首頁](../../README.zh-TW.md) · [English](training-stages.md) · **繁體中文** · [資料格式](../data-formats.zh-TW.md) · [多卡選擇](multi-gpu.zh-TW.md) · [限時訓練與私人 HF 備份](time-limits.zh-TW.md) · [多 token 預測（MTP）](../reference/mtp.zh-TW.md)

以下指令從 checkout 執行。將資料與訓練結果放在可長期保存的磁碟。

開新訓練時可直接用 `./kai plan` 給的指令，或自行指定 `--model`。推薦從 Qwen3.5-2B 指令模型出發。內建的指令版與 Base 都會自動鎖定版本，不用加 `--revision`。其他 Hub 模型請指定 commit、標籤或分支，KAI 會記錄確切的 commit；本機權重則記錄原路徑及檔案雜湊。用 `--resume` 或 `--init-full` 接續時會沿用紀錄，手動指定不同模型或版本會報錯。若舊紀錄只有可變動的分支名稱而沒有 commit，不能用它猜原版。

<a id="cpt"></a>
## 01 · CPT：讓模型熟悉台灣繁中正文

**資料**：每個 UTF-8 TXT 放一本書或一篇文章，不用合併；不同來源至少兩組。每個檔名需唯一。把你有訓練許可的檔案放進自己選的資料夾，用 `--input` 指定實際路徑。資料來源、版本與使用許可請自行另外記錄。

```bash
D="$PWD/work"
./kai clean --input "/path/to/your/txt-folder" --output data/books.jsonl --manifest data/books-clean.json
./kai prepare cpt --input data/books.jsonl --output data/cpt
./kai train cpt --model Qwen/Qwen3.5-2B --data data/cpt --output "$D/runs/cpt" \
  --epochs 1
```

`clean` 去除頁碼等非正文段落，請抽查丟棄原因。已有 JSONL 可跳過清洗：每行含 `doc_id`、`text`；同一本書分章時都給相同的 `family_id`，避免混進驗證集。GPU Linux 的 CPT 每段預設 2,048 tokens，指令會完整訓練一輪。長文分成接續的視窗，訓練不跨視窗保留上下文。若要調整序列長度、批次、學習率或多卡配置，見[常用參數](../reference/cli-reference.zh-TW.md#train)。

### CPT 分批資料接續訓練

同一批 A 中斷，用 `--resume` 接回原權重、optimizer、學習率進度、資料游標與 W&B run，必須保留原資料與訓練設定。A 完成後要訓練新收集的 B，使用 `--init-full`：接手 A 完整權重、原底模版本、LastKV、MTP 和已訓練的 PLE 索引，B 的 optimizer、學習率排程和資料游標重設，步數由 0 開始。不可意外改變模型構造；新階段的 optimizer 與執行參數自行指定。

```bash
./kai prepare cpt --input books-B.jsonl --fixed-validation data/cpt-A --output data/cpt-B
./kai train cpt --data data/cpt-B --init-full runs/cpt-A --output runs/cpt-B --optimizer mix --epochs 1
# B 中斷時，保留 B 的原資料與模型／執行參數續跑。
./kai train cpt --data data/cpt-B --resume runs/cpt-B/checkpoint.pt --output runs/cpt-B-resumed --optimizer mix --epochs 1
# B 完成後，換 C 資料及完成的 B 目錄，重複相同步驟。
```

`--fixed-validation` 會直接複製前一批的驗證檔案（逐位元相同），排除與其相關的訓練家族，不複製 A 的訓練語料。舊版切分若缺少家族別名，不能保證辨識所有改名家族；若需要此保證，請用原始輸入重建參考切分。要直接比較驗證 loss，另保持相同的 validation window 上限、context 長度和 seed。

W&B 的 B／C 沿用直接父 checkpoint 的 run ID，圖表累計 optimizer step；本機 optimizer 及資料游標仍重新開始。B 中斷後 resume 會保留相同 run ID 與偏移量。舊版已分開的 run 歷史不會合併，`--no-wandb` 可暫停上傳而不丟失繼承的監控身分。Hugging Face 備份仍用 `--hf-repo OWNER/PRIVATE_REPO` 或環境設定，同一私人 repo 的 CPT `latest` 更新為新資料的訓練存檔；checkpoint 記錄資料 fingerprint、前階段 lineage 與已驗證的父 Hub revision。請保存各階段 `backup.json` 中的 commit；較早完成版本可用 `./kai restore-run --repo OWNER/PRIVATE_REPO --stage cpt --revision COMMIT --output runs/parent` 還原，再用 `--init-full` 接續。

<a id="sft"></a>
## 02 · SFT：用示範教模型怎麼回答

**資料**：每行一段審閱過的對話。預設上限 2,048 tokens 包含對話歷史、聊天格式和最後一個助理回答。程式只對最後的回答計算 loss；超限會報錯，不會自動截掉前文。
```json
{"family_id":"meeting","messages":[{"role":"user","content":"會議改到四點了，請幫我重述。"},{"role":"assistant","content":"會議改到下午四點。"}]}
```

```bash
D="$PWD/work"
./kai prepare sft --input "$D/private/dialogues.jsonl" --reviewed --output "$D/data/sft"
./kai train sft --data "$D/data/sft" --init-full "$D/runs/cpt" --output "$D/runs/sft" \
  --max-length 2048 --epochs 1
```

**學習率**：第一輪可直接用預設。全量 Adafactor 的相對步長上限是 `2e-4`；改用 AdamW 或 Muon 時自動是 `1e-5`。見[各階段預設與公開配方對照](../reference/optimizers.zh-TW.md#learning-rate)。

**建議先做直接 SFT 對照**：省略 `--init-full`，改加 `--model Qwen/Qwen3.5-2B`，並選另一個新的輸出目錄。同樣資料與預算下，若接 CPT 沒有改善，就保留較簡單的方案。

**同階段續跑不是換階段**：用同一版程式、相同底模、切分、架構、超參數和父模型。如果 `--output` 已存在，KAI 命令列會自動使用新的 `resume-NNNN/` 子目錄，不覆寫舊結果。請傳上一輪的 `checkpoint.pt`，不是整個目錄。步數是**絕對上限**。如果已用完 1 個 epoch，也要提高 `--epochs`。例如接續上面的 SFT：

```bash
./kai train sft --data "$D/data/sft" --init-full "$D/runs/cpt" --output "$D/runs/sft-resumed" \
  --resume "$D/runs/sft/checkpoint.pt" --max-length 2048 --epochs 2
```

保留 `run.json`、`summary.json`、`metrics.jsonl` 和 `checkpoint.pt`。訓練預設使用 `--eval-every auto`：量測初始驗證與前三次成功更新，以 `median` 聚合更新時間（或改用 `--calibration-method ema`，固定 alpha `0.5`），再選出 `ceil(validation_seconds / (update_seconds * 0.05))`，最小為 1、fallback 為 50。第一次週期性驗證完成後會重新校準一次。間隔從本次輸出的成功更新開始計算；可用 `--eval-every N` 手動指定，或用 `--eval-every 0` 關閉週期性驗證。開始與結束仍會驗證。校準輸入、算出的間隔，以及驗證／checkpoint 時間、額外開銷與延後情況都會記錄在 metrics 與摘要中。

驗證列數由 `--validation-windows`（預設 128）限制。新訓練依監督目標長度分四位群，使用 run seed、SHA-256 排序與最大餘數法配置比例，最後恢復原始順序分批。選樣規格與摘要屬於續跑簽章的一部分；舊 CPT 續跑重現原本前綴，舊 SFT 續跑保留完整切分。加 `--save-best` 會保留經核對的 `checkpoint.best.pt` 與 `checkpoint.best.json` 校驗旁檔；`--best-loss-ema ALPHA` 平滑挑選分數，但最佳原始 loss／步數仍以實際值為準。`--keep-best-previous` 保留一份已核對的備援；`--restore-best PATH` 只從權重開始新訓練，不還原優化器或資料游標。最佳 checkpoint 的狀態只屬於本次輸出目錄；續跑會重新挑選本次的最佳結果。舊版程式製作的 checkpoint 可能因原始碼簽章不同而無法精確續跑，請用當時的 checkout 完成該階段。全量 2B checkpoint 約 7 GiB；原子替換可能需要兩份 checkpoint 的空間。加上 `--save-best` 後，還要預留另一份完整 checkpoint 及其暫存檔，且不包含模型快取。

<a id="rl"></a>
## 03 · RL：只獎勵可以驗證的答案

每行使用 `prompt`、`answer`，相關題型共用 `family_id`。預設判定器比對去除首尾空白後的文字；若兩邊都是只有唯一鍵的嚴格 JSON 物件，可用 `--verifier json`，欄位與 JSON 型別必須相符。從已完成的 SFT 權重開始：

```bash
./kai prepare rl --input "$D/private/rl.jsonl" --output "$D/data/rl"
./kai train rl --data "$D/data/rl" --init-full "$D/runs/sft" --output "$D/runs/rl" --max-steps 20
```

離線代號更新題可用 `./kai rl-data generate` 產生 JSON 答案家族，再用 `./kai rl-data check` 獨立重播檢查。訓練前加 `--probe-groups 8` 可從冷凍的 SFT 權重取樣，不更新、不上傳，並查看群組是否有混合獎勵。`--rollout-batch-size N` 可在 CPU／CUDA 上批次取樣同組回答，`--eval-every N` 則可加入週期性貪婪驗證。

一組抽樣全對或全錯不會更新；`no_signal` 不算完成訓練。看未見題是否優於 SFT，而不是只看訓練獎勵。

<a id="qat"></a>
## 04 · QAT：補回 4-bit 量化損失

沿用已審核的 SFT 對話切分與相同的 2,048-token 上限。下例接 SFT；要接 RL 就換成它的完整 run 目錄：

```bash
./kai train qat --data "$D/data/sft" --init-full "$D/runs/sft" --output "$D/runs/qat" \
  --max-length 2048 --epochs 1
```

## 05 · 評估訓練成果

用[同一組題目與解碼設定](../research/stages/04-evaluation.zh-TW.md)比較原始模型與訓練後的 checkpoint。

```bash
./kai eval --device cuda --full-run "$D/runs/sft" --output "$D/runs/eval-sft"
```

<a id="loop"></a>
## Dense 與 Loop

不加 `--loop` 跑原版對照；加上它才開啟兩個獨立迴圈核心（預設共 8 層，全新訓練可用 `--loop-layers N` 調整）。下一階段以 `--init-full` 轉入權重；同類型轉移會繼承舊區間，明確指定衝突寬度則會被拒絕。見 [Loop 訓練與測速](../reference/dual-loop.zh-TW.md)及 [Gated Residual、PLE、MTP 對照](../reference/architecture-lab.zh-TW.md)。

**延伸閱讀**：[路線圖](../../ROADMAP.md)。使用自製或已取得許可的語料，不要提交私人文本、權重或憑證。
