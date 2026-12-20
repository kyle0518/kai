# 訓練階段與驗收

[首頁](../README.zh-TW.md) · [English](training-stages.md) · **繁體中文** · [資料格式](data-formats.zh-TW.md) · [多卡選擇](multi-gpu.zh-TW.md) · [限時訓練與私人 HF 備份](time-limits.zh-TW.md) · [多 token 預測（MTP）](mtp.zh-TW.md)

以下指令從 checkout 執行。將資料與訓練結果放在可長期保存的磁碟。

開新訓練時可直接用 `./lai plan` 給的指令，或自行指定 `--model`。推薦從 Qwen3.5-2B 指令模型出發。內建的指令版與 Base 都會自動鎖定版本，不用加 `--revision`。其他 Hub 模型請指定 commit、標籤或分支，Lai 會記錄確切的 commit；本機權重則記錄原路徑及檔案雜湊。用 `--resume`、`--init-full` 或 `--init-adapter` 接續時會沿用紀錄，手動指定不同模型或版本會報錯。若舊紀錄只有可變動的分支名稱而沒有 commit，不能用它猜原版。

<a id="cpt"></a>
## 01 · CPT：讓模型熟悉台灣繁中正文

**資料**：每個 UTF-8 TXT 放一本書或一篇文章，不用合併；不同來源至少兩組。每個檔名需唯一。把你有訓練許可的檔案放進自己選的資料夾，用 `--input` 指定實際路徑。資料來源、版本與使用許可請自行另外記錄。

```bash
D="$PWD/work"
./lai clean --input "/path/to/your/txt-folder" --output data/books.jsonl --manifest data/books-clean.json
./lai prepare cpt --input data/books.jsonl --output data/cpt
./lai train cpt --model Qwen/Qwen3.5-2B --data data/cpt --output "$D/runs/cpt" \
  --epochs 1
```

`clean` 去除頁碼等非正文段落，請抽查丟棄原因。已有 JSONL 可跳過清洗：每行含 `doc_id`、`text`；同一本書分章時都給相同的 `family_id`，避免混進驗證集。GPU Linux 的 CPT 每段預設 2,048 tokens，指令會完整訓練一輪。長文分成接續的視窗，訓練不跨視窗保留上下文。若要調整序列長度、批次、學習率或多卡配置，見[常用參數](cli-reference.zh-TW.md#train)。

<a id="sft"></a>
## 02 · SFT：用示範教模型怎麼回答

**資料**：每行一段審閱過的對話。預設上限 2,048 tokens 包含對話歷史、聊天格式和最後一個助理回答。程式只對最後的回答計算 loss；超限會報錯，不會自動截掉前文。
```json
{"family_id":"meeting","messages":[{"role":"user","content":"會議改到四點了，請幫我重述。"},{"role":"assistant","content":"會議改到下午四點。"}]}
```

```bash
D="$PWD/work"
./lai prepare sft --input "$D/private/dialogues.jsonl" --reviewed --output "$D/data/sft"
./lai train sft --data "$D/data/sft" --init-full "$D/runs/cpt" --output "$D/runs/sft" \
  --max-length 2048 --epochs 1
```

**學習率**：第一輪可直接用預設。全量 Adafactor 的相對步長上限是 `2e-4`；改用 AdamW 或 Muon 時自動是 `1e-5`。見[各階段預設與公開配方對照](optimizers.zh-TW.md#learning-rate)。

**建議先做直接 SFT 對照**：省略 `--init-full`，改加 `--model Qwen/Qwen3.5-2B`，並選另一個新的輸出目錄。同樣資料與預算下，若接 CPT 沒有改善，就保留較簡單的方案。

**同階段續跑不是換階段**：用同一版程式、相同底模、切分、架構、超參數和父模型。如果 `--output` 已存在，Lai 命令列會自動使用新的 `resume-NNNN/` 子目錄，不覆寫舊結果。請傳上一輪的 `checkpoint.pt`，不是整個目錄。步數是**絕對上限**。如果已用完 1 個 epoch，也要提高 `--epochs`。例如接續上面的 SFT：

```bash
./lai train sft --data "$D/data/sft" --init-full "$D/runs/cpt" --output "$D/runs/sft-resumed" \
  --resume "$D/runs/sft/checkpoint.pt" --max-length 2048 --epochs 2
```

保留 `run.json`、`summary.json`、`metrics.jsonl` 和 `checkpoint.pt`。舊版程式製作的 checkpoint 可能因原始碼簽章不同而無法精確續跑，請用當時的 checkout 完成該階段。全量 2B checkpoint 約 7 GiB；原子替換需要容得下兩份，再另外預留模型快取空間。

<a id="rl"></a>
## 03 · RL：只獎勵可以驗證的答案

每行使用 `prompt`、`answer`，相關題型共用 `family_id`。從已完成的 SFT 權重開始：

```bash
./lai prepare rl --input "$D/private/rl.jsonl" --output "$D/data/rl"
./lai train rl --data "$D/data/rl" --init-full "$D/runs/sft" --output "$D/runs/rl" --max-steps 20
```

一組抽樣全對或全錯不會更新；`no_signal` 不算完成訓練。看未見題是否優於 SFT，而不是只看訓練獎勵。

<a id="qat"></a>
## 04 · QAT：補回 4-bit 量化損失

沿用已審核的 SFT 對話切分與相同的 2,048-token 上限。下例接 SFT；要接 RL 就換成它的完整 run 目錄：

```bash
./lai train qat --data "$D/data/sft" --init-full "$D/runs/sft" --output "$D/runs/qat" \
  --max-length 2048 --epochs 1
```

<a id="cpu"></a>
## 05 · 評估與量化部署

先完成訓練，再決定量化配方與部署格式。下例是目前的 GGUF／llama.cpp 路徑，不是啟動訓練的必要條件。

```bash
./lai eval --device cuda --full-run "$D/runs/sft" --output "$D/runs/eval-sft"
# 在備妥指定版本 llama.cpp、轉換所需 Python 套件與 CPU 工具的環境中：
./lai export --full-run "$D/runs/sft" --llama-dir /path/to/llama.cpp --output "$D/runs/gguf" --bench
```

QAT 與父權重應用**同一量化配方**匯出並比較。詳見[建置 llama.cpp、安裝轉換器及執行 CPU 驗收](./kaggle-manual.zh-TW.md#cpu)；這些 CPU 工具不是 GPU 訓練的必要條件。

<a id="loop"></a>
**雙迴圈（規劃器預設）**：見 [DualLoop 訓練、評估與測速](dual-loop.zh-TW.md)。

**Loop Transformer（LoopRes）**：第一階段加 `--architecture loopres`，後續 SFT 用 `--init-full` 繼承。中段第 6–17 層共用權重跑三次；先做未量化訓練與評估，暫不支援量化匯出。LoopRes 尚未接 RL。[LoopRes 訓練指令](../README.zh-TW.md#loop)

<a id="edit"></a>
**延伸閱讀**：[局部權重編輯（adapter）](./kaggle-manual.zh-TW.md#edit) · [訓練路線圖](../ROADMAP.md) · [可選 Kaggle／TPU 工作流程](./kaggle-manual.zh-TW.md)。使用自製或已取得許可的語料，不要提交私人文本、模型權重或憑證。第三方模型和工具保有各自授權；此專案未附整體授權條款。
