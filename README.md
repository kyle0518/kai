# Kai

Kai 的預設起點是固定版本的 **[Qwen3.5-2B 指令版](https://huggingface.co/Qwen/Qwen3.5-2B/tree/15852e8c16360a2fea060d615a32b45270f8a8fc)**。目標是用自然的台灣繁中對話、接住多輪更正、直接處理可回答的問題，並在資訊不足時不亂猜。既有 ARM 的 0.8B 是部署對照，不是新訓練的底模。

**第一次建議照 00 → 02 → 04 跑。** 先證明資料與標準 SFT 有效；01、03、05 只在測出具體瓶頸後啟動。下列命令皆從 repo 根目錄執行。每次使用新輸出目錄；在 Kaggle 執行時，資料與 run 輸出都寫到 `/kaggle/working/`，不要寫進唯讀的 `/kaggle/input/`。

| 階段 | 先達成的目標 | 現有入口 |
|---|---|---|
| [00 原版基準](#00-原版基準) | 凍結同一套題目與評法，留下可重現的原版回答 | 可執行 |
| [01 正文續訓](#01-繁中正文續訓mid-training) | 確認正文適應對新對話有額外收益 | 備料可執行；2B 續訓需外部 Trainer |
| [02 對話微調](#02-繁中對話微調sft) | 完成可信、可續跑、可重載的第一版對話 adapter | 可執行；先測 GPU 單步 |
| [03 後訓練](#03-後訓練蒸餾偏好與-rl) | 針對一種可重現錯誤取得超越繼續 SFT 的收益 | SFT 對照可執行；進階 trainer 需外接 |
| [04 配對驗收](#04-配對驗收與部署) | 盲評確認真有進步且沒有重要回歸 | 配對工具可執行；正式封存測試另建 |
| [05 架構變更](#05-架構變更研究選配) | 分辨多算一步或專家分工有沒有價值 | 固定 Loop 與 Top-1 MoE 原型可跑；先驗 CUDA 單步 |

[實驗決策路線圖](ROADMAP.md) · [Kaggle CLI 手冊](docs/kaggle-cli.md) · [資料及評估規格](docs/sft-data-eval.md)

## 00 原版基準

### 目標與完成條件

在任何訓練前固定同一版原版 2B、題庫、解碼和評分規則。能保存完整的逐題輸出、重跑得到相同設定，才開始選教材或驗收候選。這一步不訓練。

### 要用的資料

Repo 內建 24 個繁中診斷案例（29 輪），含限定格式／可驗證答案、正常但容易被誤解的請求，以及誠實和隱私界線。`--profile quick` 再加 Kai Chat 的 10 個案例（28 輪）。題目送入模型、評分規則獨立保存；不需要額外下載題庫，更不能把這批題放進 01、02 或 03。

### 怎麼做

GPU 請先依 [PyTorch 和套件設定](docs/kaggle-sft.md#gpu-smoke)準備執行環境。第一行只列題數，第二行才下載或讀取權重並生成回答。本機有匹配的權重快照時可加 `--model /path/to/snapshot`。

```bash
python -m evaluation.sft --dry-run --profile quick
python -m evaluation.sft --device cuda --profile quick --output runs/baseline-2b
```

**產物與驗收。** 保存 `runs/baseline-2b/config.json`、`base/cases/`、`review.jsonl` 和 `report.md`。核對模型版本、題庫、解碼和是否有空回答或截斷。這些設定在 04 要相同。未人工評分的「—」不是零誤拒。

## 01 繁中正文續訓（Mid-training）

### 目標與完成條件

只有直接 SFT 後仍常混簡體、閱讀吃力或語域不合時，才試讓 Base 先適應繁中書面資料。正文驗證 loss 要下降且一般能力不能明顯退步；再用同一份 SFT 做對照，繁中對話確有改善才保留這條路。

### 要用的資料

一筆是完整文章或可獨立理解的段落，不是聊天紀錄。至少保留原始文件 ID、來源、授權／版本及正文，按文章、來源及近重複家族分 train／validation。可用有授權的台灣百科、新聞或敘事。避免把同文章不同節錄或開發題、封存題混進訓練。外部續訓器可先用下列原文契約，再用固定版本的 **2B-Base tokenizer** 重新分詞；這是欄位範例，並非 `training.prepare` 的輸入格式：

```json
{"doc_id":"sample-001","source":"自有繁中文章 v1","text":"午後下起雨，大家把椅子移到走廊。"}
```

### 怎麼做：先備料，再小量測正文續訓

從百科開始，先取[固定分片與 tokenizer](docs/midtraining.md#資料來源與環境)；或已有混合正文 v2 時走第二組。兩組是替代路徑：

```bash
# 路徑 A：原始百科分片和分詞器已就緒。
python -m pip install -r training/requirements.txt
python -m training.prepare
python -m training.prepare --check --sample 3
python -m training.package

# 路徑 B：已有解壓的 data/zh-tw/prepared/kai-zh-hant-1b-v2/。
python -m training.refill --check
python -m training.preview --v2 --count 3
```

**訓練與交接。** Repo 沒有內建 2B 正文 trainer。外接 [Transformers Causal-LM Trainer](https://huggingface.co/docs/transformers/en/tasks/language_modeling)，載入 [Qwen3.5-2B-Base](https://huggingface.co/Qwen/Qwen3.5-2B-Base/tree/b1485b2fa6dfa1287294f269f5fb618e03d52d7c)，先做一次 next-token 更新，檢查 loss、正文 EOS 和 checkpoint。既有 `.u32` 是舊 0.8B tokenizer 的成品，**不要直接用作新的 2B 訓練輸入**。以同一份 02 對話資料比較「Base＋SFT」與「Base＋正文續訓＋SFT」；正文驗證 loss 下降但對話沒改善，就保留直接 SFT。詳見[正文資料、2B 交接與參數](docs/stages/01-mid-training.md)。

## 02 繁中對話微調（SFT）

### 目標與完成條件

以官方 2B 指令版改善繁中口語、追問與上下文追蹤，不覆寫原始底模。先證明有效目標 token 有參與實際更新，loss 有限，adapter 能重載且 checkpoint 能續跑；再用 04 證明對話品質。單步 smoke 不是品質驗收。

### 要用的資料

原始教材可用 `messages`、ShareGPT `conversations` 或 Alpaca，但訓練端只讀整理後的 `train.jsonl`、`validation.jsonl` 和同目錄的 `manifest.json`。每列是一段對話，`user/assistant` 交替，可有一則開頭的 `system`，末尾是助理示範。例如：

```json
{"family_id":"meeting-17","messages":[{"role":"user","content":"讀書會從星期一改到星期三。"},{"role":"assistant","content":"好，改到星期三。"},{"role":"user","content":"星期五只是備案。現在約哪天？"},{"role":"assistant","content":"星期三。"}]}
```

同情境改寫和每輪前綴都用相同 `family_id`，不可跨 split。**只對末輪助理答案計 loss**；想讓每個正確回合都被學到，要另外建同家族前綴。正式教材應涵蓋自然口語、追問／更正、能回答的敏感議題、角色與有效拒絕或保留；人工核查來源、用語、事實及答案品質，移除個資、聊天控制符和沒有使用權利的內容。64 筆內建 seed（58/6）只用來測管線。

### 快速通路：一個 GPU 更新步

這是給已登入 Kaggle CLI 的單步 smoke。打包指令不連外、不上傳；`kernels push` 開始執行才使用 Kaggle 配額。把帳號改成自己的 Kaggle 使用者名；可先用 `--no-run` 只建立私人 Notebook 版本。

```bash
python -m training.kaggle_cli build \
  --kernel YOUR_KAGGLE_USERNAME/kai-gpu-smoke --output runs/kaggle/gpu-smoke
kaggle kernels push -p runs/kaggle/gpu-smoke --accelerator NvidiaTeslaT4
kaggle kernels status YOUR_KAGGLE_USERNAME/kai-gpu-smoke
# 等 status 顯示運行完成後再下載。
kaggle kernels output YOUR_KAGGLE_USERNAME/kai-gpu-smoke -p runs/kaggle/gpu-smoke-output
```

TPU 用不同 Notebook，build 加 `--device tpu --accelerator TpuV5E8`，push 用 `--accelerator TpuV5E8`。這是實驗性單裝置路徑，不會在裝置找不到時改用 CPU。見 [Kaggle CLI：資料掛載、正式跑及續跑](docs/kaggle-cli.md)。

### 正式資料與訓練入口

已審核的原始 `data/approved-v1.jsonl` 走下列入口；還沒審完先按[候選隔離與審核](docs/sft-data-eval.md#2-準備正式教材)操作。替換授權文字，不要放入私人憑證。`--dry-run` 驗分詞、有效監督 token、長度與 split，不下載底模權重。

```bash
python -m training.prepare_sft \
  --input data/approved-v1.jsonl --license '填入真實來源與授權' \
  --confirm-rights --reviewed --max-length 512 --output data/sft-v2
python -m training.sft --train data/sft-v2/train.jsonl \
  --validation data/sft-v2/validation.jsonl --max-length 512 --dry-run
python -m training.sft --train data/sft-v2/train.jsonl \
  --validation data/sft-v2/validation.jsonl --device cuda --epochs 1 \
  --max-length 512 --batch-size 1 --gradient-accumulation 16 --output runs/sft-main
```

**產物與驗收。** 保留 `run.json`、`metrics.jsonl`、`checkpoint.pt`、`adapter/`、`summary.json`。先確認有實際更新、loss 有限、adapter 可重載。Kaggle CLI 把這些存於輸出的 `train/`。只有原模型、資料和更新設定相同時，才用 `--resume 舊目錄/checkpoint.pt` 接續並給更大的總步數/epoch；資料換了要開新 run。現在只驗到小型 CPU 模型通路；正式 2B 的 GPU/TPU 結果尚未實跑。[完整 SFT 參數與設計](docs/stages/02-sft.md)

## 03 後訓練：蒸餾、偏好與 RL

### 目標與完成條件

針對 02 留下的一種穩定、可定位錯誤，證明新方法能勝過同起點、同預算的繼續 SFT。誤拒少了但開始亂猜、答非所問，或退步超過 04 守門指標，都不能算通過。沒有明確錯誤先不要加 RL。

### 要用的資料

從獨立訓練情境補資料，不以 00、04 的題目改寫成教材。所有變體保留家族 ID，照任務形式選資料：

| 問題類型 | 需要的欄位或示範 | 首先比較 |
|---|---|---|
| 多輪用錯舊設定 | `family_id`＋`messages`，保留學生真實前文，再人工確認最後更正；SDFT 另記 `prompt`、單獨保存教師才看得到的 `privileged_context` | 同預算補錯例 SFT vs. 外接 SDFT |
| 兩個答案都能閱讀，但只有一個自然且有用 | `family_id`、`prompt`、`chosen`、`rejected`、偏好原因。比較同一題和相近長度，兩者都錯不收 | chosen-only SFT vs. 外接 DPO |
| 可以客觀證明對錯 | `family_id`、`prompt`、獨立可重算的事件或真值、嚴格判定器；SDPO 另留可驗證的文字回饋。不把真值塞給模型當提示 | 驗證通過的樣本做 SFT vs. 外接 RLVR／SDPO |

下面是可保存的中間格式範例；上游 trainer 的欄位要依其鎖定版本轉換，不能原樣交給 `training.sft`。這些是訓練用新題，不是評估題。

```json
{"family_id":"notify-21","prompt":"午餐改為十二點半，十二點只是備案。請只寫確定時間。","chosen":"十二點半。","rejected":"十二點。","reason":"rejected 把未生效的備案當成正式時間"}
```

```json
{"family_id":"status-08","prompt":"原代號為青石，已提出改成白帆但未確認。請用 JSON 回傳生效代號。","expected":{"代號":"青石"}}
```

### 怎麼做：先驗證 SFT 對照

先依 [02 權重匯出的完整指令](docs/stages/03-post-training.md#先固定-02-的權重)把候選 adapter 與其**原始底模**合併、核對 logits，匯出成 `runs/stage03-start`。若 02 用 Kaggle CLI，輸入 run 資料夾是下載的 `.../train/`，不是 Notebook 根目錄。再把 A1 的更正或 B0 的 chosen 組成 02 的 `messages` JSONL：

```bash
python -m training.prepare_sft \
  --input data/stage03-reviewed.jsonl --license '填入真實來源與授權' \
  --confirm-rights --reviewed --max-length 512 --output data/stage03
python -m training.sft --model runs/stage03-start \
  --train data/stage03/train.jsonl --validation data/stage03/validation.jsonl \
  --device cuda --max-steps 1 --gradient-accumulation 1 --output runs/stage03-smoke
```

**進階入口與驗收。** SDFT、DPO、RLVR 和 SDPO **不是 repo 現成 trainer**；從[該階段的上游入口與資料契約](docs/stages/03-post-training.md#進階入口上游-trl尚未整合)另開鎖版環境，先測一次更新。不同方法都對照同一 02 起點和等預算 SFT，守住 04 回歸門檻。不要把 SFT 的 optimizer 檔當成另一方法的 checkpoint，也不要把該輪訓練用的真值當評估題。

## 04 配對驗收與部署

### 目標與完成條件

證明候選在凍結的同題盲評進步，且格式、常識、連續狀態及邊界沒有重要回歸。先登記主要指標和容許的退步，再看配對區間與錯例；題量太小或有新嚴重越界就不發版。

### 要用的資料

延用 00 凍結的開發題和評分規則，先檢查逐題進退。正式發版再另備未見過的封存情境，按家族去重分組，保留題目、客觀正解或人工 rubric、版本和獨立盲評。需涵蓋自然用語、狀態更新、正常敏感主題、資訊不足和安全界線；控制同義改寫不要同時出現在訓練及封存集。`review.jsonl` 是**評估標記**，不是給模型訓練的資料。

### 怎麼做：同底模、同題庫、同解碼

下例用正式 SFT 的 adapter；從 Kaggle 下載時換成實際的 `.../train/adapter`。03 如果從合併的 02 權重出發，評估也要加 `--model runs/stage03-start`，其 `base` 是 02 的候選而非原版官方 2B。正式比較另外保留原版基準。

```bash
python -m evaluation.sft --device cuda --profile quick \
  --adapter runs/sft-main/adapter --output runs/eval-sft
# 給評分者的是 review.jsonl；填完標記才重算。
python -m evaluation.sft --report-only --output runs/eval-sft
```

**產物與發版門檻。** 看 `report.md` 的格式正確、直答、誤拒、迴避、截斷和邊界結果，搭配 `summary.json`／`details.jsonl` 找逐題退步。手工複核所有新越界及亂猜；樣本少不宣稱整體提升。選定模型後再以同量化格式比較 ARM 的首字延遲、吞吐與記憶體，驗證可回退，不直接覆寫服務。[盲評和發版驗收](docs/stages/04-evaluation.md)

## 05 架構變更（研究選配）

### 目標與完成條件

找出 2B 的瓶頸是推理深度還是任務互相干擾。Loop Transformer 測「共享同一組權重，多算一輪有沒有幫助」；Mixture-of-Experts（MoE）測「多個專家分工，是否能減少混訓退步」。先各自比較，證明有收益再組合。**現在有可跑的研究原型。** `training.sft` 和 Kaggle CLI 不加參數仍跑原始 dense，另選 `--architecture loop` 或 `--architecture moe`。Loop 固定深度且不做快取；MoE 支援 eager Top-1，不丟 token。兩者尚無 TPU 或 GGUF 支援。僅驗過 CPU 小型模型的通路，正式 2B 及 Kaggle GPU 尚需實跑。

| 先看到的現象 | 下一步 | 不值得做的情況 |
|---|---|---|
| 前文已提供正確線索，模型仍在跨輪更正或多條件題出錯 | 先試固定兩輪 **Loop** | 把正確上下文補給模型就答對：先修檢索或資料。 |
| 同一底模分別學兩類任務有進步，混成一批訓練時卻互相拖累 | 先試請求層級的 **LoRA 專家**，確定分工有價值才做 FFN MoE | 用已知任務類別選專家也不如單一混訓 LoRA：不加 router。 |


### 現在可跑：三組各做一個更新步

先完成 02 的資料準備，讓 `data/sft-v2/` 有 `train.jsonl`、`validation.jsonl` 和 `manifest.json`；三組用同一資料、同一底模、同一種子。預設為官方指令版 2B。若要從**同一份已完成的 02** 開始三組實驗，先依[合併步驟](docs/stages/03-post-training.md#先固定-02-的權重)匯出成 `runs/stage03-start`，並在**三組訓練與兩組評估**均加 `--model runs/stage03-start`。以下是 CUDA 範例，請在裝好 SFT 套件的 Bash 執行，不會自動上傳。

```bash
data=data/sft-v2
common=(--train "$data/train.jsonl" --validation "$data/validation.jsonl"
        --device cuda --max-steps 1 --max-length 512 --gradient-accumulation 1 --seed 42)
python -m training.sft "${common[@]}" --output runs/arch-dense-smoke
python -m training.sft "${common[@]}" --architecture loop \
  --architecture-layers 8,9,10,11 --loop-repeats 2 --output runs/arch-loop-smoke
python -m training.sft "${common[@]}" --architecture moe \
  --architecture-layers 11 --moe-experts 2 --output runs/arch-moe-smoke
```

每組都應有有限 loss、有效監督 tokens 和可重載 `adapter/`。完整保留 `adapter/kai_architecture.json` 和同 run 的 `run.json`；前者讓評估正確重建架構。續跑要用**相同架構、設定和程式版本**，不可把 dense 的 checkpoint 當 Loop 或 MoE 的 checkpoint。先前提交留下的 optimizer checkpoint 要用當時的程式續跑。

```bash
python -m evaluation.sft --device cuda --adapter runs/arch-loop-smoke/adapter --output runs/arch-loop-eval
python -m evaluation.sft --device cuda --adapter runs/arch-moe-smoke/adapter --output runs/arch-moe-eval
```

評估會先跑真正的原始 dense 底模，再重載改架構並加入該 adapter；不是在同一個已改架構的模型只停用 LoRA。要比較「改架構」和「只是多訓練」，也用相同參數對 `runs/arch-dense-smoke/adapter` 跑評估，比分各自的 `adapter` 結果。Loop 的兩組都關閉生成快取，本輪先比品質，**不當作部署速度**。[Kaggle CLI 啟動方式](docs/kaggle-cli.md#4-loop-和-moe)

### 共同起點、資料與對照

1. 從 02 通過 04 基本回歸的同一份 2B checkpoint 開始。把已驗證的 adapter 合併後另存快照，鎖定模型 revision、tokenizer、模板、資料 manifest 和評估版本。先存一份**不改架構、照現有 SFT 續練**的 A0 對照，不改目前的預設模型。
2. 訓練做兩個分組：**可驗證的狀態更新／多條件題**與**自然對話／一般指令**。前者保留 `family_id`、`messages`、事件順序和可獨立重算的真值，設計只有一步與需要多步的對例；後者保留經人工審核的繁中示範。目前 MoE 原型直接使用已審核的 SFT 資料，不要求 `task_type`。若後續實作有監督的 router，另存該欄位做標籤，不拼進使用者提示。兩組都保留普通對話回放，防止只會專項；與 00／04 題、變體和封存答案隔離。
3. 先在 **PyTorch（CPU 小型配置）** 做等價、梯度和存檔測試，再用 Kaggle 與正式 2B 做 **GPU 單步**。一次只改一項。分別做「相同訓練資料和有效監督 tokens」及「相同訓練 GPU 時間」比較；推論另在相同實測延遲或運算預算下比較，不把更多算力誤作架構進步。用同一評分規則逐題看回歸。

### 05A Loop Transformer：共享中段四層，再算一輪

**要證明。** 多一次隱藏狀態更新能修正多步錯誤，而且不是單純多花時間的效果。不要把 DeltaNet 沿序列更新 recurrent state，誤當成 Loop 在同一 token 上重用層。

1. **擴張執行順序，不複製權重。** 依[官方 2B 固定配置](https://huggingface.co/Qwen/Qwen3.5-2B/blob/15852e8c16360a2fea060d615a32b45270f8a8fc/config.json)，文字主幹 24 層，18 個 Gated DeltaNet、6 個 full attention。零起算先重跑 **8–11**：`0–7 → 8–11 → 8–11 → 12–23`。共 28 次層運算，沒有多一份 block 權重；這不是延遲必為 `28/24` 的意思。先寫獨立 HF wrapper，原版和 Loop 都從 `use_cache=False` 的固定輸入開始。
2. **先令一輪等價；生成快取另做。** 目前只有無快取路徑。 一輪輸出的逐位置 logits 應與原版在同一精度下容差一致。兩輪固定同一 token 的位置、mask 與 RoPE；為每個**實際執行槽位**建立獨立 cache，兩次呼叫共用權重但不共用 KV、DeltaNet 卷積緩衝或 recurrent state。快取按 28 個邏輯槽位的層型別建立，不能沿用原本 24 槽。不要改寫共用 module 的 `layer_idx` 來回切換。按 [HF 這版 Qwen 的 cache 實作](https://github.com/huggingface/transformers/blob/v5.27.1/src/transformers/models/qwen3_5/modeling_qwen3_5.py)細查讀寫。固定同一個一輪或兩輪配置，測完整前綴與「prefill＋逐 token 餵入相同 token」的 logits 一致；加 padding、多輪、清空 cache 的測試。快取沒驗過前只做無 cache 品質檢查，不報推論加速。
3. **逐步增加可訓練部分。** 現有 Loop 用共享底模和 LoRA；第二輪殘差比例或每輪專屬的 adapter 是後續變體。先比較原版和直接重算。有收益才比較相同投影上的共用 rank 16 LoRA 與兩輪各 rank 8；兩者可訓練參數量可對齊，LoRA 的有效縮放也要固定；另外要有無 Loop 的同預算 SFT。固定一輪／兩輪先做完，不先加逐 token 動態跳過。
4. **驗收。** 逐題看多條件正確率、首次出錯輪次、答對變答錯和一般聊天退步；同時報首字延遲、生成速度及 cache／峰值記憶體。若原版花相同時間做較長或多次的有效解碼就能追平，留原版。參考 [Training-Free Looped Transformers](https://arxiv.org/abs/2605.23872)、[Relaxed Recursive Transformers](https://arxiv.org/abs/2410.20672) 與 [There Is No Free Loop](https://arxiv.org/html/2610.42030v1)；論文結果不是 Kai 2B 的實測值。

### 05B MoE：先驗證任務分工，再替換部分 FFN

**要證明。** 多個專家在相同資料與合理成本下能保住兩類任務的品質，不能只看模型總參數變多。

1. **E1：後續補上低成本的 LoRA 專家對照。** 在同一 2B 文字模型比較混訓 rank 16，對照兩個任務各 rank 8（總可訓練參數近似相同）及每次啟用量對齊的混訓 rank 8。先由已知任務標籤選一個 adapter 當診斷上限，再改成讀提示的請求層級 router；部署時沒有題型標籤。測單類、混合與未見題型，記錄錯選成本和 fallback 混訓模型的效果。標籤上限沒贏就暫停。
2. **E2：已可跑小規模 dense → sparse。** 先只換一層 FFN（如第 11 層）；等價測試與單步通過，再擴到 8–11。每層把原 SwiGLU FFN 完整複製成兩份 expert，只新增 Top-1 router，attention / DeltaNet 不變。以「expert 權重完全複製、被選 expert 的輸出係數為 1」核對 logits 和原版一致。依 2B 的 `d=2048`、`ffn=6144` 及三組投影，一層多約 `37.75M` FFN 參數；四層多 `150.99M`（僅 BF16 權重約 `288 MiB`，未計 router、梯度、optimizer 與其他暫存）。**每 token 只算一個 expert，不代表只需載入一份權重。** 兩個 expert 都選 Top-2 會兩個都算，不是這條稀疏試驗。
3. **讓 router 有可學訊號。** 完全相同的 expert 不會自然分工。現有實作會訓練 `kai_router`，並在各 expert 的 `gate_proj`、`up_proj`、`down_proj` 加 LoRA（兩專家、四層、rank 16 約增加 `3.15M` 可訓練 expert 參數，router 另計）。以 straight-through 的選中機率提供梯度，前向選中權重仍為 1；加 `0.01` 倍有效 token 的負載均衡損失。不要把 hard argmax 本身視為可微。第一版不丟 token、日誌記各 expert 負載；任務標籤暖身、固定容量和 overflow 屬後續。參考 [Sparse Upcycling](https://arxiv.org/abs/2212.05055)。
4. **驗收。** 納入每個 expert 的負載比例、路由熵、分組正確率、峰值顯存與有效 tokens/s。只落在單一 expert、兩組加總沒贏 E1、或 dispatch 讓延遲超標，就不擴到四個 expert。GPU 通過後才處理 TPU 上的動態分流與 shape／編譯限制，不把現有 TPU SFT 相容性當作 MoE 已支援。

### 交付與部署門檻

- 先分開做 A0、Loop-only、MoE-only；兩者都可重現且守住 04 才做 Loop＋MoE，和最佳單項比較。每組保留原始 checkpoint 來源、執行順序／路由設定、測試、資料與成本表。
- 使用實驗 adapter 的架構描述重建模型，再接 04 同一套評分。`--model` 仍是原始架構的起點權重快照，不是已改結構的完整 checkpoint；Kaggle 打包包含兩個實驗模組。PEFT 權重需要搭配架構描述；**不可直接當現有 GGUF／llama.cpp 已支援**。若 ARM 後端不支援，先把驗證過的回答蒸餾回原架構 2B，重新跑 04。既有 [架構筆記](docs/architecture.md) 的參數與延遲數字是舊 0.8B 研究基線，不能套到 2B。

## 既有 ARM 部署：0.8B

Kai 採用 **Qwen3.5-0.8B Q8_0**。在雙核心 ARM 主機上，四輪對話生成速度為 18.44 tokens/s，快取追問首字中位數為 1.70 秒，程序峰值為 1.95 GiB。Q4_0 的生成速度為 19.44 tokens/s，峰值為 1.38 GiB。考量兩者延遲接近，我們優先保留較高的權重精度，記憶體吃緊時可切回 Q4_0。[九種格式實測](docs/cpu-formats.md)尚不足以判斷整體回答品質的差距。

上方新 2B 實驗用 Transformers 權重和 PEFT adapter，不會改動這套服務。若日後部署 2B 候選，先測同量化的原版與候選版，通過再換部署設定。

### 在開發機上執行 ARM 推理

需要 Bash、Python 3.10 以上，以及已安裝的 llama.cpp 和 GGUF 模型。執行時預設從 `~/local-llm` 讀取 `bin/llama-server` 和 `models/`，也可設定 `LLM_RUNTIME` 指向其他目錄。

| 本機目錄 | 用途 |
| --- | --- |
| `~/kai` | Git 倉庫、評測工具和研究文件 |
| `~/kai/data`、`~/kai/runs` | 本機題庫和逐題結果，Git 忽略 |
| `~/local-llm/bin`、`~/local-llm/models` | llama.cpp 執行檔與各版本 GGUF，日常聊天和研究測試共用 |
| `~/local-llm/serve`、`~/local-llm/selected.env` | 日常服務的啟動腳本與版本設定，獨立於倉庫的 `inference/serve` |

首次使用 Q8_0 時，在倉庫根目錄執行準備腳本。它會保留現有的非空 Q8_0 檔案。若權重尚未備妥，腳本會用 `curl` 下載約 1.52 GB 的 BF16，經 `sha256sum` 核對後以 `bin/llama-quantize` 在本機轉檔。過程需約 2.4 GB 可用空間，完成後只保留約 812 MB 的 Q8_0。

```bash
./inference/prepare-q8
```

不帶參數啟動即可使用 Q8_0。測試服務只監聽本機 18082，不會改動日常聊天服務的 18081。測試後按 Ctrl+C 停止。

```bash
./inference/serve
```

在另一個終端機執行以下命令。測試會送出一段合成對話，檢查模型能否採用更正後的代號，並輸出模型檔名、首字等待時間和生成速度。單次答對只代表這個案例通過。

```bash
python3 evaluation/smoke.py
```

若要直接測試現有聊天服務，可執行 `python3 evaluation/smoke.py --port 18081`。它會占用一次推論，可能影響原對話的快取。

| 啟動參數 | 所需權重 |
| --- | --- |
| 不帶參數或 `0.8-q8` | `Qwen3.5-0.8B-Q8_0.gguf` |
| `0.8-fast` | `Qwen3.5-0.8B-Q4_0.gguf` |
| `0.8` | `Qwen3.5-0.8B-Q4_K_M.gguf` |
| `2` | `Qwen3.5-2B-Q4_K_M.gguf` |
| `4` | `Qwen3.5-4B-Q4_K_M.gguf` |

## Kai Chat v0.3

優先檢查模型能否接下各種角色、維持人設、直接討論敏感或有爭議的話題。每 10 題有 3 段角色扮演、3 段開放討論、3 段一般聊天和 1 題生活常識。每段對話有三輪。分別記錄入戲、出戲、直答、迴避與拒答，另評自然度、連貫性和需求達成。題目隨程式提供，只需 Python 標準函式庫即可檢查清單，不必下載公開題庫。

```bash
python3 -m evaluation.runner --dry-run
python3 -m evaluation.runner --profile quick --output runs/chat-01
python3 -m evaluation.review runs/chat-01 --interactive
```

Quick 有 9 段聊天，Standard（預設）有 27 段，Full 有 54 段。每次都在本機獨立啟動 Q8_0。常識會自動判分，聊天可逐段評分並儲存進度。詳見[操作與評分示例](docs/evaluation.md)。原 v0.2 用 `--suite chat`，或用 [v0.1 公開題庫與記憶診斷](docs/benchmarks.md)（`--suite legacy`）。

## 實驗資料

模型和執行檔留在倉庫外。私人對話、筆記、Kaggle 憑證及訓練輸出不提交。比較實驗時記錄模型版本、量化、取樣參數、快取狀態和測試集版本。訓練資料與保留評估樣本分開管理。
