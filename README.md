# Kai · 繁中對話模型

用 **Kaggle GPU** 微調 [Qwen3.5-2B 指令版](https://huggingface.co/Qwen/Qwen3.5-2B/tree/15852e8c16360a2fea060d615a32b45270f8a8fc)，交付能用 **llama.cpp 在 CPU 對話**的 GGUF。只訓練文字主幹的 rsLoRA，沒有把兩張 T4 當成一張大顯卡，也不是全參數訓練。

**先跑通：** [GPU 單步](#start) → [SFT](#sft) → [CPU 量化](#cpu)<br>
**完整實驗：** [CPT](#cpt) → [SFT](#sft) → [RL](#rl) → [QAT](#qat) → [GGUF](#cpu)<br>
**研究選配：** [Loop Transformer / MoE](#loop) · [權重編輯](#edit)

| 要改善什麼 | 準備什麼 | 通過才往下走 |
|---|---|---|
| [01 繁中語感](#cpt) | 文章、段落 | 同一份 SFT 後，優於直接 SFT |
| [02 對話](#sft) | 多輪問答 | 自然、聽懂更正，沒有增加臆測 |
| [03 答題正確率](#rl) | 可精確驗證的問答 | 新題答對率提升，不只訓練分數上升 |
| [04 低位元品質](#qat) | 代表實際用法的對話 | 同格式下勝過直接量化 |
| [05 CPU 推論](#cpu) | 選定的 adapter，不用新資料 | GGUF 實測品質、速度和記憶體合格 |

> **驗證範圍**：已在 CPU 離線重播四段 Kaggle Notebook，小型 Qwen3.5 用合成資料實際取樣與更新；另測過合併、GGUF 解碼與測速。尚未在 Kaggle 跑完整 2B，沒有實測品質或吞吐承諾。

<a id="快速通路一個-gpu-更新步"></a>
<a id="start"></a>
## 先跑一個 GPU 更新步

用 GitHub Codespaces 開啟本 repo 時，[開發容器](.devcontainer/devcontainer.json) 會安裝輕量 CLI 並跑離線測試；在終端機執行 `source .venv/bin/activate`。本機則在自己的 Python 3.12 環境執行。兩者都從 repo 根目錄開始。先登入 [Kaggle CLI](https://github.com/Kaggle/kaggle-cli/blob/main/docs/README.md)；`U` 填 Kaggle 帳號，不一定等於 GitHub 帳號。以下輸出目錄都要用新的。

```bash
python -m pip install -r training/requirements-cli.txt  # Codespaces 已安裝可略過
kaggle auth login  # 已登入可略過
U=YOUR_KAGGLE_USERNAME  # 換成你的 Kaggle 帳號（小寫）
python -m training.kaggle_cli build --kernel "$U/kai-sft-check" --output runs/smoke
kaggle kernels push -p runs/smoke --accelerator NvidiaTeslaT4
kaggle kernels status "$U/kai-sft-check"
```

`build` 只在本機打包，**`push` 才上傳並啟動**。只想存草稿，在 push 加 `--no-run`。內建 64 筆示範只驗通路，不代表可交付的模型。成功後：

```bash
kaggle kernels output "$U/kai-sft-check" -p runs/download
cat runs/download/kai-sft-check/train/summary.json
```

看 `step=1`、監督 token 大於 0、loss 有限。首次正式實驗前，固定同一份評測題；所有階段用同一模型版本、模板、rank、alpha。每段都產生**一份累積 adapter**，下一段只接上一份，不重複疊加。

<details>
<summary><strong>正式資料怎麼上傳？如何改跑本機、續跑或評估？</strong></summary>

每個章節先清洗本機檔案，再建 Kaggle 私人 Dataset。先設定來源與授權，只有逐筆檢查過、確實獲准使用及上傳的資料才加確認旗標。格式是 UTF-8 JSONL，一行一筆；欄位範例不是完整資料集，分割至少需要兩個獨立家族。

```bash
RIGHTS='換成實際來源、版本、授權與用途'
LICENSE='換成 Kaggle 接受的實際授權名稱'

# 範例：CPT 用 cpt / kai-text；SFT 用 sft / kai-chat；RL 用 rl / kai-tasks。
stage_data() {
  python -m training.kaggle_cli stage-data --stage "$1" --prepared "data/$1" \
    --dataset "$U/$2" --license "$LICENSE" --license-description "$RIGHTS" \
    --output "runs/upload-$1" || return
  kaggle datasets create -p "runs/upload-$1" -t
}
```

`stage_data` 會上傳，預設私人，不要加 `--public`。等 `kaggle datasets status "$U/kai-text"` 等確認可用再送相應訓練。只取清洗後的 `manifest.json`、`train.jsonl`、`validation.jsonl`，不打包原始資料、金鑰或本地權重。正規表示式與保留題過濾無法代替人工審查。

**本機訓練／評估**先安裝對應裝置的 PyTorch，再安裝 `python -m pip install -r training/requirements-sft.txt`。先用 `python -m evaluation.sft --dry-run --profile quick` 看題數，再以 `python -m evaluation.sft --device cuda --profile quick --output runs/base` 留下原版結果。

**跨階段**用 `--from-kernel`，它會掛載前一個已完成的 Notebook 輸出，檢查底模、模板、權重及訓練紀錄，重設 optimizer。**同一階段中斷**才用 `--kernel-source "$U/舊作業" --resume /kaggle/input/.../train/checkpoint.pt`，保留相同資料、起始 adapter 和設定；`--max-steps` 是累計上限。掛載目錄不符預設時，改用 `--dataset-source` 搭配 `--data`、`--kernel-source` 搭配 `--init-adapter` 指向實際路徑。見 [Kaggle 手冊](docs/kaggle-cli.md)。

</details>

<a id="cpt"></a>
## 01 · CPT：讓模型熟悉台灣繁中正文

**目的**：補足詞彙、語域與行文。這裡對同一個指令版做領域續訓，不偷偷換成 Base。若直接 SFT 已更好，就跳過本段。

```json
{"doc_id":"report-2026-01","family_id":"river","text":"午後雨勢逐漸變大，河岸步道暫時封閉，請遊客改走堤頂道路。"}
```

<details>
<summary>清洗、送訓、驗收</summary>

`doc_id` 必填。同篇節錄用同一 ID；不同版本或近似內容用同一 `family_id`。短於 12 個漢字、可疑個資、控制符、明顯簡體及重複文章會被過濾。從原始正文重新分詞，不沿用舊版 `.u32`。每篇獨立，以 `<|endoftext|>` 分界，切窗時重疊一個上下文 token，不重複計算標籤。

```bash
python -m training.prepare_stage cpt --input private/articles.jsonl \
  --license "$RIGHTS" --confirm-rights --reviewed --output data/cpt
stage_data cpt kai-text
# 資料集就緒後：
python -m training.kaggle_cli build --stage cpt --mode train --kernel "$U/kai-cpt" \
  --from-dataset "$U/kai-text" --max-steps 100 --output runs/job-cpt
kaggle kernels push -p runs/job-cpt --accelerator NvidiaTeslaT4
```

本機入口 `python -m training.cpt --train data/cpt/train.jsonl --validation data/cpt/validation.jsonl --output runs/cpt`。預設學習率 `5e-5`，驗證最多 128 個視窗。先看同一批正文的驗證 loss，再比較「CPT＋SFT」和「相同預算的直接 SFT」。只改善正文 loss 不算對話進步。

</details>

<a id="sft"></a>
## 02 · SFT：用示範教模型怎麼回答

**目的**：學會自然繁中、延續多輪情境及處理更正。每行可含先前的完整對話，**只有最後一則助理回答與結尾符號計入 loss**。

```json
{"family_id":"meeting-01","messages":[{"role":"user","content":"明天三點開會。"},{"role":"assistant","content":"好，明天下午三點。"},{"role":"user","content":"改到四點，幫我重述。"},{"role":"assistant","content":"會議改到明天下午四點。"}]}
```

<details>
<summary>從官方模型或 CPT 接續，做兩組可比較的實驗</summary>

先去除個資、控制符、重複與保留題；同題改寫共用 `family_id`。沒加 `--reviewed` 只會產生候選池，不能訓練。可在已裝訓練套件時加 `--max-length 512` 預篩；超長對話預設報錯，不截斷答案。

```bash
python -m training.prepare_sft --input private/dialogues.jsonl \
  --license "$RIGHTS" --confirm-rights --reviewed --output data/sft
stage_data sft kai-chat
# CPT 成功後；若從官方模型直接做 SFT，刪除 --from-kernel "$U/kai-cpt"。
python -m training.kaggle_cli build --stage sft --mode train --kernel "$U/kai-sft" \
  --from-dataset "$U/kai-chat" --from-kernel "$U/kai-cpt" \
  --max-steps 100 --evaluate --output runs/job-sft
kaggle kernels push -p runs/job-sft --accelerator NvidiaTeslaT4
```

本機入口 `python -m training.sft --train data/sft/train.jsonl --validation data/sft/validation.jsonl --init-adapter runs/cpt/adapter --output runs/sft`。預設 `rank=16`、`alpha=8`、學習率 `1e-4`；單卡先用 batch 1。比較時用不同 Notebook 名稱和輸出目錄。`--evaluate` 跑固定診斷，不含額外 Kai Chat quick 題。詳見 [資料與評測規格](docs/sft-data-eval.md)。

</details>

<a id="rl"></a>
## 03 · RL：只獎勵可以驗證的答案

**目的**：改善短答案、算術與格式遵循。開放式聊天留給 SFT 和人評，不用「有回覆就得分」當獎勵。

```json
{"family_id":"sum-01","prompt":"只回覆 19 加 24 的阿拉伯數字結果。","answer":"43"}
```

<details>
<summary>建立可驗證題目、執行 RLOO、判斷沒訊號時怎麼辦</summary>

`answer` 必須是字串，挑唯一正解、長度能含 EOS 的樣本。相同提示不同答案會報錯。每題預設串行取樣 4 次，正常結束且去頭尾空白後完全相等才給 1 分。用其餘樣本的均分當基線，僅對新生成 token 做一次策略更新，不額外載入 critic。全對或全錯都跳過；整輪沒有得分差會寫 `no_signal`，不假裝產生新權重。

```bash
python -m training.prepare_stage rl --input private/tasks.jsonl \
  --license "$RIGHTS" --confirm-rights --reviewed --output data/rl
stage_data rl kai-tasks
# SFT 及資料集就緒後：
python -m training.kaggle_cli build --stage rl --mode train --kernel "$U/kai-rl" \
  --from-dataset "$U/kai-tasks" --from-kernel "$U/kai-sft" \
  --group-size 4 --max-new-tokens 32 --max-steps 20 --output runs/job-rl
kaggle kernels push -p runs/job-rl --accelerator NvidiaTeslaT4
```

本機入口 `python -m training.rl --data data/rl --init-adapter runs/sft/adapter --output runs/rl`。先檢查 `metrics.jsonl` 的 `exact`、`ended`、`skipped`，全錯時檢查題目難度、答案格式與長度，全對則換更難的題。預設學習率 `1e-6`，一次只看一題；以未見題的貪婪解碼驗證，未勝過 SFT 就不要沿用。

</details>

<a id="qat"></a>
## 04 · QAT：補回 4-bit 量化造成的損失

**目的**：先把 SFT 或 RL 成品直接送到 05，確認 PTQ 的品質損失，再決定是否花 GPU 時間修復。**QAT 輸出仍是 adapter，不是 GGUF。**

沿用 02 的 `messages` 格式。選實際會出現的多輪對話、數字、繁中專有名詞與短答，不放驗收題。

<details>
<summary>以 Q4_0 為目標微調，再與直接量化公平比較</summary>

```bash
python -m training.kaggle_cli build --stage qat --mode train --kernel "$U/kai-qat" \
  --from-dataset "$U/kai-chat" --from-kernel "$U/kai-rl" \
  --max-steps 20 --learning-rate 5e-6 --output runs/job-qat
kaggle kernels push -p runs/job-qat --accelerator NvidiaTeslaT4
```

跳過 RL 就改接 `"$U/kai-sft"`。本機入口 `python -m training.sft --stage qat --train data/sft/train.jsonl --validation data/sft/validation.jsonl --init-adapter runs/rl/adapter --output runs/qat`。

這不是 QLoRA。前向先把 `W + scale × BA` 合成，再按 32 權重一組模擬 Q4_0，反向用 STE 更新 adapter。凍結的 decoder 線性層只模擬一次。Embedding、輸出頭和部分不對齊的矩陣沒有完整模擬，不能用訓練 loss 代替實際 GGUF 測試。對照組必須從相同父權重、相同量化配方匯出。

</details>

<a id="cpu"></a>
## 05 · 匯出並在 CPU 上對話

**目的**：將通過驗收的 adapter 與原底模合併，得到可單獨執行的 `kai-q4_0.gguf`。預設保留較高精度的 Q8_0 詞嵌入／輸出頭。

<details>
<summary>下載、合併、量化、測速、開啟對話</summary>

Linux CPU 開發機需 Git、CMake、C++ 工具鏈與足夠的模型快取、合併及轉換暫存空間。所有操作在 repo 根目錄執行。範例選 `kai-qat`；要測直接量化，改為 `kai-sft` 或 `kai-rl`。保留下載的整個 `train/`，不只複製權重檔。

```bash
JOB=kai-qat
kaggle kernels output "$U/$JOB" -p "runs/download-$JOB"
A="runs/download-$JOB/$JOB/train/adapter"
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.9.0
python -m pip install -r training/requirements-sft.txt sentencepiece protobuf requests
bash inference/build-cpu runs/llama.cpp
python -m training.export_cpu --adapter "$A" --llama-dir runs/llama.cpp \
  --threads 4 --bench --compare-q8 --output "runs/cpu-$JOB"
runs/llama.cpp/build/bin/llama-cli -m "runs/cpu-$JOB/kai-q4_0.gguf" \
  -ngl 0 -t 4 --offline --no-mmproj --reasoning off -c 2048
```

第一次建置後重用 `runs/llama.cpp`。匯出器會先比較合併前後 logits，再以 CPU 讀回 GGUF 解碼。核對 `export.json` 的 SHA-256、`visible_response`、實際回答，以及 `bench-*.json` 的提示處理及生成速度。空白回答不算通過。`--compare-q8` 產生同一候選的 Q8_0 對照。切換候選時重跑匯出且使用新資料夾。

**用相同 CPU 實測兩個檔案**（Linux，僅監聽本機）。下例每種格式測 3 次固定長度，再跑 14 個代號更正／拒猜案例。`--memory` 是對話記憶題；程序峰值 RAM 另記在 `peak_kib`。

```bash
python -m evaluation.cpu_formats --bin runs/llama.cpp/build/bin --threads 4 \
  --fixed 128 32 3 --memory \
  "Q4=runs/cpu-$JOB/kai-q4_0.gguf" "Q8=runs/cpu-$JOB/kai-q8_0.gguf" \
  > "runs/cpu-$JOB/comparison.jsonl"
```

檢查 `empty`、`exact`、`first`（首個可見文字秒數）及 `timing.predicted_per_second`；空回答算錯，不能從分母中刪除。固定長度測試只用於效能，不列入答對率。

**不要只看速度**：在同一 CPU、執行緒與上下文比較 PTQ、QAT 和 Q8_0 的逐題回答、記憶體與延遲。HF 版本先用 `python -m evaluation.sft --device cpu --profile quick --adapter "$A" --output "runs/review-$JOB"`，人工標記後再 `python -m evaluation.sft --report-only --output "runs/review-$JOB"`。這個分數不是 GGUF 分數，仍須在 CPU 成品上重驗。

</details>

<a id="05-架構變更研究選配"></a>
<a id="loop"></a>
## 研究選配 · Loop Transformer 與 MoE

**目的**：先確認多一次推理深度或專家分工值得增加成本。兩者都是獨立實驗，不可直接套進上面的標準 GGUF 匯出。

<details>
<summary>如何重跑中間四層，並與 dense 做等預算比較</summary>

Loop 共用 8–11 層，執行順序是 `0–7 → 8–11 → 8–11 → 12–23`。權重不複製，層運算從 24 增至 28 次。以同一資料、種子、底模、更新量，分別設定 `--architecture dense` 與：

```bash
python -m training.kaggle_cli build --stage sft --mode train --kernel "$U/kai-loop" \
  --from-dataset "$U/kai-chat" --architecture loop --architecture-layers 8,9,10,11 \
  --loop-repeats 2 --max-steps 100 --evaluate --output runs/job-loop
kaggle kernels push -p runs/job-loop --accelerator NvidiaTeslaT4
```

要測 MoE，換新作業名稱和路徑，把架構選項改為 `--architecture moe --architecture-layers 11 --moe-experts 2`。Loop 目前不開 KV／DeltaNet 快取；MoE 會多占權重記憶體。先看多條件題與多輪答對率，再看 FLOPs、峰值記憶體和延遲。增益不足就保留 dense。詳見[架構實驗手冊](docs/architecture-lab.md)。

</details>

<a id="edit"></a>
## 研究選配 · 權重編輯

**目的**：只修正一類正常問題的誤拒或穩定的事實錯誤，避免改動無關能力。像每日庫存這種常變的事實，交給查詢工具，不用改權重。

<details>
<summary>準備修正集、保留集，做單層編輯與消融驗證</summary>

先留下能重現錯誤的 dense SFT 或 RL adapter。兩份 JSONL 都沿用 02 的對話格式。**修正集**放已核對的正常回答及不同說法；**保留集**放模型原本答對、與修正目標無關的題目，各至少兩個獨立家族，每份最多 128 筆。另留完全沒用來選層或調參的題目做人評。

```json
{"family_id":"library-a","messages":[{"role":"user","content":"海角社區閱覽室星期一有開嗎？"},{"role":"assistant","content":"海角社區閱覽室週一休館。"}]}
```

```bash
for d in fixes retain; do
  python -m training.prepare_sft --input "private/$d.jsonl" --license "$RIGHTS" \
    --confirm-rights --reviewed --validation-fraction 0.25 --output "data/$d"
done
python -m training.edit --init-adapter runs/sft/adapter --layer 15 \
  --data data/fixes --retain data/retain --steps 8 --max-relative-change 0.05 \
  --output runs/edit-15
```

1. `--layer 15` 是零起算的候選，不是宣稱最佳。只更新該層輸出投影的 LoRA B，固定其他權重。從保留集訓練部分估計需保護的低維方向，將每次改動投影到其正交補空間，預設改動量不超過原 B 矩陣範數的 5%。
2. 讀 `summary.json`：修正集驗證 NLL 要降低，保留集增加不能超過 0.01。再暫時撤下本次增量，`validation_ablated` 必須重現編輯前的結果。任何一項失敗都不輸出 adapter；通過才可把 `runs/edit-15/adapter` 交給 QAT 或匯出器。
3. 用 `python -m evaluation.sft --device cuda --profile quick --adapter runs/edit-15/adapter --output runs/review-edit` 重跑，另比父版與編輯版的逐題輸出。NLL 是初篩，不代表已答對或完全無副作用。若有退步，直接換回未修改的父版。

**與 abliteration 的差異**：這裡消融的是這一次局部編輯的增量，檢查效應可否逆轉；不是全模型移除拒答方向。正常題誤拒、資訊不足時亂猜及不當回覆要分開計分，不能用總拒答率代替品質。

</details>

---

[訓練決策與論文](docs/training-decisions.md) · [Kaggle 進階設定](docs/kaggle-cli.md) · [評測與發版](docs/stages/04-evaluation.md) · [舊版 0.8B ARM 與 Kai Chat](docs/legacy-arm.md)
