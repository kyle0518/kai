# Kai

**Kai 是一套繁體中文語言模型訓練工具，專注於台灣用語與對話。**

[![訓練測試](https://github.com/kyle0518/kai/actions/workflows/training.yml/badge.svg?branch=main)](https://github.com/kyle0518/kai/actions/workflows/training.yml)　[English](README.md) · **繁體中文**

[快速上手](#快速上手) · [Loop Transformer](#loop) · [詳細指南](#詳細指南)

以下以 **[Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B) 的文字主幹**為例。你可以用自己的文章讓模型熟悉特定文體，也可以用審閱過的對話教它怎麼回答。訓練後，先跟原始模型在同一組題目上比較，再匯出給 [llama.cpp](https://github.com/ggml-org/llama.cpp) 在 CPU 上執行。這個專案提供工具，不附 Kai 成品權重或語料。

![Kai 流程：準備 TXT 或 JSONL，訓練 Qwen3.5-2B，匯出供 CPU 推論的 GGUF](docs/assets/kai-workflow.svg)

## 快速上手

### 1. 安裝環境

先確認 Linux 上的 `nvidia-smi` 看得到 GPU，並安裝 [uv](https://docs.astral.sh/uv/getting-started/installation/)。下面會從零建立 Python 3.12 環境，不用先裝 PyTorch。

```bash
git clone https://github.com/kyle0518/kai.git
cd kai
uv venv --python 3.12
source .venv/bin/activate
uv pip install --torch-backend=auto -r requirements.txt
./kai doctor
```

**選用：自動備份到 Hugging Face。** 先建立私人模型 repo，用有寫入權限的帳號／token 登入，再在同一個 shell 設一次目的地：

```bash
hf auth login
export KAI_HF_REPO=OWNER/PRIVATE_MODEL_REPO
```

之後 CPT、SFT、RL、QAT 正常完成時會自動備份各自的 checkpoint，並在 Hugging Face 按階段分開。只登入、不指定 repo 不會上傳；單次不想上傳就加 `--no-hf-upload`。

**選用：用 Weights & Biases 看訓練曲線。** 先在 W&B 建立私人專案：

```bash
uv pip install -r training/requirements-wandb.txt
wandb login
export KAI_WANDB_PROJECT=kai-training  # PROJECT
# export KAI_WANDB_ENTITY=YOUR_TEAM
```

把範例換成你的專案名稱。只登入不會啟用監控。[W&B 監控與續接](docs/wandb.md)。

### 2. 準備資料

建立 `data/zh-tw/raw/`，放入至少兩份不同來源的 UTF-8 書籍或文章，一本或一篇一個 `.txt` 檔。在專案根目錄執行：

```bash
./kai clean --output data/corpus.jsonl
```

切分清理後的語料。請將 `--license` 的範例文字換成實際的資料來源、版本與訓練許可。

```bash
./kai prepare cpt --input data/corpus.jsonl --output data/cpt \
  --license '換成你的資料來源、版本和訓練許可'
```

### 3. 啟動訓練

拿切分好的語料做全量正文續訓（CPT）。下面用單卡把訓練集完整跑一輪，不設步數上限。請在可長期保存的磁碟上指定一個新的輸出目錄。

```bash
CUDA_VISIBLE_DEVICES=0 ./kai train cpt --model Qwen/Qwen3.5-2B \
  --data data/cpt --output runs/cpt --epochs 1
```

| 常用參數 | 預設值 | 怎麼改 |
| --- | --- | --- |
| `--model MODEL` | 無；新訓練必填 | 選相容的 Qwen3.5 Hub 模型或本機權重目錄。從 checkpoint 或上一階段接續時不必填。 |
| `--revision REF` | Qwen3.5-2B 範例使用固定 commit | 其他 Hub 模型須指定 commit、標籤或分支，Kai 會記錄實際的 commit；本機權重不用填。 |
| `--resume CHECKPOINT` | 不設定 | `--resume runs/cpt/checkpoint.pt` 用已記錄的模型版本接續**同一階段**和優化器狀態。沿用原設定，換新的 `--output`。 |
| `--init-full RUN_DIR` | 不設定 | `./kai train sft … --init-full runs/cpt` 用 CPT 權重和原底模版本開始**新階段**，優化器重新初始化。 |
| `--epochs` | `1`，完整跑一輪 | `--epochs 2` 跑兩輪。 |
| `--max-steps` | 不設定，沒有步數上限 | `--max-steps 2000` 最多累計更新 2,000 次；輪數先跑完就先停。 |
| `--max-length` | `2048` tokens | `--max-length 1024` 可縮短視窗。[SFT／QAT](docs/training-stages.zh-TW.md#sft) 的上限包含對話歷史和最後回答。 |
| `--attention-backend` | `auto`（CUDA 用 SDPA） | 用 `--attention-backend eager` 切回一般實作；DeltaNet 另有[選用加速](docs/attention.md#delta-net)。 |
| `--batch-size` | 每卡 `1` 筆 | `--batch-size 2` 每卡一次處理兩筆。 |
| `--gradient-accumulation` | 累積 `16` 批 | `--gradient-accumulation 32` 會把每次更新累積的批次加倍，不必增加每卡 batch。 |
| `--optimizer` | 全量用 `adafactor` | 可改 `--optimizer muon` 或 `--optimizer adamw`。見[優化器怎麼選](docs/optimizers.md)。 |
| `--learning-rate` | 全量 CPT：Adafactor 相對步長上限 `3e-4`；Muon／AdamW `2e-5` | 例如 `--optimizer adamw --learning-rate 1e-5`。見[各階段預設](docs/optimizers.md#learning-rate)。 |
| `--save-every` | 每 `50` 次權重更新 | `--save-every 100` 改為每 100 次更新存一次。訓練結束仍會存。 |
| `--mtp`／`--no-mtp` | 關閉（`--no-mtp`） | 加 `--mtp` 開啟輔助預測；要明確關閉就加 `--no-mtp`。見 [MTP 開關](docs/mtp.zh-TW.md)。 |
| `--mtp-weight` | 開啟 MTP 時為 `0.3` | `--mtp --mtp-weight 0.1` 可降低輔助損失的權重。 |
| `--split-model` | 關閉，預設用一張卡 | 單卡放不下完整模型時，加 `--split-model` 把一份模型分到前兩張可見 GPU。 |
| `--nproc` | 不設定，不啟用 DDP | 每張卡都放得下完整模型、想提高吞吐時，加 `--nproc 2`。不能和 `--split-model` 一起用。見[多卡指南](docs/multi-gpu.md)。 |
| `--hf-repo` | 用 `KAI_HF_REPO` 的值；兩者皆未設定就不上傳 | `--hf-repo OWNER/PRIVATE_MODEL_REPO` 可啟用本次訓練的備份，並覆蓋 shell 的設定。 |
| `--wandb-project PROJECT` | 新訓練用 `KAI_WANDB_PROJECT`；未設定則不監控 | `--wandb-project kai-training` 開啟監控；用 `--resume` 會接回原 W&B run。 |
| `--time-limit` | 不設定，不計時 | `--time-limit 4h` 從啟動時計時，在到期前備份。須先用 `KAI_HF_REPO` 或 `--hf-repo` 指定私人 repo。見[限時訓練](docs/time-limits.md)。 |
| `--upload-buffer` | 有設限時時，取 `15m` 和總時間 `20%` 中較短者 | `--upload-buffer 20m` 會預留最後 20 分鐘存檔與上傳。 |

CPT 視窗填滿時，預設單卡每次更新約訓練 32K tokens；用 DDP 再乘卡數。實際 token 數看 `metrics.jsonl`。

訓練進度看 `runs/cpt/metrics.jsonl`，訓練前後的驗證 loss 看 `runs/cpt/summary.json`。

#### 從 Hugging Face 拉回 checkpoint

備份成功後，checkpoint 在私人模型 repo 的 `kai-checkpoints/<階段>/<備份 ID>/<階段>-checkpoint.pt`。用 `runs/cpt/backup.json`（正常結束）、`runs/cpt/pause.json`（限時暫停）或終端收據中的 `remote.repo`、`remote.path`、`remote.revision` 換掉範例值。尚未登入時先執行 `hf auth login`。

Hugging Face 檔案網址：`https://huggingface.co/OWNER/PRIVATE_MODEL_REPO/blob/HUB_COMMIT_SHA/kai-checkpoints/cpt/BACKUP_ID/cpt-checkpoint.pt`

```bash
REPO=OWNER/PRIVATE_MODEL_REPO
CKPT=kai-checkpoints/cpt/BACKUP_ID/cpt-checkpoint.pt
REV=HUB_COMMIT_SHA

hf download "$REPO" "$CKPT" --revision "$REV" --local-dir runs/restored
CUDA_VISIBLE_DEVICES=0 ./kai train cpt --data data/cpt --output runs/cpt-resumed \
  --resume "runs/restored/$CKPT"
```

底模及版本由 checkpoint 自動帶入；手動填了不同值會被拒絕。續跑請用原本的 Kai 版本、資料切分與訓練設定，輸出換成新目錄。若新一輪也有時限，重新加上 `--time-limit`，並用 `KAI_HF_REPO` 或 `--hf-repo` 指定目的地。 [限時備份與故障重試](docs/time-limits.md)

<a id="loop"></a>
## Loop Transformer（實驗功能）

Kai 可以讓 Qwen3.5-2B 文字主幹的中段重跑一次。預設重複第 **8–11 層**（層號從 0 起算）：三個 Gated DeltaNet 層加一個完整注意力層。第二輪接收第一輪的隱藏表示，兩輪共用同一份權重。模型仍只有 24 個解碼器層，但每個 token 會經過 28 次層運算。這是加深運算，不是增加可訓練層。

![Loop Transformer：先跑第 0–7 層，共用第 8–11 層重跑一次，再接第 12–23 層。訓練共用權重，匯出 GGUF 則將重跑的層展開。](docs/assets/kai-loop.zh-TW.svg)

要用 Loop，在**第一個訓練階段**加 `--architecture loop`。以下先做 CPT，再用已準備好的對話資料做 SFT：

```bash
./kai train cpt --model Qwen/Qwen3.5-2B --data data/cpt \
  --output runs/cpt-loop --architecture loop
./kai train sft --data data/sft --init-full runs/cpt-loop \
  --output runs/sft-loop
```

`--init-full` 會繼承上一階段的架構。如果跳過 CPT，可直接用 `--model Qwen/Qwen3.5-2B --architecture loop` 啟動新的 SFT。不能用 `--init-full` 把已完成的 Dense CPT 切換成 Loop。

預設值是 `--architecture-layers 8,9,10,11 --loop-repeats 2 --loop-init damped`。`damped` 只在初始化時縮小重複區塊的注意力與前饋層輸出投影。匯出 GGUF 時會複製重跑的四層，讓每次執行各自保存 KV 快取或 DeltaNet 狀態，**不是壓縮功能**。流程已有小模型測試，正式 2B 的品質及速度仍待驗證。見[架構實驗手冊](docs/architecture-lab.md)。

<a id="操作指南"></a>
## 詳細指南

| 主題 | 細項說明 |
| --- | --- |
| 安裝環境 | [Linux GPU、uv、手動選 CUDA 版本](docs/environment.md) |
| 準備資料 | [正文清理、對話格式、訓練／驗證切分](docs/data-formats.md) |
| 各階段訓練 | [正文續訓（CPT）](docs/training-stages.zh-TW.md#cpt) · [對話微調（SFT）](docs/training-stages.zh-TW.md#sft) · [可驗證答題（RL）](docs/training-stages.zh-TW.md#rl) · [量化感知訓練（QAT）](docs/training-stages.zh-TW.md#qat) |
| 單卡與多卡 | [怎麼選單卡、雙卡分層或 DDP](docs/multi-gpu.md) |
| CUDA 訓練加速 | [SDPA 與選用的 FLA 核心](docs/attention.md) |
| 優化器與學習率 | [各階段預設、Adafactor、AdamW、Muon](docs/optimizers.md#learning-rate) |
| Loop Transformer | [共享層、接續訓練與 GGUF 匯出](docs/architecture-lab.md) |
| 多 token 預測 | [MTP 開關、權重與續跑](docs/mtp.zh-TW.md) |
| 備份與續跑 | [Hugging Face 私人備份、限時、重試與下載](docs/time-limits.md) |
| 評估與部署 | [如何和底模比較](docs/stages/04-evaluation.md) · [GGUF 匯出與 CPU 驗收](docs/training-stages.zh-TW.md#cpu) |

用 `./kai --help` 查看全部入口，或用 `./kai train sft --help` 查看單一階段的參數。後續規劃見[開發路線圖](ROADMAP.md)，過去異動見[變更記錄](CHANGELOG.md)。

**授權：**請使用有訓練許可的資料。第三方模型與工具各自適用原授權，本專案目前未附整體授權條款。
