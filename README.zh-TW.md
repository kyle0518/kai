# Kai

**Kai 是一套繁體中文語言模型訓練工具，專注於台灣用語與對話。**

[![訓練測試](https://github.com/kyle0518/kai/actions/workflows/training.yml/badge.svg?branch=main)](https://github.com/kyle0518/kai/actions/workflows/training.yml)　[English](README.md) · **繁體中文**

[快速上手](#快速上手) · [Loop Transformer](#loop) · [詳細指南](#詳細指南)

Kai 採用 **[LoopRes](#loop)** 作為主要的 Loop Transformer 架構，沿用 **[Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B) 的文字主幹**。你可以用自己的文章讓模型熟悉特定文體，也可以用審閱過的對話教它怎麼回答。訓練後，先跟原始模型在同一組題目上比較。Dense 基線仍可匯出給 [llama.cpp](https://github.com/ggml-org/llama.cpp)，在 CPU 上執行量化模型。這個專案提供工具，不附 Kai 成品權重或語料。

![Kai 流程：準備 TXT 或 JSONL，訓練 Qwen3.5-2B，準備在 CPU 上量化部署](docs/assets/kai-workflow.svg)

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

之後 CPT、SFT、RL、QAT 正常完成時會備份各自的 checkpoint。Hugging Face 按階段保留最新檔，單次略過備份可加 `--no-hf-upload`。

**選用：用 Weights & Biases 看訓練曲線。** 先在 W&B 建立私人專案：

```bash
uv pip install -r training/requirements-wandb.txt
wandb login
export KAI_WANDB_PROJECT=kai-training  # PROJECT
# export KAI_WANDB_ENTITY=YOUR_TEAM
```

把 `kai-training` 換成你的私人專案名稱。

**接回原本的 W&B 曲線。** 如果上一輪 CPT 已開 W&B，換機後在新環境安裝上面的套件、登入有權限的 W&B 帳號，然後用同一份資料續跑：

```bash
./kai train cpt --resume OWNER/PRIVATE_MODEL_REPO \
  --data data/cpt --output runs/cpt-02 --epochs 2 --max-steps 200
```

也可把 repo 換成 `runs/cpt-01/checkpoint.pt` 從本機續跑。Kai 會從 checkpoint 接回原本的 W&B 專案與 run ID，不必重填；假如 checkpoint 在第 100 步，訓練會從第 101 步繼續，已上傳的曲線點不會重寫。每次換新的 `--output`。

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

快速上手使用 Dense 基線。要訓練 Kai 的 [Loop Transformer](#loop)，請加上 `--architecture loopres`。下面用單卡做全量正文續訓（CPT），把訓練集完整跑一輪，不設步數上限。請在可長期保存的磁碟上指定一個新的輸出目錄。

```bash
CUDA_VISIBLE_DEVICES=0 ./kai train cpt --model Qwen/Qwen3.5-2B \
  --data data/cpt --output runs/cpt --epochs 1
```

| 常用參數 | 預設值 | 怎麼改 |
| --- | --- | --- |
| `--model MODEL` | 無；新訓練必填 | 選相容的 Qwen3.5 Hub 模型或本機權重目錄。從 checkpoint 或上一階段接續時不必填。 |
| `--revision REF` | Qwen3.5-2B 範例使用固定 commit | 其他 Hub 模型須指定 commit、標籤或分支，Kai 會記錄實際的 commit；本機權重不用填。 |
| `--resume CHECKPOINT_OR_REPO` | 不設定 | `--resume runs/cpt/checkpoint.pt` 或 `--resume OWNER/PRIVATE_MODEL_REPO` 用已記錄的模型版本接續**同一階段**和優化器狀態。沿用原設定，換新的 `--output`。 |
| `--init-full RUN_DIR` | 不設定 | `./kai train sft … --init-full runs/cpt` 用 CPT 權重和原底模版本開始**新階段**，優化器重新初始化。 |
| `--epochs` | `1`，完整跑一輪 | `--epochs 2` 跑兩輪。 |
| `--max-steps` | 不設定，沒有步數上限 | `--max-steps 2000` 最多累計更新 2,000 次；輪數先跑完就先停。 |
| `--max-length` | `2048` tokens | `--max-length 1024` 可縮短視窗。[SFT／QAT](docs/training-stages.zh-TW.md#sft) 的上限包含對話歷史和最後回答。 |
| `--attention-backend` | `auto`（CUDA 用 SDPA） | 用 `--attention-backend eager` 切回一般實作；DeltaNet 另有[選用加速](docs/attention.zh-TW.md#delta-net)。 |
| `--batch-size` | 每卡 `1` 筆 | `--batch-size 2` 每卡一次處理兩筆。 |
| `--gradient-accumulation` | 累積 `16` 批 | `--gradient-accumulation 32` 會把每次更新累積的批次加倍，不必增加每卡 batch。 |
| `--optimizer` | 全量用 `adafactor` | 可改 `--optimizer muon` 或 `--optimizer adamw`。見[優化器怎麼選](docs/optimizers.zh-TW.md)。 |
| `--learning-rate` | 全量 CPT：Adafactor 相對步長上限 `3e-4`；Muon／AdamW `2e-5` | 例如 `--optimizer adamw --learning-rate 1e-5`。見[各階段預設](docs/optimizers.zh-TW.md#learning-rate)。 |
| `--save-every` | 每 `50` 次權重更新 | `--save-every 100` 改為每 100 次更新存一次。訓練結束仍會存。 |
| `--mtp`／`--no-mtp` | 關閉（`--no-mtp`） | 加 `--mtp` 開啟輔助預測；要明確關閉就加 `--no-mtp`。見 [MTP 開關](docs/mtp.zh-TW.md)。 |
| `--mtp-weight` | 開啟 MTP 時為 `0.3` | `--mtp --mtp-weight 0.1` 可降低輔助損失的權重。 |
| `--split-model` | 關閉，預設用一張卡 | 單卡放不下完整模型時，加 `--split-model` 把一份模型分到前兩張可見 GPU。 |
| `--nproc` | 不設定，不啟用 DDP | 每張卡都放得下完整模型、想提高吞吐時，加 `--nproc 2`。不能和 `--split-model` 一起用。見[多卡指南](docs/multi-gpu.zh-TW.md)。 |
| `--hf-repo` | 用 `KAI_HF_REPO` 的值；兩者皆未設定就不上傳 | `--hf-repo OWNER/PRIVATE_MODEL_REPO` 可啟用本次訓練的備份，並覆蓋 shell 的設定。 |
| `--wandb-project PROJECT` | 新訓練用 `KAI_WANDB_PROJECT`；未設定則不監控 | `--wandb-project kai-training` 開啟監控；用 `--resume` 會接回原 W&B run。 |
| `--time-limit` | 不設定，不計時 | `--time-limit 4h` 從啟動時計時，在到期前備份。須先用 `KAI_HF_REPO` 或 `--hf-repo` 指定私人 repo。見[限時訓練](docs/time-limits.zh-TW.md)。 |
| `--upload-buffer` | 有設限時時，取 `15m` 和總時間 `20%` 中較短者 | `--upload-buffer 20m` 會預留最後 20 分鐘存檔與上傳。 |

CPT 視窗填滿時，預設單卡每次更新約訓練 32K tokens；用 DDP 再乘卡數。實際 token 數看 `metrics.jsonl`。

訓練進度看 `runs/cpt/metrics.jsonl`，訓練前後的驗證 loss 看 `runs/cpt/summary.json`。

#### 從自己的 Hugging Face repo 續訓

第一次用 `--model` 指定原始 Qwen，另用 `--hf-repo OWNER/PRIVATE_MODEL_REPO` 指定備份位置。換機後先 `hf auth login`，回到相同的 Kai Git 版本，用同一份資料直接續訓：

```bash
./kai train cpt --resume OWNER/PRIVATE_MODEL_REPO \
  --data data/cpt --output runs/cpt-resumed --epochs 2 --max-steps 200
```

不用另下 `hf download`，也不用重填底模。Kai 會讀取該私人 repo 的 CPT 最新 checkpoint，沿用其中記錄的架構、優化器和步數；正常結束或限時暫停時，更新同一 repo 的 `kai-checkpoints/cpt/latest/cpt-checkpoint.pt`。舊版仍可用備份收據的 commit 取回。**只上傳 checkpoint；資料自行備份、程式由 Git 管理。** 步數是累計上限。若原本接上一階段，仍要傳相同的 `--init-full` 或 `--init-adapter`。[詳細用法與舊版回復](docs/time-limits.zh-TW.md#重試或續跑)

#### CPT 完成後接 SFT

如果不是繼續原來的 CPT，而是要開始 SFT，準備好 `data/sft` 後，將 `--init-full` 指向完整的 CPT 輸出目錄：

```bash
./kai train sft --data data/sft --init-full runs/cpt-02 \
  --output runs/sft-01 --epochs 1
```

SFT 會沿用 CPT 的權重和架構，但重新建立優化器；有開 W&B 時也會另開一條曲線。換機時要保留 CPT 目錄裡的 `checkpoint.pt`、`run.json`、`summary.json`，因為 HF 自動備份只傳 checkpoint。

<a id="loop"></a>
## Loop Transformer：LoopRes

要使用 [LoopRes 論文的 2B 架構](https://arxiv.org/html/2611.31094#A1)，指定 `--architecture loopres`。前後各 6 層各跑一次，第 6–17 層共用權重跑三次。中段分兩個區塊，用帶有輪次資訊的殘差注意力讀取上一輪的表示。每個 token 做 48 次層運算。

```bash
./kai train sft --model Qwen/Qwen3.5-2B-Base \
  --revision b1485b2fa6dfa1287294f269f5fb618e03d52d7c \
  --data data/sft --output runs/sft-loopres --architecture loopres
```

先準備切分好的對話資料。若要先做正文 CPT，在 CPT 指定 `--architecture loopres`，SFT 再用 `--init-full` 繼承。同階段續跑應沿用相同的程式版本與 LoopRes 設定。指令從指定的 Qwen 底模新開訓練，不會自動載入第三方的 LoopRes 權重。

這條路徑支援 CPU／CUDA 全量 CPT、SFT 和未量化評估。LoopRes 尚未接原生 RL、量化匯出、TPU、MTP 或雙卡分層。這是 PyTorch 的架構移植，不代表重現了論文的訓練配方或成績。

<a id="操作指南"></a>
## 詳細指南

| 主題 | 細項說明 |
| --- | --- |
| 安裝環境 | [Linux GPU、uv、手動選 CUDA 版本](docs/environment.zh-TW.md) |
| 準備資料 | [正文清理、對話格式、訓練／驗證切分](docs/data-formats.zh-TW.md) |
| 各階段訓練 | [正文續訓（CPT）](docs/training-stages.zh-TW.md#cpt) · [對話微調（SFT）](docs/training-stages.zh-TW.md#sft) · [可驗證答題（RL）](docs/training-stages.zh-TW.md#rl) · [量化感知訓練（QAT）](docs/training-stages.zh-TW.md#qat) |
| 單卡與多卡 | [怎麼選單卡、雙卡分層或 DDP](docs/multi-gpu.zh-TW.md) |
| CUDA 訓練加速 | [SDPA 與選用的 FLA 核心](docs/attention.zh-TW.md) |
| 優化器與學習率 | [各階段預設、Adafactor、AdamW、Muon](docs/optimizers.zh-TW.md#learning-rate) |
| Loop Transformer | [共享層與接續訓練](docs/architecture-lab.zh-TW.md) |
| 多 token 預測 | [MTP 開關、權重與續跑](docs/mtp.zh-TW.md) |
| 備份與續跑 | [Hugging Face 私人備份、限時、重試與下載](docs/time-limits.zh-TW.md) |
| 訓練監控 | [Weights & Biases 設定與續接](docs/wandb.zh-TW.md) |
| 評估與部署 | [如何和底模比較](docs/stages/04-evaluation.zh-TW.md) · [量化部署與 CPU 驗收](docs/training-stages.zh-TW.md#cpu) |

用 `./kai --help` 查看全部入口，或用 `./kai train sft --help` 查看單一階段的參數。後續規劃見[開發路線圖](ROADMAP.md)。

**授權：**請使用有訓練許可的資料。第三方模型與工具各自適用原授權，本專案目前未附整體授權條款。
