# Lai

**Lai 是一套繁體中文語言模型訓練工具，專注於台灣用語與對話。**

[English](README.md) · **繁體中文**

[快速上手](#快速上手) · [Loop Transformer](#loop) · [詳細指南](#詳細指南)

Lai 採用 **[LoopRes](#loop)** 作為主要的 Loop Transformer 架構，沿用 **[Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B) 的文字主幹**。你可以用自己的文章讓模型熟悉特定文體，也可以用審閱過的對話教它怎麼回答。訓練後，先跟原始模型在同一組題目上比較。量化部署保留到訓練完成後處理。這個專案提供工具，不附 Lai 成品權重或語料。

![Lai 流程：準備 TXT 或 JSONL，訓練 Qwen3.5-2B，準備在 CPU 上量化部署](docs/assets/lai-workflow.svg)

## 快速上手

### 1. 安裝環境

在 GPU 主機的 Linux Bash 終端機操作。若還沒裝 uv，先用 [官方安裝程式](https://docs.astral.sh/uv/getting-started/installation/)：

```bash
curl -LsSf https://astral.sh/uv/0.13.15/install.sh | env UV_INSTALL_DIR="$HOME/.local/bin" UV_NO_MODIFY_PATH=1 sh
export PATH="$HOME/.local/bin:$PATH"
```

下載 Lai（已下載就進入原本的目錄）：

```bash
git clone https://github.com/kyle0518/kai.git lai
cd lai
```

下面兩種安裝方式選一種。已有編好的 wheel，就直接走 A；想先在別台機器編譯，可以[先準備 wheel](#build-causal-wheel)再回到 A。要在這台機器直接安裝，就走 B。

#### A. 用預先編譯好的 wheel 安裝

**已有 wheel：** 把 `.whl` 和同名的 `.whl.json` 放到 Lai 目錄下的 `wheelhouse/`。`--causal-wheel` 要指定一個 `.whl` **檔案**，不是目錄，也不是 JSON。若目錄裡只有一個 causal-conv1d wheel，可直接用這條指令：

```bash
bash training/setup-uv.sh --causal-wheel wheelhouse/causal_conv1d-*.whl
```

如果目錄裡有多個版本，請改填要用的確切檔名。安裝會沿用這顆 wheel，不會重新編譯 causal-conv1d；其他依賴照常下載。

<a id="build-causal-wheel"></a>
**還沒有 wheel、想先編譯：**

在編譯機的 Lai 目錄，啟用與訓練機相符的 Python 和 CUDA PyTorch 環境，並確認有相容的 `nvcc` 和 C++ 編譯器。編譯機不用先跑完整 Lai 安裝。

```bash
python -m training.build_causal_conv1d_wheel --output wheelhouse
```

加 `--jobs N` 可限制同時編譯的程序數，例如 `--jobs 4`；記憶體不足時可用 `--jobs 1`。沒指定時沿用 `MAX_JOBS`，沒設定則用 2。

把匯出的 `.whl` 和 `.whl.json` 一起存到持久磁碟或其他不會隨工作階段清除的儲存空間。JSON 有 Python、PyTorch、CUDA、C++ ABI 和檔案雜湊，可用來核對環境及檔案。把兩個檔案複製到訓練機的 `wheelhouse/`，再執行上面的 `--causal-wheel` 安裝指令。

#### B. 沒有 wheel，直接安裝

```bash
bash training/setup-uv.sh
```

腳本會建立 Python 3.12 的 `.venv`，選擇 NVIDIA 驅動支援的 PyTorch，然後安裝[必裝的 CUDA 核心](docs/attention.zh-TW.md)。若沒有符合的官方 wheel，這一步會用本機 `nvcc` 編譯 causal-conv1d，可能要等較久。

#### 安裝完成後，檢查環境

選定的安裝完成後，在同一個終端機檢查：

```bash
source .venv/bin/activate && ./lai doctor
```

看到 `GPU environment checks passed` 再開始訓練。若要確認 Gated DeltaNet 的加速核心確實能用，改跑 `./lai doctor --require-gdn-kernels`。

**Kaggle Notebook：** 把 `cd lai`、你選的安裝指令和上面的檢查放在同一個 `%%bash` cell。不同的 `!` 行不會保留 `cd`、`source` 或 `export PATH` 的狀態；若 uv 是在另一個 cell 裝的，在安裝用的 cell 裡再執行一次上面的 `export PATH`。

換了終端機，回 Lai 目錄重新執行 `source .venv/bin/activate` 即可，不用重裝。若你用的是已裝好 CUDA PyTorch 的環境，見[用 `./lai setup` 安裝](docs/attention.zh-TW.md#預先編譯與匯出-causal-conv1d-wheel)。

**選用：自動備份到 Hugging Face。** 先建立私人模型 repo，用有寫入權限的帳號／token 登入，再在同一個 shell 設一次目的地：

```bash
hf auth login
export HF_CHECKPOINT_REPO=OWNER/PRIVATE_MODEL_REPO
```

之後 CPT、SFT、RL、QAT 正常完成時會備份各自的 checkpoint。Hugging Face 按階段保留最新檔，單次略過備份可加 `--no-hf-upload`。

**選用：用 Weights & Biases 看訓練曲線。** 先在 W&B 建立私人專案：

```bash
uv pip install -r training/requirements-wandb.txt
wandb login
export WANDB_PROJECT=lai-training  # PROJECT
# export WANDB_ENTITY=YOUR_TEAM
```

把 `lai-training` 換成你的私人專案名稱。

### 2. 準備資料

把至少兩份不同來源的 UTF-8 書籍或文章放進你選的資料夾，一本或一篇一個 `.txt` 檔。把下方 `--input` 換成該資料夾的實際路徑；Lai 不會自動選擇資料夾。掃描會進入子資料夾，但會跳過 `.venv`、`.git` 等環境與快取目錄。若 TXT 檔名重複，會列出所有衝突檔的完整路徑。

```bash
./lai clean --input "/path/to/your/txt-folder" --output data/corpus.jsonl --preview
```

切分清理後的語料。資料來源與使用許可請自行另外記錄。

```bash
./lai prepare cpt --input data/corpus.jsonl --output data/cpt --preview
```

- `clean --preview` 看前兩份保留下來的原稿清掉了什麼：保留／移除幾行、移除原因，以及清理後的段落。搭配 `--check` 時只顯示已存的段落，不重讀原文。
- `prepare --preview` 看各份資料切到哪裡：訓練集和保留的驗證集各有幾筆、占多少，並列出各自前兩筆樣本的來源列與分組。

想只看一筆就用 `--preview 1`，想關進度條就加 `--no-progress`。

預設不會覆蓋已有產物。要在原路徑重建就加 `--overwrite`；要保留新舊兩份，就換一個輸出路徑。

### 3. 先用工具看建議，再開始 LoopRes 訓練

把上一步切好的資料路徑交給工具。它會讀取實際可見的 CUDA GPU 和剩餘顯存，列出一個推薦模式，再印出可直接複製的訓練指令。預設從固定版 Qwen3.5-2B 指令模型出發，採用 LoopRes，優化器與精度由工具選擇；規劃階段不讀語料、不下載模型權重，也不啟動正式訓練。若分層和 FSDP2 都放得下，可能會用合成資料短跑比較。

```bash
./lai plan cpt --data data/cpt
```

複製 **Recommended usage** 下方的指令即可。檢查訓練環境用 `./lai doctor`。見[建議是怎麼選的](docs/multi-gpu.zh-TW.md#plan-before-training)。

#### 規劃參數：`./lai plan`

優化器、混合精度、TF32 和視窗長度可留給 `plan` 選。**有指定的值就固定**，只有填 `auto` 才交給工具。資料和輸出路徑則只補預設值；有指定就用原路徑。建議指令會自帶所選的多卡參數。

也可用 `./lai plan --help` 查看參數。

| 參數 | 預設值 | 用途 |
| --- | --- | --- |
| `cpt` 或 `sft` | `cpt` | 選擇要新開的全量訓練階段。做 CPT 可省略。 |
| `--data DIR` | `data/cpt` 或 `data/sft` | 把已準備好的資料路徑填進建議指令；工具不讀取該目錄。 |
| `--output DIR` | `runs/cpt-01` 或 `runs/sft-01` | 未指定時依序找未使用的編號。有指定就保留該路徑；若已存在，會請你換一個。 |
| `--model MODEL` | 固定版 `Qwen/Qwen3.5-2B`（指令版） | 要從 Base 起跑可指定 `Qwen/Qwen3.5-2B-Base`，也可選其他相容的 Qwen3.5 Hub 模型或本機權重。 |
| `--revision REF` | 內建 Qwen 模型自動用固定 commit | 需要改指定版本時才填 Hub commit、標籤或分支。內建模型與本機權重不用填。 |
| `--architecture {loopres,dense}` | `loopres` | 選所要估算的模型架構。 |
| `--optimizer {auto,adafactor,adamw,muon}` | `auto` | 同一配置放得下時，CPT 在原生 BF16 卡上偏好 Muon，SFT 偏好 AdamW；顯存吃緊時可選 Adafactor。指定名稱就固定。 |
| `--mixed-precision {auto,bf16,fp16,off}` | `auto` | 有原生 BF16 優先使用。沒有就先估 FP32；CPT 只有在較穩健的配置都放不下時才建議 FP16 並警告。SFT 要手動選 FP16。 |
| `--tf32 {auto,on,off}` | `auto` | 選用的顯卡支援時，預設允許適用的 FP32 運算用 TF32；與混合精度獨立。 |
| `--goal {fit,throughput}` | `fit` | **`fit`：** 不確定設定跑不跑得動，或想少用 GPU，先用這個。**`throughput`：** 有多張可用的卡、想縮短長訓練時用；若至少兩張相容的卡各自放得下一份完整訓練副本，就優先用 DDP。 |
| `--parallelism MODE` | 不設定則自動選擇 | 指定後只評估 `ddp`、`fsdp2`、`mp` 或 `mp-pipeline` 中選的那個。 |
| `--max-length N` | 先試 `2048` tokens | 只有沒指定時才會嘗試縮短。 |
| `--batch-size N` | 每卡 `1` 筆 | 每張卡每批處理的樣本數。 |
| `--json` | 關閉 | 輸出機器可讀的 JSON，而非一般文字。 |
| `-h`／`--help` | 關閉 | 只顯示說明，不探測 GPU。 |

#### 啟動正式訓練：`./lai train`

以這條指令為起點，沿用規劃工具建議的 GPU 選擇和多卡旗標。例如建議雙卡分層，就加 `--parallelism mp`。長度、每卡批次和優化器沿用你交給規劃工具的設定。

```bash
./lai train cpt --model Qwen/Qwen3.5-2B \
  --architecture loopres --data data/cpt --output runs/cpt-01 --epochs 1
```

| 常用參數 | 預設值 | 怎麼改 |
| --- | --- | --- |
| `--model MODEL` | 無；新訓練必填 | 選相容的 Qwen3.5 Hub 模型或本機權重目錄。從 checkpoint 或上一階段接續時不必填。 |
| `--revision REF` | 內建 Qwen 模型自動用固定 commit | `Qwen/Qwen3.5-2B-Base`、`Qwen/Qwen3.5-2B` 和本機權重不用填。要改用別的版本或另選 Hub 模型時再填。續訓沿用已記錄的版本。 |
| `--resume CHECKPOINT_OR_REPO` | 不設定 | `--resume runs/cpt-01/checkpoint.pt` 或 `--resume OWNER/PRIVATE_MODEL_REPO` 用已記錄的模型版本接續**同一階段**和優化器狀態。沿用原設定。若 `--output` 已存在，這次續跑會寫入新的 `resume-NNNN/` 子目錄。 |
| `--init-full RUN_DIR` | 不設定 | `./lai train sft … --init-full runs/cpt-01` 用 CPT 權重和原底模版本開始**新階段**，優化器重新初始化。 |
| `--epochs` | `1`，完整跑一輪 | `--epochs 2` 跑兩輪。 |
| `--max-steps` | 不設定，沒有步數上限 | `--max-steps 2000` 最多累計更新 2,000 次；輪數先跑完就先停。 |
| `--max-length` | `2048` tokens | `--max-length 1024` 可縮短視窗。[SFT／QAT](docs/training-stages.zh-TW.md#sft) 的上限包含對話歷史和最後回答。 |
| `--attention-backend` | `auto`（CUDA 用 SDPA） | 用 `--attention-backend eager` 切回一般實作；DeltaNet 另有[選用加速](docs/attention.zh-TW.md#delta-net)。 |
| `--batch-size` | 每卡 `1` 筆 | `--batch-size 2` 每卡一次處理兩筆。 |
| `--gradient-accumulation` | 累積 `16` 批 | `--gradient-accumulation 32` 會把每次更新累積的批次加倍，不必增加每卡 batch。 |
| `--optimizer` | 全量用 `adafactor` | 可改 `--optimizer muon` 或 `--optimizer adamw`。見[優化器怎麼選](docs/optimizers.zh-TW.md)。 |
| `--mixed-precision`、`--tf32` | 省略時保留原行為 | 照抄 `plan` 給的設定。要使用 FP32 且不用 TF32，就同時加 `--mixed-precision off --tf32 off`。 |
| `--learning-rate` | 全量 CPT：Adafactor 相對步長上限 `3e-4`；Muon／AdamW `2e-5` | 例如 `--optimizer adamw --learning-rate 1e-5`。見[各階段預設](docs/optimizers.zh-TW.md#learning-rate)。 |
| `--save-every` | 每 `50` 次權重更新 | `--save-every 100` 改為每 100 次更新存一次。訓練結束仍會存。 |
| `--mtp`／`--no-mtp` | 關閉 | 重用原廠 Qwen3.5 MTP block 做多步輔助預測。見 [MTP 設定](docs/mtp.zh-TW.md)。 |
| `--mtp-depth` | 額外 `2` 步 | 開啟 MTP 後可選 `1–3` 步；預設除下一個 token，還算第 2、第 3 個 token。 |
| `--mtp-weight` | 開啟 MTP 時為 `0.3` | `--mtp --mtp-weight 0.1` 可降低輔助損失的權重。 |
| `--parallelism {ddp,fsdp2,mp,mp-pipeline}` | 不指定，用單張卡 | 選 DDP、FSDP2、串行 MP 或流水線 MP。見[多卡指南](docs/multi-gpu.zh-TW.md)。 |
| `--nproc N` | DDP／FSDP2 預設 2 | 指定 DDP 或 FSDP2 的本機程序數量。MP 以一個程序用兩張卡。 |
| `--hf-repo` | 用 `HF_CHECKPOINT_REPO` 的值；兩者皆未設定就不上傳 | `--hf-repo OWNER/PRIVATE_MODEL_REPO` 可啟用本次訓練的備份，並覆蓋 shell 的設定。 |
| `--wandb-project PROJECT` | 新訓練用 `WANDB_PROJECT`；未設定則不監控 | `--wandb-project lai-training` 開啟監控；用 `--resume` 會接回原 W&B run。 |
| `--time-limit` | 不設定，不計時 | `--time-limit 4h` 從啟動時計時，在到期前備份。須先用 `HF_CHECKPOINT_REPO` 或 `--hf-repo` 指定私人 repo。見[限時訓練](docs/time-limits.zh-TW.md)。 |
| `--upload-buffer` | 有設限時時，取 `15m` 和總時間 `20%` 中較短者 | `--upload-buffer 20m` 會預留最後 20 分鐘存檔與上傳。 |

CPT 視窗填滿時，預設單卡每次更新約訓練 32K tokens；用 DDP 再乘卡數。實際 token 數看 `metrics.jsonl`。

訓練會以好讀的文字顯示資料、執行環境、進度與驗證結果。`clean`、`prepare` 和 `train` 使用同一種進度條。互動式終端和新建的 Kaggle Notebook 會更新原有進度列；DDP 終端、Notebook 的手動 shell 指令和重新導向的輸出則顯示可讀的逐行進度。訓練會先標示準備與驗證，再按實際更新步數顯示百分比。若腳本需要原本的控制台 JSON，可加 `--log-format json` 或設定 `LAI_LOG_FORMAT=json`。完整指標照常寫入 `runs/cpt-01/metrics.jsonl`，訓練前後的驗證結果則在 `runs/cpt-01/summary.json`。

#### 從自己的 Hugging Face repo 續訓

第一次用 `--model` 指定原始 Qwen，另用 `--hf-repo OWNER/PRIVATE_MODEL_REPO` 指定備份位置。換機後先 `hf auth login`，回到相同的 Lai Git 版本，用同一份資料直接續訓：

```bash
./lai train cpt --resume OWNER/PRIVATE_MODEL_REPO \
  --data data/cpt --output runs/cpt-02 --epochs 2 --max-steps 200
```

不用另下 `hf download`，也不用重填底模。Lai 會讀取該私人 repo 的 CPT 最新 checkpoint，沿用其中記錄的架構、優化器和步數；正常結束或限時暫停時，更新同一 repo 的 `lai-checkpoints/cpt/latest/cpt-checkpoint.pt`。舊版仍可用備份收據的 commit 取回。**只上傳 checkpoint；資料自行備份、程式由 Git 管理。** 步數是累計上限。若原本接上一階段，仍要傳相同的 `--init-full` 或 `--init-adapter`。若 checkpoint 在第 100 步，這條指令是接著跑到累計第 200 步，不是再加 200 步。[舊版 checkpoint 回復](docs/time-limits.zh-TW.md#重試或續跑)

**重用同一個輸出目錄。** `--resume` 搭配已存在的 `--output runs/cpt-01`，會依序在 `runs/cpt-01/resume-0001`、`resume-0002` 等新子目錄寫入產物，並印出本次實際路徑。若指定的目錄還不存在，就直接使用該路徑。不覆寫舊產物。要換訓練階段時，把已完成的子目錄交給 `--init-full`。多卡要重用目錄請用 Lai 的 `--nproc`；直接用 `torchrun` 時，所有 GPU 程序請共用一條尚未存在的輸出路徑。

**一起接回 W&B 曲線。** 如果上一輪有開 W&B，上面同一條 `--resume` 指令也會接回原來的專案和 run ID，已上傳的點不會重寫。換機先裝好 W&B 套件並登入有權限的帳號，不用再填 run ID。若從本機接續，把 `OWNER/PRIVATE_MODEL_REPO` 換成 `runs/cpt-01/checkpoint.pt`。

#### CPT 完成後接 SFT

如果不是繼續原來的 CPT，而是要開始 SFT，準備好 `data/sft` 後，將 `--init-full` 指向完整的 CPT 輸出目錄：

```bash
./lai train sft --data data/sft --init-full runs/cpt-02 \
  --output runs/sft-01 --epochs 1
```

SFT 會沿用 CPT 的權重和架構，但重新建立優化器；有開 W&B 時也會另開一條曲線。若 CPT 一次跑完，`--init-full` 就指向 `runs/cpt-01`。換機時保留完成目錄中的 `checkpoint.pt`、`run.json`、`summary.json`，因為 HF 自動備份只傳 checkpoint。

<a id="loop"></a>
## Loop Transformer：LoopRes

LoopRes 是 Lai 的主要架構。目前支援全量 CPT、SFT 和未量化評估；CPU／CUDA 可用；CUDA 訓練可用雙卡分層，CPT/SFT 可啟用[遞迴 MTP](docs/mtp.zh-TW.md)，暫不支援原生 RL、量化匯出或 TPU。技術細節見[架構指南：LoopRes 跨輪殘差](docs/architecture-lab.zh-TW.md#loopres-design)。

要量測實際生成速度差（包括首 token 與逐 token 解碼），執行 `./lai bench-generate --device cuda`（Dense、LoopRes 預設都開快取）；可直接使用 [Kaggle 測速步驟](docs/forward-speed.zh-TW.md)。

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
| 模型架構 | [LoopRes 的層與殘差連線](docs/architecture-lab.zh-TW.md#loopres-design) · [Dense 基線](docs/architecture-lab.zh-TW.md#dense) |
| 多 token 預測 | [MTP 開關、權重與續跑](docs/mtp.zh-TW.md) |
| 備份與續跑 | [Hugging Face 私人備份、限時、重試與下載](docs/time-limits.zh-TW.md) |
| 訓練監控 | [Weights & Biases 設定與續接](docs/wandb.zh-TW.md) |
| 評估與部署 | [如何和底模比較](docs/stages/04-evaluation.zh-TW.md) · [量化部署與 CPU 驗收](docs/training-stages.zh-TW.md#cpu) |

用 `./lai --help` 查看全部入口，或用 `./lai train sft --help` 查看單一階段的參數。後續規劃見[開發路線圖](ROADMAP.md)。

**授權：**請使用有訓練許可的資料。第三方模型與工具各自適用原授權，本專案目前未附整體授權條款。
