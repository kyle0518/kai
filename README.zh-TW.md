# KAI

**使用自有資料訓練及調整語言模型。**

[English](README.md) · **繁體中文** · [文件索引](docs/README.md) · [KAI 架構](#kai-架構) · [安裝與共通設定](#安裝與共通設定) · [CPT](#cpt) · [SFT](#sft) · [對話](#chat) · [RL](#rl) · [模型開關](#model-switches) · [詳細指南](#詳細指南)

KAI 是開源的語言模型訓練工具，以 Qwen3.5 Dense 系列指令模型的文字主幹為基礎。架構設計適用於整個系列，不綁定特定模型尺寸。下表列出三種能力訓練方式。若要部署 4-bit 模型，可再進行獨立的 [QAT 量化感知訓練](docs/guides/training-stages.zh-TW.md#qat)。

| 階段 | 適合解決的問題 | 輸入資料 | 是否需要前置階段 |
| --- | --- | --- | --- |
| [CPT](#cpt) | 使用連續文本進行持續預訓練 | 文章、書籍等連續文本 | 否 |
| [SFT](#sft) | 教模型如何對話、遵循指令、維持人設與格式 | 審核過的對話 | 否；可接在 CPT 之後 |
| [RL](#rl) | 用可驗證答案進一步改善正確率 | 有精確答案的任務 | 需要完成的 SFT run |

**推薦順序是先做 SFT，再視需要加入 CPT 或 RL。** CPT 與 RL 都是選配實驗，不是每條流程都必須執行。規劃與訓練預設使用原版 Dense 主幹；加上 `--loop` 才啟用 [Loop](#model-switches)。兩種架構都更新完整文字主幹權重。本 repo 提供工具，不附 KAI 成品權重或語料。

[Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) 是快速驗證架構與訓練流程的輕量選擇。可透過 `--model` 依硬體資源與品質目標，自由選擇相容的 Qwen3.5 Dense 模型或本機 snapshot。Loop 與 PLE 的位置會依所選模型的深度調整，詳見[架構參考](docs/reference/architecture-lab.zh-TW.md)。

![KAI 流程：備料、訓練與評估](docs/assets/kai-workflow.svg)

## KAI 架構

下圖說明 Qwen3.5 Dense 搭配 `--kai` 預設組合的架構。層編號從零開始，圖中的預設位置會依所選模型的深度調整。PLE 在指定層首次執行後寫回。

![Qwen3.5 Dense 與 KAI 主幹](docs/assets/kai-overview.PNG)

![預設層區間與 PLE 位置](docs/assets/kai-layer-positions.PNG)

<details>
<summary>各層與模組細節</summary>

![KAI 解碼器層](docs/assets/kai-layer.PNG)

![LastKV 分塊重用](docs/assets/kai-lastkv.PNG)

![PLE 讀取與寫回](docs/assets/kai-ple.PNG)

![Loop 第二輪閘門](docs/assets/kai-loop-gate.PNG)

</details>

## 安裝與共通設定

### 1. 安裝環境

在有 NVIDIA GPU 的 Linux 主機上用 Bash 操作。還沒裝 uv 時，使用[官方安裝程式](https://docs.astral.sh/uv/getting-started/installation/)：

```bash
curl -LsSf https://astral.sh/uv/0.13.15/install.sh | env UV_INSTALL_DIR="$HOME/.local/bin" UV_NO_MODIFY_PATH=1 sh
export PATH="$HOME/.local/bin:$PATH"
```

```bash
git clone https://github.com/kyle0518/kai.git
cd kai
```

#### 共通環境選擇（A、B、C 均適用）

三種安裝路線都使用相同的環境選擇機制，與 causal-conv1d wheel 的取得方式無關。腳本會自動偵測現有 Python、PyTorch、NVIDIA 驅動與實際 CUDA 工具組，選擇相符的固定版本配置：

| 配置 | CPython | PyTorch | Transformers | CUDA wheel |
| --- | --- | --- | --- | --- |
| `primary`（主要） | 3.11／3.12 | 2.12.0 | 5.27.1 | `cu126`、`cu130` |
| `legacy`（相容） | 3.10 | 2.11.0 | 5.20.2 | `cu128` |

以下任一 setup 指令都可以選擇環境模式：

- **自動（預設）：** 優先沿用相容的現有 `.venv`。尚未建立時，先嘗試沿用相容的預裝映像（含 PyTorch + JupyterLab），若無法沿用映像才建立獨立的主要 Python 3.12 環境。已存在但不相容的 `.venv` 不會被默默替換。
- **強制沿用映像（`--reuse-image`）：** 要求沿用相容的映像式 `.venv`，或從相容的預裝映像建立專案環境（overlay）。保留映像原有的 PyTorch 與原生函式庫，只在專案環境補足缺少或版本不符的訓練套件。無法沿用時直接停止，不會改為下載另一個 PyTorch；仍可能下載其他依賴套件或編譯原始碼。
- **獨立安裝（`--no-reuse-image`）：** 不使用映像的套件。若已有映像式 `.venv`，請先將它移走再切換。可搭配 `--profile primary` 或 `--profile legacy` 指定配置；沒有現有環境且未指定配置或 CUDA wheel 時，預設使用主要配置。
- **選用指定參數：** `--profile primary`／`--profile legacy` 和 `--cuda-backend cu126`／`cu128`／`cu130` 都適用於三種路線。指定 CUDA wheel 時會選擇對應配置，必須與明確指定的配置相符；配置衝突或驅動不支援時會停止。主要配置需要支援至少 CUDA 12.6 的驅動，相容配置則需要至少 CUDA 12.8。

如果預裝映像已有 Python 3.10 與 PyTorch 2.11.0+cu128，強制沿用映像會自動選擇 `legacy`，不必重新下載主要配置的 Torch。請從映像原本的 Python 環境執行；若 shell 和 Jupyter 使用不同的 Python，可在 Notebook 中查看 `sys.executable`，建立 overlay 時以 `--image-python` 指定該直譯器的絕對路徑。

**切換舊的 `.venv`：** 先停止使用該專案環境的工作，若目前已啟用該環境也請先退出。即使 PyTorch 版本相符，強制沿用映像仍會拒絕既有的獨立 `.venv`，也不會替換不相容或損壞的映像式環境。請保留舊環境，不必刪除：

```bash
mv -T -n -- .venv .venv-old
```

如果 `.venv-old` 已存在，請另選尚未使用的備份名稱；這個指令不會覆蓋它，也不會把 `.venv` 移入其中。回到映像原本的 Python 後，再執行所選路線的 `--reuse-image` 指令。C 路線兩次 setup 之間不要改名或移走新環境。

配置選擇與相容配置的 packed kernel 限制詳見 [Linux GPU 訓練環境](docs/guides/environment.zh-TW.md)。

**安裝三選一：**有 causal-conv1d wheel 就走 A；想直接安裝走 B；想先自行編譯 wheel 則走 C。

#### A. 用預編譯 wheel 安裝

自動選擇環境：

```bash
bash training/setup-uv.sh --causal-wheel wheelhouse/causal_conv1d-*.whl
```

強制沿用映像：

```bash
bash training/setup-uv.sh --reuse-image --causal-wheel wheelhouse/causal_conv1d-*.whl
```

以上（以及 C）萬用字元必須恰好符合一個 wheel，否則請指定確切檔名。wheel 必須符合目標平台、Python ABI、PyTorch build、CUDA build 與 C++ ABI。主要配置的 wheel 即使同樣使用 CUDA，也不能直接套用在相容配置。KAI 匯出的 wheel 就算被改名、放在唯讀目錄也能用；安裝程式會從檔內確認相容性，再用暫存檔安裝。有對應的 `.whl.json` 時放在 wheel 旁邊，以便驗證校驗碼及 CUDA 架構紀錄。安裝會在每張可見目標 GPU 實際執行卷積檢查；ABI 相符不表示任何 GPU 都可使用。

#### B. 沒有 wheel，直接安裝

自動選擇環境：

```bash
bash training/setup-uv.sh
```

強制沿用映像：

```bash
bash training/setup-uv.sh --reuse-image
```

腳本會安裝 CUDA 必裝套件（含固定版 Liger Kernel）並偵測相容的外部 FlashAttention 後端。如果找不到相容的 causal-conv1d wheel，會用本機 `nvcc` 編譯原始碼，可能要等較久。強制沿用映像不代表可以略過編譯工具；如果映像缺乏適用的編譯器，可以改走 A 路線，使用相符的預編譯 wheel。

#### C. 先自行編譯 wheel，再安裝 CUDA 核心

先備妥所選的固定版本 CUDA 環境，**不安裝或編譯 GPU 核心**。

自動選擇環境：

```bash
bash training/setup-uv.sh --skip-kernels
```

強制沿用映像：

```bash
bash training/setup-uv.sh --reuse-image --skip-kernels
```

從原始碼編譯需要真正安裝含相容 `nvcc` 的 CUDA 工具組和 C++ 編譯器。`nvidia-smi` 顯示的 CUDA 版本是驅動支援版本，不代表本機已安裝該版本的編譯工具。編譯前確認剛備妥的環境：

```bash
nvidia-smi
command -v nvcc && nvcc --version
.venv/bin/python -c 'import torch; from torch.utils.cpp_extension import CUDA_HOME; print("PyTorch CUDA:", torch.version.cuda); print("CUDA_HOME:", CUDA_HOME)'
```

請使用與該環境 PyTorch CUDA build 相符的工具組（`cu126`：CUDA 12.6、`cu128`：CUDA 12.8、`cu130`：CUDA 13.0；同一主要版本中相容的較新次版本也可能可用）。必要時將 `CUDA_HOME` 指向實際安裝的工具組目錄。自動安裝會依相容的編譯工具組選擇 CUDA wheel；若要保留特定相容映像的 CUDA build，可指定對應的 `--cuda-backend`，但仍須在編譯前確認工具組相容。僅有 CUDA runtime 的映像可能通過 PyTorch 檢查，但不能編譯 CUDA 擴充套件；若沒有編譯工具，可以改用相容的預編譯 wheel。

**Ubuntu 22.04 x86_64 找不到 `nvcc`？** 請從 NVIDIA 官方套件庫安裝指定版本且只含 Toolkit 的套件，不要直接安裝發行版未指定版本的 `nvidia-cuda-toolkit`（可能裝到不相符的 CUDA 版本）。先設定 NVIDIA 套件庫一次（若已設定，可略過前兩行）：

```bash
wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-keyring_1.1-1_all.deb
sudo dpkg -i cuda-keyring_1.1-1_all.deb
sudo apt-get update
```

依剛備妥環境的 `torch.version.cuda` 選擇下列**其中一組**，不要依驅動回報的 CUDA 版本安裝。管理平台或預裝映像中，請先查看被鎖定（hold）的套件，並模擬安裝所選版本（以 CUDA 12.8 為例，其他版本請替換成對應套件）：

```bash
apt-mark showhold
apt-get -s install cuda-toolkit-12-8 build-essential
```

下列完整 Toolkit 安裝流程只適用於沒有套件衝突的環境。平台可能將 cuBLAS、cuDNN 或 NCCL 等 runtime 函式庫鎖定在較舊的修補版本。若模擬安裝回報依賴衝突，或準備更換平台保護的 runtime 套件，請停止；不要解除 hold、強制升級或向下更換平台函式庫。請管理員提供與現有 runtime 相容的 compiler／development 套件，或改用相符的預編譯 wheel（A 路線）。

**CUDA 12.8（相容配置 PyTorch 2.11.0+cu128）**

```bash
sudo apt-get install cuda-toolkit-12-8 build-essential
export CUDA_HOME=/usr/local/cuda-12.8
export PATH="$CUDA_HOME/bin:$PATH"
nvcc -V
```

**CUDA 12.6（主要配置 PyTorch 2.12.0+cu126）**

```bash
sudo apt-get install cuda-toolkit-12-6 build-essential
export CUDA_HOME=/usr/local/cuda-12.6
export PATH="$CUDA_HOME/bin:$PATH"
nvcc -V
```

**CUDA 13.0（主要配置 PyTorch 2.12.0+cu130）**

```bash
sudo apt-get install cuda-toolkit-13-0 build-essential
export CUDA_HOME=/usr/local/cuda-13.0
export PATH="$CUDA_HOME/bin:$PATH"
nvcc -V
```

這些指定版本的 Toolkit 套件不包含 NVIDIA 驅動程式，也不會替換映像中的 PyTorch。此處不要安裝包含驅動程式的 `cuda` 套件。請在設定環境變數的同一個 shell 裡執行編譯（Notebook 中不同的 shell 指令不會互相繼承 `export` 的設定）。如無管理權限，請使用相容的預編譯 wheel 或請管理員安裝 Toolkit；其他 Linux 發行版請參考 NVIDIA 官方安裝指南：[CUDA 12.6](https://docs.nvidia.com/cuda/archive/12.6.3/cuda-installation-guide-linux/index.html)、[CUDA 12.8](https://docs.nvidia.com/cuda/archive/12.8.2/cuda-installation-guide-linux/index.html)、[CUDA 13.0](https://docs.nvidia.com/cuda/archive/13.0.3/cuda-installation-guide-linux/index.html)。

用剛備妥的 Python 執行編譯，不要使用系統或 Notebook 的 Python：

```bash
.venv/bin/python -m training.build_causal_conv1d_wheel --output wheelhouse
```

最後使用匯出的 wheel 完成安裝。保留前一步的同一個 `.venv` 與相同的環境模式。

自動選擇環境：

```bash
bash training/setup-uv.sh --causal-wheel wheelhouse/causal_conv1d-*.whl
```

強制沿用映像（前一步使用了 `--reuse-image --skip-kernels`）：

```bash
bash training/setup-uv.sh --reuse-image --causal-wheel wheelhouse/causal_conv1d-*.whl
```

若前一步手動指定了配置或 CUDA wheel，完成安裝時也請使用相同參數。這一步沿用已建立的固定 PyTorch，安裝其餘 CUDA 套件，不會重新編譯 causal-conv1d。編譯會自動偵測可用 CPU、RAM 和容器配額，選擇合理的最高並行數；可用 wheel 編譯指令的 `--jobs N` 或 `MAX_JOBS=N` 覆寫。詳見 [CPU 編譯設定](docs/attention.zh-TW.md#cpu-compilation-and-workers)。將匯出的 `.whl` 與 `.whl.json` 一起存到持久儲存，需要時再複製到 Python／PyTorch／CUDA／C++ ABI 相容且 wheel 涵蓋其 GPU 架構的訓練環境。

**三種路線均適用：**若某項 CUDA 必裝套件失敗，安裝器仍會嘗試不依賴該項目的其他套件，最後逐項顯示 READY、FAILED 或 SKIPPED。causal-conv1d 編譯失敗也不會阻擋 FLA 與 Liger 安裝。成功的套件會保留；所有必裝套件通過各自檢查前，setup 仍會以非零狀態結束。

#### 啟用環境

每次開新的 Bash 終端機時啟用一次。若 Notebook 每行指令都另開 shell，則直接使用 `.venv/bin/python`。

```bash
source .venv/bin/activate
```

#### 選用：檢查環境

```bash
./kai doctor
```

在 Jupyter／Kaggle 的 KAI checkout 中，每次啟動 Notebook 核心只需執行一次 `%load_ext training.notebook`，之後 cell 可直接用 `%kai doctor` 或 `%kai verify cpt --kai`。CLI 參數相同，執行中保留即時 log，成功後改成結構化報告。詳見 [Notebook CLI 說明](docs/reference/cli-reference.zh-TW.md#train)。

若執行 Doctor，看到 `GPU environment checks passed` 代表環境預檢通過。若要驗證 Gated DeltaNet 加速核心也能實際運作：

```bash
./kai doctor --require-gdn-kernels
```

到其他 GPU 機器上做可攜帶的訓練驗收時，執行：

```bash
./kai doctor --gpu-smoke --output gpu-smoke.json
```

這個指令除了環境預檢，還會在每張可見 GPU 上用本機構建的小型 Qwen3.5 執行 forward／backward／optimizer update，以及 checkpoint 儲存／載入／resume 一致性檢查。不會下載模型權重、讀取資料集、使用 API key 或存取網路。加 `--check-ce` 可一併檢查 CE backend；只做基本 update 可用 `--gpu-smoke tiny`。失敗時會以非零狀態結束，並把包含失敗項目的 JSON 報告以原子方式寫入指定檔案。

到目標 GPU 主機後，可另外執行獨立硬體回歸，不必跑正式訓練：

```bash
./kai doctor --gpu-tests --json gpu-tests.json
```

使用小型本機測試模型及合成資料，不下載模型權重或資料集。Doctor GPU tests 與 Verify 預設沒有總時間上限，會嘗試預設範圍內的相容項目。可以只選需要的群組（例如 `--gpu-tests transfer ce parallel`），也可以選填 `--budget-seconds N` 明確限制總時間。獨立的 `--timeout N` 無進度保護會停止卡住的程序（預設 900 秒）。`partial` 表示有測試被跳過，**不代表所有 GPU 測試通過**；失敗、逾時或完全沒有通過的測試會回傳非零。若要比較 CPT 執行優化的 loss、梯度、顯存峰值與吞吐量，使用 `./kai verify cpt --json verify.json`（預設測相容執行優化；獨立多卡策略需選用 `--checks parallel`），詳見[消融驗證指南](docs/guides/verify.zh-TW.md)。

本機也可以用 CPU 驗證這個工具本身：

```bash
./kai doctor --device cpu --gpu-smoke --output cpu-smoke.json
```

#### 選用：備份與訓練指標

```bash
# Hugging Face 私人模型備份
hf auth login
export HF_CHECKPOINT_REPO=YOUR_ACCOUNT/YOUR_PRIVATE_MODEL_REPO

# Weights & Biases
uv pip install -r training/requirements-wandb.txt
wandb login
export WANDB_PROJECT=YOUR_PROJECT
```

### 2. 共用目錄與訓練觀念

以下範例統一使用：

```bash
WORK_DIR="$PWD/work"
MODEL="Qwen/Qwen3.5-0.8B" # 快速驗證範例；可換成相容的 Dense 模型或本機 snapshot。
mkdir -p "$WORK_DIR/data/raw" "$WORK_DIR/private" "$WORK_DIR/runs"
```

請把 `WORK_DIR` 換成有足夠空間的持久路徑。CPT 原始 TXT 放在 `$WORK_DIR/data/raw`，清理與準備產物放在 `$WORK_DIR/data` 下，SFT／RL 私有原始資料放在 `$WORK_DIR/private`，訓練產物放在 `$WORK_DIR/runs`。只使用有訓練許可的資料，並保留來源、版本與審核紀錄。

三個階段都依同一個節奏進行：

```text
準備資料 → prepare 切分與檢查 → dry-run 預檢 → plan／train → 同題評估
```

共用參數：

| 參數 | 用途 |
| --- | --- |
| `--data DIR` | 指定 `prepare` 產生的資料目錄 |
| `--output DIR` | 指定訓練輸出目錄；既有目錄會建立新的 `run-NNNN/` 子目錄 |
| `--model MODEL` | 指定底模或本機權重 |
| `--max-length N` | CPT 視窗或 SFT 對話的 token 上限（CPU／CUDA 預設 4096） |
| `--validation-windows N` | 最多驗證列數；依監督長度分層並可重現選樣（預設 128） |
| `--validation-config PATH` | 用 YAML 啟用[多層級、多資料集驗證](docs/reference/validation.zh-TW.md) |
| `--batch-size N` | 每張 GPU 一次處理的樣本數 |
| `--packing {off,bfd}` / `--token-budget N` | 手動啟用隔離的變長序列打包或帶 padding 的 token 預算批次；見[打包指南](docs/reference/variable-length.zh-TW.md) |
| `--gradient-accumulation N` | 累積多個批次後才更新一次權重 |
| `--optimizer NAME` | 例如 `adafactor`、`adamw`、`muon`、`lion`、`mix` |
| `--mixed-precision MODE` | 例如 `bf16`；不相容時可用 `auto` |
| `--parallelism MODE` | 多卡模式，例如 `ddp` 或 `fsdp2` |
| `--epochs N`／`--max-steps N` | 資料輪數或累計更新步數上限 |
| `--eval-every N|auto` | 週期性驗證間隔；`auto` 自動校準到約 5% 額外開銷，`0` 只保留初始／最終驗證 |
| `--save-best` | 保留已核對的最佳 checkpoint；可用 `--best-loss-ema` 平滑挑選 |
| `--resume CHECKPOINT` | 續跑相同階段與已準備資料，保留 optimizer 狀態 |
| `--init-full RUN_DIR` | 從完成的模型權重開始新階段或新一批 CPT 資料，建立新的 optimizer |

完整預設值與參數見[命令參考](docs/reference/cli-reference.zh-TW.md)。

<a id="cpt"></a>

## 1. CPT：持續預訓練（Continued Pretraining）

CPT 使用未經對話或指令格式整理的連續文本進行持續預訓練，不套用聊天模板。SFT 則使用指令或對話資料；若只需要調整模型的回答行為，可以直接做 SFT。

### 1.1 準備正文資料

現有 `clean` 與 `prepare cpt` 的資料篩選為繁中語料設計：`clean --min-han-ratio` 預設 0.3，但仍要求每段有漢字；`prepare cpt` 每篇至少 12 個漢字，且兩者皆會篩掉指定簡化字。純英文等語料目前不能直接使用這套預處理。

每個 UTF-8 TXT 放一本書或一篇文章，存入 `$WORK_DIR/data/raw`，檔名唯一，至少準備兩個獨立來源家族。清理指令明確指定這個原始目錄，將清理後的語料與 manifest 寫到目錄外。已有 JSONL 時，每行提供不重複的 `doc_id` 與 `text`；同一本書的章節要共用 `family_id`。

```bash
./kai clean --input "$WORK_DIR/data/raw" \
  --output "$WORK_DIR/data/corpus.jsonl" \
  --manifest "$WORK_DIR/data/corpus-clean.json" --preview

./kai prepare cpt --input "$WORK_DIR/data/corpus.jsonl" \
  --output "$WORK_DIR/data/cpt" --preview
```

- `clean --preview`：檢查清理掉哪些非正文內容。
- `prepare --preview`：查看訓練集與驗證集樣本。
- `--overwrite`：明確覆蓋既有產物。
- `--check`：只驗證既有產物。

單冊和合集混在同一個資料夾時，可用 `clean --containment-mode auto` 排除高度重複的版本，保留原始 TXT。擴充語料時，用 `prepare cpt --keep-validation` 指定舊切分目錄。搭配 `--tokenizer`、`--validation-families` 和 `--validation-tokens` 可按實際正文 token 數平衡驗證家族。詳見[自動去重與驗證集擴充](docs/data-formats.zh-TW.md#自動去重與驗證集擴充)。

CPT 在 CPU／CUDA 上預設每段 4,096 tokens；長文在訓練時切成接續視窗，不跨視窗保留上下文。既有 prepare 資料可直接沿用。舊 checkpoint 續訓保留原窗口大小（例如 2,048），不會自動改為 4,096。

### 1.2 預檢

```bash
./kai prepare cpt --check --output "$WORK_DIR/data/cpt"

./kai train cpt --dry-run --kai --data "$WORK_DIR/data/cpt" \
  --model "$MODEL" --no-hf-upload
```

### 1.3 規劃與訓練

```bash
./kai plan cpt --kai --model "$MODEL" \
  --data "$WORK_DIR/data/cpt" --output "$WORK_DIR/runs/cpt"
```

Plan 最後印出 **Recommended usage** 時，直接複製其完整的 `./kai train cpt ...` 指令執行即可。如果有 `CUDA_VISIBLE_DEVICES` 前綴也一併複製，保留選定的模型、架構、optimizer、精度、batch、累積及其他執行設定。Plan 已包含指定的資料及輸出路徑（輸出目錄若已存在，會選擇新的子目錄）；後續階段使用實際印出的 run 路徑。若想改訓練量或會影響測速的設定，先在 Plan 指定，而非直接改掉實測結果。

已在前面設定 `HF_CHECKPOINT_REPO`、`WANDB_PROJECT` 時，訓練會讀取這些環境變數，不必在 Plan 產生的指令中重複填寫。需要時可附加明確的 `--hf-repo OWNER/PRIVATE_MODEL_REPO` 或 `--wandb-project PROJECT`；若改實測配置請重新 Plan。

**CPT 續訓：** 相同資料中斷後，沿用原本 train 指令，加上 `--resume` 與其 checkpoint。若換一批準備好的 CPT 資料，prepare 時保留既有驗證切分，並用 `--init-full` 指向前一個已完成的 run，繼承其架構及權重，重新建立 optimizer 與資料游標。例如已備妥 `$WORK_DIR/data/cpt-next` 後：

```bash
./kai train cpt --data "$WORK_DIR/data/cpt-next" \
  --init-full "$WORK_DIR/runs/cpt" --output "$WORK_DIR/runs/cpt-next"
```

續訓時使用實際前一輪 run 路徑及相容的實測執行設定，不要另加架構預設來覆寫 checkpoint。

### 1.4 驗收與交給 SFT

確認 loss 有限、checkpoint 可重新載入，並保留：

```text
run.json
summary.json
metrics.jsonl
checkpoint.pt
```

備好 SFT 資料後，若要接著做 SFT，使用實際完成的 CPT run 目錄：

```bash
./kai train sft --data "$WORK_DIR/data/sft" \
  --init-full "$WORK_DIR/runs/cpt" \
  --output "$WORK_DIR/runs/sft-from-cpt"
```

`--init-full` 用於新階段或新一批 CPT 資料；相同階段與相同已準備資料才使用 `--resume`。同時保留直接 SFT 對照，才能判斷 CPT 是否真的帶來增益。

更多細節見 [CPT 階段說明](docs/guides/training-stages.zh-TW.md#cpt)與[資料格式](docs/data-formats.zh-TW.md)。

<a id="sft"></a>

## 2. SFT：示範對話微調（Supervised Fine-Tuning）

**用途：**用高品質示範教模型如何回答、追問、修正、遵循格式與維持人設。SFT 是 KAI 的主要對話訓練階段。

**何時需要：**

- 想改善繁體中文對話自然度。
- 想建立或調整 KAI 的人設。
- 想減少誤拒、迴避、格式錯誤與角色崩壞。
- 想讓模型學會特定的回答風格。

### 2.1 準備審核過的對話

每行是一段對話的 JSON 物件，包含 `family_id` 與 `messages`。可有開頭的 `system`，之後必須交替 `user`／`assistant`，並以 assistant 結尾。

```json
{"family_id":"meeting-01","messages":[{"role":"user","content":"會議改到四點了，請幫我重述。"},{"role":"assistant","content":"會議改到下午四點。"}]}
```

注意：

- 只提供乾淨的 `messages`，**不要自行加入** `<|im_start|>`、`<|im_end|>` 等 Qwen 特殊 token；KAI 會透過官方 tokenizer 套用聊天模板。
- 只有最後一則 assistant 回覆與 EOS 計算 loss。
- 超過 `--max-length` 的資料會被退回，不會悄悄截斷。
- 同來源改寫題要共用 `family_id`，訓練與驗證集不得混用家族。

### 2.2 資料路線 A：使用自有對話

```bash
./kai prepare sft --input "$WORK_DIR/private/dialogues.jsonl" \
  --reviewed --output "$WORK_DIR/data/sft" --preview

./kai prepare sft --check --output "$WORK_DIR/data/sft"
```

`--reviewed` 代表你已完成人工審核，不是自動審核。來源、版本與使用許可請另行記錄。

### 2.3 資料路線 B：用 SFT Studio 產生對話

生成 SFT 資料時，記得設計[多輪記憶題](docs/sft-studio.zh-TW.md#多輪對話記憶)，考模型能否隔幾輪仍記得前文、排除干擾，並分辨已生效的變更和撤回的提議。

用 `./kai sft-data design --pack mixed --limit 2` 可預覽社交任務與訂單題。[Studio 指南](docs/sft-studio.zh-TW.md) 收錄本機自我對話、Magpie、評審排序和逐輪重複比對指令。

SFT Studio 可搭配 OpenAI、Mistral 或 Gemini，以 KAI 人設及選用的 SillyTavern V2／V3 角色卡產生多輪對話。密鑰與工作區預設放在 Git checkout 外：

- `~/.config/kai/sft-studio.env`，權限必須為 `600`
- `~/.local/share/kai/sft-studio`

```bash
./kai sft-data init

# 編輯外部密鑰檔，並在 config.json 選擇帳號可用的模型。
./kai sft-data doctor
./kai sft-data estimate
./kai sft-data generate --limit 2 --concurrency 2
./kai sft-data budget
./kai sft-data status
./kai sft-data quality
./kai sft-data review
./kai sft-data export \
  --output "$HOME/.local/share/kai/sft-studio/approved.jsonl" \
  --min-families 2 --max-family-share 0.5 \
  --max-repeated-assistant-turns 0

./kai prepare sft \
  --input "$HOME/.local/share/kai/sft-studio/approved.jsonl" \
  --reviewed --output "$WORK_DIR/data/sft-canary"
./kai prepare sft --check --output "$WORK_DIR/data/sft-canary"
```

角色卡匯入：

```bash
./kai sft-data import-card /path/to/card.png
```

`first_mes` 會保留為角色資料，提示詞覆寫欄位不會匯入。每段生成對話仍必須人工審核。OpenAI 用量受持久化的輸入＋輸出 **token** 額度管控，並採 KAI 穩定的本機家族政策：Astra／Sol 家族（含 GPT-6.3 Astra、GPT-6.2 Sol）共用 250,000；Terra／Luna 家族（含 GPT-6 Luna、GPT-6.1 Terra）共用 2,500,000。這套本機分組刻意與官方 Data Sharing 名單解耦，實際資格與計費仍以 provider 為準。Mistral 與 Gemini 不受這項 quota 限制。額度會持續累計，直到使用 `./kai sft-data budget --reset ...` 手動清零。這不是美元保證，且只能追蹤 KAI 記錄的呼叫。完整設定見 [SFT Studio 指南](docs/sft-studio.zh-TW.md)。

Generator 與使用者模擬器的提示詞規則已分開，分別使用 `policy.generator.extra_rules` 與 `policy.user_simulator.extra_rules`；核心安全政策仍由兩者共用，無法關閉。

Provider 暴露的 reasoning 文字／摘要與 reasoning token 數會另存到 SQLite `calls` ledger，並在 `review` 顯示；不會進入 SFT `messages` 或匯出資料。OpenAI Chat Completions 通常只提供 token 數，不提供完整 raw chain-of-thought。

第一個真實 canary 固定為 **2 段人工核准對話、2 個獨立家族**。沿用既有 splitter 會得到 1 筆 train、1 筆 validation。Export 使用 strict v3 manifest 與品質 gate；`prepare sft` 會重新驗證 checksum、provenance、reviewer 與 gate。Training signature 會綁定 prepared manifest 與 Studio export hashes。發版前先封存 evaluation protocol，以 `--prepared-data` 做 `base/full` 配對評估，填完所有 blind-review labels，再用 `./kai release verify/approve/check` 驗證整條產物鏈。不可覆寫的 release receipt 是最後的人工核准標記，不會自動部署。完整 canary 與 release 指令見 [SFT Studio 指南](docs/sft-studio.zh-TW.md)。

### 2.4 預檢

```bash
./kai train sft --dry-run --kai --data "$WORK_DIR/data/sft" \
  --model "$MODEL" --no-hf-upload
```

若使用 SFT Studio 資料，把 `--data` 換成 `$WORK_DIR/data/sft-canary`。

### 2.5 規劃與訓練

建議至少保留兩個版本：直接 SFT 對照，以及選擇性的 CPT＋SFT。

**直接 SFT：**

```bash
./kai plan sft --kai --model "$MODEL" \
  --data "$WORK_DIR/data/sft" --output "$WORK_DIR/runs/sft-direct"
```

直接複製並執行 Plan 最後的完整 **Recommended usage** 指令，包含可能出現的 GPU 選擇前綴與實測設定；Plan 已帶入選定的資料與輸出路徑。選用的 HF／W&B 設定可由環境變數讀取，或按照 CPT 段落所述附加。

**CPT＋SFT（繼承已完成的 checkpoint）：**

```bash
./kai train sft --data "$WORK_DIR/data/sft" \
  --init-full "$WORK_DIR/runs/cpt" \
  --output "$WORK_DIR/runs/sft-from-cpt" \
  --epochs 1
```

### 2.6 續跑與評估

同階段續跑要保持資料、底模、架構與相容的超參數一致。沿用中斷前的實際 train 指令，加上 `--resume "$WORK_DIR/runs/sft-from-cpt/checkpoint.pt"`（替換成實際 checkpoint 路徑），需要時將 `--output` 換成新的 run 目錄。在記錄的排程允許下才增加總 epochs 或 steps，保留原架構及執行設定。

評估：

```bash
./kai eval --device cuda --full-run "$WORK_DIR/runs/sft-direct" \
  --output "$WORK_DIR/runs/eval-sft-direct"

./kai eval --device cuda --full-run "$WORK_DIR/runs/sft-from-cpt" \
  --output "$WORK_DIR/runs/eval-sft-from-cpt"
```

以相同題目與解碼設定比較原版、直接 SFT 與 CPT＋SFT，並進行人工盲評；不要只看訓練 loss。

Studio canary 要先封存 protocol，並綁定實際的 prepared 資料：

```bash
./kai eval --write-seal "$WORK_DIR/runs/eval-canary-seal.json" --profile quick
./kai eval --device cuda --full-run "$WORK_DIR/runs/sft-canary" \
  --prepared-data "$WORK_DIR/data/sft-canary" \
  --seal "$WORK_DIR/runs/eval-canary-seal.json" --profile quick \
  --output "$WORK_DIR/runs/eval-sft-canary"
```

填完 `review.jsonl` 的所有 labels 後，用 `--report-only` 更新報表，再以 `./kai release` 驗證並核准產物鏈。

更多細節見 [SFT 階段說明](docs/guides/training-stages.zh-TW.md#sft)、[對話資料與評估](docs/research/sft-data-eval.md)。

<a id="chat"></a>

### 2.7 與已存 checkpoint 對話

先安裝選用的 Gradio 介面，再直接載入 SFT checkpoint：

```bash
uv pip install -r training/requirements-chat.txt
./kai chat --checkpoint "$WORK_DIR/runs/sft-direct" --device cuda
```

開啟 `http://127.0.0.1:7860`。預設只綁定 loopback；`--share` 會明確建立公開的 Gradio 連結。`--host 0.0.0.0` 會將 UI 暴露到 loopback 之外，請只在可信網路使用。`--checkpoint` 可接 checkpoint 檔案或 run 目錄；傳目錄時優先使用 `checkpoint.pt`，要與最佳存檔對話請明確傳入 `checkpoint.best.pt`。

載入器會依 checkpoint 記錄重建架構，還原 FP32 權重且不建立 optimizer。模型設定與 tokenizer 檔案仍需要原底層 snapshot 或已 pin 的 Hub revision。對話請使用 SFT checkpoint；CPT checkpoint 並未針對對話微調。小型本機測試可用 `--device cpu`，`--device auto` 則在有 CUDA 時自動選用。多 GPU 主機可用 `CUDA_VISIBLE_DEVICES` 指定一張卡；介面一次在一張裝置上提供一個模型。

生成預設值也會出現在 UI 控制項：`--max-new-tokens`、`--temperature`（`0` 為貪心解碼）與 `--top-p`。`--system-prompt` 會在每段對話前加入 system 訊息，`--seed` 讓重複請求可重現。此載入器以正確性為先，保留 FP32 master 權重並重現訓練記錄的 CUDA autocast，請據此預留 GPU 記憶體。

<a id="rl"></a>

## 3. RL：可驗證答案的 RLOO／RLVR

**用途：**只對有客觀真值、可獨立重算的答案給獎勵，進一步改善正確率。開放式角色扮演或價值判斷不適合直接套用這個 reward。

**何時需要：**

- 已經有可用的 SFT 模型。
- 任務有唯一或明確可驗證的答案。
- 例如算術、格式抽取、規則判斷或精確答案問答。

如果問題是「回答得不自然」或「人設不穩」，通常應該回到 SFT 資料，而不是直接加 RL。

### 3.1 準備可驗證任務

每行包含 `prompt`、`answer` 與 `family_id`：

```json
{"family_id":"arithmetic-01","prompt":"只回覆 19 加 24 的阿拉伯數字結果。","answer":"43"}
```

相關變體共用家族，評估題不得混入訓練。預設 `--verifier exact` 會去除模型回答的首尾空白後與 `answer` 完全比對。結構化答案可加 `--verifier json`：兩邊都必須是只有唯一鍵的嚴格 JSON 物件，並逐欄位檢查 JSON 型別（`true`、`1` 與 `1.0` 視為不同）。先測試判定器的正例、反例與格式邊界。

### 3.2 切分、檢查與預檢

RL 沒有 `plan` 子命令；`--init-full` 必須指向完成的全參數 Dense SFT run，而非前面 KAI 的直接 SFT checkpoint。若需要另外準備相容的 Dense SFT 對照，SFT Plan **不加** `--kai`，將輸出指定為 `--output "$WORK_DIR/runs/sft-dense"`，再直接執行 Recommended usage 指令。RL 使用實際完成的 Dense run。

```bash
./kai prepare rl --input "$WORK_DIR/private/rl.jsonl" \
  --output "$WORK_DIR/data/rl" --preview

./kai prepare rl --check --output "$WORK_DIR/data/rl"

./kai train rl --dry-run --data "$WORK_DIR/data/rl" \
  --init-full "$WORK_DIR/runs/sft-dense" --no-hf-upload
```

需要離線繁體中文代號更新題時，可先產生 JSON 答案並用反向重播檢查，再切分：

```bash
./kai rl-data generate --output "$WORK_DIR/private/rl-code.jsonl" \
  --families 40 --variants 2
./kai rl-data check --input "$WORK_DIR/private/rl-code.jsonl"
./kai prepare rl --input "$WORK_DIR/private/rl-code.jsonl" --output "$WORK_DIR/data/rl-code"

./kai train rl --dry-run --data "$WORK_DIR/data/rl-code" \
  --init-full "$WORK_DIR/runs/sft-dense" --verifier json \
  --max-length 512 --max-new-tokens 32 --group-size 4 \
  --rollout-batch-size 4 --no-hf-upload
```

`--probe-groups N` 會從冷凍的 SFT 權重取樣不同的訓練題，不更新權重、不上傳，也不強制指定輸出目錄。它會報告混合、全對、全錯群組數，以及截斷、獨特樣本與 token 總量，方便先確認題目是否有可用訊號。

### 3.3 小步驟試跑

```bash
./kai train rl --data "$WORK_DIR/data/rl" \
  --init-full "$WORK_DIR/runs/sft-dense" \
  --output "$WORK_DIR/runs/rl" \
  --max-steps 20 --group-size 4 \
  --rollout-batch-size 4 --eval-every 5
```

這個範例最多更新 20 次，每題取 4 個樣本。`--rollout-batch-size` 在 CPU／CUDA 上可同時取樣同組的多個回答；TPU 必須設 1。全對或全錯的抽樣組不會更新，`no_signal` 不算完成訓練。`--eval-every N` 每 N 次成功更新做一次貪婪驗證；RL 預設為 0，開始與結束仍會驗證。

### 3.4 評估與退回條件

```bash
./kai eval --device cuda --full-run "$WORK_DIR/runs/rl" \
  --output "$WORK_DIR/runs/eval-rl"
```

分別以相同題目與解碼設定評估 SFT 和 RL，比較未見家族的正確率、格式與人工盲評，並保留同預算的 SFT 對照。

reward 上升不代表真實品質上升。若可讀性、誠實度或一般對話退步，應退回 SFT。更多細節見 [RL 階段說明](docs/guides/training-stages.zh-TW.md#rl)與[後訓練分支](docs/research/stages/03-post-training.md)。

<a id="model-switches"></a>

## 模型開關

KAI 在 Qwen3.5 Dense 文字主幹上提供選配架構改進。規劃或執行 CPT／SFT 時，可自由搭配需要的開關，或用 `--kai` 啟用完整組合。不指定任何架構開關時，保留原版 Dense 主幹作為對照。

| 改進 | 做什麼 | 開啟參數 |
| --- | --- | --- |
| <a id="ple"></a>[N-gram PLE](docs/reference/architecture-lab.zh-TW.md#n-gram-ple-接線) | 用共用的 2／3-token 組合表，在輸入、思考核心起點與核心終點三個段落邊界補充詞組資訊。 | `--ple` |
| <a id="s0"></a>[S₀](docs/reference/architecture-lab.zh-TW.md#s0) | 每個 Gated DeltaNet 層各有一份可訓練的初始記憶，從零開始，與主幹一起更新。 | `--s0` |
| <a id="block-attnres"></a>[Block AttnRes](docs/reference/architecture-lab.zh-TW.md#block-attnres) | 每四層讀取前面各組的更新，以零初始化閘門加回殘差。 | `--block-attnres` |
| <a id="esc"></a>[ESC](docs/reference/architecture-lab.zh-TW.md#esc) | 各層首次執行前，用獨立的零初始化係數加回正規化後的輸入 embedding。 | `--esc` |
| <a id="gated-residual"></a>[Gated Residual](docs/reference/architecture-lab.zh-TW.md) | 在每層替 DeltaNet／Attention 和 MLP 各加一道閘門，調整各分支寫回主幹的幅度。 | `--gated-residual` |
| <a id="loop"></a>[Loop Transformer](docs/reference/dual-loop.zh-TW.md) | 中間兩個核心各多跑一輪，共用原本權重，並以獨立閘門控制第二輪寫回。 | `--loop`；可加 `--loop-layers N` |
| [LastKV](docs/reference/architecture-lab.zh-TW.md#lastkv) | 重用最後一個全注意力層的較早 KV 歷史，前一個完整分塊使用可訓練閘門混合。 | `--lastkv-chunk-size N`（`--kai` 預設 256） |
| [MTP](docs/reference/mtp.zh-TW.md) | 除了下一個 token，訓練時也預測後面幾個 token；不會開啟推測解碼。 | `--mtp` |

搭配 `--loop --loop-lora` 可在 A、B 兩個核心每層的第二輪加上 [Loop LoRA](docs/reference/dual-loop.zh-TW.md#loop-lora)，預設 rank 為 8。新建時每層的第二輪另有兩組獨立 RMSNorm，從第一輪權重複製。主幹仍參與全參數訓練。

Loop 預設使用 8 層中央核心，並依模型 config 自動調整位置。`--loop-layers N` 可按完整四層組調整全新訓練的寬度。resume 與評估會還原確切的舊區間及 PLE 索引，不套用新預設。

**量測訓練成本：**

```bash
./kai bench-train --model "$MODEL" --device cuda --kai \
  --max-length 1024 --optimizer mix --mixed-precision auto --gdn-kernels off \
  --gradient-accumulation 2 --warmup 1 --repeats 3 --json architecture.json
```

這會用相同版本的權重及合成訓練樣本比較 Dense 與完整 KAI。執行優化另用 `./kai verify cpt --kai`（預設自動測所有相容群組）。兩者都不能判定模型品質，詳見[架構與執行對照](docs/reference/cli-reference.zh-TW.md#verify)。

在兩張 GPU 上比較完整投影與不同的 [CE 分塊大小](docs/reference/cli-reference.zh-TW.md#詞表投影與交叉熵)。

```bash
./kai bench-train --model "$MODEL" --parallelism mp \
  --lengths 1024 2048 --chunks 128 256 512
```

想看各項功能接在模型的哪裡，從[前向流程](kai_model/forward.py)或[程式碼地圖](docs/development/codebase.zh-TW.md)開始。

<a id="詳細指南"></a>

## 詳細指南

- **環境：**[Linux GPU](docs/guides/environment.zh-TW.md) · [CUDA 核心與 wheel](docs/attention.zh-TW.md)
- **資料：**[資料格式](docs/data-formats.zh-TW.md) · [SFT Studio](docs/sft-studio.zh-TW.md) · [對話資料與評估](docs/research/sft-data-eval.md)
- **訓練：**[CPT／SFT／RL／QAT](docs/guides/training-stages.zh-TW.md) · [命令與參數](docs/reference/cli-reference.zh-TW.md)
- **評估：**[與原始模型比較](docs/research/stages/04-evaluation.zh-TW.md)
- **效能：**[消融驗證實驗](docs/guides/verify.zh-TW.md) · [多卡與精度](docs/guides/multi-gpu.zh-TW.md) · [優化器與學習率](docs/reference/optimizers.zh-TW.md) · [MTP](docs/reference/mtp.zh-TW.md)
- **長跑：**[私有備份、限時與續跑](docs/guides/time-limits.zh-TW.md) · [Weights & Biases](docs/guides/wandb.zh-TW.md)

**授權：**請使用有訓練許可的資料。第三方模型與工具各自適用原授權；本專案目前未附整體授權條款。
