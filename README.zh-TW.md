# KAI

**用你自己的資料，把語言模型調成台灣繁體中文。**

[English](README.md) · **繁體中文** · [快速上手](#快速上手) · [常用參數](#常用參數) · [操作指南](#詳細指南) · [模型開關](#model-switches)

KAI 以 [Qwen3.5-2B 指令模型](https://huggingface.co/Qwen/Qwen3.5-2B)的文字主幹為起點。用文章做正文續訓（CPT），用審閱過的對話做微調（SFT），再和原始模型比較。規劃與訓練預設走原版 Dense 主幹；加上 `--loop` 才開 [Loop](#loop)，兩種都更新完整文字主幹的權重。這裡提供工具，不附 KAI 成品權重或語料。

![KAI 流程：備料、訓練、評估與部署](docs/assets/kai-workflow.svg)

## 快速上手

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

**安裝二選一：**有 causal-conv1d wheel 就走 A（也可[先編譯](#build-causal-wheel)）；沒有 wheel、想直接安裝就走 B。

#### A. 用預編譯 wheel 安裝

已有 wheel 就跳過編譯，直接指定檔案路徑，不是資料夾。KAI 匯出的 wheel 就算被改名、放在唯讀目錄也能用；安裝程式會從檔內確認相容性，再用暫存檔安裝。有對應的 JSON 就和 wheel 放在一起，以便驗證校驗碼。只在發行檔名標示相容性的上游官方 wheel，仍須保留原名。

```bash
bash training/setup-uv.sh --causal-wheel wheelhouse/causal_conv1d-*.whl
```

<a id="build-causal-wheel"></a>
**還沒有 wheel、想先編譯：**在編譯機的 KAI 目錄，啟用與訓練機相符的 Python 和 CUDA PyTorch，並備妥相容的 `nvcc` 與 C++ 編譯器。不用先跑完整 KAI 安裝。

```bash
python -m training.build_causal_conv1d_wheel --output wheelhouse
```

`--jobs N` 可限制並行編譯數，例如 `--jobs 4`；記憶體吃緊就用 `--jobs 1`。不指定則沿用 `MAX_JOBS`，若未設定則用 2。將匯出的 `.whl` 和 `.whl.json` 一起存到持久儲存，再複製到訓練機的 `wheelhouse/`，執行上面的安裝指令。其他依賴照常下載，無須備齊離線 wheelhouse。

#### B. 沒有 wheel，直接安裝

```bash
bash training/setup-uv.sh
```

腳本會建立 Python 3.12 的 `.venv`、選擇 CUDA PyTorch 並安裝依賴。如果找不到相容的官方 wheel，會用本機 `nvcc` 編譯 causal-conv1d，可能要等較久。

#### 安裝後檢查

```bash
source .venv/bin/activate && ./kai doctor
```

看到 `GPU environment checks passed` 再繼續。若要驗證 Gated DeltaNet 加速核心也能實際運作，用 `./kai doctor --require-gdn-kernels`。換終端機後只需重新啟用 `.venv`，不用重裝。

#### 選用：備份訓練進度與記錄指標

**Hugging Face 備份。** 先建立私人模型 repo，在要執行訓練的終端機用有寫入權限的 token 登入，再指定備份位置：

```bash
hf auth login
export HF_CHECKPOINT_REPO=YOUR_ACCOUNT/YOUR_PRIVATE_MODEL_REPO
```

**Weights & Biases 訓練指標。** 啟用 `.venv` 後，安裝選用套件、登入，並指定要接收訓練指標的專案：

```bash
uv pip install -r training/requirements-wandb.txt
wandb login
export WANDB_PROJECT=YOUR_PROJECT
# 團隊專案可加：export WANDB_ENTITY=YOUR_TEAM
```

### 2. 準備資料

從至少兩個不同來源的 UTF-8 文章或書籍開始，每篇一個檔名不重複的 `.txt`。把下面的路徑換成放原文的資料夾：

```bash
./kai clean --input "/path/to/your/txt-folder" --output data/corpus.jsonl --preview
./kai prepare cpt --input data/corpus.jsonl --output data/cpt --preview
```

`clean --preview` 看原文清掉了什麼；`prepare --preview` 分開顯示訓練集與驗證集的樣本。重跑要覆蓋產物才加 `--overwrite`；只檢查既有產物用 `--check`。已有 JSONL 可以跳過 `clean`，格式見[資料準備指南](docs/data-formats.zh-TW.md)。

<a id="常用參數"></a>
### 3. 規劃並執行訓練

#### 先規劃再執行

執行 **Recommended usage** 下方的指令。`plan` 讀取可見 GPU 的剩餘顯存，預設用固定版 Qwen3.5-2B 指令模型的原版 Dense 主幹。加 `--loop` 才會用 Loop 規劃。它不啟動正式訓練；比較顯卡配置時會用合成資料做短測。若有已備好的訓練資料，會按實際監督 token 數，估算各已通過短測配置的訓練時間。

```bash
./kai plan cpt --data data/cpt
```

| 參數 | 什麼時候用 |
| --- | --- |
| `--goal fit`／`--goal throughput` | 不確定跑不跑得動，或想少用 GPU，選 `fit`（預設）。有多張空閒的卡、想縮短訓練時間時，選 `throughput`；至少兩張相容的卡各自放得下完整訓練副本，才優先用 DDP。 |
| `--data DIR` | 設定建議指令中的備料路徑，例如 `data/cpt`。 |
| `--output DIR` | 指定訓練輸出目錄。`plan` 不填時，會依序找未使用的目錄，例如 `runs/cpt-01`。 |
| `--model MODEL` | 改用其他相容的 Qwen3.5 模型或本機權重。 |
| `--loop` | 規劃 Loop；不加就是原版 Dense。 |
| `--gated-residual` | 讓規劃與短測包含每層的 Attention／GDN 和 MLP 殘差閘門；可搭配 Dense 或 Loop。 |
| `--max-length N` | 設定每個 CPT 視窗或 SFT 對話的 token 上限；顯存不足時可以縮短。 |
| `--batch-size N` | 設定每張 GPU 一次處理幾筆。 |
| `--optimizer NAME` | 指定優化器，例如顯存吃緊時可選 `adafactor`；`mix` 依[配置檔](docs/optimizers.zh-TW.md#mixed-optimizer)分組。 |
| `--mixed-precision MODE` | 指定運算精度，例如 GPU 支援時可選 `bf16`。 |
| `--parallelism MODE` | 只評估指定的多卡模式，例如 `ddp` 或 `fsdp2`。 |

GPU 配置怎麼選，見[多卡規劃](docs/multi-gpu.zh-TW.md#plan-before-training)。

#### 手動指定訓練設定

如果要略過規劃，直接指定訓練設定即可。輸出目錄可以重複使用：

```bash
./kai train cpt --model Qwen/Qwen3.5-2B --loop \
  --data data/cpt --output runs/cpt-01 --optimizer adafactor \
  --max-length 1024 --mixed-precision auto
```

| 參數 | 什麼時候用 |
| --- | --- |
| `--data DIR` | 指定 `prepare` 產生的資料目錄，例如 `data/cpt`。 |
| `--output DIR` | 輸出目錄已存在時，新訓練寫到新的 `run-NNNN/` 子目錄，`--resume` 寫到新的 `resume-NNNN/` 子目錄，不覆蓋舊結果。 |
| `--model MODEL` | 改用其他相容的 Qwen3.5 模型或本機權重。 |
| `--loop` | 開啟 Loop；不加就是原版 Dense。 |
| `--gated-residual` | 啟用 24 層的[殘差閘門](#gated-residual)，預設關閉。 |
| `--max-length N` | 設定每個 CPT 視窗或 SFT 對話的 token 上限；顯存不足時可以縮短。 |
| `--batch-size N` | 設定每張 GPU 一次處理幾筆。 |
| `--optimizer NAME` | 指定優化器，例如顯存吃緊時可選 `adafactor`；`mix` 依[配置檔](docs/optimizers.zh-TW.md#mixed-optimizer)分組。 |
| `--mixed-precision MODE` | 指定運算精度，例如 GPU 支援時可選 `bf16`。 |
| `--parallelism MODE` | 指定多卡模式，例如 `ddp` 或 `fsdp2`。 |
| `--gradient-accumulation N` | 增加每次權重更新累積的批次數，不必加大每卡 batch。 |
| `--epochs N`／`--max-steps N` | 設定資料要跑幾輪，也可限制累計權重更新次數。 |
| `--resume CHECKPOINT_OR_REPO` | 從本機 checkpoint 或私人 Hugging Face repo 續跑同一階段，保留優化器狀態。[續訓指南](docs/time-limits.zh-TW.md) |
| `--init-full RUN_DIR` | [接續已完成的 CPT 做 SFT](docs/training-stages.zh-TW.md#sft)，沿用文字權重；重新選擇模型功能，並建立新的優化器。 |

預設值和其他選項見[命令參考](docs/cli-reference.zh-TW.md)。

<a id="model-switches"></a>
## 四個新增的改進

KAI 在 Qwen3.5 文字主幹上加了四項改進。把想用的參數加到 `./kai plan` 或 `./kai train`，也可以一起使用。

| 改進 | 做什麼 | 開啟參數 |
| --- | --- | --- |
| <a id="ple"></a>[N-gram PLE](docs/architecture-lab.zh-TW.md#n-gram-ple-接線) | 用共用的 2／3-token 組合表補充相鄰詞組資訊，預設在第 1、3、5 組寫回主幹。 | `--ple` |
| <a id="gated-residual"></a>[Gated Residual](docs/architecture-lab.zh-TW.md) | 在每層替 DeltaNet／Attention 和 MLP 各加一道閘門，調整各分支寫回主幹的幅度。 | `--gated-residual` |
| <a id="loop"></a>[Loop Transformer](docs/dual-loop.zh-TW.md) | 第 3、4 組各多跑一輪，共用原本權重，再由各組的閘門決定第二輪要寫回多少。 | `--loop` |
| [MTP](docs/mtp.zh-TW.md) | 除了下一個 token，訓練時也預測後面幾個 token；不會開啟推測解碼。 | `--mtp` |

**實測時間與 TPS 差距。** 兩個指令都用 `--model` 指定同一個模型，比較原廠 Dense 與指定旗標全開的一組。只想測某項功能，就只保留那項旗標。

```bash
# 訓練：四項全開，測一次完整權重更新的時間與有效 TPS
./kai bench-train --model Qwen/Qwen3.5-2B --device cuda \
  --loop --ple --gated-residual --mtp \
  --max-length 128 --gradient-accumulation 2 --warmup 1 --repeats 3

# 推論：開啟支援生成的三項功能，測實際逐 token 生成的 TPS
./kai bench-generate --model Qwen/Qwen3.5-2B --device cuda \
  --loop --ple --gated-residual --lengths 128 512 --new-tokens 64 --repeats 3
```

訓練用相同的合成批次，報告每步時間與有效監督 token/s 的百分比變化。[生成測速](docs/forward-speed.zh-TW.md)則比較總生成時間、整體 TPS 和解碼 TPS。Dense 和 Loop 都能用生成快取執行 PLE；加 `--mtp` 可測單序列的草稿驗證。

想看各項功能接在模型的哪裡，從[前向流程](kai_model/forward.py)或[程式碼地圖](docs/codebase.zh-TW.md)開始。

<a id="操作指南"></a>

## 詳細指南

- **環境：**[Linux GPU](docs/environment.zh-TW.md) · [CUDA 核心與 wheel](docs/attention.zh-TW.md)
- **訓練：**[資料格式](docs/data-formats.zh-TW.md) · [CPT／SFT／RL／QAT](docs/training-stages.zh-TW.md) · [命令與參數](docs/cli-reference.zh-TW.md)
- **評估與部署：**[與原始模型比較](docs/stages/04-evaluation.zh-TW.md) · [Dense 量化匯出與 CPU 驗收](docs/training-stages.zh-TW.md#cpu)
- **效能：**[多卡與精度](docs/multi-gpu.zh-TW.md) · [優化器與學習率](docs/optimizers.zh-TW.md) · [MTP](docs/mtp.zh-TW.md)
- **長跑：**[私有備份、限時與續跑](docs/time-limits.zh-TW.md) · [Weights & Biases](docs/wandb.zh-TW.md)
- **專案：**[開發路線圖](ROADMAP.md)

**授權：**請使用有訓練許可的資料。第三方模型與工具各自適用原授權；本專案目前未附整體授權條款。
