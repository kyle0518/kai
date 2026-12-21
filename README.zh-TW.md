# Lai

**用你自己的資料，把語言模型調成台灣繁體中文。**

[English](README.md) · **繁體中文** · [快速上手](#快速上手) · [常用參數](#常用參數) · [操作指南](#詳細指南) · [模型開關](#model-switches)

Lai 以 [Qwen3.5-2B 指令模型](https://huggingface.co/Qwen/Qwen3.5-2B)的文字主幹為起點。用文章做正文續訓（CPT），用審閱過的對話做微調（SFT），再和原始模型比較。規劃器預設 [Loop](#loop)；Dense 是無迴圈對照，兩種都更新完整文字主幹的權重。這裡提供工具，不附 Lai 成品權重或語料。

![Lai 流程：備料、訓練、評估與部署](docs/assets/lai-workflow.svg)

## 快速上手

### 1. 安裝環境

在有 NVIDIA GPU 的 Linux 主機上用 Bash 操作。還沒裝 uv 時，使用[官方安裝程式](https://docs.astral.sh/uv/getting-started/installation/)：

```bash
curl -LsSf https://astral.sh/uv/0.13.15/install.sh | env UV_INSTALL_DIR="$HOME/.local/bin" UV_NO_MODIFY_PATH=1 sh
export PATH="$HOME/.local/bin:$PATH"
```

```bash
git clone https://github.com/kyle0518/kai.git lai
cd lai
```

**安裝二選一：**有 causal-conv1d wheel 就走 A（也可[先編譯](#build-causal-wheel)）；沒有 wheel、想直接安裝就走 B。

#### A. 用預編譯 wheel 安裝

已有 wheel 就跳過編譯。把 `.whl` 和同名的 `.whl.json` 放到 `wheelhouse/`。`--causal-wheel` 指定的是一顆 `.whl` **檔案**，不是資料夾。若有多個版本，請填確切檔名。

```bash
bash training/setup-uv.sh --causal-wheel wheelhouse/causal_conv1d-*.whl
```

<a id="build-causal-wheel"></a>
**還沒有 wheel、想先編譯：**在編譯機的 Lai 目錄，啟用與訓練機相符的 Python 和 CUDA PyTorch，並備妥相容的 `nvcc` 與 C++ 編譯器。不用先跑完整 Lai 安裝。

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
source .venv/bin/activate && ./lai doctor
```

看到 `GPU environment checks passed` 再繼續。若要驗證 Gated DeltaNet 加速核心也能實際運作，用 `./lai doctor --require-gdn-kernels`。換終端機後只需重新啟用 `.venv`，不用重裝。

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
./lai clean --input "/path/to/your/txt-folder" --output data/corpus.jsonl --preview
./lai prepare cpt --input data/corpus.jsonl --output data/cpt --preview
```

`clean --preview` 看原文清掉了什麼；`prepare --preview` 分開顯示訓練集與驗證集的樣本。重跑要覆蓋產物才加 `--overwrite`；只檢查既有產物用 `--check`。已有 JSONL 可以跳過 `clean`，格式見[資料準備指南](docs/data-formats.zh-TW.md)。

<a id="常用參數"></a>
### 3. 規劃並執行訓練

#### 先規劃再執行

執行 **Recommended usage** 下方的指令。`plan` 讀取可見 GPU 的剩餘顯存，預設從固定版 Qwen3.5-2B 指令模型開始，採用 Loop。它不啟動正式訓練；比較顯卡配置時會用合成資料做短測。若有已備好的訓練資料，會按實際監督 token 數，估算各已通過短測配置的訓練時間。

```bash
./lai plan cpt --data data/cpt
```

| 參數 | 什麼時候用 |
| --- | --- |
| `--goal fit`／`--goal throughput` | 不確定跑不跑得動，或想少用 GPU，選 `fit`（預設）。有多張空閒的卡、想縮短訓練時間時，選 `throughput`；至少兩張相容的卡各自放得下完整訓練副本，才優先用 DDP。 |
| `--data DIR` | 設定建議指令中的備料路徑，例如 `data/cpt`。 |
| `--output DIR` | 指定訓練輸出目錄。`plan` 不填時，會依序找未使用的目錄，例如 `runs/cpt-01`。 |
| `--model MODEL` | 改用其他相容的 Qwen3.5 模型或本機權重。 |
| `--architecture ARCH` | `plan` 預設用 `loop`；需要不循環的對照時選 `dense`。 |
| `--gated-residual` | 讓規劃與短測包含每層的 Attention／GDN 和 MLP 殘差閘門；可搭配 Dense 或 Loop。 |
| `--max-length N` | 設定每個 CPT 視窗或 SFT 對話的 token 上限；顯存不足時可以縮短。 |
| `--batch-size N` | 設定每張 GPU 一次處理幾筆。 |
| `--optimizer NAME` | 指定優化器，例如顯存吃緊時可選 `adafactor`。 |
| `--mixed-precision MODE` | 指定運算精度，例如 GPU 支援時可選 `bf16`。 |
| `--parallelism MODE` | 只評估指定的多卡模式，例如 `ddp` 或 `fsdp2`。 |

GPU 配置怎麼選，見[多卡規劃](docs/multi-gpu.zh-TW.md#plan-before-training)。

#### 手動指定訓練設定

如果要略過規劃，直接指定訓練設定即可。輸出目錄可以重複使用：

```bash
./lai train cpt --model Qwen/Qwen3.5-2B --architecture loop \
  --data data/cpt --output runs/cpt-01 --optimizer adafactor \
  --max-length 1024 --mixed-precision auto
```

| 參數 | 什麼時候用 |
| --- | --- |
| `--data DIR` | 指定 `prepare` 產生的資料目錄，例如 `data/cpt`。 |
| `--output DIR` | 輸出目錄已存在時，新訓練寫到新的 `run-NNNN/` 子目錄，`--resume` 寫到新的 `resume-NNNN/` 子目錄，不覆蓋舊結果。 |
| `--model MODEL` | 改用其他相容的 Qwen3.5 模型或本機權重。 |
| `--architecture ARCH` | 新訓練可選 `loop` 或 `dense`；`plan` 的建議指令已填入架構。 |
| `--gated-residual` | 啟用 24 層的[殘差閘門](#gated-residual)，預設關閉。 |
| `--max-length N` | 設定每個 CPT 視窗或 SFT 對話的 token 上限；顯存不足時可以縮短。 |
| `--batch-size N` | 設定每張 GPU 一次處理幾筆。 |
| `--optimizer NAME` | 指定優化器，例如顯存吃緊時可選 `adafactor`。 |
| `--mixed-precision MODE` | 指定運算精度，例如 GPU 支援時可選 `bf16`。 |
| `--parallelism MODE` | 指定多卡模式，例如 `ddp` 或 `fsdp2`。 |
| `--gradient-accumulation N` | 增加每次權重更新累積的批次數，不必加大每卡 batch。 |
| `--epochs N`／`--max-steps N` | 設定資料要跑幾輪，也可限制累計權重更新次數。 |
| `--resume CHECKPOINT_OR_REPO` | 從本機 checkpoint 或私人 Hugging Face repo 續跑同一階段，保留優化器狀態。[續訓指南](docs/time-limits.zh-TW.md) |
| `--init-full RUN_DIR` | [接續已完成的 CPT 做 SFT](docs/training-stages.zh-TW.md#sft)，沿用權重和架構，重新建立優化器。 |

預設值和其他選項見[命令參考](docs/cli-reference.zh-TW.md)。

<a id="model-switches"></a>
## 四個可獨立開關的模型功能

新開 CPT／SFT 時可各自選擇。規劃器 `plan` 預設用 Loop；直接 `train` 且沒有繼承 checkpoint 時，預設用 Dense。

| 功能 | 開啟 | 關閉 | 開關影響哪裡 |
| --- | --- | --- | --- |
| [N-gram／PLE Gated Injection](#ple) | `--ple` | `--no-ple`（新訓練預設） | 共用 bigram／trigram 查表，預設在第 1、3、5 組末尾用各自的 gate 注入。用 `--ple-groups` 改注入位置。 |
| [主幹 Gated Residual](#gated-residual) | `--gated-residual` | 不加這個旗標（新訓練預設） | 在**每一層內**調整 Attention／GDN 與 MLP 的殘差寫回；不是 PLE 或 Loop 的 gate。 |
| [Gated Loop](#loop) | `--architecture loop` | `--architecture dense` | 第 3、4 組各自多跑一輪，共用原權重，再由各組自己的 gate 合併兩輪。若同時開 PLE，第 3 組仍只在合併後注入一次。 |
| [MTP](docs/mtp.zh-TW.md) | `--mtp` | `--no-mtp`（新訓練預設） | 利用最終隱狀態訓練 Qwen 額外的未來 token 預測。不增加主幹層的執行次數，也不會開啟推測解碼。 |

**四個都開：**

```bash
./lai train cpt --model Qwen/Qwen3.5-2B --data data/cpt --output runs/cpt-all \
  --architecture loop --ple --gated-residual --mtp
```

要做消融實驗，每次只改一個開關，模型、資料和訓練設定保持一致。四項可在 24 層模型的 CPU／CUDA CPT、SFT 一起使用；開 PLE 或 MTP 時不用 MP pipeline。若用 `--resume`，請維持原來的模型設定；從 CPT 接到 SFT 會沿用 Loop、Gated Residual 和 PLE；MTP 則要再帶 `--mtp` 才會繼續訓練，新開的 SFT 階段也可不開 MTP 而保留主幹。

**想看程式從哪裡開始：**先讀[實際的 Transformer forward](lai_model/forward.py)與[模型組裝入口](lai_model/architecture.py)，再看[程式碼地圖](docs/codebase.zh-TW.md)找訓練與裝置配置的部分。


<a id="loop"></a>
## Loop

Loop 讓 L8–L11 和 L12–L15 各自跑兩輪，以零起點閘門寫回。共 32 次層執行，Dense 是 24 次。第二輪共享權重，但使用獨立的解碼快取。支援全量 CPT／SFT、雙卡 MP 與未量化評估；不支援標準 GGUF 匯出、RL、QAT 或 TPU。見 [Loop 設計和指令](docs/dual-loop.zh-TW.md)。

用 `./lai bench-train --device cuda` 測完整訓練更新，`./lai bench-forward` 測一次前向。要實測原廠 Qwen3.5、Loop、N-gram PLE 和 Gated Residual 逐項增加多少生成時間，跑 [`./lai bench-generate --device cuda --ple --gated-residual`](docs/forward-speed.zh-TW.md)。

<a id="gated-residual"></a>
## Gated Residual

`--gated-residual` 替 24 個實體層的 Attention／GDN 和 MLP 各加一個獨立閘門。每個 token、每個通道的寫回從 `x + F(n)` 改成 `x + 2·sigmoid(a⊙n+b)⊙F(n)`，`n` 是原本的 RMSNorm 輸出。兩個參數向量 `a`、`b` 都從 0 開始，乘數一開始恰好是 1。這個開關不改 RMSNorm、Qwen 原有的注意力閘門，也不取代 Loop 的兩個跨輪寫回閘門。Qwen3.5-2B 新增 196,608 個參數，不增加層執行次數。

```bash
./lai plan cpt --architecture dense --gated-residual --data data/cpt
./lai train cpt --architecture dense --gated-residual --data data/cpt --output runs/cpt-gated
./lai bench-train --device cuda --architecture dense --baseline-architecture dense --gated-residual
```

用 Loop 時把架構改成 `loop`；在 Kaggle Notebook 可在指令前加 `!`。要只比較殘差閘門，測速候選和基準應選同一架構。支援全量 CPT／SFT 和未量化 `eval --full-run`，不支援 RL、QAT、標準 GGUF 或 TPU。同階段 `--resume` 必須保留原架構與開關；用 `--init-full` 開始 SFT 會沿用閘門，或可明確加開關，在舊 Dense／Loop 權重上新建零初始化閘門並重建優化器。

<a id="操作指南"></a>

<a id="ple"></a>
### N-gram PLE（選用）

`./lai train cpt --model Qwen/Qwen3.5-2B --data data/cpt --output runs/cpt-ple --architecture loop --ple`

沿用 Qwen tokenizer，從訓練 split 建一組共享的 65,536×64 bigram／trigram 表。每個選定位置有自己的 gate 和殘差寫回。預設在第 **1、3、5** 組結束後注入（0-based L3／L11／L19）；Loop 的第 3 組在兩輪融合之後只注入一次。可用 `--ple-groups 1,3,5` 指定組別。2B 預設合計新增 **9,961,472** 個參數，BF16 權重 19 MiB、FP32 權重 38 MiB，不含 optimizer、梯度或索引。未開 `--ple` 不改模型。

適用 24 層 Dense／Loop 全量 CPT、SFT，支援單裝置、DDP、FSDP2 和序列 MP；目前不支援 MP pipeline、TPU、RL、QAT 或 GGUF 匯出。續訓和 SFT 階段承接同一份 checkpoint 裡的索引；不需要另外保存表檔。`lai eval --full-run` 會復原 PLE，並用不走快取的方式比較。圖中的組別以外的層、Loop 的權重及預設 MTP 設定不變。

## 詳細指南

- **環境：**[Linux GPU](docs/environment.zh-TW.md) · [Kaggle 實跑](docs/kaggle-manual.zh-TW.md) · [CUDA 核心與 wheel](docs/attention.zh-TW.md)
- **訓練：**[資料格式](docs/data-formats.zh-TW.md) · [CPT／SFT／RL／QAT](docs/training-stages.zh-TW.md) · [命令與參數](docs/cli-reference.zh-TW.md)
- **評估與部署：**[與原始模型比較](docs/stages/04-evaluation.zh-TW.md) · [Dense 量化匯出與 CPU 驗收](docs/training-stages.zh-TW.md#cpu)
- **效能：**[多卡與精度](docs/multi-gpu.zh-TW.md) · [優化器與學習率](docs/optimizers.zh-TW.md) · [MTP](docs/mtp.zh-TW.md)
- **長跑：**[私有備份、限時與續跑](docs/time-limits.zh-TW.md) · [Weights & Biases](docs/wandb.zh-TW.md)
- **專案：**[開發路線圖](ROADMAP.md)

**授權：**請使用有訓練許可的資料。第三方模型與工具各自適用原授權；本專案目前未附整體授權條款。
