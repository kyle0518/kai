# KAI

**用你自己的資料，把語言模型調成台灣繁體中文。**

[English](README.md) · **繁體中文** · [快速上手](#快速上手) · [CPT](#cpt) · [SFT](#sft) · [RL](#rl) · [常用參數](#常用參數) · [操作指南](#詳細指南) · [模型開關](#model-switches)

KAI 是開源的語言模型訓練工具，以 [Qwen3.5-2B 指令模型](https://huggingface.co/Qwen/Qwen3.5-2B)的文字主幹為起點。用文章做正文續訓（CPT），用審閱過的對話做微調（SFT），再和原始模型比較。規劃與訓練預設走原版 Dense 主幹；加上 `--loop` 才開 [Loop](#loop)，兩種都更新完整文字主幹的權重。這裡提供工具，不附 KAI 成品權重或語料。

![KAI 流程：備料、訓練與評估](docs/assets/kai-workflow.svg)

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

<a id="sft-studio"></a>
### 2A. 選用：用 SFT Studio 產生並審核對話

`sft-data` 可搭配 OpenAI、Mistral 或 Gemini，以 KAI 人設及選用的 SillyTavern V2／V3 角色卡產生多輪對話。密鑰與工作區預設放在 Git checkout 外：`~/.config/kai/sft-studio.env`（權限 `600`）及 `~/.local/share/kai/sft-studio`；同名環境變數優先於密鑰檔。

```bash
./kai sft-data init
# 編輯外部密鑰檔，並在 config.json 選擇帳號可用的模型。
./kai sft-data doctor
./kai sft-data estimate --budget-tokens 50000
./kai sft-data generate --budget-tokens 50000 --limit 2 --concurrency 2
./kai sft-data review
./kai sft-data export --output "$HOME/.local/share/kai/sft-studio/approved.jsonl"
./kai prepare sft --input "$HOME/.local/share/kai/sft-studio/approved.jsonl" \
  --reviewed --output data/sft-generated
```

用 `./kai sft-data import-card /path/to/card.png` 匯入 SillyTavern JSON 或 PNG 角色卡。`first_mes` 會保留為角色資料，提示詞覆蓋欄位不會匯入，且每段生成對話都必須經過人工審核。預算是保守的輸入＋輸出 **token** 上限，不是美元額度，也不能取代 provider 帳單。設定、角色卡、續跑與匯出細節見 [SFT Studio 完整指南](docs/sft-studio.zh-TW.md)。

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
| `--gated-residual` | 啟用每層的[殘差閘門](#gated-residual)，預設關閉。 |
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

## 工作流程

先完成上方環境安裝，並從 repo 根目錄執行。以下範例統一使用 `D="$PWD/work"`；請換成有足夠空間的持久路徑，只使用有訓練許可的資料，並保留來源、版本與審核紀錄。共用參數見上方「規劃並執行訓練」及[命令參考](docs/cli-reference.zh-TW.md)。`plan` 只支援全新 CPT／SFT；RL 直接從完成的 SFT run 接續。每個階段都依「資料準備 → 預檢 → 訓練 → 同題評估」執行；CPT 與 RL 是可選實驗，不是為了跑完流程就必須執行。

<a id="cpt"></a>
## CPT：正文續訓（Continued Pretraining）

**目的**：讓模型熟悉台灣繁體中文正文，不是對話微調；不一定要先做 CPT，才能執行 SFT。

**1. 準備並檢查資料。** 每個 UTF-8 TXT 放一本書或一篇文章，檔名唯一，至少有兩個獨立來源家族；已有 JSONL 可直接提供不重複的 `doc_id` 與 `text`。同一本書的章節要共用 `family_id`，避免訓練／驗證集洩漏。

```bash
D="$PWD/work"
mkdir -p "$D/data" "$D/runs"
./kai clean --input "/path/to/your/txt-folder" \
  --output "$D/data/books.jsonl" --manifest "$D/data/books-clean.json" --preview
./kai prepare cpt --input "$D/data/books.jsonl" \
  --output "$D/data/cpt" --preview
./kai prepare cpt --check --output "$D/data/cpt"
./kai train cpt --dry-run --data "$D/data/cpt" \
  --model Qwen/Qwen3.5-2B --no-hf-upload
```

`clean --preview` 及 `prepare --preview` 分別檢查清理結果與切分樣本；`--check` 只讀取既有產物。CPT 預設每段為 2,048 tokens，長文會切窗且不跨窗保留上下文。

**2. 規劃並訓練。** 優先採用 `plan` 印出的建議命令；下面是可直接修改的手動範例，輸出目錄必須是新的：

```bash
./kai plan cpt --data "$D/data/cpt"
./kai train cpt --model Qwen/Qwen3.5-2B \
  --data "$D/data/cpt" --output "$D/runs/cpt" --epochs 1
```

**3. 驗收與交接。** 確認 loss 有限、checkpoint 可重載，並保留 `run.json`、`summary.json`、`metrics.jsonl` 與 `checkpoint.pt`。要進入 SFT 時，對**實際完成的 CPT run 目錄**使用 `--init-full`，不要用 `--resume` 接不同階段；同時保留直接 SFT 對照，才能判斷 CPT 是否真的帶來增益。細節見 [CPT 階段說明](docs/training-stages.zh-TW.md#cpt)與[資料格式](docs/data-formats.zh-TW.md)。

<a id="sft"></a>
## SFT：示範對話微調（Supervised Fine-Tuning）

**目的**：用高品質示範教模型如何回答、追問及修正，而不只是背誦正文。

**1. 準備審核過的對話。** 每行是一段對話的 JSON 物件，包含 `family_id` 與 `messages`；可有開頭的 `system`，之後必須交替 `user`／`assistant` 並以 assistant 結尾。只有最後一則 assistant 回答計算 loss，超過 `--max-length` 的資料會被退回，不會悄悄截斷。

```json
{"family_id":"meeting","messages":[{"role":"user","content":"會議改到四點了，請幫我重述。"},{"role":"assistant","content":"會議改到下午四點。"}]}
```

**2. 切分、檢查與預檢。** `--reviewed` 代表你已完成人工審核，不是自動審核；同來源改寫題要共用 `family_id`，訓練與驗證集不得混用家族。

```bash
D="$PWD/work"
./kai prepare sft --input "$D/private/dialogues.jsonl" \
  --reviewed --output "$D/data/sft" --preview
./kai prepare sft --check --output "$D/data/sft"
./kai train sft --dry-run --data "$D/data/sft" \
  --model Qwen/Qwen3.5-2B --no-hf-upload
```

若資料來自 SFT Studio，先依 [SFT Studio 流程](#sft-studio)完成 `init → doctor → estimate → generate → review → export`，再把**核准匯出**的 `approved.jsonl` 傳給上面的 `prepare sft --input`；生成後仍須人工審核。角色卡與 API 密鑰的完整設定見 [SFT Studio 指南](docs/sft-studio.zh-TW.md)。

**3. 規劃並訓練。** 接 CPT 時使用 `--init-full`；若要建立直接 SFT 對照，省略它、改加 `--model Qwen/Qwen3.5-2B`，並換一個新的輸出目錄。

```bash
./kai plan sft --data "$D/data/sft"
./kai train sft --data "$D/data/sft" \
  --init-full "$D/runs/cpt" --output "$D/runs/sft" \
  --max-length 2048 --epochs 1
```

**4. 續跑與評估。** 同階段續跑要保持資料、底模、架構與超參數一致，傳上一輪的 `checkpoint.pt`；步數是絕對上限，跑完一輪後要提高 `--epochs`。切換階段才用 `--init-full`。

```bash
./kai train sft --data "$D/data/sft" --init-full "$D/runs/cpt" \
  --output "$D/runs/sft-resumed" \
  --resume "$D/runs/sft/checkpoint.pt" --max-length 2048 --epochs 2
./kai eval --device cuda --full-run "$D/runs/sft" \
  --output "$D/runs/eval-sft"
```

以相同題目、解碼設定比較原版、直接 SFT 與 CPT＋SFT，並進行人工盲評；不要只看訓練 loss。完整契約與驗收見 [SFT 階段說明](docs/training-stages.zh-TW.md#sft)及[對話資料與評估](docs/sft-data-eval.md)。

<a id="rl"></a>
## RL：可驗證答案的 RLOO／RLVR

**目的**：只對有客觀真值、可獨立重算的答案給獎勵；開放式角色扮演或價值判斷不適合直接套用這個 reward。

**1. 準備可驗證任務。** 每行包含 `prompt`、精確 `answer` 與 `family_id`；相關變體共用家族，評估題不得混入訓練。模型回答會在去除首尾空白後與 `answer` 完全比對計分，因此先測試判定器的正例、反例與格式邊界。

```json
{"family_id":"arithmetic","prompt":"只回覆 19 加 24 的阿拉伯數字結果。","answer":"43"}
```

**2. 切分、檢查與預檢。** RL 沒有 `plan` 子命令；`--init-full` 必須指向完成的全參數 Dense SFT run，dry-run 也會檢查這個父 run 與 tokenizer。

```bash
D="$PWD/work"
./kai prepare rl --input "$D/private/rl.jsonl" \
  --output "$D/data/rl" --preview
./kai prepare rl --check --output "$D/data/rl"
./kai train rl --dry-run --data "$D/data/rl" \
  --init-full "$D/runs/sft" --no-hf-upload
```

**3. 先小步驟試跑，再評估。** 下例最多更新 20 次，每題取 4 個樣本；正式實驗再依預算調整。全對或全錯的抽樣組不會更新，`no_signal` 不算完成訓練。

```bash
./kai train rl --data "$D/data/rl" \
  --init-full "$D/runs/sft" --output "$D/runs/rl" \
  --max-steps 20 --group-size 4
./kai eval --device cuda --full-run "$D/runs/rl" \
  --output "$D/runs/eval-rl"
```

分別以相同題目與解碼設定評估 SFT 和 RL，比較未見家族的正確率、格式與人工盲評，並保留同預算的 SFT 對照。reward 上升不代表真實品質上升；若可讀性、誠實度或一般對話退步，應退回 SFT。細節見 [RL 階段說明](docs/training-stages.zh-TW.md#rl)與[後訓練分支](docs/stages/03-post-training.md)。

三階段都應保留完整 run 與評估紀錄；正式交付前再依[跨階段評估與回歸](docs/stages/04-evaluation.zh-TW.md)檢查未見題、隱私、誠實度及一般能力，不要把私人資料、權重或憑證提交到 Git。

<a id="model-switches"></a>
## 四個新增的改進

KAI 在 Qwen3.5 文字主幹上加了四項改進。把想用的參數加到 `./kai plan` 或 `./kai train`，也可以一起使用。

| 改進 | 做什麼 | 開啟參數 |
| --- | --- | --- |
| <a id="ple"></a>[N-gram PLE](docs/architecture-lab.zh-TW.md#n-gram-ple-接線) | 用共用的 2／3-token 組合表，在輸入、思考核心起點與核心終點三個段落邊界補充詞組資訊。 | `--ple` |
| <a id="gated-residual"></a>[Gated Residual](docs/architecture-lab.zh-TW.md) | 在每層替 DeltaNet／Attention 和 MLP 各加一道閘門，調整各分支寫回主幹的幅度。 | `--gated-residual` |
| <a id="loop"></a>[Loop Transformer](docs/dual-loop.zh-TW.md) | 中間兩個核心各多跑一輪，共用原本權重，並以獨立閘門控制第二輪寫回。 | `--loop`；可加 `--loop-layers N` |
| [MTP](docs/mtp.zh-TW.md) | 除了下一個 token，訓練時也預測後面幾個 token；不會開啟推測解碼。 | `--mtp` |

Loop 預設使用 8 層中央核心，並依模型 config 自動調整位置（支援 24、32、64 層）。`--loop-layers N` 可按完整四層組調整全新訓練的寬度；執行仍為 A→A→B→B、兩個閘門，並使用 D+N 次執行／快取槽。全新 Dense PLE 跟著三個段落邊界配置。resume 與評估會還原確切的舊區間及 PLE 索引，不套用新預設。

**量測訓練成本。** 用同一個底模比較原版 Dense 與下列四項功能全開的設定。只想測某項功能，就只保留那項旗標。

```bash
# 訓練：四項全開，測一次完整權重更新的時間與有效 TPS
./kai bench-train --model Qwen/Qwen3.5-2B --device cuda \
  --loop --ple --gated-residual --mtp \
  --max-length 128 --gradient-accumulation 2 --warmup 1 --repeats 3
```

訓練用相同的合成批次，報告每步時間與有效監督 token/s 的百分比變化。

想看各項功能接在模型的哪裡，從[前向流程](kai_model/forward.py)或[程式碼地圖](docs/codebase.zh-TW.md)開始。

<a id="操作指南"></a>

## 詳細指南

- **環境：**[Linux GPU](docs/environment.zh-TW.md) · [CUDA 核心與 wheel](docs/attention.zh-TW.md)
- **訓練：**[資料格式](docs/data-formats.zh-TW.md) · [CPT／SFT／RL／QAT](docs/training-stages.zh-TW.md) · [命令與參數](docs/cli-reference.zh-TW.md)
- **評估：**[與原始模型比較](docs/stages/04-evaluation.zh-TW.md)
- **效能：**[多卡與精度](docs/multi-gpu.zh-TW.md) · [優化器與學習率](docs/optimizers.zh-TW.md) · [MTP](docs/mtp.zh-TW.md)
- **長跑：**[私有備份、限時與續跑](docs/time-limits.zh-TW.md) · [Weights & Biases](docs/wandb.zh-TW.md)
- **專案：**[開發路線圖](ROADMAP.md)

**授權：**請使用有訓練許可的資料。第三方模型與工具各自適用原授權；本專案目前未附整體授權條款。
