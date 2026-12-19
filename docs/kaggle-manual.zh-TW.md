# Kai · Kaggle 工作流程（選用）

[English](../README.md) · [一般 GPU 容器主線](../README.zh-TW.md)

Kai 是一套可重現的研究訓練流程，目標是改善小型語言模型的台灣繁體中文對話能力，並讓成品能在 CPU 上執行。涵蓋資料清洗與切分、Kaggle 訓練、逐階段評估，以及 GGUF 匯出。這個倉庫提供程式與操作指南，不是預訓練權重或可直接部署的聊天服務。

- **先看結果與限制**：下方「已驗證」區分離線通路與尚未完成的完整 2B 實測。
- **先跑通流程**：從 [雙 T4 單步檢查](#start) 開始；若只想看成品部署，跳到 [CPU 推論](#cpu)。
- **做研究比較**：以 dense 為基準，選配 [Loop Transformer](#loop)，固定資料切分並比較品質、耗時和記憶體。

**預設全量訓練 [Qwen3.5-2B 指令版](https://huggingface.co/Qwen/Qwen3.5-2B/tree/15852e8c16360a2fea060d615a32b45270f8a8fc) 的文字模型。** 1,881,825,088 個參數全部更新，包括共用的詞嵌入／輸出頭、18 層 Gated DeltaNet、6 層完整注意力、MLP 與正規化。不是 LoRA，也不訓練視覺分支或 MTP。

**本頁主線：** [Kaggle 雙 T4 單步](#start) → [繁中 CPT](#cpt) → [SFT](#sft) → [RL](#rl) → [QAT](#qat) → [CPU GGUF](#cpu)

[Loop Transformer](#loop) 在第一段加 `--architecture loop`，後面自動繼承。共享第 8–11 層、跑兩輪，**24 層權重做 28 次層運算**；匯出時展開成 28 層，讓 llama.cpp 可用獨立快取。要做 dense 對照，首段不加架構參數即可。

| 要改善什麼 | 準備什麼 | 通過才往下走 |
|---|---|---|
| [01 繁中語感](#cpt) | 文章、段落 | 同一份 SFT 後，優於直接 SFT |
| [02 對話](#sft) | 多輪問答 | 自然、聽懂更正，沒有增加臆測 |
| [03 答題正確率](#rl) | 可精確驗證的問答 | 新題答對率提升，不只訓練分數上升 |
| [04 低位元品質](#qat) | 代表實際用法的對話 | 同格式下勝過直接量化 |
| [05 CPU 推論](#cpu) | 選定的完整訓練目錄，不用新資料 | GGUF 實測品質、速度和記憶體合格 |

> **已驗證**：小型混合注意力 Qwen3.5 在 CPU 離線重播四段全量 Loop Notebook，含真實取樣與更新；另驗證續跑、展開前後 logits、快取解碼、Q4_0 GGUF 載入、生成與測速。**尚未實跑 Kaggle 雙 T4 或完整 2B 權重**，不代表品質、顯存或吞吐已達標。

<a id="快速通路一個-gpu-更新步"></a>
<a id="start"></a>
## 先跑一個全量 Loop 更新步

用 Kaggle 的 [`NvidiaTeslaT4`（兩張 T4）](https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels.md)，用 `--split-model` 明確選擇單程序分層：

- 第 0 卡：詞嵌入、輸出頭、前 5 層
- 第 1 卡：其餘 19 層
- 權重與梯度 FP32，搭配 Adafactor、混合精度、activation checkpointing
- 估算 optimizer 更新時各需 **7.83／8.14 GiB**，不含啟動值、暫存與 CUDA 本身（[估算依據](./training-decisions.md#memory)）

估算不是實測：內建 seed 只有短句，`collate` 依批次內最長句補齊，所以跑 seed 量不到真實長度。分兩次跑，第一次確認通路，第二次才量真實情況。

環境兩種，都從 repo 根目錄開始：

- Codespaces：[開發容器](../.devcontainer/devcontainer.json) 會裝輕量 CLI 並跑離線測試，終端機先 `source .venv/bin/activate`
- 本機：Python 3.12 環境

先登入 [Kaggle CLI](https://github.com/Kaggle/kaggle-cli/blob/main/docs/README.md)。帳號不用寫進指令：下方可從 `~/.kaggle/credentials.json` 取使用者名稱，存到 `~/.kai.env`，每個區塊開頭 `source` 它。若該檔沒有 `username`，自行在 `~/.kai.env` 寫入 `U=你的Kaggle帳號`，不要寫 API token。Kaggle 帳號不一定等於 GitHub 帳號。`prepare_stage` 的輸出目錄必須是新的；`build` 與 `stage-data` 可以重跑同一個目錄覆蓋。

```bash
python3 -m pip install -r training/requirements-cli.txt  # Codespaces 已安裝可略過
kaggle auth login  # 已登入可略過
# 只做一次：把 Kaggle 帳號從憑證抓出來存到 ~/.kai.env，後面的區塊都靠它
echo "U=$(python3 -c 'import json,os;print(json.load(open(os.path.expanduser("~/.kaggle/credentials.json")))["username"])')" > ~/.kai.env
```

**A. 通路檢查：種子資料、1 步。** 確認雙卡分層、全量參數與 Loop 展開。

```bash
source ~/.kai.env   # U：你的 Kaggle 帳號
python3 -m training.kaggle_cli build --kernel "$U/kai-sft-check" --split-model \
  --method full --architecture loop --loop-init damped --output runs/smoke
kaggle kernels push -p runs/smoke --accelerator NvidiaTeslaT4
kaggle kernels status "$U/kai-sft-check"
kaggle kernels output "$U/kai-sft-check" -p runs/download
cat runs/download/kai-sft-check/train/summary.json
cat runs/download/kai-sft-check/train/run.json
```

- `build` 只在本機打包，**`push` 才上傳並啟動**；只想存草稿加 `--no-run`
- 通過條件：`step=1`、監督 token 大於 0、loss 有限
- `run.json` 要有 `method=full`、`trainable_parameters=total_parameters`、`physical_layers=24`、`logical_layers=28`、兩個 `partitions`
- 內建 64 筆示範只驗通路，不代表可交付的模型

**B. 真實情況：你自己的資料、2 步、真實長度。** 這一步用你的真實序列長度與梯度累積量測記憶體，並檢查第二次 checkpoint 能否替換第一次。需要先上傳自己的資料集，做法見 [02 SFT：清洗與上傳對話資料](#sft)。以 batch 1、梯度累積 16 跑滿兩步，先備妥至少 32 筆訓練對話及獨立驗證集。

```bash
source ~/.kai.env   # U：你的 Kaggle 帳號
python3 -m training.kaggle_cli build --kernel "$U/kai-sft-real" --mode train --stage sft --split-model \
  --model Qwen/Qwen3.5-2B \
  --method full --architecture loop --loop-init damped \
  --from-dataset "$U/kai-sft-dialogues" --max-length 1024 --gradient-accumulation 16 \
  --max-steps 2 --save-every 1 --output runs/real
kaggle kernels push -p runs/real --accelerator NvidiaTeslaT4 -t 3600
kaggle kernels output "$U/kai-sft-real" -p runs/download
ls -lh runs/download/kai-sft-real/train/checkpoint.pt
```

`metrics.jsonl` 每行有 `peak_allocated_per_gpu` 與 `supervised_tokens_per_second`，用這四個數字決定後續排程：

1. 檢查兩張卡的實際峰值是否都留有餘裕；逼近上限就先降 `--max-length` 或 microbatch 大小。
2. `checkpoint.pt` 約 7 GiB 且下載成功，代表 `/kaggle/working` 容得下原子替換需要的兩份。
3. `supervised_tokens_per_second` 是更新期間的吞吐量。估算正式時程時，另計模型載入、驗證、存檔及下載時間。
4. 下載回來的 checkpoint 能當 `--resume` 的輸入，中斷後才接得回去。

每段的 `train/checkpoint.pt` 含全量 FP32 參數、optimizer 和續跑狀態，約 **7 GiB**。原子替換時暫時需要兩份空間。保留同層 `run.json`、`summary.json`，只讀自己信任的產物。GPU 不夠會報錯，不會偷偷切換 LoRA。

**改用 Kaggle TPU？** 先跑不下載 2B 的微型 probe，通過後才跑正式模型。CPT／SFT／RL／QAT 可做全量 dense 或 Loop；目前只用一顆 TPU，主機保存 FP32 權重，**不是八晶片並行**。以下 build 不耗配額，實際 push 與驗收見 [TPU 兩步教學](./kaggle-cli.md#tpu)。

```bash
source ~/.kai.env
python3 -m training.kaggle_cli build --kernel "$U/kai-tpu-probe" --device tpu \
  --mode probe --architecture loop --output runs/tpu-probe
```

<details>
<summary><strong>改跑本機、續跑與評估</strong></summary>

資料怎麼清洗與上傳，見 [01 CPT](#cpt)；各階段的掛載與續跑細節見 [Kaggle 手冊](./kaggle-cli.md)。

**本機訓練／評估**：

- 先裝對應裝置的 PyTorch，再 `python3 -m pip install -r training/requirements-sft.txt`
- 看題數：`python3 -m evaluation.sft --dry-run --profile quick`
- 留原版結果：`python3 -m evaluation.sft --device cuda --profile quick --output runs/base`

- **跨階段**：`--from-kernel` 掛載前一個 Notebook 輸出，檢查底模、模板、權重與訓練紀錄，重設 optimizer
- **同階段中斷**：`--kernel-source "$U/舊作業" --resume /kaggle/input/.../train/checkpoint.pt`，資料、起始權重、架構、設定都要相同；`--max-steps` 是累計上限
- **掛載路徑不符預設**：`--dataset-source` 配 `--data`、`--kernel-source` 配 `--init-full`
- 細節見 [Kaggle 手冊](./kaggle-cli.md)

</details>

<a id="cpt"></a>
## 01 · CPT：讓模型熟悉台灣繁中正文

**目的**：補足詞彙、語域與行文。這裡對同一個指令版做領域續訓，不偷偷換成 Base。若直接 SFT 已更好，就跳過本段。

```json
{"doc_id":"river-01","family_id":"river","text":"午後雨勢逐漸變大，河岸步道暫時封閉，請遊客改走堤頂道路。"}
{"doc_id":"river-02","family_id":"river","text":"雨停後溪水退去，步道留下一層薄泥，清潔隊隔日清晨進場沖洗。"}
```

範例只示範欄位，長度不代表需求：**一行應該是一整篇文章或一整章**。以訓練窗長 512 為例，優先保留足以填滿至少一個視窗的自然段落群；1000 tokens 左右的文章可涵蓋約兩個視窗。漢字數／1.5 只是打包時的估算，實際長度以底模 tokenizer 為準。大量只有幾十字的行較難保留長上下文，也容易讓同批序列的填充增加。

一個檔案就是完整一篇時，`doc_id` 與 `family_id` 用同一個名字即可（`clean_text` 就是這樣做）。只有把同一個來源拆成多個 `doc_id`（例如一本書分章、一個網站分頁）時，才需要共用一個 `family_id`，讓切分時整批歸同一邊。

<details>
<summary>清洗、送訓、驗收</summary>

**一行一篇，三個欄位。**

| 欄位 | 必填 | 說明 |
|---|---|---|
| `text` | 是 | 正文，去掉樣板後的自然段落 |
| `doc_id` | 是 | 這篇的 ID；用檔名即可 |
| `family_id` | 否 | 同來源共用一個值，避免切分時被拆到兩邊 |

會被丟掉的整行：漢字少於 12 個、出現簡體字、含控制符或個資樣式、與另一行完全重複。通過的行重新分詞，不沿用舊版 `.u32`；每行獨立，文末加 `<|endoftext|>`，切窗時重疊一個 token，每個標籤只計算一次 loss。

**手上的 TXT 先過 `clean_text`。**

它移除頁碼、章節標記、目錄、封面、版權與出版資訊、網址、跨頁重複段落、簡體段；保留 `「對。」` 這種短對話。每個 `.txt` 成為一篇文件，也是一個 `family_id`。

規則是 [training/rules/non_prose.txt](../training/rules/non_prose.txt)，一行一條，`#` 開頭是註解：

```
封面                      整行等於「封面」才丟
search: ISBN              整行任何位置出現就丟
short: search: 下一頁      同上，但只判 80 字以內的短行
```

要加規則就改這個檔案。版權頁那幾條用 `^` 限定行首，正文提到「作者」「定價」不會被整段誤殺。

換一份規則：`--rules 你的.txt`，可重複；給了就只讀指定的檔案，不併入 `non_prose.txt`。規則檔的 SHA-256 會寫進 manifest。

```bash
IN=data/zh-tw/raw
OUT=data/zh-tw/prepared/zh-hant.jsonl     # 這批資料的名字，自己取
MANIFEST=data/zh-tw/prepared/zh-hant.manifest.json

# 逐段清洗，寫成 JSONL；manifest 記下規則檔雜湊與丟棄原因
python3 -m training.clean_text --input "$IN" --output "$OUT" --manifest "$MANIFEST"

# 驗證：照 manifest 記下的規則重讀輸出，確認沒有殘留樣板
python3 -m training.clean_text --output "$OUT" --manifest "$MANIFEST" --check
```

`--check` 帶上建檔那份 manifest，就照當時的規則重判，不必重打 `--rules`；規則檔在那之後被改過會直接報錯，不會拿新規則去判舊輸出。沒有 manifest 時才自己帶 `--rules`。兩個子目錄不要放同名的 `.txt`，否則直接報錯。

`files` 與 `documents` 必須相等；不相等代表有檔案被整篇丟掉，`dropped` 會列出原因。`--output` 不接受已存在的檔名，換一批資料就換一個新檔名。這一步不記錄授權。

**切分、打包、上傳：前兩步在本機，上傳才連網。三個區塊在同一條 shell 依序執行，變數會沿用。**

```bash
source ~/.kai.env                          # U：你的 Kaggle 帳號
OUT=data/zh-tw/prepared/zh-hant.jsonl      # 清洗的輸出
# 記錄真實來源、版本和許可；只有確認授權允許訓練與雲端上傳，才執行後面的步驟
RIGHTS='示例：自製繁中語料；已確認允許模型訓練與上傳至私有 Kaggle 資料集'
# Kaggle 的授權欄位：非公開授權填 other；資料本身是公眾授權才填 CC0-1.0、CC-BY-4.0、MIT 等
LICENSE=other
```

**1. 切分。** 驗證、去重、整本書綁成一個 family，抽完驗證集寫成三個檔。

```bash
python3 -m training.prepare_stage cpt \
  --input "$OUT" --license "$RIGHTS" --output data/cpt
```

**2. 打包。** 在副本上再驗一次 manifest，寫好 `dataset-metadata.json`，不上傳。

```bash
python3 -m training.kaggle_cli stage-data --stage cpt --prepared data/cpt \
  --dataset "$U/kai-cpt-corpus" --license "$LICENSE" \
  --license-description "$RIGHTS" --output runs/upload-cpt
```

**3. 上傳。** 建立私有資料集（`-t` 保留 tabular，不要加 `-u`，那是公開），再等到 `ready`。

```bash
kaggle datasets create -p runs/upload-cpt -t
kaggle datasets status "$U/kai-cpt-corpus"
```

新增資料後，可用 `python3 -m training.prepare_stage cpt --check --output data/cpt-v2 --keep-validation data/cpt` 確認新版完整保留舊驗證資料。

- `--license` 必填；`--output` 不能是已存在的目錄。被硬殺（`kill -9`、斷電）會在輸出目錄旁留下 `.kai-split-*` 暫存目錄，直接刪掉即可。
- 訓練與驗證要能按來源分開，輸入至少要有兩個獨立 family。
- 之後加資料時，帶 `--keep-validation data/cpt` 並指定新的 `--output`。程式會核對舊切分，再把每筆舊驗證資料所在的新 family 整組留在驗證；只要有任何舊驗證資料缺失或被清洗排除，就中止，不會默默把舊題移進訓練。新 family 可能新增內容；需要直接比較兩次 loss 時，另外固定同一份驗證檔。
- `--validation-tokens`（預設 10 萬）是**估算**預算，按切分後的完整 family 累計；太大的新 family 會跳過。舊驗證 family 不受預算縮減影響；若沒有任何 family 塞得下，至少仍保留一組。訓練實際限制是 `--validation-windows`，所以被分到驗證不保證每個視窗都會計分。要按 family 比例抽才用 `--validation-fraction`。

`stage-data` 可以重跑同一個 `runs/upload-*`，它只會覆蓋自己寫的那四個檔；裡面若有別的檔案就直接拒絕。所以換資料的流程是重跑 `stage-data`，再開新版本（舊版永久保留）：

```bash
# 重跑 stage-data 會覆蓋同一個資料夾，接著用同一個資料夾開新版本
kaggle datasets version -p runs/upload-cpt -m "說明這次改了什麼"
```

**Kaggle 名稱的規則**：資料集用 `<專案>-<階段>-<內容>`（`kai-cpt-corpus`、`kai-sft-dialogues`、`kai-rl-tasks`），Notebook 只用階段名（`kai-cpt`、`kai-sft`、`kai-rl`、`kai-qat`）。名稱建立後不能改，要換只能建新的資料集。

授權名稱不被接受時，錯誤訊息會列出可用值。人工複查不可省：正規表示式與保留題過濾擋不掉語意改寫、翻譯腔或個人資料。

**資料集就緒後送訓。** 改參數就重跑同一條 `build`，它會覆蓋 `runs/job-cpt`（裡面有別的檔案會拒絕），push 之後就是新版本。

```bash
source ~/.kai.env   # U：你的 Kaggle 帳號
# 產生 notebook 與 kernel-metadata.json；--from-dataset 讓它掛載上面的資料集
python3 -m training.kaggle_cli build --stage cpt --mode train --kernel "$U/kai-cpt" --split-model \
  --model Qwen/Qwen3.5-2B \
  --from-dataset "$U/kai-cpt-corpus" --architecture loop --loop-init damped \
  --max-steps 100 --output runs/job-cpt
# 推到 Kaggle 執行；權重與資料都在雲端，本機只留設定
kaggle kernels push -p runs/job-cpt --accelerator NvidiaTeslaT4
```

- 想知道 Notebook 實際跑什麼：`python3 -m training.kaggle_cli unpack --job runs/job-cpt --output /tmp/job-cpt-code`，解出該作業實際嵌入的程式，可逐檔比對
- 本機跑：`python3 -m training.cpt --model Qwen/Qwen3.5-2B --architecture loop --train data/cpt/train.jsonl --validation data/cpt/validation.jsonl --output runs/cpt`
- Adafactor，相對步長上限 `3e-4`，預設驗證最多 128 個視窗。範例 100 步不是完整跑完語料；實際訓練量看 `summary.json` 的 `supervised_tokens_this_run`。
- 先看同一批正文的驗證 loss，再比「CPT＋SFT」與「相同預算的直接 SFT」
- 只改善正文 loss 不算對話進步

</details>


<a id="sft"></a>
## 02 · SFT：用示範教模型怎麼回答

**目的**：學會自然繁中、延續多輪情境及處理更正。每行可含先前的完整對話，**只有最後一則助理回答與結尾符號計入 loss**。

```json
{"family_id":"meeting-01","messages":[{"role":"user","content":"明天三點開會。"},{"role":"assistant","content":"好，明天下午三點。"},{"role":"user","content":"改到四點，幫我重述。"},{"role":"assistant","content":"會議改到明天下午四點。"}]}
```

<details>
<summary>清洗、送訓、驗收</summary>

**一行一段對話。**

| 欄位 | 必填 | 說明 |
|---|---|---|
| `messages` | 是 | 使用 `role`、`content` 記錄逐輪對話，最後一輪是要學的助理答案 |
| `family_id` | 否 | 同題改寫、同一情境的變體用同一個值，避免切到訓練與驗證兩邊 |

清洗會擋掉個資樣式、控制符、重複資料與保留題，但不取代人工審閱。未加 `--reviewed` 只會產生候選池。裝好訓練相依套件後，可加 `--max-length 512` 用 tokenizer 預篩；訓練預設不會靜默截斷過長答案。

**切分、打包、上傳。** 三段指令在同一條 shell 執行。設定這批對話的實際來源與授權，不沿用 CPT 語料的授權標註。

```bash
source ~/.kai.env
OUT=private/dialogues.jsonl
RIGHTS='填入對話的實際來源、版本與使用許可'
LICENSE=other

# 1. 切分：人工確認後才加 --reviewed
python3 -m training.prepare_sft --input "$OUT" \
  --license "$RIGHTS" --reviewed --output data/sft

# 2. 打包：本機驗證已審閱的切分
python3 -m training.kaggle_cli stage-data --stage sft --prepared data/sft \
  --dataset "$U/kai-sft-dialogues" --license "$LICENSE" \
  --license-description "$RIGHTS" --output runs/upload-sft

# 3. 上傳：私有資料集，狀態成為 ready 後才送訓
kaggle datasets create -p runs/upload-sft -t
kaggle datasets status "$U/kai-sft-dialogues"
```

**資料集就緒後送訓。** 接 CPT 時會繼承其架構；直接做 Loop SFT 則把 `--from-kernel "$U/kai-cpt"` 換成 `--architecture loop`；dense 對照不指定 Loop。不同實驗用不同 Notebook 名稱與輸出目錄。

```bash
python3 -m training.kaggle_cli build --stage sft --mode train --kernel "$U/kai-sft" --split-model \
  --from-dataset "$U/kai-sft-dialogues" --from-kernel "$U/kai-cpt" \
  --max-steps 100 --evaluate --output runs/job-sft
kaggle kernels push -p runs/job-sft --accelerator NvidiaTeslaT4
```

**怎麼驗收。** 在同一組未見題比較自然繁中、跨輪更正、台灣用語與資訊不足時是否亂猜。`--evaluate` 跑固定診斷，不含額外 Kai Chat quick 題；詳見[資料與評測規格](./sft-data-eval.md)。本機入口是 `python3 -m training.train --train data/sft/train.jsonl --validation data/sft/validation.jsonl --init-full runs/cpt --output runs/sft`。Adafactor 相對步長上限 `2e-4`，先用 batch 1。

</details>


<a id="rl"></a>
## 03 · RL：只獎勵可以驗證的答案

**目的**：改善短答案、算術與格式遵循。開放式聊天留給 SFT 和人評，不用「有回覆就得分」當獎勵。

```json
{"family_id":"sum-01","prompt":"只回覆 19 加 24 的阿拉伯數字結果。","answer":"43"}
```

<details>
<summary>清洗、送訓、驗收</summary>

**一行一題，有唯一正解。**

| 欄位 | 必填 | 說明 |
|---|---|---|
| `prompt` | 是 | 可讀懂且可自動評分的指令 |
| `answer` | 是 | 唯一正解，數字也要用字串 |
| `family_id` | 否 | 題型相同、只換數字或措辭的變體放同一組 |

相同提示若有不同答案會報錯。每題預設串行取樣 4 次，正常結束且去頭尾空白後完全相等才給 1 分。RLOO 用其他樣本的平均得分當基線，只對新生成 tokens 做策略更新，不額外載入 critic。全對或全錯都跳過；整輪沒有得分差就記為 `no_signal`。

**切分、打包、上傳。** 在同一條 shell 執行，記錄這份題庫的實際來源與授權。

```bash
source ~/.kai.env
OUT=private/tasks.jsonl
RIGHTS='填入題庫的實際來源、版本與使用許可'
LICENSE=other

# 1. 切分：驗證格式、去重，按題組留驗證集
python3 -m training.prepare_stage rl --input "$OUT" \
  --license "$RIGHTS" --output data/rl

# 2. 打包：上傳前在本機驗證
python3 -m training.kaggle_cli stage-data --stage rl --prepared data/rl \
  --dataset "$U/kai-rl-tasks" --license "$LICENSE" \
  --license-description "$RIGHTS" --output runs/upload-rl

# 3. 上傳：私有資料集
kaggle datasets create -p runs/upload-rl -t
kaggle datasets status "$U/kai-rl-tasks"
```

**資料集就緒後送訓。** 接上驗收通過的 SFT 權重。

```bash
python3 -m training.kaggle_cli build --stage rl --mode train --kernel "$U/kai-rl" --split-model \
  --from-dataset "$U/kai-rl-tasks" --from-kernel "$U/kai-sft" \
  --group-size 4 --max-new-tokens 32 --max-steps 20 --output runs/job-rl
kaggle kernels push -p runs/job-rl --accelerator NvidiaTeslaT4
```

**怎麼驗收。** 先看 `metrics.jsonl` 的 `exact`、`ended`、`skipped`。全錯時檢查難度、答案格式與生成長度；全對時換具挑戰的題。最後用**未見題的貪婪解碼**比較與 SFT 的正確率，不靠訓練獎勵上升交卷。沒有改善就保留 SFT。本機入口是 `python3 -m training.rl --data data/rl --init-full runs/sft --output runs/rl`；Adafactor 相對步長上限 `2e-5`，一次只看一題。

</details>


<a id="qat"></a>
## 04 · QAT：補回 4-bit 量化造成的損失

**目的**：先把 SFT 或 RL 成品送到 05 做直接量化（PTQ）。只有觀察到品質損失，才花 GPU 時間做量化感知訓練（QAT）。**QAT 輸出仍是全量浮點權重，不是 GGUF。**

```json
{"family_id":"station-no-03","messages":[{"role":"user","content":"集合在南門三號出口。更正：南門五號，不是三號。請只回覆出口編號。"},{"role":"assistant","content":"5"}]}
```

<details>
<summary>選資料、送訓、驗收</summary>

**一行一段對話。**

| 欄位 | 必填 | 說明 |
|---|---|---|
| `messages` | 是 | 沿用 02 的資料格式，涵蓋常見的多輪、數字、專名與短答 |
| `family_id` | 否 | 同一情境的變體放一起，不把 05 驗收題拿來訓練 |

**1. 準備資料與父權重。** 最短路徑直接用 02 的私有 SFT 資料集。若需要更貼近使用情境的新資料，按 02 的清洗、切分、打包、上傳流程，另建 `kai-qat-dialogues`，並替換下方 `--from-dataset`。先用父權重做一份 PTQ 對照。以下選用 RL；跳過 RL 就改接 `"$U/kai-sft"`。

**2. 送訓。** 產生 Notebook 後再推上 Kaggle 執行。

```bash
source ~/.kai.env
python3 -m training.kaggle_cli build --stage qat --mode train --kernel "$U/kai-qat" --split-model \
  --from-dataset "$U/kai-sft-dialogues" --from-kernel "$U/kai-rl" \
  --max-steps 20 --learning-rate 5e-5 --output runs/job-qat
kaggle kernels push -p runs/job-qat --accelerator NvidiaTeslaT4
```

全量模式在前向讓符合條件的 decoder 線性層每 32 個權重一組模擬 Q4_0，再用 STE 近似傳回梯度。詞嵌入、輸出頭及尺寸不對齊的矩陣仍參與訓練，但不模擬 Q4_0。本機入口是 `python3 -m training.train --stage qat --train data/sft/train.jsonl --validation data/sft/validation.jsonl --init-full runs/rl --output runs/qat`。

**3. 驗收。** 把 QAT 與其父權重用 05 的**同一份量化配方**各匯出；固定 CPU、執行緒、上下文和提示，比實際 GGUF 的答對率、繁中品質、延遲與記憶體。不能用訓練 loss 代替這組對照。

</details>

<a id="cpu"></a>
## 05 · 匯出並在 CPU 上對話

**目的**：讀回通過驗收的全量 checkpoint，必要時展開 Loop，得到可單獨執行的 `kai-q4_0.gguf`。預設保留較高精度的 Q8_0 詞嵌入／輸出頭。

<details>
<summary>下載、匯出、驗收</summary>

Linux CPU 開發機需 Git、CMake、C++ 工具鏈與足夠的模型快取、權重展開及轉換暫存空間。所有操作在 repo 根目錄執行。範例選 `kai-qat`；要測直接量化，改為 `kai-sft` 或 `kai-rl`。本階段不用準備新的訓練資料。

| 輸入／輸出 | 必要內容 | 用途 |
|---|---|---|
| `train/` | `checkpoint.pt`、`run.json`、`summary.json` | 還原權重與架構、核對訓練來源 |
| `kai-q4_0.gguf` | 量化成品 | 實際在 CPU 測試與對話 |
| `export.json` | SHA-256、探針回覆、工具版本 | 驗證測到的就是準備交付的檔案 |

**1. 抓回輸出。** 保留下載的整個 `train/`，不只權重檔。

```bash
source ~/.kai.env   # U：你的 Kaggle 帳號
JOB=kai-qat                                        # 要匯出的 Notebook
kaggle kernels output "$U/$JOB" -p "runs/download-$JOB"
RUN="runs/download-$JOB/$JOB/train"                # 權重與 summary 在這裡
```

**2. 安裝 CPU 環境並編譯 llama.cpp。** 編譯只要做一次，之後重用 `runs/llama.cpp`。

```bash
python3 -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.9.0
python3 -m pip install -r training/requirements-sft.txt sentencepiece protobuf requests
bash inference/build-cpu runs/llama.cpp
```

**3. 匯出 GGUF。** 展開 Loop 層、轉檔、測速，並輸出 Q8_0 對照。

```bash
python3 -m training.export_cpu --full-run "$RUN" --llama-dir runs/llama.cpp \
  --threads 4 --bench --compare-q8 --output "runs/cpu-$JOB"
```

**4. 讀回對話。** 匯出器會先用 CPU 對話提示做一次相容性檢查；若只得到空白，不會發布這次匯出。正常出字也不等於品質達標，還要親自讀回成品。

```bash
runs/llama.cpp/build/bin/llama-cli -m "runs/cpu-$JOB/kai-q4_0.gguf" \
  -ngl 0 -t 4 --offline --no-mmproj --reasoning off -c 2048
```

- 第一次建置後重用 `runs/llama.cpp`
- 匯出器會先比較權重展開前後的 logits；`--keep-hf` 保留標準 HF 版
- 核對 `export.json` 的 SHA-256、`visible_response`、實際回答，以及 `bench-*.json` 的提示處理與生成速度；空白回答不算通過
- `--compare-q8` 產生同一候選的 Q8_0 對照；切換候選要重跑匯出並用新的資料夾

**5. 用相同 CPU 實測兩個檔案。**（Linux，僅監聽本機）。下例每種格式測 3 次固定長度，再跑 14 個代號更正／拒猜案例。`--memory` 是對話記憶題；程序峰值 RAM 另記在 `peak_kib`。

```bash
# 逐題比對兩個檔案：固定長度測速、對話記憶題與 14 個更正題，結果寫成 jsonl
python3 -m evaluation.cpu_formats --bin runs/llama.cpp/build/bin --threads 4 \
  --fixed 128 32 3 --memory \
  "Q4=runs/cpu-$JOB/kai-q4_0.gguf" "Q8=runs/cpu-$JOB/kai-q8_0.gguf" \
  > "runs/cpu-$JOB/comparison.jsonl"
```

檢查 `empty`、`exact`、`first`（首個可見文字秒數）及 `timing.predicted_per_second`。多輪實測可帶 `--history` 和 `--questions`（格式見 `--help`），用 `visible_han_per_s` 比從送出請求到收到完整答案的每秒可見漢字；長輸入的預填速度可另加 `--fixed 1024 32 3 --fixed 8064 32 3`。空回答算錯，不能從分母中刪除。固定長度測試只用於效能，不列入答對率。

**6. 用同一套題目評最終 GGUF。** 可以直接指定匯出的檔案，不用替換官方底模。Q8_0 或 PTQ 對照同樣跑一遍，改用不同輸出目錄。

```bash
python3 -m evaluation.runner --gguf "runs/cpu-$JOB/kai-q4_0.gguf" \
  --llama-bin runs/llama.cpp/build/bin/llama-server --threads 4 \
  --suite focus --profile quick --mode generate --output "runs/eval-$JOB-q4"
```

- `config.json` 記錄成品 SHA-256、聊天模板雜湊與執行緒數，可以確認每份分數對到正確檔案。
- 同一 CPU、執行緒、上下文下比較 PTQ、QAT、Q8_0 的逐題回答、記憶體與延遲
- 全量浮點版先跑 `python3 -m evaluation.sft --device cpu --profile quick --full-run "$RUN" --output "runs/review-$JOB"`
- 人工標記後再 `python3 -m evaluation.sft --report-only --output "runs/review-$JOB"`
- 這個分數不是 GGUF 分數；在 CPU 成品上重驗繁中用語、事實與多輪更正。額外記錄長提示的首字延遲與每秒可見中文字，避免出現 tokens/s 看似很快、實際還要等很久的情況。
- [雙核 ARM 的原版 2B Q4_K_M 基準](./baseline.md)是單機實測參考（8.53 tokens/s、熱首字 4.46 秒、峰值 2.85 GiB），**不是 Kai 2B 或 Loop 的成績**。

</details>

<a id="05-架構變更研究選配"></a>
<a id="loop"></a>
## Loop Transformer：全量訓練時共享，部署時展開

**目的**：測試多一輪中段運算能否改善多條件推理與跨輪更正。不要把增加計算量本身當成進步。

| 第一段旗標（CPT 或直接 SFT） | 訓練時 | 匯出時 |
|---|---|---|
| `--architecture dense` | 24 層，無額外運算 | 24 層 |
| `--architecture loop --loop-init repeat` | 直接重跑中段 | 28 層 |
| `--architecture loop --loop-init damped` | 兩個殘差分支先各縮至 1/2，再全量更新 | 28 層 |

預設迴圈是 `0–7 → 8–11 → 8–11 → 12–23`。`damped` 在**第一次載入**時把所選層的注意力輸出（含 DeltaNet）和 MLP 輸出投影除以輪數；之後讓模型繼續學，不會每步、續跑或換階段再除。不是凍結主幹。可用 `--architecture-layers 8,9,10,11 --loop-repeats 2` 明確指定區間與總輪數。

<details>
<summary>準備資料、送訓、驗收</summary>

**輸入沿用 02。** 用同一份對話資料，分別執行兩個私人作業，不另切驗證集。`build` 不會提交，確認參數與配額後才分別 `push`。

```bash
source ~/.kai.env   # U：你的 Kaggle 帳號
for arch in dense loop; do
  python3 -m training.kaggle_cli build --stage sft --mode train --kernel "$U/kai-sft-$arch" --split-model \
    --model Qwen/Qwen3.5-2B \
    --from-dataset "$U/kai-sft-dialogues" --method full --architecture "$arch" \
    --max-steps 100 --evaluate --output "runs/job-$arch"
done
kaggle kernels push -p runs/job-loop --accelerator NvidiaTeslaT4
kaggle kernels push -p runs/job-dense --accelerator NvidiaTeslaT4
```

**怎麼驗收。** 每條線後續都用自己的 `--from-kernel`，不能跨架構續跑。Loop 在訓練及共享權重評測時不開快取；匯出器會複製重跑的層，分配獨立的 KV／DeltaNet 快取索引。預設 2B 會增加 **228,877,280** 個匯出參數，換取標準 CPU runtime 相容性。先比等資料、等更新量，再比等 GPU 時間、CPU 延遲和記憶體。完整比較見[架構實驗](./architecture-lab.md)。

</details>

> **舊版對照**：`--method rslora` 或 `--method lora` 才走 adapter；Top-1 MoE 和下方局部編輯只支援對應的 adapter 實驗，不能接在全量主線上。TPU 全量路徑與舊版 rsLoRA SFT 是不同模式，詳見 [TPU 教學](./kaggle-cli.md#tpu)。

<a id="edit"></a>
## 研究選配 · 權重編輯

**目的**：只修正一類正常問題的誤拒或穩定的事實錯誤，避免改動無關能力。像每日庫存這種常變的事實，交給查詢工具，不用改權重。

<details>
<summary>準備資料、編輯、驗收</summary>

**輸入是能重現錯誤的 dense SFT 或 RL adapter。**兩份 JSONL 都沿用 02 的對話格式。**修正集**放已核對的正常回答及不同說法；**保留集**放模型原本答對、與修正目標無關的題目，各至少兩個獨立家族，每份最多 128 筆。另留完全沒用來選層或調參的題目做人評。

```json
{"family_id":"library-a","messages":[{"role":"user","content":"海角社區閱覽室星期一有開嗎？"},{"role":"assistant","content":"海角社區閱覽室週一休館。"}]}
```

```bash
for d in fixes retain; do
  python3 -m training.prepare_sft --input "private/$d.jsonl" --license "$RIGHTS" \
    --reviewed --validation-fraction 0.25 --output "data/$d"
done
python3 -m training.edit --init-adapter runs/sft/adapter --layer 15 \
  --data data/fixes --retain data/retain --steps 8 --max-relative-change 0.05 \
  --output runs/edit-15
```

1. `--layer 15` 是零起算的候選，不是宣稱最佳。只更新該層輸出投影的 LoRA B，固定其他權重。從保留集訓練部分估計需保護的低維方向，將每次改動投影到其正交補空間，預設改動量不超過原 B 矩陣範數的 5%。
2. 讀 `summary.json`：修正集驗證 NLL 要降低，保留集增加不能超過 0.01。再暫時撤下本次增量，`validation_ablated` 必須重現編輯前的結果。任何一項失敗都不輸出 adapter；通過才可把 `runs/edit-15/adapter` 交給 QAT 或匯出器。
3. 用 `python3 -m evaluation.sft --device cuda --profile quick --adapter runs/edit-15/adapter --output runs/review-edit` 重跑，另比父版與編輯版的逐題輸出。NLL 是初篩，不代表已答對或完全無副作用。若有退步，直接換回未修改的父版。

**與 abliteration 的差異**：這裡消融的是這一次局部編輯的增量，檢查效應可否逆轉；不是全模型移除拒答方向。正常題誤拒、資訊不足時亂猜及不當回覆要分開計分，不能用總拒答率代替品質。

</details>

## 資料、權重與授權

- 使用自製或已取得適當許可的資料。購買、下載或持有文本不等於取得訓練、雲端上傳或轉散布的權利；私有資料集也不能取代授權。
- 不提交訓練語料、私人對話、API 憑證、模型權重或執行輸出。README 的少量合成範例只示範資料格式。
- 基礎模型、資料及第三方工具各自適用其授權；未附授權的專案程式碼，不應視為已授予開源使用權。

---

[訓練決策與論文](./training-decisions.md) · [Kaggle 進階設定](./kaggle-cli.md) · [評測與發版](./stages/04-evaluation.md) · [2B ARM 基準與本機啟動](./baseline.md)
