# Kaggle CLI：提交 Lai 的私人訓練 Notebook

這條路不用在 Notebook 登入 GitHub。`training.kaggle_cli` 在本機把 Lai 程式、固定依賴清單和內建測試資料封進一個 Notebook，只收指定檔案，不收 `.git`、憑證、任意資料夾或現有權重。**產生檔案不會連線、上傳或啟動工作。** 真正啟動是你執行 `kaggle kernels push`。

[四段資料與權重交接](#stages) · [量化部署](training-stages.zh-TW.md#cpu)

## 開始之前

- 本機已登入 [官方 Kaggle CLI](https://github.com/Kaggle/kaggle-cli/blob/main/docs/README.md)。在 repo 根目錄先跑 `kaggle --version`、`kaggle kernels push --help`、`kaggle kernels list --mine`。Help 若沒有 `--accelerator` 或 `--no-run`，先更新 CLI。不要把 token 寫進 Notebook、指令稿或設定檔。
- 把 `YOUR_KAGGLE_USERNAME` 換成 **Kaggle** 使用者名，不一定等同 GitHub。第一次選全新 Notebook slug；同名 push 會新增該 Notebook 的版本。
- 產生的 Notebook 設為私人。資料集的私人狀態取決於你上傳時的設定；不要加 datasets 的 `--public`，只掛載可交給 Kaggle 處理的資料。

## 1. GPU：先跑一個更新步

```bash
owner=YOUR_KAGGLE_USERNAME
python3 -m training.kaggle_cli build \
  --kernel "$owner/lai-gpu-smoke" --device cuda --split-model \
  --output runs/kaggle/gpu-smoke
```

查看資料夾中的 `kernel-metadata.json` 和 `lai-plan.json`。應是私人、`NvidiaTeslaT4`、`mode: smoke`、一個更新步，產物寫到 `/kaggle/working/lai-gpu-smoke`。第一次可選 `--no-run` 只上傳不運算；它仍會建立私人 Notebook 版本。

```bash
# 選用：只登記版本，不執行。
kaggle kernels push -p runs/kaggle/gpu-smoke --accelerator NvidiaTeslaT4 --no-run
# 正式啟動，這會使用配額。
kaggle kernels push -p runs/kaggle/gpu-smoke --accelerator NvidiaTeslaT4
kaggle kernels status "$owner/lai-gpu-smoke"
kaggle kernels logs "$owner/lai-gpu-smoke"
kaggle kernels output "$owner/lai-gpu-smoke" -p runs/kaggle/gpu-smoke-output
```

下載後確認 `lai-gpu-smoke/train/summary.json` 的 `step=1`、有限驗證 loss 和 `format=lai-full-text-v1`，並保留 `train/checkpoint.pt`。在 `train/run.json` 檢查 `signature.method=full`、訓練參數量等於總參數量，`hardware.partitions` 應列出兩張卡；`train/metrics.jsonl` 會逐卡記錄 PyTorch 峰值。Kaggle 的 `NvidiaTeslaT4` 提供兩卡；上面明確加 `--split-model`，才會用單程序分層，不會用 DDP 複製模型。單張 T4 放不下本設定，不會退回 adapter。有單卡 L4 配額可把 build 和 push 的 `--accelerator` 都改成 `NvidiaL4`，並在 build 拿掉 `--split-model`，不要只在提交時換成不同類型的硬體。

<a id="tpu"></a>
## 2. TPU：先驗證硬體，再做 Qwen3.5-2B 全量訓練

**第一步：硬體 probe（不下載模型、不需要資料集）。** 在 Kaggle 真正的 TPU 上建立有線性與完整注意力的兩層微型 Qwen，執行 BF16 前後向、全量更新、FP32 checkpoint 回讀。它只檢查算子和執行環境，不驗證 2B 是否放得下。預設會連網安裝相依套件；執行以下的 `push` 才會用配額。

```bash
owner=YOUR_KAGGLE_USERNAME
accel=TpuV5E8  # 有 v6e 配額可改 TpuV6E8；build 和 push 一律選同一種
python3 -m training.kaggle_cli build --kernel "$owner/lai-tpu-probe" \
  --device tpu --accelerator "$accel" --mode probe --architecture dense --output runs/tpu-probe
kaggle kernels push -p runs/tpu-probe --accelerator "$accel"
kaggle kernels status "$owner/lai-tpu-probe"
# 等 status 是 complete 再下載
kaggle kernels output "$owner/lai-tpu-probe" -p runs/out-probe
cat runs/out-probe/lai-tpu-probe/probe.json
```

通過條件：`job.json` 為 `complete`，`probe.json` 有 `synthetic=true`、`device=tpu`（可帶 `:0`）、`update_steps=1`、正的 `grad_norm` 與已改變的權重名稱。無 TPU 不會退到 CPU。這是 Dense 合成模型，不是正式模型或可接續的 checkpoint。

**第二步：真實 2B 一步 SFT。** 通過 probe 後，另外建立 Notebook；這次會下載指定版本的 Qwen3.5-2B，使用內建短對話並保留完整 checkpoint。

```bash
python3 -m training.kaggle_cli build --kernel "$owner/lai-tpu-smoke" \
  --device tpu --accelerator "$accel" --mode smoke --stage sft --method full \
  --architecture dense --output runs/tpu-smoke
kaggle kernels push -p runs/tpu-smoke --accelerator "$accel"
kaggle kernels status "$owner/lai-tpu-smoke"
kaggle kernels output "$owner/lai-tpu-smoke" -p runs/out-smoke
cat runs/out-smoke/lai-tpu-smoke/train/summary.json
cat runs/out-smoke/lai-tpu-smoke/train/run.json
```

確認 `step=1`、loss 有限、`signature.method=full`，`hardware.trainable_parameters=hardware.total_parameters`、`compute_dtype=bfloat16`、`optimizer_device=cpu`，並確認 `train/checkpoint.pt` 可下載。做正式 CPT、SFT、RL、QAT 時沿用[下方各段指令](#stages)，每次 build 加 `--device tpu --accelerator "$accel"`，push 指定同一 accelerator。TPU 新訓練使用 Dense，後續階段用 `--from-kernel` 繼承；LoopRes、MoE 不支援 TPU。配對評估請另用 CPU／CUDA 讀取 `train/`，TPU build 不接受 `--evaluate`。

**目前是單晶片，不是八晶片分散式。** [TorchTPU](https://docs.cloud.google.com/tpu/docs/pytorch-on-tpu) 晶片執行 BF16 的全部權重與梯度；主機 RAM 保留 FP32 權重，以 Adafactor 更新後再同步回晶片。1.88B 參數僅 BF16 權重＋梯度約 **7.01 GiB HBM**；主機 FP32 權重＋梯度約 **14.02 GiB RAM**，另須預留 activation、optimizer、載入與 checkpoint 的空間。不是把八顆 HBM 合併；每次更新來回傳整份梯度／權重，速度需實測。RL 使用無 KV cache 的分桶生成，QAT 在主機計算 Q4_0 權重；兩者都可能比 GPU 慢。完整模型和真實 Kaggle TPU 尚未在本 repo 驗證，開長訓前先用自己的序列長度試短跑。失敗時執行 `kaggle kernels logs "$owner/lai-tpu-smoke"` 查第一個錯誤；不要把裝置不可用或缺少算子當成通過。

## 3. 接入自己的資料和正式訓練

先依[資料審核](sft-data-eval.md#2-準備正式教材)產生 `data/sft-v2/`。`stage-data` 只複製已驗證的三檔：`train.jsonl`、`validation.jsonl`、`manifest.json`。請先確定這三檔可上傳到 Kaggle。`--license other` 僅為範例，填入實際適用的授權和來源，不放秘密。

```bash
owner=YOUR_KAGGLE_USERNAME
python3 -m training.kaggle_cli stage-data \
  --prepared data/sft-v2 --dataset "$owner/lai-sft-v2" \
  --license other --license-description '換成實際授權紀錄' \
  --output runs/kaggle/sft-v2-upload
kaggle datasets create -p runs/kaggle/sft-v2-upload -t
kaggle datasets status "$owner/lai-sft-v2"
```

等 Dataset 就緒。`--dataset-source` 是 Kaggle 資源 ID，`--data` 是 **Input 面板顯示的實際掛載路徑**。下例路徑是範例，部分環境會掛在 `/kaggle/input/lai-sft-v2`；找不到可在 Notebook 中用 `find /kaggle/input -name manifest.json` 核對。正式訓練換成自己的審核資料，不用 seed 來宣稱品質。

```bash
owner=YOUR_KAGGLE_USERNAME
input="/kaggle/input/datasets/$owner/lai-sft-v2"  # 換成畫面上實際路徑
python3 -m training.kaggle_cli build \
  --kernel "$owner/lai-gpu-train-v2" --device cuda --mode train --split-model \
  --model Qwen/Qwen3.5-2B \
  --dataset-source "$owner/lai-sft-v2" --data "$input" \
  --epochs 1 --max-length 512 --gradient-accumulation 16 \
  --output runs/kaggle/gpu-train-v2
kaggle kernels push -p runs/kaggle/gpu-train-v2 --accelerator NvidiaTeslaT4
```

範例使用固定快照的 [Qwen3.5-2B 指令版](https://huggingface.co/Qwen/Qwen3.5-2B/tree/15852e8c16360a2fea060d615a32b45270f8a8fc)。完全離線時，另掛載權重及 tokenizer 快照，指定 `--offline --model /kaggle/input/.../snapshot`，再給 `--wheelhouse /kaggle/input/.../wheels` 安裝相容依賴，或加 `--no-install` 使用已裝齊的環境。CUDA 的離線 wheelhouse 或預裝環境也需要[一般 CUDA 必裝套件](attention.zh-TW.md)。每份掛載都用對應的 `--dataset-source` 或 `--kernel-source`。要在 CUDA 訓練後一併跑配對評估，build 時加 `--evaluate`。

### 續跑

新 build 用新 Notebook slug、相同資料、seed、精度及訓練設定；底模和版本沿用 checkpoint 紀錄。用 `--kernel-source "$owner/原筆記本"` 掛載之前成功保存的輸出，再給 `--resume /kaggle/input/.../train/checkpoint.pt` 和更大的 `--max-steps` 或 `--epochs`。`--max-steps` 是**總步數**，例：第 50 步接到第 100 步，給 `--max-steps 100`。不能把 smoke checkpoint 用在正式資料，也不要假設跨 GPU／TPU 後精度仍相同。中途取消的版本不保證有可掛載輸出。

### 產物與排錯

- 最後一格會更新同一個訓練進度顯示，先標示準備及驗證，再依已完成的權重更新顯示百分比、loss 和速度。如果執行介面不能更新顯示，會改用逐行進度。Notebook 內含程式快照，舊的 `lai-training.ipynb` 要重新 build 才會有新版介面。

- `kernel-metadata.json` 與 `lai-training.ipynb` 是提交檔。`lai-plan.json` 為本機審核用；單改它不會改 Notebook。調參後重新 build 到新目錄。
- Notebook 顯示摘要、設定、每個檔案一格的可讀 UTF-8 原始碼（標準 IPython `%%writefile`），最後才啟動 worker。沒有 Base64、遠端 clone 或額外程式 Dataset。執行所有 cells，逐檔 SHA-256 不符即中止；要改程式請改 repo 後重建。可離線 `python3 -m training.kaggle_cli unpack --job runs/job-cpt --output /tmp/job-cpt-code` 與 repo 做 diff，舊 ZIP Notebook 仍可 unpack。
- Notebook 的 `job.json` 記錄選項及檢查結果；`train/` 是訓練產物，CUDA 加 `--evaluate` 才有 `eval/`。用 `kernels logs` 看執行，`kernels output` 取結果。
- 找不到資料先查 Dataset 狀態、掛載及帳號權限。序列太長先做[分詞預檢](sft-data-eval.md#2-準備正式教材)。缺裝置、網路或套件時先修第一個錯誤，不直接開長跑。


## 4. LoopRes 和 MoE

第一段預設 Dense。要用 [LoopRes](training-stages.zh-TW.md#loop)，在 CPT 或直接 SFT 選 `--architecture loopres`，CUDA 可用一張卡；Kaggle T4 ×2 用 `--split-model` 把一份模型分在兩卡，不要用 `--nproc 2`。SFT 可透過 `--from-kernel` 讀取 LoopRes CPT；RL、QAT、量化匯出暫不支援。MoE 是另一路 adapter SFT。

```bash
owner=YOUR_KAGGLE_USERNAME
python3 -m training.kaggle_cli build \
  --kernel "$owner/lai-loopres-smoke" --device cuda --accelerator NvidiaL4 \
  --architecture loopres --model Qwen/Qwen3.5-2B \
  --output runs/kaggle/loopres-smoke
kaggle kernels push -p runs/kaggle/loopres-smoke --accelerator NvidiaL4

# 若只有 T4 ×2，將 build 和 push 的硬體都改為 NvidiaTeslaT4，build 加 --split-model。
python3 -m training.kaggle_cli build --mode smoke --stage cpt --method full \
  --kernel "$owner/lai-loopres-t4-smoke" --device cuda --accelerator NvidiaTeslaT4 \
  --architecture loopres --split-model --model Qwen/Qwen3.5-2B \
  --output runs/kaggle/loopres-t4-smoke
kaggle kernels push -p runs/kaggle/loopres-t4-smoke --accelerator NvidiaTeslaT4

python3 -m training.kaggle_cli build \
  --kernel "$owner/lai-moe-smoke" --device cuda \
  --method rslora --architecture moe --architecture-layers 11 --moe-experts 2 \
  --output runs/kaggle/moe-smoke
kaggle kernels push -p runs/kaggle/moe-smoke --accelerator NvidiaTeslaT4
```

打包前檢查 GPU 配額與 `lai-plan.json`，想先登記可用 `--no-run`。保留整份 `train/`。LoopRes `--evaluate` 只做未量化評估，預設使用生成快取。MoE 不需要 router 人工標籤；訓練資料留兩種以上任務和獨立驗證家族。

<a id="stages"></a>

## 5. 分開提交四個 Notebook，逐段交接全量 checkpoint

從 [Kaggle 專用的資料格式與命令](kaggle-manual.zh-TW.md#start) 開始。`build` 預設是 `--stage sft --mode smoke`；正式資料改用 `--mode train --from-dataset owner/slug`；新訓練另需 `--model`，接續前一階段或 checkpoint 則沿用紀錄。請先在本機確認各階段的 `lai-plan.json`，每次工作完成後檢查 `job.json` 與 `train/summary.json`，再送下一步。不要一次執行所有 push，也不要把正在運算中的 Notebook 當已完成的輸入。

| `--stage` | Dataset schema | 上一段 `--from-kernel` | Adafactor 相對步長上限 |
|---|---|---|---:|
| `cpt` | `lai-cpt-v1` | 無 | 3e-4 |
| `sft` | `lai-sft-dialogues` | 可選 CPT，延續其架構 | 2e-4 |
| `rl` | `lai-rlvr-v1` | 必須是 SFT | 2e-5 |
| `qat` | `lai-sft-dialogues` | SFT 或 RL | 5e-5 |

- **Dataset 打包**：`stage-data --stage cpt` 和 `--stage rl` 使用各自的驗證器；`--stage qat` 讀 SFT 對話格式。掛載路徑支援 `/kaggle/input/SLUG`、`/kaggle/input/datasets/OWNER/SLUG`。用 `--from-dataset` 自動搜尋時，manifest 必須在資料集根目錄。
- **跨階段**：`--from-kernel OWNER/SLUG` 掛載前一個 Notebook，支援 `/kaggle/input/SLUG` 和 `/kaggle/input/notebooks/OWNER/SLUG`，在其中尋找含 `checkpoint.pt` 的 `SLUG/train` 或 `train`。找不到、找到兩份、有自訂 `--working-output`，請改用下方的顯式路徑。要保留同層 `run.json` 和 `summary.json`，不能只帶 checkpoint 檔。
- **同階段續跑**：仍要提供原始輸入及前一階段的起始權重，再加 `--kernel-source OWNER/PARTIAL --resume /kaggle/input/.../checkpoint.pt`。checkpoint 比對來源檔案雜湊和資料版本。RL 額外記錄已嘗試題組數；若上一輪已跑完，需增加 `--epochs` 或 `--max-steps` 絕對上限。只使用自己信任的 checkpoint。
- **驗收**：RL 看 `validation_before/after.exact`、`policy_tokens_this_run` 和跳過組數；沒有混合得分組，會停止並留 `no_signal` 摘要。其他三段看 `validation_loss_before/after` 與監督 token。`--evaluate` 是浮點模型的短診斷，不等於正式 GGUF 的評測。
- **裝置**：四段支援 CUDA 或單晶片 TPU 全量訓練；RL 一次一題，串行取樣。區分 `--init-full`（讀全量 run 目錄）、`--resume`（同階段 checkpoint 檔）和 `--method rslora --init-adapter`（獨立的舊版 adapter 支線）；不可混搭。

```bash
# 當預設掛載路徑不合時用這組。路徑換成你 Notebook 看見的實際目錄。
python3 -m training.kaggle_cli build --kernel "$owner/lai-rl-explicit" \
  --stage rl --mode train --dataset-source "$owner/lai-rl-tasks" \
  --data /kaggle/input/lai-rl-tasks --kernel-source "$owner/lai-sft" \
  --init-full /kaggle/input/lai-sft/lai-sft/train \
  --max-steps 5 --output runs/kaggle/rl-explicit
```

**可重現性**：`--from-kernel` 指向同一 slug 上可用的輸出；若你把已驗收的 Notebook 改成新版本，之前的資料可能跟著改變。正式比較用新 slug，另存 `lai-plan.json` 與父 checkpoint SHA。不要把 Notebook 網路權限和資料上傳授權混為一談。

CLI 語法見[官方 kernels 指令](https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels.md)與 [Notebook metadata 格式](https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels_metadata.md)。
