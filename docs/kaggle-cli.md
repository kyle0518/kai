# Kaggle CLI：提交 Kai 的私人訓練 Notebook

這條路不用在 Notebook 登入 GitHub。`training.kaggle_cli` 在本機把 Kai 程式、固定依賴清單和內建測試資料封進一個 Notebook，只收指定檔案，不收 `.git`、憑證、任意資料夾或現有權重。**產生檔案不會連線、上傳或啟動工作。** 真正啟動是你執行 `kaggle kernels push`。

## 開始之前

- 本機已登入 [官方 Kaggle CLI](https://github.com/Kaggle/kaggle-cli/blob/main/docs/README.md)。在 repo 根目錄先跑 `kaggle --version`、`kaggle kernels push --help`、`kaggle kernels list --mine`。Help 若沒有 `--accelerator` 或 `--no-run`，先更新 CLI。不要把 token 寫進 Notebook、指令稿或設定檔。
- 把 `YOUR_KAGGLE_USERNAME` 換成 **Kaggle** 使用者名，不一定等同 GitHub。第一次選全新 Notebook slug；同名 push 會新增該 Notebook 的版本。
- 產生的 Notebook 設為私人。資料集的私人狀態取決於你上傳時的設定；不要加 datasets 的 `--public`，只掛載可交給 Kaggle 處理的資料。

## 1. GPU：先跑一個更新步

```bash
owner=YOUR_KAGGLE_USERNAME
python -m training.kaggle_cli build \
  --kernel "$owner/kai-gpu-smoke" --device cuda \
  --output runs/kaggle/gpu-smoke
```

查看資料夾中的 `kernel-metadata.json` 和 `kai-plan.json`。應是私人、`NvidiaTeslaT4`、`mode: smoke`、一個更新步，產物寫到 `/kaggle/working/kai-gpu-smoke`。第一次可選 `--no-run` 只上傳不運算；它仍會建立私人 Notebook 版本。

```bash
# 選用：只登記版本，不執行。
kaggle kernels push -p runs/kaggle/gpu-smoke --accelerator NvidiaTeslaT4 --no-run
# 正式啟動，這會使用配額。
kaggle kernels push -p runs/kaggle/gpu-smoke --accelerator NvidiaTeslaT4
kaggle kernels status "$owner/kai-gpu-smoke"
kaggle kernels logs "$owner/kai-gpu-smoke"
kaggle kernels output "$owner/kai-gpu-smoke" -p runs/kaggle/gpu-smoke-output
```

下載後確認 `kai-gpu-smoke/train/summary.json` 的 `step=1` 和有限驗證 loss，以及 `train/adapter/adapter_model.safetensors`、`train/checkpoint.pt`。Kaggle 的 `NvidiaTeslaT4` 選項提供兩卡，Kai **只用一張**。有 L4 配額可同時把 build 和 push 的 `--accelerator` 改成 `NvidiaL4`，不要只在提交時換成不同類型的硬體。

## 2. TPU：用另一個私人 Notebook

```bash
owner=YOUR_KAGGLE_USERNAME
python -m training.kaggle_cli build \
  --kernel "$owner/kai-tpu-smoke" --device tpu --accelerator TpuV5E8 \
  --output runs/kaggle/tpu-smoke
kaggle kernels push -p runs/kaggle/tpu-smoke --accelerator TpuV5E8
kaggle kernels status "$owner/kai-tpu-smoke"
kaggle kernels logs "$owner/kai-tpu-smoke"
```

這是實驗性路徑。worker 依 [TorchTPU 版本規格](kaggle-sft.md#tpu-smoke)準備環境，先驗證 TPU 上的 BF16 算子。生成的 Notebook 不帶 CPU/GPU image pin。CLI 接受名稱不代表你的帳號有配額或已分配 TPU；若檢查失敗，讀第一個錯誤，不會靜默以 CPU 續跑。`--evaluate` 僅 CUDA 可用；TPU 產物下載後移到 CUDA／CPU 評估。

## 3. 接入自己的資料和正式訓練

先依[資料審核](sft-data-eval.md#2-準備正式教材)產生 `data/sft-v2/`。`stage-data` 只複製已驗證的三檔：`train.jsonl`、`validation.jsonl`、`manifest.json`。請先確定這三檔可上傳到 Kaggle。`--license other` 僅為範例，填入實際適用的授權和來源，不放秘密。

```bash
owner=YOUR_KAGGLE_USERNAME
python -m training.kaggle_cli stage-data \
  --prepared data/sft-v2 --dataset "$owner/kai-sft-v2" \
  --license other --license-description '換成實際授權紀錄' \
  --output runs/kaggle/sft-v2-upload
kaggle datasets create -p runs/kaggle/sft-v2-upload -t
kaggle datasets status "$owner/kai-sft-v2"
```

等 Dataset 就緒。`--dataset-source` 是 Kaggle 資源 ID，`--data` 是 **Input 面板顯示的實際掛載路徑**。下例路徑是範例，部分環境會掛在 `/kaggle/input/kai-sft-v2`；找不到可在 Notebook 中用 `find /kaggle/input -name manifest.json` 核對。正式訓練換成自己的審核資料，不用 seed 來宣稱品質。

```bash
owner=YOUR_KAGGLE_USERNAME
input="/kaggle/input/datasets/$owner/kai-sft-v2"  # 換成畫面上實際路徑
python -m training.kaggle_cli build \
  --kernel "$owner/kai-gpu-train-v2" --device cuda --mode train \
  --dataset-source "$owner/kai-sft-v2" --data "$input" \
  --epochs 1 --max-length 512 --gradient-accumulation 16 \
  --output runs/kaggle/gpu-train-v2
kaggle kernels push -p runs/kaggle/gpu-train-v2 --accelerator NvidiaTeslaT4
```

預設取得固定快照的 [Qwen3.5-2B 指令版](https://huggingface.co/Qwen/Qwen3.5-2B/tree/15852e8c16360a2fea060d615a32b45270f8a8fc)。完全離線時，另掛載權重及 tokenizer 快照，指定 `--offline --model /kaggle/input/.../snapshot`，再給 `--wheelhouse /kaggle/input/.../wheels` 安裝相容依賴，或加 `--no-install` 使用已裝齊的環境。每份掛載都用對應的 `--dataset-source` 或 `--kernel-source`。要在 CUDA 訓練後一併跑配對評估，build 時加 `--evaluate`。

### 續跑

新 build 用新 Notebook slug、相同底模與資料、seed、精度及訓練設定。用 `--kernel-source "$owner/原筆記本"` 掛載之前成功保存的輸出，再給 `--resume /kaggle/input/.../train/checkpoint.pt` 和更大的 `--max-steps` 或 `--epochs`。`--max-steps` 是**總步數**，例：第 50 步接到第 100 步，給 `--max-steps 100`。不能把 smoke checkpoint 用在正式資料，也不要假設跨 GPU／TPU 後精度仍相同。中途取消的版本不保證有可掛載輸出。

### 產物與排錯

- `kernel-metadata.json` 與 `kai-training.ipynb` 是提交檔。`kai-plan.json` 為本機審核用；單改它不會改 Notebook。調參後重新 build 到新目錄。
- Notebook 的 `job.json` 記錄選項及檢查結果；`train/` 是訓練產物，CUDA 加 `--evaluate` 才有 `eval/`。用 `kernels logs` 看執行，`kernels output` 取結果。
- 找不到資料先查 Dataset 狀態、掛載及帳號權限。序列太長先做[分詞預檢](sft-data-eval.md#2-準備正式教材)。缺裝置、網路或套件時先修第一個錯誤，不直接開長跑。


## 4. Loop 和 MoE

Dense 仍是預設。架構功能是 [05 的研究原型](../README.md#05-架構變更研究選配)，只在 CUDA 路徑提交，不與 TPU 混用。先跑單步，再決定是否用正式資料。

```bash
owner=YOUR_KAGGLE_USERNAME
python -m training.kaggle_cli build \
  --kernel "$owner/kai-loop-smoke" --device cuda \
  --architecture loop --architecture-layers 8,9,10,11 --loop-repeats 2 \
  --output runs/kaggle/loop-smoke
kaggle kernels push -p runs/kaggle/loop-smoke --accelerator NvidiaTeslaT4

python -m training.kaggle_cli build \
  --kernel "$owner/kai-moe-smoke" --device cuda \
  --architecture moe --architecture-layers 11 --moe-experts 2 \
  --output runs/kaggle/moe-smoke
kaggle kernels push -p runs/kaggle/moe-smoke --accelerator NvidiaTeslaT4
```

打包前檢查 GPU 配額和 `kai-plan.json`；想先只登記，不運算，用 `--no-run`。跑完需保留 `train/adapter/kai_architecture.json`、adapter 權重和 `train/run.json`。`--evaluate` 可在 CUDA 接配對評估，但 Loop 全程無生成快取較慢，建議先下載 adapter 再跑一輪短評估。MoE 不需要 router 人工標籤；訓練資料留兩種以上任務和獨立驗證家族。

CLI 語法見[官方 kernels 指令](https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels.md)與 [Notebook metadata 格式](https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels_metadata.md)。本次未替你上傳、執行 Kaggle 或使用配額。
