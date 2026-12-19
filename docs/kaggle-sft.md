# Kai：Qwen3.5-2B 對話微調

[階段計畫與參數](stages/02-sft.md) · [資料及評估](sft-data-eval.md) · [訓練入口](../training/train.py)

已登入 Kaggle CLI、想直接推私人 Notebook？請走 [自動打包與提交](kaggle-cli.md)。這一頁是手動在 Notebook 操作的對照指引。

先跑全量 GPU 通路，目標是兩張 T4。也可用單晶片 TPU 加主機 FP32 optimizer 做全量訓練；兩者的 smoke 都只驗證資料、loss、裝置與權重存取。不要把單步成功當成品質提升。

## 啟動順序

1. 先從下面準備種子資料。首次驗證不需要取得大型訓練資料。
2. 在 [GPU smoke](#gpu-smoke) 跑一個全量更新步（TPU 先做[硬體 probe 再跑 2B smoke](kaggle-cli.md#tpu)），檢查輸出後再擴大。建議從 GPU 開始。
3. 結束試跑後，用 [Full SFT](#full-sft) 切換正式資料並另開 run；要接上原 run 的進度，用 [Resume](#resume)。
4. 完成後用 [04 評估入口](stages/04-evaluation.zh-TW.md) 與原版同題比較；只有存在具體錯例才考慮 [03 後訓練](stages/03-post-training.md)。

## 先準備資料

從 repo 根目錄執行。資料和輸出都放到 `/kaggle/working`，不需要修改私人輸入裡的唯讀 checkout：

```bash
set -e
python3 -m training.prepare_sft --output /kaggle/working/sft-v1
python3 -m training.prepare_sft --output /kaggle/working/sft-v1 --check
```

內建繁中示範用來驗證流程，並非足以發版的訓練量。正式實驗請匯入授權明確的對話，保存來源和版本，人工抽查自然度、事實及需求達成。任何同源改寫應按情境家族分組，不可跨訓練、驗證和封存測試。不要把正文語料當成對話樣本，也不要把封存題交給教師生成教材。[資料與評估](sft-data-eval.md)

## 在 Kaggle 執行

私人 repo 用你自己的授權方式取用，或把程式與資料作為私人輸入掛載。避免在 Notebook cell、輸出或 repo 中放入 token。第一次下載 [Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B) 需要網路；若 Notebook 不開網路，先將權重和依賴準備為私人輸入。輸出資料夾放在可寫的 `/kaggle/working`，不要寫入唯讀輸入。

以下使用 Bash；在 Notebook 請將每段命令放進 `%%bash` cell，第一行是 `%%bash`，接著 `cd` 到專案根目錄。不同 cell 不會保留 shell 變數。`--train` 和 `--validation` 必須指向同一批資料，並保留 `manifest.json`。範例使用這個[固定版本](https://huggingface.co/Qwen/Qwen3.5-2B/tree/15852e8c16360a2fea060d615a32b45270f8a8fc)；離線可在首次訓練、檢查及評估指定 `--model /kaggle/input/你的模型目錄`，目錄必須包含原始 safetensors、設定、tokenizer 和聊天模板。

### GPU smoke

先檢查 [Kaggle 映像](https://github.com/Kaggle/docker-python) 實際可見的裝置。以下假設已有相容的 PyTorch（CPU 測試版為 2.9.0），不要安裝 TPU wheel 到 GPU 工作階段。先只做一個完整的 optimizer 更新。

```bash
set -e
python3 -m pip install -r training/requirements-sft.txt
python -c 'import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(), torch.cuda.mem_get_info())'
python3 -m training.train --model Qwen/Qwen3.5-2B --train /kaggle/working/sft-v1/train.jsonl --validation /kaggle/working/sft-v1/validation.jsonl --dry-run --max-length 256
python3 -m training.train --model Qwen/Qwen3.5-2B \
  --train /kaggle/working/sft-v1/train.jsonl --validation /kaggle/working/sft-v1/validation.jsonl \
  --output /kaggle/working/kai-gpu-smoke --device cuda \
  --max-steps 1 --max-length 256 --gradient-accumulation 1
```

### TPU smoke

另開 [Kaggle TPU v5e-8](https://www.kaggle.com/product-announcements/607202) 或其他受支援的 TPU runtime，確認目前帳號有可選硬體。這裡採 [TorchTPU](https://docs.cloud.google.com/tpu/docs/pytorch-on-tpu) 原生 PyTorch 後端，不混用[已棄用的 PyTorch/XLA](https://docs.pytorch.org/xla/release/r2.9/)。下列安裝組合使用 Linux x86-64、Python 3.12。先裝 PyTorch CPU wheel 是為避免安裝 CUDA 依賴；運算裝置仍必須是 TPU。不必先初始化 JAX 或 TensorFlow。

```bash
set -e
python3 -m venv --without-pip --system-site-packages /tmp/kai-tpu-env
py=/tmp/kai-tpu-env/bin/python
"$py" -m pip install torch==2.12.0+cpu --index-url https://download.pytorch.org/whl/cpu
"$py" -m pip install torch_tpu==0.3.0 libtpu==0.0.54 -r training/requirements-sft.txt
"$py" -c 'import torch, torch_tpu; print(torch.__version__, torch.tpu.get_device_properties()); print(torch.ones(1, device="tpu", dtype=torch.bfloat16).cpu())'
"$py" -m training.tpu_probe --architecture dense --output /kaggle/working/probe.json
"$py" -m training.train --model Qwen/Qwen3.5-2B \
  --train /kaggle/working/sft-v1/train.jsonl --validation /kaggle/working/sft-v1/validation.jsonl \
  --output /kaggle/working/kai-tpu-smoke --method full --device tpu \
  --max-steps 1 --max-length 256 --gradient-accumulation 1
```

這是單晶片全量訓練，並非八晶片分散式。先由 probe 驗證混合注意力前後向、梯度、權重更新、checkpoint 回讀，再試 2B。上方兩步也可從 [Kaggle CLI](kaggle-cli.md#tpu) 直接建置。若無 TPU 或原生算子不支援，保留第一個錯誤與 traceback，另開 GPU 基線，不會靜默以 CPU 續跑。評估時下載整個 `train/` 並使用 `--full-run`；僅舊版 LoRA／rsLoRA 產出 `adapter/`。

### Resume

下面接 GPU 試跑的第 1 步；原設定不變，只把總更新步上限改為第 2 步。續跑一定寫新目錄。若改用下次 session 的私人掛載，把 `--resume` 換成該掛載的完整 checkpoint 路徑。

```bash
set -e
python3 -m training.train \
  --train /kaggle/working/sft-v1/train.jsonl \
  --validation /kaggle/working/sft-v1/validation.jsonl \
  --device cuda --max-length 256 --gradient-accumulation 1 --max-steps 2 \
  --resume /kaggle/working/kai-gpu-smoke/checkpoint.pt \
  --output /kaggle/working/kai-gpu-resume
```

換到 TPU 時要在 TPU 環境呼叫 Python，保持相同精度與腳本；不要用 GPU FP16 checkpoint 在 TPU BF16 強行恢復。換精度、資料或底模時開新實驗。

### Full SFT

把正式授權、審核並切好的 `train.jsonl`、`validation.jsonl`、`manifest.json` 一起放到 `/kaggle/working/sft-v2`；見[準備正式教材](sft-data-eval.md#2-準備正式教材)。建議從同一底模開始，不接 smoke 的 optimizer。以下假設 GPU 套件已安裝：

```bash
set -e
data=/kaggle/working/sft-v2
run=/kaggle/working/kai-sft-v2
python3 -m training.prepare_sft --check --output "$data"
python3 -m training.train --model Qwen/Qwen3.5-2B --train "$data/train.jsonl" --validation "$data/validation.jsonl" \
  --max-length 512 --dry-run
python3 -m training.train --model Qwen/Qwen3.5-2B --train "$data/train.jsonl" --validation "$data/validation.jsonl" \
  --device cuda --output "$run" --max-length 512 --epochs 1 \
  --method full --learning-rate 2e-4 \
  --batch-size 1 --gradient-accumulation 16 --save-every 50
python3 -m evaluation.sft --device cuda --profile quick \
  --full-run "$run" --output /kaggle/working/kai-sft-v2-eval
```

若 `--dry-run` 報樣本太長，先看出錯行、評估合理上下文並重切資料或調整 `--max-length`，不要把答案裁掉。完整實驗請保存 `run.json`、`metrics.jsonl`、`checkpoint.pt`、`summary.json` 及獨立評估資料夾。只有 LoRA／rsLoRA 另存 `adapter/`。

### 如何判斷跑完

以 GPU 的輸出為例，確認 `summary.json` 中 `step=1`、兩個驗證 loss 皆為有限值，並比較相同原版與微調版。參考[續訓步驟與所有輸出欄位](stages/02-sft.md)。

```bash
cat /kaggle/working/kai-gpu-smoke/summary.json
python3 -m evaluation.sft --device cuda \
  --full-run /kaggle/working/kai-gpu-smoke \
  --output /kaggle/working/kai-eval-smoke
```

**驗證範圍**：本地 CPU 用隨機小型 Qwen3.5（含 linear / full attention）通過真實更新、loss 等價、續跑、全量與 adapter 重載測試。另以官方 2B tokenizer 和 64 筆 seed 驗證訓練入口。並未下載完整 2B 權重或實跑 Kaggle GPU/TPU。TorchTPU 依賴可安裝，但本地無 TPU 的受限環境在匯入原生 runtime 時中止，因此不能把 TPU 範例視為已驗證。不要由 smoke loss 或 seed 推論模型品質。

## 實驗與驗收

1. **訓練管線**：確認 log 有有效的 assistant 監督 token、有限 loss、至少一次更新和可重載的全量 checkpoint。再試少量樣本與多步訓練，確認不是只跑通空的 batch。
2. **模型品質**：原版 2B 與候選版 使用同一題庫、模板和生成設定。分別檢查繁中／台灣用語、格式、事實、跨輪狀態與正常請求的誤拒，不能把「有回答」當成「答得對」。對邊界題做人工複核；僅憑拒答關鍵字不能判定品質。
3. **交付**：保留模型與資料版本、checkpoint、參數和逐題報告。不要直接覆蓋日常聊天服務的權重。若要上 ARM，先以相同量化格式實測原版與微調 2B 的品質、記憶體和延遲。
