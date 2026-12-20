# 單卡、雙卡分層、DDP 與 FSDP2

[首頁](../README.zh-TW.md) · [English](multi-gpu.md) · **繁體中文**

Lai 預設只用第一張可見 GPU。就算環境看得到兩張或更多，也不會自動拆模型或開啟 DDP。用 `CUDA_VISIBLE_DEVICES` 挑卡，用下列參數選訓練模式。

| 你的情況 | 選哪種模式 |
|---|---|
| 一張卡就放得下 | 不加多卡旗標，預設單卡。 |
| 單卡放不下，兩張合起來才夠 | `--split-model`：把一份完整模型按層分到前兩張可見 GPU，降低單卡所需顯存。 |
| 每張卡都放得下，想提高吞吐 | `--nproc N`：DDP 讓每張卡各有一份完整模型，各自處理部分資料再同步梯度，不合併顯存。 |

```bash
# 用兩卡顯存放一份完整模型
CUDA_VISIBLE_DEVICES=0,1 ./lai train cpt --model Qwen/Qwen3.5-2B --data data/cpt --output runs/cpt-split \
  --split-model

# 用兩份模型分攤資料，提高吞吐
CUDA_VISIBLE_DEVICES=0,1 ./lai train cpt --model Qwen/Qwen3.5-2B --data data/cpt --output runs/cpt-ddp \
  --nproc 2 --gradient-accumulation 8
```

- 分層與 DDP 不能同時用。LoopRes 的 CUDA 全量 CPT/SFT 也可雙卡分層；反覆執行的 12 層保持在同一張卡，切分點只在迴圈之外。分層支援全量 CPT、SFT、RL、QAT；DDP 支援 CPT、SFT、QAT，不支援 RL 和實驗性 MoE。有自己的 launcher 時可用 `torchrun --standalone --nproc-per-node=2 ./lai train cpt --model Qwen/Qwen3.5-2B --ddp …`，不要再加 `--nproc`。直接用 `torchrun` 時，若需另填 `--revision`，請給完整 commit SHA；`--nproc` 可在啟動各程序前統一解析標籤或分支。
- DDP 的每次更新批次是卡數 × 每卡 batch × 累積步數。上面用 2 卡各累積 8 次，對齊單卡累積 16 次。
- 在 `run.json` 中，分層記錄為 `signature.placement=cuda-two-gpu-layer-split-v1`；DDP 記錄 `hardware.backend=nccl` 和 `signature.world_size`。`metrics.jsonl` 有每卡峰值；只有 rank 0 存 checkpoint。要精確續跑，保留原本的訓練模式和卡數。


<a id="plan-before-training"></a>
## 開訓前先用工具看建議

新開全量訓練可先跑 `./lai plan cpt --data data/cpt --max-length 128`。單卡有餘裕就優先用一張；雙卡分層比較合適才用分層；只有明確選 AdamW 時才考慮 FSDP2。加 `--goal throughput` 才會另外考慮 DDP。工具看的是**當下剩餘**顯存，不是卡的標稱容量。估算下限和預留空間不是實測的激活或通訊用量，要用正式的長度做一步驗證。沒有配置通過估算時，工具只報原因，不會印訓練指令。程式可用 `--json` 讀取。

預設的 [Qwen3.5-2B-Base 文字模型尺寸](https://huggingface.co/Qwen/Qwen3.5-2B-Base/blob/b1485b2fa6dfa1287294f269f5fb618e03d52d7c/config.json) 隨 Lai 提供，可離線規劃。其他相容的 Qwen3.5 可以指定版本只讀模型設定，或用本機目錄。工具只給**新開全量 CPT/SFT**的指令，不替舊 checkpoint、TPU 或 adapter 重新選模式。SFT 仍會跑驗證，初測請用較小的已準備驗證集。

## FSDP2：拆權重、梯度和優化器狀態

[PyTorch FSDP2](https://docs.pytorch.org/tutorials/intermediate/FSDP_tutorial.html) 會在需要某一層時才聚合該層權重，反傳後把梯度還原成各卡的分片。平時每張卡只保留自己的分片，換來較低的常駐顯存；逐層通訊有成本，不一定比 DDP 或雙卡分層快。

```bash
CUDA_VISIBLE_DEVICES=0,1 ./lai train cpt --model Qwen/Qwen3.5-2B-Base \
  --revision b1485b2fa6dfa1287294f269f5fb618e03d52d7c \
  --architecture loopres --data data/cpt --output runs/fsdp2-smoke \
  --nproc 2 --fsdp2 --max-length 128 --max-steps 1 \
  --gradient-accumulation 1 --validation-windows 2 --no-hf-upload --no-wandb
```

- 支援 Dense／LoopRes 全量 CPT、SFT。FSDP2 用 AdamW，不用 Adafactor 或 Muon；卡組都支援原生 BF16 才用 BF16，否則用 FP32。不能混用 `--split-model`、MTP 或 `--time-limit`；可用 `--max-steps` 與 `--save-every` 控制步數和存檔頻率。
- 顯存仍不夠、且主機 RAM 有餘裕才加 `--fsdp-cpu-offload`。權重分片、梯度和優化器狀態會在主機與 GPU 間搬移，通常較慢。Kaggle T4 ×2 建議先用 `--split-model`。
- 啟動時會顯示模式。看 `run.json` 裡的 `hardware.distribution=fsdp2` 和 `hardware.sharded_parameters_per_rank`，再看 `metrics.jsonl` 的逐卡峰值。先確認一更新有 `summary.json` 的 `step: 1` 和 `checkpoint.pt`。匯集 checkpoint 也需要主機 RAM 和磁碟。
- 同階段續訓要保留同一版程式、優化器、模式、卡數與 offload 設定。FSDP2 完成的全量 CPT 可用 `--init-full` 交給新的 SFT，只移轉權重。Kaggle notebook 可直接執行 `./lai`；自動產生的 Kaggle 工作尚不會加入 FSDP2 旗標。
