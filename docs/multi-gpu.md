# Multi-GPU training · 單卡、分層與 DDP

Kai 預設只用第一張可見 GPU。就算環境看得到兩張或更多，也不會自動拆模型或開啟 DDP。用 `CUDA_VISIBLE_DEVICES` 挑卡，用下列參數選訓練模式。

| 你的情況 | 選哪種模式 |
|---|---|
| 一張卡就放得下 | 不加多卡旗標，預設單卡。 |
| 單卡放不下，兩張合起來才夠 | `--split-model`：把一份完整模型按層分到前兩張可見 GPU，降低單卡所需顯存。 |
| 每張卡都放得下，想提高吞吐 | `--nproc N`：DDP 讓每張卡各有一份完整模型，各自處理部分資料再同步梯度，不合併顯存。 |

```bash
# 用兩卡顯存放一份完整模型
CUDA_VISIBLE_DEVICES=0,1 ./kai train cpt --model Qwen/Qwen3.5-2B --data data/cpt --output runs/cpt-split \
  --split-model

# 用兩份模型分攤資料，提高吞吐
CUDA_VISIBLE_DEVICES=0,1 ./kai train cpt --model Qwen/Qwen3.5-2B --data data/cpt --output runs/cpt-ddp \
  --nproc 2 --gradient-accumulation 8
```

- 分層與 DDP 不能同時用。分層支援全量 CPT、SFT、RL、QAT；DDP 支援 CPT、SFT、QAT，不支援 RL 和實驗性 MoE。有自己的 launcher 時可用 `torchrun --standalone --nproc-per-node=2 ./kai train cpt --model Qwen/Qwen3.5-2B --ddp …`，不要再加 `--nproc`。直接用 `torchrun` 時，若需另填 `--revision`，請給完整 commit SHA；`--nproc` 可在啟動各程序前統一解析標籤或分支。
- DDP 的每次更新批次是卡數 × 每卡 batch × 累積步數。上面用 2 卡各累積 8 次，對齊單卡累積 16 次。
- 在 `run.json` 中，分層記錄為 `signature.placement=cuda-two-gpu-layer-split-v1`；DDP 記錄 `hardware.backend=nccl` 和 `signature.world_size`。`metrics.jsonl` 有每卡峰值；只有 rank 0 存 checkpoint。要精確續跑，保留原本的訓練模式和卡數。

Single-device training is the default even when multiple GPUs are visible. Use `--split-model` if a full model must span two GPUs to fit, or `--nproc N` for DDP if each GPU can hold a replica.
