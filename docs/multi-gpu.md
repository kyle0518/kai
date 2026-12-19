# Multi-GPU training · 單卡、分層與 DDP

| 你的情況 | 選哪種模式 |
|---|---|
| 一張卡就放得下 | `CUDA_VISIBLE_DEVICES=0 ./kai train sft …` |
| 單卡放不下，兩張合起來才夠 | `CUDA_VISIBLE_DEVICES=0,1 ./kai train sft …`：預設全量訓練把模型按層切在兩張卡上，**不是 DDP** |
| 每張卡都放得下，希望增加吞吐 | `./kai train sft --nproc N …`：單機 PyTorch DDP/NCCL，N 個 rank 各自吃不同資料，再同步梯度。**不合併顯存** |

```bash
CUDA_VISIBLE_DEVICES=0,1 ./kai train sft --nproc 2 --data work/data/sft \
  --output work/runs/sft-ddp --batch-size 1 --gradient-accumulation 4 --max-steps 100
```

還沒有正式資料？先用 `CUDA_VISIBLE_DEVICES=0,1 ./kai smoke --nproc 2 --output work/runs/smoke-ddp`，兩個 rank 會用示範資料共同更新一步。

- **實際 batch** 是卡數 × 每卡 batch × 累積步數，上例是 8 筆，最後一批可不足 8 筆。要和單卡做同 batch 對照，可把單卡的梯度累積改成 8。
- **看是否真有用到多卡**：`run.json` 記錄 `hardware.backend=nccl` 與 `signature.world_size`；`metrics.jsonl` 記錄各 rank 的監督 token 數、各卡峰值顯存。只有 rank 0 寫 checkpoint。續跑時保留相同卡數和訓練設定。
- **適用階段**：CPT、SFT、QAT；RL 仍能使用原本的全量雙卡分層，但不支援 DDP，實驗性 MoE 也不支援 DDP。不用自行啟動 torchrun；已有 launcher 才使用 `torchrun --standalone --nproc-per-node=2 ./kai train sft --ddp …`，不要再加 `--nproc`。
- 先用真實長度跑兩步查看峰值顯存與 tokens/s。完整 2B CUDA 性能、實體多卡 NCCL 尚未實測，不會因顯存不足自動改用 LoRA。


Single-process full training can split the decoder over the first two visible GPUs to save memory. When the model fits each GPU, use single-node DDP with `--nproc N` to parallelize CPT, SFT or QAT. Every rank holds a full replica. Check `supervised_tokens_per_rank` for distinct data contributions and `peak_allocated_per_gpu` for per-device peak memory.
