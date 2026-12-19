# CPT optimizers · 正文續訓優化器

| `--optimizer` | Full-parameter training | When to choose it |
| --- | --- | --- |
| `adafactor` | Default; factored optimizer state for matrices. | Start here if optimizer memory is tight. CPT learning rate defaults to `3e-4`. |
| `muon` | Native [PyTorch Muon](https://docs.pytorch.org/docs/stable/generated/torch.optim.Muon.html) for hidden Linear weights, with AdamW for embeddings, the output head, norms, biases and other parameters. | Compare on the same split and token budget if memory allows. CPT starts at `2e-5`, with PyTorch's `match_rms_adamw` scaling. |
| `adamw` | AdamW for all parameters; two full-size moment buffers. | Use as an unfactored baseline. CPT starts at `2e-5`. |

```bash
CUDA_VISIBLE_DEVICES=0 ./kai train cpt --data data/cpt --output runs/cpt-muon \
  --optimizer muon --epochs 1
```

Muon is available for full CPT, SFT and QAT on CPU and CUDA GPUs with native BF16. It can train the MTP hidden projections when `--mtp` is enabled. Adapter runs still use AdamW; full TPU and RL paths keep their existing Adafactor behavior. For CUDA [layer splitting and DDP](multi-gpu.md), each GPU must fit the optimizer state for its partition or replica respectively. Lowering the context length or per-GPU batch size reduces activation memory, not optimizer-state memory.

## 怎麼選

- **先跑基準**：用預設 Adafactor，記下驗證 loss 和顯存峰值。Adafactor 對矩陣只存分解後的統計量；Muon 對內部線性層矩陣要保留一份完整的 momentum，其餘參數用 AdamW。
- **比較 Muon**：沿用同一組訓練／驗證切分、token 預算與批次，另開輸出目錄。不要直接複製 Adafactor 的學習率；兩種更新的尺度不同。
- **續跑**：同一個 checkpoint 要用同一版程式、優化器、學習率與資料。可增加 `--epochs` 或 `--max-steps`（後者是從原始開始計算的絕對步數上限）。要換優化器，從底模重新開始 CPT，或在進入下一訓練階段時用 `--init-full` 轉入模型權重，不延續 optimizer 狀態。
