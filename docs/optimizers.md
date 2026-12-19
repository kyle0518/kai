# Optimizers and learning rates · 優化器與學習率

| `--optimizer` | Full-parameter training | When to choose it |
| --- | --- | --- |
| `adafactor` | Default; factored optimizer state for matrices. | Start here if optimizer memory is tight. CPT learning rate defaults to `3e-4`. |
| `muon` | Native [PyTorch Muon](https://docs.pytorch.org/docs/stable/generated/torch.optim.Muon.html) for hidden Linear weights, with AdamW for embeddings, the output head, norms, biases and other parameters. | Compare on the same split and token budget if memory allows. CPT starts at `2e-5`, with PyTorch's `match_rms_adamw` scaling. |
| `adamw` | AdamW for all parameters; two full-size moment buffers. | Use as an unfactored baseline. CPT starts at `2e-5`. |

```bash
CUDA_VISIBLE_DEVICES=0 ./kai train cpt --model Qwen/Qwen3.5-2B --data data/cpt --output runs/cpt-muon \
  --optimizer muon --epochs 1
```

Muon is available for full CPT, SFT and QAT on CPU and CUDA GPUs with native BF16. It can train the MTP hidden projections when `--mtp` is enabled. Adapter runs still use AdamW; full TPU and RL paths keep their existing Adafactor behavior. For CUDA [layer splitting and DDP](multi-gpu.md), each GPU must fit the optimizer state for its partition or replica respectively. Lowering the context length or per-GPU batch size reduces activation memory, not optimizer-state memory.

<a id="learning-rate"></a>
## Learning-rate defaults · 學習率預設

| Stage | Full Adafactor (relative cap) | Full AdamW / Muon | (rs)LoRA AdamW |
| --- | ---: | ---: | ---: |
| CPT | `3e-4` | `2e-5` | `5e-5` |
| SFT | `2e-4` | `1e-5` | `1e-4` |
| QAT | `5e-5` | `5e-6` | `5e-6` |
| RL (exact answers) | `2e-5` | Not supported | `1e-6` |

For the first full dialogue SFT run, keep the default `2e-4` Adafactor cap. If you select `--optimizer adamw` or `--optimizer muon`, the trainer selects `1e-5` automatically. You can omit `--learning-rate` in either case. Kai keeps the configured rate constant across updates; it does not apply a separate warmup or decay schedule. [PyTorch Adafactor](https://github.com/pytorch/pytorch/blob/v2.12.0/torch/optim/_adafactor.py#L348-L356) additionally scales the update by each tensor's weight RMS (with a floor) and its internal relative-step rule. Its cap is not equivalent to the same number in AdamW.

如果目標是繁中多輪對話，先用**全量 SFT 的預設**，不需要自己掃學習率。用 Adafactor 就是相對步長上限 `2e-4`；改用 AdamW 或 Muon 時會自動用 `1e-5`。不要把 Adafactor 的數值手動帶過去。

### Published recipes and how they compare · 公開配方為什麼不照抄

| Reference | Published rate | Why it matters for Kai |
| --- | --- | --- |
| [TAIDE-LX-7B-Chat](https://huggingface.co/taide/TAIDE-LX-7B-Chat/blob/main/README.md), AdamW | CPT `1e-4`; SFT `5e-5` | Same language goal, but about 1M and 256K tokens per update respectively. Those rates are not the default for a much smaller run. |
| [Llama 3.2 1B/3B financial CPT](https://arxiv.org/html/2512.12384#S3.SS3), AdamW | Fixed `5e-6` | A conservative narrow-domain example at model sizes close to Kai; different data and batch. |
| [Qwen2-7B-Instruct full SFT](https://github.com/QwenLM/Qwen3/blob/main/examples/llama-factory/qwen2-7b-full-sft.yaml) / [LoRA SFT](https://github.com/QwenLM/Qwen3/blob/main/examples/llama-factory/qwen2-7b-lora-sft.yaml) | Full `1e-5`; LoRA `1e-4` | Same starting rates as Kai's AdamW paths; Qwen's examples use warmup and cosine decay, so the training schedules still differ. |
| [SmolLM3-3B SFT](https://github.com/huggingface/alignment-handbook/blob/main/recipes/smollm3/sft/sft.yaml) | Peak `2e-5` | A similarly sized dialogue model; it decays from that peak. Kai uses the lower constant `1e-5` with full AdamW/Muon. |

## 怎麼選

- **先跑基準**：用預設 Adafactor，記下驗證 loss 和顯存峰值。Adafactor 對矩陣只存分解後的統計量；Muon 對內部線性層矩陣要保留一份完整的 momentum，其餘參數用 AdamW。
- **比較 Muon**：沿用同一組訓練／驗證切分、token 預算與批次，另開輸出目錄。不要直接複製 Adafactor 的學習率；兩種更新的尺度不同。
- **續跑**：同一個 checkpoint 要用同一版程式、優化器、學習率與資料。可增加 `--epochs` 或 `--max-steps`（後者是從原始開始計算的絕對步數上限）。要換優化器，從底模重新開始 CPT，或在進入下一訓練階段時用 `--init-full` 轉入模型權重，不延續 optimizer 狀態。
