# Optimizers and learning rates

[Home](../../README.md) · **English** · [繁體中文](optimizers.zh-TW.md)

| `--optimizer` | Full-parameter training | When to choose it |
| --- | --- | --- |
| `adafactor` | Default; factored optimizer state for matrices. | Start here if optimizer memory is tight. CPT learning rate defaults to `3e-4`. |
| `muon` | Native [PyTorch Muon](https://docs.pytorch.org/docs/stable/generated/torch.optim.Muon.html) for hidden Linear weights, with AdamW for embeddings, the output head, norms, biases and other parameters. | Compare on the same split and token budget if memory allows. CPT starts at `2e-5`, with PyTorch's `match_rms_adamw` scaling. |
| `adamw` | AdamW for all parameters; two full-size moment buffers. | Use as an unfactored baseline. CPT starts at `2e-5`. |
| `lion` | [Lion](https://arxiv.org/abs/2302.06675), a sign update with one full-size momentum buffer. | Uses less optimizer-state memory than AdamW, but more than factored Adafactor for large matrices. CPT starts at `5e-6`. |

```bash
CUDA_VISIBLE_DEVICES=0 ./kai train cpt --model Qwen/Qwen3.5-2B --data data/cpt --output runs/cpt-muon \
  --optimizer muon --epochs 1
```

Muon is available for full CPT, SFT and QAT on CPU and CUDA. If any selected CUDA GPU lacks native BF16, Muon automatically uses FP32 for Newton–Schulz orthogonalization on every device. This uses more temporary VRAM and does not change model mixed precision. Use `--mixed-precision off` if you also want the model to compute in FP32. It can train the MTP hidden projections when `--mtp` is enabled. Lion supports CPT, SFT, QAT, and RL on CPU/CUDA, without requiring native BF16. TPU uses Adafactor; RL supports Adafactor or Lion. For CUDA [layer splitting and DDP](../guides/multi-gpu.md), each GPU must fit the optimizer state for its partition or replica respectively. Lowering the context length or per-GPU batch size reduces activation memory, not optimizer-state memory.

[FSDP2](../guides/multi-gpu.md#fsdp2-shard-weights-gradients-and-optimizer-state) supports all four built-in optimizers for full CPT/SFT. Lion updates each shard locally without gathering weights or momentum. Adafactor combines the factored statistics across shards. Muon keeps momentum sharded but gathers one matrix at a time for orthogonalization, so its update needs extra communication and temporary VRAM. Third-party optimizers need their own DTensor support or a cross-shard update.

<a id="mixed-optimizer"></a>
## Mixed optimizer (`--optimizer mix`)

```bash
./kai train cpt --model Qwen/Qwen3.5-2B --data data/cpt --output runs/cpt-mix --optimizer mix
```

| Parameters | Optimizer | Weight decay | CPT peak LR | SFT peak LR |
| --- | --- | ---: | ---: | ---: |
| Attention and DeltaNet linear matrices | Muon | 0.1 | `2e-5` | `1e-5` |
| MLP matrices | Muon | 0.1 | `2e-5` | `1e-5` |
| MTP internal linear matrices | Muon | 0.1 | `2e-5` | `1e-5` |
| PLE gate and writeback matrices | Muon | 0.1 | `1e-4` | `5e-5` |
| Loop LoRA matrices | Muon | 0.1 | `1e-4` | `5e-5` |
| Token embeddings and LM head | Lion | 0 | `5e-6` | `3e-6` |
| PLE bigram and trigram tables (new) | Lion | 0 | `2.5e-5` | `1.5e-5` |
| PLE bigram and trigram tables (transferred) | Lion | 0 | `5e-6` | `3e-6` |
| Pretrained norms, biases, GDN dynamics and remaining parameters | Lion | 0 | `5e-6` | `3e-6` |
| Loop / residual gates, ESC, Block AttnRes | Lion | 0 | `1e-4` | `5e-5` |
| LastKV blending logits | Lion | 0 | `3e-4` | `1e-4` |
| S0 recurrent initial states | Lion | 0 | `1e-4` | `5e-5` |
| Conv1D | Lion | 0 | `5e-6` | `3e-6` |

Copy [`training/optimizer_mix.json`](../../training/optimizer_mix.json), set each group's `optimizer`, `weight_decay`, and stage-specific `learning_rate`, then pass `--optimizer-config path.json`. The optional `ple_ngrams.trained_learning_rate` is selected only when `--init-full` carries over an existing PLE table. Missing stage rates use the stage's global rate. An explicit `--learning-rate` scales the group peaks by its ratio to the stage's default global rate. Warmup and WSD preserve the group ratios. The run records every active group's peak rate, and the checkpoint stores the effective config so resuming does not require the original JSON.

Fresh mixed-optimizer runs use config version 2. New zero/identity-initialized KAI parameters have their own adaptation groups; pretrained parameters (including cloned second-visit RMSNorms) retain conservative rates. A LastKV logit initialized at zero blends 50/50, and Lion can move it by at most the sum of effective learning rates. These are practical starting rates, not an experimentally established optimum. Version 1 custom JSON and checkpoints retain their original roles, rates and group order; resume never silently upgrades them. For a new stage using the default config, version 2 applies.

`plan` and `bench-train` accept the same flags. The normal default is unchanged. The same FP32 fallback applies to Muon groups in `mix`, including on T4. Planner budgets the extra temporary VRAM without changing the optimizer. Mix does not support TPU, RL or FSDP CPU offload. It does not enable model features.

<a id="learning-rate"></a>
## Learning-rate defaults

| Stage | Full Adafactor (relative cap) | Full AdamW / Muon | Lion |
| --- | ---: | ---: | ---: |
| CPT | `3e-4` | `2e-5` | `5e-6` |
| SFT | `2e-4` | `1e-5` | `3e-6` |
| QAT | `5e-5` | `5e-6` | `1.5e-6` |
| RL (exact answers) | `2e-5` | Not supported | `5e-6` |

For the first full dialogue SFT run, keep the default `2e-4` Adafactor cap. If you select `--optimizer adamw` or `--optimizer muon`, the trainer selects `1e-5` automatically. You can omit `--learning-rate` in either case. Without a scheduler flag, KAI keeps the configured rate or cap constant. [PyTorch Adafactor](https://github.com/pytorch/pytorch/blob/v2.12.0/torch/optim/_adafactor.py#L348-L356) additionally scales the update by each tensor's weight RMS (with a floor) and its internal relative-step rule. Its cap is not equivalent to the same number in AdamW.


## Automatic Warmup-Stable-Decay (WSD)

```bash
./kai train cpt --model Qwen/Qwen3.5-2B --data data/cpt --output runs/cpt-lion \
  --optimizer lion --wsd
```

`--wsd` enables all three phases described in [MiniCPM](https://arxiv.org/abs/2404.06395). KAI derives the update budget from the prepared data, global batch, accumulation, epochs and optional `--max-steps`. It chooses a linear warmup, holds the peak LR, and uses a cosine decay over the last 10% of planned updates (rounded up), ending at 10% of the peak. For 1,000 updates, KAI chooses 55 warmup, 845 stable and 100 decay updates. For Adafactor this schedule changes the LR cap. Use `--wsd --dry-run` to preview the plan; logs show the phase and LR at each update.

The checkpoint saves the original schedule. Resuming does not restart or stretch it; updates beyond the original decay end stay at the final LR. RL can only estimate an upper bound on updates before rollouts; equal-reward groups do not advance the schedule, so an RL run may end before decay completes.

### Published recipes and how they compare

| Reference | Published rate | Why it matters for KAI |
| --- | --- | --- |
| [TAIDE-LX-7B-Chat](https://huggingface.co/taide/TAIDE-LX-7B-Chat/blob/main/README.md), AdamW | CPT `1e-4`; SFT `5e-5` | Same language goal, but about 1M and 256K tokens per update respectively. Those rates are not the default for a much smaller run. |
| [Llama 3.2 1B/3B financial CPT](https://arxiv.org/html/2512.12384#S3.SS3), AdamW | Fixed `5e-6` | A conservative narrow-domain example at model sizes close to KAI; different data and batch. |
| [Qwen2-7B-Instruct full SFT](https://github.com/QwenLM/Qwen3/blob/main/examples/llama-factory/qwen2-7b-full-sft.yaml) | `1e-5` | Same starting rates as KAI's AdamW paths; Qwen's examples use warmup and cosine decay, so the training schedules still differ. |
| [SmolLM3-3B SFT](https://github.com/huggingface/alignment-handbook/blob/main/recipes/smollm3/sft/sft.yaml) | Peak `2e-5` | A similarly sized dialogue model; it decays from that peak. KAI uses the lower constant `1e-5` with full AdamW/Muon. |

## What to choose

- **Establish a baseline first.** Use the default Adafactor and record validation loss and peak memory. Adafactor keeps factored matrix statistics. Muon keeps a full momentum buffer for hidden linear matrices and uses AdamW for other parameters.
- **Compare Muon on equal terms.** Keep the train/validation split, token budget and batch fixed, and select a separate output directory. Do not copy the Adafactor rate: the updates use different scales.
- **Resume with unchanged training settings.** A checkpoint requires the same KAI revision, optimizer, rate and data. You may increase `--epochs` or `--max-steps` (an absolute step limit counted from the start). To change optimizer, start CPT from base weights or use `--init-full` when entering the next training stage. Stage transfer carries weights but not optimizer state.
