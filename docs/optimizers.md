# Optimizers and learning rates

[Home](../README.md) · **English** · [繁體中文](optimizers.zh-TW.md)

| `--optimizer` | Full-parameter training | When to choose it |
| --- | --- | --- |
| `adafactor` | Default; factored optimizer state for matrices. | Start here if optimizer memory is tight. CPT learning rate defaults to `3e-4`. |
| `muon` | Native [PyTorch Muon](https://docs.pytorch.org/docs/stable/generated/torch.optim.Muon.html) for hidden Linear weights, with AdamW for embeddings, the output head, norms, biases and other parameters. | Compare on the same split and token budget if memory allows. CPT starts at `2e-5`, with PyTorch's `match_rms_adamw` scaling. |
| `adamw` | AdamW for all parameters; two full-size moment buffers. | Use as an unfactored baseline. CPT starts at `2e-5`. |

```bash
CUDA_VISIBLE_DEVICES=0 ./lai train cpt --model Qwen/Qwen3.5-2B --data data/cpt --output runs/cpt-muon \
  --optimizer muon --epochs 1
```

Muon is available for full CPT, SFT and QAT on CPU and CUDA GPUs with native BF16. It can train the MTP hidden projections when `--mtp` is enabled. Adapter runs still use AdamW; full TPU and RL paths keep their existing Adafactor behavior. For CUDA [layer splitting and DDP](multi-gpu.md), each GPU must fit the optimizer state for its partition or replica respectively. Lowering the context length or per-GPU batch size reduces activation memory, not optimizer-state memory.

[FSDP2](multi-gpu.md#fsdp2-shard-weights-gradients-and-optimizer-state) supports all three built-in optimizers for full CPT/SFT. Adafactor combines the factored statistics across shards. Muon keeps momentum sharded but gathers one matrix at a time for orthogonalization, so its update needs extra communication and temporary VRAM. Third-party optimizers need their own DTensor support or a cross-shard update.

<a id="learning-rate"></a>
## Learning-rate defaults

| Stage | Full Adafactor (relative cap) | Full AdamW / Muon | (rs)LoRA AdamW |
| --- | ---: | ---: | ---: |
| CPT | `3e-4` | `2e-5` | `5e-5` |
| SFT | `2e-4` | `1e-5` | `1e-4` |
| QAT | `5e-5` | `5e-6` | `5e-6` |
| RL (exact answers) | `2e-5` | Not supported | `1e-6` |

For the first full dialogue SFT run, keep the default `2e-4` Adafactor cap. If you select `--optimizer adamw` or `--optimizer muon`, the trainer selects `1e-5` automatically. You can omit `--learning-rate` in either case. Lai keeps the configured rate constant across updates; it does not apply a separate warmup or decay schedule. [PyTorch Adafactor](https://github.com/pytorch/pytorch/blob/v2.12.0/torch/optim/_adafactor.py#L348-L356) additionally scales the update by each tensor's weight RMS (with a floor) and its internal relative-step rule. Its cap is not equivalent to the same number in AdamW.


### Published recipes and how they compare

| Reference | Published rate | Why it matters for Lai |
| --- | --- | --- |
| [TAIDE-LX-7B-Chat](https://huggingface.co/taide/TAIDE-LX-7B-Chat/blob/main/README.md), AdamW | CPT `1e-4`; SFT `5e-5` | Same language goal, but about 1M and 256K tokens per update respectively. Those rates are not the default for a much smaller run. |
| [Llama 3.2 1B/3B financial CPT](https://arxiv.org/html/2512.12384#S3.SS3), AdamW | Fixed `5e-6` | A conservative narrow-domain example at model sizes close to Lai; different data and batch. |
| [Qwen2-7B-Instruct full SFT](https://github.com/QwenLM/Qwen3/blob/main/examples/llama-factory/qwen2-7b-full-sft.yaml) / [LoRA SFT](https://github.com/QwenLM/Qwen3/blob/main/examples/llama-factory/qwen2-7b-lora-sft.yaml) | Full `1e-5`; LoRA `1e-4` | Same starting rates as Lai's AdamW paths; Qwen's examples use warmup and cosine decay, so the training schedules still differ. |
| [SmolLM3-3B SFT](https://github.com/huggingface/alignment-handbook/blob/main/recipes/smollm3/sft/sft.yaml) | Peak `2e-5` | A similarly sized dialogue model; it decays from that peak. Lai uses the lower constant `1e-5` with full AdamW/Muon. |

## What to choose

- **Establish a baseline first.** Use the default Adafactor and record validation loss and peak memory. Adafactor keeps factored matrix statistics. Muon keeps a full momentum buffer for hidden linear matrices and uses AdamW for other parameters.
- **Compare Muon on equal terms.** Keep the train/validation split, token budget and batch fixed, and select a separate output directory. Do not copy the Adafactor rate: the updates use different scales.
- **Resume with unchanged training settings.** A checkpoint requires the same Lai revision, optimizer, rate and data. You may increase `--epochs` or `--max-steps` (an absolute step limit counted from the start). To change optimizer, start CPT from base weights or use `--init-full` when entering the next training stage. Stage transfer carries weights but not optimizer state.
