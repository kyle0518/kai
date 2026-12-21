# Qwen3.5-2B architecture comparisons

[Home](../README.md) · **English** · [繁體中文](architecture-lab.zh-TW.md) · [Loop](dual-loop.md)

## What to compare

| Variant | What changes | Command-line switch |
| --- | --- | --- |
| Dense | Stock 24-layer Qwen3.5 text decoder; all parameters train. | `--architecture dense` |
| Loop | The L8–L11 and L12–L15 groups each execute twice. The two write-back gates start at zero. | `--architecture loop` |
| Gated Residual | Adds identity-initialized gates to attention/DeltaNet and MLP residual updates. | `--gated-residual` |
| N-gram PLE | One shared pair of exact bigram/trigram tables. Independent read-outs inject after groups 1, 3, and 5 by default. | `--ple`; optional `--ple-groups 1,3,5` |
| Recurrent MTP | Train the original shared auxiliary module for more than one prediction horizon. | `--mtp`; optional `--mtp-depth 3` |

The base architectures are Dense and Loop. The options are separate changes: first test one change against a matched baseline, then test combinations if the individual results justify them. If supplying the correct context fixes a task, improve data or retrieval before adding model depth.

## Run a matched comparison

```bash
./lai train cpt --model Qwen/Qwen3.5-2B --data data/cpt --architecture dense \
  --output runs/cpt-dense
./lai train cpt --model Qwen/Qwen3.5-2B --data data/cpt --architecture loop \
  --output runs/cpt-dualloop
./lai eval --device cuda --model Qwen/Qwen3.5-2B --full-run runs/cpt-dualloop \
  --output runs/eval-dualloop
```

Keep the tokenizer, model revision, split, maximum length, optimizer and GPU budget fixed. Record effective training tokens, peak memory, generation latency and held-out Traditional Chinese quality. A smoke test proves the checkpoint can be saved and reloaded, not that quality improved.

## N-gram PLE placement

The lookup uses the existing tokenizer and only counts training-split token tuples. A hybrid group is three DeltaNet layers plus one full-attention layer. On the 24-layer 2B layout, group outputs are L3, L11 and L19 at the default sites (zero-based physical indices). Loop group 3 writes PLE once, **after** merging its two visits. Two 65,536 × 64 embedding tables plus three separate gates and write-back projections add 9,961,472 parameters (19 MiB BF16 or 38 MiB FP32 weights, excluding the index, optimizer and gradients).

```bash
./lai plan cpt --architecture loop --ple --data data/cpt
./lai train cpt --model Qwen/Qwen3.5-2B --data data/cpt --architecture loop \
  --ple --output runs/cpt-ple
```

PLE stores its index in the checkpoint. Use the same groups for exact resume; a subsequent SFT stage can inherit the index. Evaluation restores the PLE branch and disables generation caches. CUDA two-GPU layer splitting uses serial MP with PLE. See [training stages](training-stages.md) and [MTP](mtp.md) for separate stage and accelerator constraints.
