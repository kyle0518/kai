# Qwen3.5 architecture comparisons

[Home](../README.md) · **English** · [繁體中文](architecture-lab.zh-TW.md) · [Loop](dual-loop.md)

## Depth-aware Qwen3.5 layouts

KAI trains the text backbone of the [official Qwen3.5 family](https://huggingface.co/collections/Qwen/qwen35). All eight original instruction checkpoints are pinned. Append `-Base` for 0.8B, 2B, 4B, 9B or 35B-A3B. The planner can inspect these shapes offline. Use the original weights. Prequantized FP8, GPTQ, GGUF and vision training are outside this path. The internal `dense` setting means a single pass through the native backbone. MoE retains the router and all experts, and the memory budget includes every expert.

```bash
./kai plan cpt --model Qwen/Qwen3.5-4B --loop --ple --gated-residual --mtp
```

Layer numbers below start at zero. By default Loop repeats two central **four-layer cores** (8 layers total), preferring the earlier interval when the remaining groups cannot be split evenly. `--loop-layers N` changes the fresh central width: N must be a multiple of 4 and at least 8, and must leave at least one complete four-layer group before and after the core. The two cores remain A→A→B→B with two independent gates; if N contains an odd number of groups, B receives the extra group. Second-pass cache slots follow the physical layers, so a depth-D model with width N has D+N logical visits and cache slots.

For fresh Dense layouts, PLE writes once per site after the first visit at the three segment boundaries: L0, the core start S, and the core end S+N. Thus the default Dense sites are 0, 8, 16 (24 layers), 0, 12, 20 (32), and 0, 28, 36 (64). Override with one-based `--ple-groups`, e.g. `1,4,6` for the 4B default. Continued training retains the saved architecture interval and PLE index; old indexes are never moved to the new defaults. Legacy family placement remains unchanged.

| Qwen3.5 | Depth | Loop A | Loop B | PLE | Loop visits |
| --- | ---: | --- | --- | --- | ---: |
| 0.8B / 2B | 24 | 8–11 | 12–15 | 0, 8, 16 | 32 |
| 4B / 9B | 32 | 12–15 | 16–19 | 0, 12, 20 | 40 |
| 35B-A3B | 40 | 16–19 | 20–23 | 0, 12, 28 | 48 |
| 122B-A10B | 48 | 20–23 | 24–27 | 0, 16, 32 | 56 |
| 397B-A17B | 60 | 24–27 | 28–31 | 0, 20, 40 | 68 |
| 27B | 64 | 28–31 | 32–35 | 0, 28, 36 | 72 |

For example, `--model Qwen/Qwen3.5-4B --loop --loop-layers 16 --ple` selects A=L8–L15 and B=L16–L23, fresh PLE sites L0/L8/L24, and 48 logical visits. The table shows the default width N=8; it is not a per-size manual table required from the user.

## What to compare

| Variant | What changes | Command-line switch |
| --- | --- | --- |
| Dense | Stock Qwen3.5 text decoder; all parameters train. | Omit `--loop` |
| Loop | Two central variable-length cores each execute twice (8 layers by default). The two write-back gates start at zero. | `--loop`; optional `--loop-layers N` |
| Gated Residual | Adds identity-initialized gates to attention/DeltaNet and MLP residual updates. | `--gated-residual` |
| N-gram PLE | One shared pair of exact bigram/trigram tables. Independent read-outs inject at three sites chosen by depth. | `--ple`; optional `--ple-groups 1,3,5` |
| Recurrent MTP | Train the shared module on a depth sampled once per optimizer update (default: 1–2 extra tokens). | `--mtp`; optional `--mtp-min-depth 2 --mtp-max-depth 3` |

The base architectures are Dense and Loop. The options are separate changes: first test one change against a matched baseline, then test combinations if the individual results justify them. If supplying the correct context fixes a task, improve data or retrieval before adding model depth.

## Run a matched comparison

```bash
./kai train cpt --model Qwen/Qwen3.5-2B --data data/cpt \
  --output runs/cpt-dense
./kai train cpt --model Qwen/Qwen3.5-2B --data data/cpt --loop \
  --output runs/cpt-dualloop
./kai eval --device cuda --model Qwen/Qwen3.5-2B --full-run runs/cpt-dualloop \
  --output runs/eval-dualloop
```

Keep the tokenizer, model revision, split, maximum length, optimizer and GPU budget fixed. Record effective training tokens, peak memory, generation latency and held-out Traditional Chinese quality. A smoke test proves the checkpoint can be saved and reloaded, not that quality improved.

## N-gram PLE placement

The lookup uses the existing tokenizer and only counts training-split token tuples. A hybrid group is three DeltaNet layers plus one full-attention layer. On 2B with the default width, the injection sites are L0, L8 and L16 (zero-based), after the first DeltaNet in groups 1, 3 and 5. Loop group 3 injects after the first visit to L8, not after the repeat. With a custom width, the middle sites move to the actual serialized core boundaries; readers inside a widened core also inject only on its first visit. Two 262,144 × 64 embedding tables plus three separate gates and write-back projections add 35,127,296 parameters (67 MiB BF16 or 134 MiB FP32 weights, excluding the index, optimizer and gradients).

```bash
./kai plan cpt --loop --ple --data data/cpt
./kai train cpt --model Qwen/Qwen3.5-2B --data data/cpt --loop \
  --ple --output runs/cpt-ple
```

PLE stores its index and table dimensions in the checkpoint. A legacy 65,536-row index keeps its original dimensions and L3/L11/L19 sites on resume or stage transfer. Use the same groups for exact resume; a subsequent SFT stage can inherit the index. Resume and same-type stage transfer inherit the exact saved Loop interval when `--loop-layers` is omitted; an explicit width change is rejected rather than silently reusing gates at new boundaries. Evaluation restores the saved PLE branch and Loop layout and keeps generation caches on by default. CUDA two-GPU layer splitting uses serial MP with PLE. See [training stages](training-stages.md) and [MTP](mtp.md) for separate stage and accelerator constraints.
