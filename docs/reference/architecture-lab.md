# Qwen3.5 architecture comparisons

[Home](../../README.md) · **English** · [繁體中文](architecture-lab.zh-TW.md) · [Loop](dual-loop.md)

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
| S₀ | Train one zero-initialized recurrent state per Gated DeltaNet layer alongside the backbone. | `--s0` |
| LastKV | Share the final Full Attention layer’s history and learn a blend for the preceding chunk. | `--lastkv-chunk-size N` |
| Block AttnRes | Read earlier group updates at four-layer boundaries with a zero-initialized gate. | `--block-attnres` |
| ESC | Add the normalized input embedding before each layer’s first visit using a separate scalar initialized to zero. | `--esc` |
| Gated Residual | Adds identity-initialized gates to attention/DeltaNet and MLP residual updates. | `--gated-residual` |
| N-gram PLE | One shared pair of exact bigram/trigram tables. Independent read-outs inject at three sites chosen by depth. | `--ple`; optional `--ple-groups 1,3,5` |
| Recurrent MTP | Train the shared module on a depth sampled once per optimizer update (default: 1–2 extra tokens). | `--mtp`; optional `--mtp-min-depth 2 --mtp-max-depth 3` |

The base architectures are Dense and Loop. The options are separate changes: first test one change against a matched baseline, then test combinations if the individual results justify them. If supplying the correct context fixes a task, improve data or retrieval before adding model depth.

## LastKV

LastKV is part of the full `--kai` architecture in CPT and SFT planning, verification and training. It uses 256 decoder input tokens per chunk. Use `--lastkv-chunk-size N` to override the size or study LastKV on its own. Omitting all architecture flags keeps the Dense baseline. Use the same chunk size on resume and transfer from CPT to SFT.

KAI implements the [LastKV authors’ reusekv variant](https://zefancai.com/en/blog/lastkv/). Each layer uses its own causal attention within the current chunk. For the previous complete chunk, a learned gate per receiving layer and KV head blends local and final-layer KV, initially in equal proportions. Older chunks use the last layer’s post-RoPE keys and corresponding values directly. Gated DeltaNet keeps its convolution tail and recurrent state per logical visit. Gradients cross chunk boundaries. Packed samples have independent histories and use segmented execution. Leave native VarLen overrides unset. During evaluation/generation, masked padding is removed independently for each row before updating its LastKV/GDN state, including left-padded batches. To exercise the complete architecture and cross a real LastKV boundary in one optimizer update, use `./kai smoke --kai --optimizer mix` (or `%kai smoke --kai --optimizer mix` in a notebook). A completed smoke must update a LastKV gate; it does not establish model quality.

For a single device with uniform KV widths, let F be the number of Full Attention visits, T the context length and C the chunk size. At a complete chunk boundary, inference stores `T + (F − 1) × C` KV pairs per head in place of `F × T`. An open chunk also holds local KV for each visit. This count excludes GDN, weights, device replicas and tensors retained for backward. Attention still reads every past position.

Run [the cost comparison](../guides/verify.zh-TW.md#lastkv), then compare late-context loss and cross-chunk retrieval on held-out examples after training on identical data and token budgets. The cache supports KAI PyTorch evaluation. Speculative rollback, native ARM inference and standard GGUF export are currently unsupported.

## S0

`--s0` adapts the initial-state design of [S₀ Tuning](https://arxiv.org/abs/2604.01168). The paper freezes the backbone. KAI jointly trains the backbone and `linear_attn.kai_s0` during full CPT or SFT. This option defaults to off. Each physical Gated DeltaNet layer learns a zero-initialized matrix of shape (value heads, key head dimension, value head dimension). Convolution and full attention keep their original initialization.

Every independent training window or new request starts from these learned weights. Loop visits share the starting value and maintain independent histories. Cached continuation uses the existing state without extra per-token matrix operations. No chat content passes between requests.

| Model | GDN layers | Added parameters | BF16 weights | FP32 weights |
| --- | ---: | ---: | ---: | ---: |
| 0.8B | 18 | 4,718,592 | 9 MiB | 18 MiB |
| 4B | 24 | 12,582,912 | 24 MiB | 48 MiB |

Use with or without Loop. Resume requires matching switches. For CPT to SFT transfer, keep `--s0` to inherit learned states, add it to start from zeros or omit it to remove them. Supports full CPU/CUDA training and PyTorch inference. TPU, QAT, RL, native ARM and stock GGUF export remain unsupported. Traditional Chinese dialogue quality needs separate evaluation.

```bash
./kai plan cpt --model Qwen/Qwen3.5-0.8B --loop --loop-lora --s0
```

## Block AttnRes

`--block-attnres` is KAI's lightweight adaptation of [Attention Residuals](https://arxiv.org/abs/2603.15031). It retains pretrained residuals and reads only before the first visit to L4, L8, L12 and subsequent group starts (zero-based). Each token attends to its original embedding and the net update of each previous four-layer group (exit minus entry). Loop revisits skip boundary attention. A boundary after a core sees the merged result. ESC runs after the boundary write.

Each boundary owns a query vector q and a scalar g. Compute `q · RMSNorm(s)` for each source s, take a softmax over depth and add the weighted sum of raw sources scaled by `tanh(g)` to the residual. Both start at zero. The gate learns first, then the query. This adds 5 reads and 5,125 parameters for 0.8B, or 7 reads and 17,927 parameters for 4B. Source tensors live for one forward pass. KV and DeltaNet cache slot counts stay unchanged.

Supports full CPU/CUDA CPT and SFT, PyTorch evaluation and benchmarks. Keep the switch on resume. During CPT to SFT transfer, keep it to inherit weights, add it to start at zero or omit it to drop the module. Use `--parallelism mp` for a two-device split. MP pipeline, QAT, RL and stock GGUF export are unsupported.

```bash
./kai plan cpt --model Qwen/Qwen3.5-0.8B --loop --loop-lora --block-attnres
```

## ESC

`--esc` reuses the input token embedding and applies RMSNorm without affine weights once per forward pass. Before physical layer i first runs, KAI computes `h = h + α[i] × RMSNorm(embedding)`. Loop skips this step on the second visit. PLE keeps its own dynamic gates and writes phrase features after the selected layers.

The coefficients in `model.kai_esc` start at zero. ESC adds 24 parameters to 0.8B and 32 to 4B. Resume requires the same switches. For CPT to SFT transfer with `--init-full`, keep `--esc` to inherit the coefficients, add it to start at zero, or omit it to drop them.

Compare Dense, `--esc`, `--ple` and `--esc --ple` on 0.8B with identical Traditional Chinese data, seed, training tokens and evaluation prompts. Measure held-out conversation quality, validation loss and decode speed at matched context lengths.

Add `--probe-writes` to `./kai eval --full-run …` to save ESC coefficients and per-layer ESC and PLE update RMS in `full/writes.json`. This diagnostic uses the first prompt in a separate pass outside generation timing. It describes that prompt only.

ESC supports full CPT and SFT on CPU or CUDA and PyTorch evaluation. For two-device layer splits use `--parallelism mp`. MP pipeline, QAT, RL and stock GGUF export are unsupported. Quantized 4B CPU throughput requires a separate test on an ESC-capable runtime.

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

PLE stores its index and table dimensions in the checkpoint. A legacy 65,536-row index keeps its original dimensions and L3/L11/L19 sites on resume or stage transfer. Use the same groups for exact resume; a subsequent SFT stage can inherit the index. Resume and same-type stage transfer inherit the exact saved Loop interval when `--loop-layers` is omitted; an explicit width change is rejected rather than silently reusing gates at new boundaries. Evaluation restores the saved PLE branch and Loop layout and keeps generation caches on by default. CUDA two-GPU layer splitting uses serial MP with PLE. See [training stages](../guides/training-stages.md) and [MTP](mtp.md) for separate stage and accelerator constraints.
