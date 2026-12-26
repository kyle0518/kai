# Loop: training, decoding and speed measurements

[README](../../README.md) · [繁體中文](dual-loop.zh-TW.md)

See the [family layout table](architecture-lab.md) for all sizes. In the 2B example with the default `--loop-layers 8`, Loop keeps all 24 pretrained Qwen3.5-2B text layers. It runs L0–L7, L8–L11 twice, gate A, L12–L15 twice, gate B, then L16–L23 (zero-based). Each four-layer group has three Gated DeltaNet layers and one full-attention layer. L15 is visited exactly twice.

The ordinary layer residuals are retained. A gate writes back the difference between the first and second visits: x + tanh(a+b⊙RMSNorm(y−x))⊙(y−x). Its two channel-wise vectors start at zero. The two gates are independent. The optional [Block AttnRes](architecture-lab.md#block-attnres) reads the merged result at the next group boundary. Both visits still run at initialization and in inference; the gate does not skip compute. The gates add 8,192 parameters on the 2B backbone. With the default width, appended decode slots 24–27 and 28–31 hold separate second-visit histories: six extra DeltaNet state slots and two extra full-attention KV slots, not extra weight copies.

## Configurable central width

`--loop-layers N` selects the fresh central interval after the model config is read. N defaults to 8, must be a multiple of 4 and at least 8, and must leave one complete four-layer group on both sides. The interval is centered by complete groups, with a tie toward the input. A and B are variable-length cores, not a variable number of gates: an odd group count gives B the extra group. Execution remains prefix → A → A → gate A → B → B → gate B → suffix. Every selected layer has two visits, and cache slots are allocated cumulatively as first visits `[D]`, second A `[N_A]`, then second B `[N_B]`, for D+N total slots.

For example, 32 layers with `--loop-layers 12` select S=8, A=L8–L11 and B=L12–L19, with 44 visits/cache slots and fresh Dense PLE sites L0/L8/L20. Fresh Dense PLE defaults always use L0, S and S+N. Saved checkpoints are different: resume, same-type stage transfer and evaluation reconstruct the exact serialized `architecture.layers`; omitting `--loop-layers` inherits that interval, while explicitly changing width is rejected so old gates are never silently reused at new boundaries. Saved PLE indexes likewise keep their original sites and version.

## Loop LoRA

`--loop --loop-lora` adapts every layer in both cores on the second visit. The default width is eight layers and the default rank is 8 with unit scaling. Other widths follow the actual core boundaries.

| Module | Projections on visit two | Default count |
| --- | --- | ---: |
| 6 DeltaNet layers | `in_proj_qkv`, `out_proj` | 12 |
| 2 full attention layers | `q_proj`, `k_proj`, `v_proj`, `o_proj` | 8 |
| 8 MLPs | `gate_proj`, `up_proj`, `down_proj` | 24 |

Each projection has its own matrices. Visit one computes `Wx` and visit two computes `Wx + B(Ax)`. DeltaNet keeps its existing a, b and z projections. MoE applies MLP adapters only to the shared expert. Training updates the full backbone. A starts random and B starts at zero. Fresh Loop gates also start at zero. The adapters receive zero gradient on the first update. B starts learning once the gate opens, then A can learn.

Fresh runs copy each core layer’s `input_layernorm` and `post_attention_layernorm` for independent training on its second visit. Enabling this at SFT copies the trained CPT weights. Each visit still runs each norm once. Q/K normalization, internal DeltaNet normalization and final normalization stay shared.

At width 8 and rank 8 the 0.8B model adds 1,556,480 LoRA and 16,384 RMSNorm parameters across L8–L15 (1,572,864 total). The 4B model adds 3,489,792 LoRA and 40,960 RMSNorm parameters across L12–L19 (3,530,752 total, zero-based). Cache slots stay unchanged. Merging BA into W would also change the first visit. Use PyTorch checkpoints. Native quantized CPU inference and stock GGUF export remain unsupported.

```bash
./kai plan cpt --model Qwen/Qwen3.5-0.8B --loop --loop-lora
```

Use `--loop-lora-rank R` to set the initial rank. Resume requires the same switches. For CPT to SFT transfer, keep `--loop --loop-lora` to inherit the matrices, add the LoRA flag to initialize new matrices, or omit it to drop adapters and second-visit RMSNorms. Existing adapters retain their saved rank and targets. Legacy unversioned checkpoints keep their attention-only `o_proj` adapters. Version 2 adapts all core layers. Both legacy layouts share RMSNorms across visits. New runs store `loop_lora_version=3`.

## Commands

    ./kai doctor --loop
    ./kai plan cpt --loop
    ./kai train cpt --model Qwen/Qwen3.5-2B --loop \
      --data data/cpt --output runs/dual-cpt
    ./kai train sft --init-full runs/dual-cpt --data data/sft --output runs/dual-sft
    ./kai eval --full-run runs/dual-sft --output runs/dual-eval

Checkpoints retain their architecture. For local --resume keep --loop and the original flags, sources and data; no optimizer conversion. Omit `--loop-layers` to inherit the saved width. When starting SFT with --init-full, --loop retains trained gates or initializes fresh gates on a Dense parent; same-type transfer cannot silently change the core width. Omit --loop to use Dense with the learned text weights. This is not resume. Full CPT/SFT, DDP, FSDP2, split MP and checkpoint evaluation are supported. QAT, RL and TPU are not supported for this architecture.

    ./kai bench-train --model Qwen/Qwen3.5-2B --device cuda --loop \
      --max-length 1024 --batch-size 1 --gradient-accumulation 16 --json runs/dual-speed.json
    CUDA_VISIBLE_DEVICES=0,1 ./kai bench-train --model Qwen/Qwen3.5-2B --device cuda \
      --loop --baseline-loop \
      --baseline-parallelism mp --parallelism mp-pipeline \
      --max-length 1024 --batch-size 1 --gradient-accumulation 16 --json runs/dual-mp-speed.json

For training, the two configurations use matched synthetic batches, separate starts from the same backbone, warm-up and actual optimizer updates. Compare effective tokens/s, step time and per-device peak bytes. These are not quality measurements or a substitute for a run at the user's real batch and hardware settings.

The Loop MP pipeline schedules prefix, suffix and the shared GPU0 head separately, with a two-microbatch decoder window. Either variable-length core and its gate stay on one GPU. Keep the architecture and width fixed on both sides to isolate pipeline performance; `--baseline-loop` inherits the candidate width unless `--baseline-loop-layers` is explicitly supplied. No speedup is assumed: device balance, interconnect and local kernels matter. The default 2B schedule has thirty-two layer executions (+33.3% versus Dense); generally the count is D+N. This is a schedule count, not a VRAM or runtime percentage. Tiny CPU tests cannot establish target GPU speed.
