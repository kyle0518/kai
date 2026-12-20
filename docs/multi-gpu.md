# Single-GPU, layer splitting, DDP, and FSDP2

[Home](../README.md) · **English** · [繁體中文](multi-gpu.zh-TW.md)

[DualLoop](dual-loop.md) keeps each four-layer core and its gate on one device and can use a dedicated stage pipeline. Compare it with serial MP using `lai bench-train` on your GPUs.


Lai uses the first visible GPU by default. It does not split the model or turn on DDP merely because more GPUs are visible. Choose the devices with `CUDA_VISIBLE_DEVICES`, then choose a training mode:

| Situation | Mode |
|---|---|
| The model fits on one GPU | Use the default single-GPU mode without a multi-GPU flag. |
| The model only fits across two GPUs | `--parallelism mp` splits the layers of one full model across the first two visible GPUs, reducing memory required per GPU. |
| A full replica fits on each GPU and you want higher throughput | `--parallelism ddp` starts DDP; optionally add `--nproc N`. Each GPU keeps a separate full replica and processes a different part of the data before gradients are synchronized. DDP does not pool GPU memory. |

```bash
# Split one full model across two GPUs
CUDA_VISIBLE_DEVICES=0,1 ./lai train cpt --model Qwen/Qwen3.5-2B --data data/cpt --output runs/cpt-split \
  --parallelism mp

### Pipeline a two-GPU layer split

On full CUDA CPT/SFT, `--parallelism mp-pipeline` queues at most one additional decoder microbatch on separate streams, then uses one tied LM head and accumulates gradients in the original order. A single microbatch still uses the serial path. Keep `--gradient-accumulation` at two or more, and allow memory for the additional decoder work. The planner accounts for that extra memory and may recommend serial MP instead; control the split candidates with `--parallelism mp-pipeline` or `--parallelism mp`.

# Use two replicas for higher throughput
CUDA_VISIBLE_DEVICES=0,1 ./lai train cpt --model Qwen/Qwen3.5-2B --data data/cpt --output runs/cpt-ddp \
  --parallelism ddp --nproc 2 --gradient-accumulation 8
```

- Layer splitting and DDP are mutually exclusive. Layer splitting supports full-weight CPT, SFT, RL and QAT. DDP supports CPT, SFT and QAT, but not RL or the experimental MoE path. LoopRes supports CUDA layer-split CPT/SFT with all 12 recurrent layers kept on the same GPU; only the boundaries outside the loop can cross GPUs. With your own launcher, use `torchrun --standalone --nproc-per-node=2 ./lai train cpt --model Qwen/Qwen3.5-2B --parallelism ddp …` without `--nproc`. For `torchrun`, pass an exact commit SHA if specifying `--revision`; `--nproc` can resolve a shared tag or branch before the workers launch.
- The DDP batch per update is GPUs × per-GPU batch × accumulation steps. The example uses two GPUs with eight accumulation steps each to match one GPU with 16.
- In `run.json`, layer splitting records `signature.placement=cuda-two-gpu-layer-split-v1`. DDP records `hardware.backend=nccl` and `signature.world_size`; `metrics.jsonl` also reports per-GPU peaks. Only rank 0 saves checkpoints. For an exact resume, keep the same mode and number of GPUs.


`train` uses one device if you omit `--parallelism`. Choose `ddp`, `fsdp2`, `mp` (serial) or `mp-pipeline` (pipelined). DDP and FSDP2 use two local workers by default; change that with `--nproc N` or use your own `torchrun`. MP always uses two GPUs in one process. Older scripts keep working, but `plan` only emits the new syntax. Use `./lai plan --parallelism fsdp2 --nproc 2` to check one specific strategy without switching it.

<a id="plan-before-training"></a>
## Plan before training

Run `./lai plan cpt --data data/cpt` for a fresh full-weight run. Choose the goal based on whether you want to use fewer GPUs or finish sooner:

- **`--goal fit` (default):** Start here if you’re not sure the run fits or you want to keep other GPUs free. Within the same precision, it tries one GPU first, then layer splitting or FSDP2.
- **`--goal throughput`:** DDP has first priority in the estimate when compatible GPUs can each fit a complete replica, then it must actually complete a short training trial. Other eligible multi-GPU layouts at the same precision (serial MP, pipelined MP, FSDP2) also run and can win. Each trial runs one warm-up and two timed optimizer updates on synthetic inputs, measuring total supervised tokens per second across all GPUs. Within 5% of the fastest result, the planner keeps DDP priority if DDP passed, otherwise prefers the simpler layout. When only DDP was requested or only DDP fits, it still runs the trial. The summary gives the reason a layout was not chosen; `--details` includes rates, GPU memory and trial errors.

Before measuring current free VRAM, the planner runs Python garbage collection and frees unused PyTorch CUDA cache in its own process. It cannot release active tensors or another process's cache. A Kaggle `!./lai plan` subprocess cannot clear the parent notebook kernel's cache. Omit `--max-length` to try 2048 tokens and reduce it if needed. An explicit context length and per-device batch size are never changed. The planner estimates the per-GPU VRAM peak from the checkpointed decoder, full-length logits and backward pass, optimizer update, and distributed overhead; it requires extra headroom on every selected GPU. The VRAM check and synthetic trials are not guarantees that your data and pretrained weights will train without issues. The trials do not read your data, download model weights, or write checkpoints, and give each layout separate budgets for setup plus warm-up (300 seconds by default) and measurement (120 seconds, starting after warm-up). Use `--benchmark-startup-timeout SECONDS` or `--benchmark-timeout SECONDS` to adjust them. The live status shows the current phase; the bar counts completed updates, not estimated compilation time. Eligible comparison layouts start their trial once the VRAM estimate passes; there is no separate host-RAM threshold. A reported host RAM allocation failure is shown separately from a CUDA VRAM OOM. Pass `--no-benchmark` to use only the VRAM estimate and layout rules. If the requested settings do not clear the estimate, it reports the closest layout and may suggest re-planning with a smaller length or batch. It never silently changes the requested settings or prints a training command that does not clear the estimate. Copy the command at the top under **Recommended usage**. Use `--details` to see per-GPU memory, estimates, and the underlying error and Python/Transformers environment if a short trial fails, or `--json` for machine-readable output (`recommended_usage` contains the command). Use `./lai doctor` to check the training environment.

To estimate how long each measured layout takes with prepared data:

```bash
./lai plan cpt --data data/cpt --goal throughput --epochs 2 --details
```

The estimate divides the real supervised tokens by each layout's measured synthetic-trial speed. CPT counts each next token once (including document endings); SFT counts the answer and its terminator, not the prompt. With `--max-steps`, the estimate follows training's seeded order and per-layout global batch size, so identical update limits may cover different numbers of tokens. No completed trial means no estimate for that layout. These are approximate **optimizer-update times**, excluding setup, validation, checkpoints, and uploads. The short trial defaults to two microbatches per update while training defaults to 16; specify `--gradient-accumulation 16` if you want the trial to match, which makes the trial longer and scales its default measurement timeout. The actual corpus is used only to count tokens, not to run the training trial.

The default is the pinned [Qwen3.5-2B instruction model](https://huggingface.co/Qwen/Qwen3.5-2B/tree/15852e8c16360a2fea060d615a32b45270f8a8fc). Lai bundles its text dimensions for offline planning; the pinned Base model has the same dimensions and is also available offline for planning. For another compatible Qwen3.5 Hub model, omitting `--revision` resolves the current default-branch commit. The planner reads only the model config at that SHA and pins it in the recommended command. A local snapshot needs no revision. The planner emits a **fresh CPT/SFT** command; it does not infer a layout for older checkpoints, TPU or adapter runs. The trainer still runs normal validation.

### Optimizer selection

The planner keeps any named optimizer fixed. With `--optimizer auto`, it prefers [Muon for CPT](https://arxiv.org/abs/2502.16982) on native BF16 hardware or AdamW for SFT when the same type of layout and GPU count fit. It can choose Adafactor when optimizer state is tight. These are planning preferences, not measured quality or training speed for your data. Synthetic trials only compare layouts using the selected optimizer, precision, and window size.

### Mixed precision and TF32

`./lai plan cpt` and `./lai plan sft` detect native BF16 and TF32 on the selected GPUs and include explicit flags in **Recommended usage**. BF16 is preferred for both stages. On cards without native BF16 (such as T4), plan prefers FP32; CPT can suggest FP16 if no safer layout fits, while SFT requires explicit `--mixed-precision fp16`. FP16 can overflow with a BF16-pretrained model even when GradScaler is in use. TF32 affects eligible FP32 operations and is not a smaller storage dtype. For IEEE FP32 on supported CUDA hardware:

```bash
./lai plan sft --data data/sft --mixed-precision off --tf32 off
```

Omitting the flags on `train` keeps the old defaults for existing commands. Use the same effective precision and TF32 settings when resuming a run.

## FSDP2: shard weights, gradients and optimizer state

[PyTorch FSDP2](https://docs.pytorch.org/tutorials/intermediate/FSDP_tutorial.html) uses per-parameter shards. It all-gathers each active layer for computation and reduce-scatters the gradients. This saves persistent GPU memory but costs communication; it is not necessarily faster than DDP or the two-GPU layer split.

```bash
CUDA_VISIBLE_DEVICES=0,1 ./lai train cpt --model Qwen/Qwen3.5-2B \
  --architecture loopres --data data/cpt --output runs/fsdp2-01 \
  --parallelism fsdp2 --nproc 2 --optimizer adamw
```

- Use full Dense/LoopRes CPT or SFT. FSDP2 supports AdamW (default if omitted), Adafactor, and Muon. It uses BF16 if every card supports it natively, otherwise FP32 for AdamW or Adafactor. CUDA Muon requires native BF16 on every rank. FSDP2 does not offer FP16 without a validated sharded GradScaler. It supports [recurrent MTP](mtp.md) in full CPT/SFT. It cannot be combined with `--parallelism mp` or `--time-limit`. Use `--save-every` and `--max-steps` to bound a run instead.
- With AdamW, add `--fsdp-cpu-offload` only if GPU memory is too tight and the host has enough RAM. It moves shards, gradients and optimizer state to the host between computations; interconnect and CPU overhead can be substantial. For T4 ×2, try `--parallelism mp` first.
- The launcher reports the selected mode. Check `hardware.distribution=fsdp2`, `hardware.sharded_parameters_per_rank` and the measured GPU peaks in `metrics.jsonl`. The completed run writes `summary.json` and `checkpoint.pt`. Checkpoint gathering also needs host RAM and disk space.
- Same-stage resume requires the same code, optimizer, mode, rank count and offload setting. Completed full FSDP2 runs can supply `--init-full` to a fresh SFT phase; only the weights transfer. Use the normal `./lai` command in a Kaggle notebook; the generated Kaggle worker does not add FSDP2 flags.
