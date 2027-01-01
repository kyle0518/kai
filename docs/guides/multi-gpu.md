# Single GPU, layer splitting, DDP, FSDP2 and context parallelism

[Home](../../README.md) · **English** · [繁體中文](multi-gpu.zh-TW.md)

[Loop](../reference/dual-loop.md) keeps each variable-length core and its gate on one device and can use a dedicated stage pipeline. Compare it with serial MP using `kai bench-train` on your GPUs; use the same `--loop-layers N` on both sides of a comparison.


KAI uses the first visible GPU by default. It does not split the model or turn on DDP merely because more GPUs are visible. Choose the devices with `CUDA_VISIBLE_DEVICES`, then choose a training mode:

| Situation | Mode |
|---|---|
| The model fits on one GPU | Use the default single-GPU mode without a multi-GPU flag. |
| A full model exceeds one GPU | Use `--parallelism mp` to place contiguous groups of layers on multiple GPUs. |
| A full replica fits on each GPU and you want higher throughput | `--parallelism ddp` starts DDP; optionally add `--nproc N`. Each GPU keeps a separate full replica and processes a different part of the data before gradients are synchronized. DDP does not pool GPU memory. |
| One long sequence dominates memory | Try `--parallelism cp` for dense CPT. Use `cp-fsdp2` to shard model state as well. |

```bash
# Split one full model across two GPUs
CUDA_VISIBLE_DEVICES=0,1 ./kai train cpt --model Qwen/Qwen3.5-2B --data data/cpt --output runs/cpt-split \
  --parallelism mp

```

### Multi-GPU layer splits and pipelines

Full CUDA CPT and SFT support `--parallelism mp-pipeline`. Each GPU owns a contiguous layer range. GPU 0 also owns the embeddings, final norm and vocabulary projection. The pipeline keeps at most the smaller of the GPU count and gradient accumulation count in flight. Use at least two accumulation steps. Use serial MP with token batching, MTP, PLE, ESC or Block AttnRes.

Direct MP training uses visible GPUs up to the number of independent layer groups. Set `--mp-size N` to limit the width. Plan uses available VRAM, SM count and GPU peer access to select placements for throughput trials. Keep the emitted `CUDA_VISIBLE_DEVICES` order and `--mp-cuts`. For example, `--mp-cuts 6,14` starts the second and third stages at zero-based layer indices 6 and 14.

```bash
./kai plan cpt --data data/cpt --optimizer mix --goal throughput
./kai verify cpt --focus mp --optimizer mix --mp-size 3 --mp-cuts 6,14

# Use two replicas for higher throughput
CUDA_VISIBLE_DEVICES=0,1 ./kai train cpt --model Qwen/Qwen3.5-2B --data data/cpt --output runs/cpt-ddp \
  --parallelism ddp --nproc 2 --gradient-accumulation 8
```

- Layer splitting and DDP are mutually exclusive. Each repeated variable-length core in Loop stays on one GPU; split only outside those cores. For a custom launcher use `torchrun --standalone --nproc-per-node=2 ./kai train cpt --parallelism ddp …` without `--nproc`. Use an exact commit SHA for a custom Hub revision under torchrun.
- The DDP batch per update is GPUs × per-GPU batch × accumulation steps. The example uses two GPUs with eight accumulation steps each to match one GPU with 16.
- In `run.json`, pinned splits record `cuda-layer-split-v2`, the width and the cuts. Resume restores the layout and accepts legacy two-GPU v1 checkpoints. DDP records `hardware.backend=nccl` and `signature.world_size`; `metrics.jsonl` also reports per-GPU peaks. Only rank 0 saves checkpoints. For an exact resume, keep the same mode and number of GPUs.


`train` uses one device if you omit `--parallelism`. Choose `ddp`, `fsdp2`, `mp` (serial) or `mp-pipeline` (pipelined). DDP and FSDP2 use two local workers by default; change that with `--nproc N` or use your own `torchrun`. MP uses one process with at least two GPUs. Older scripts keep working, but `plan` only emits the new syntax. Use `./kai plan --parallelism fsdp2 --nproc 2` to check one specific strategy without switching it.

<a id="plan-before-training"></a>
## Plan before training

Run `./kai plan cpt --data data/cpt --optimizer mix`. Plan honors a pinned optimizer, context and execution settings. Trials use random weights and token IDs. Prepared data supplies real example lengths. Without data, Plan uses fixed-length synthetic examples.

- **`--goal auto` (default)** uses throughput with benchmarking enabled and fit with `--no-benchmark`.
- **`--goal fit`** Start here if you’re not sure the run fits or you want to keep other GPUs free. Within the same precision, it tries one GPU first, then layer splitting or FSDP2.
- **`--goal throughput`** compares aggregate supervised tokens per second. An asterisk marks the recommended run.

1. **Estimate.** Check VRAM and headroom on every GPU for single, DDP, FSDP2, serial MP and pipelined MP. Use layer work, pipeline fill, peer access, padding and microbatch capacity to order trials. If standard CE cannot fit, start with a large fitting chunk and keep a smaller one in reserve for OOM. Unpinned BF16/FP32 CPT trials include installed Liger automatically.
2. **Screen (quick by default).** Run an isolated warmup and two timed updates on a credible representative. Use a common short update (roughly 4,096 token positions, subject to legal rank/batch/pipeline sizes and explicit workload pins), keeping the longest available sampled row. Admit another strategy when its compute, capacity or observed failure justifies testing it. Optional capacity trials advance to a nearby legal batch rather than the largest estimated fit; a clearly slower family or poor safety clearance can defer them. If a safely fitting nearby batch of the measured leader was excluded only by the short specimen, Quick can enlarge the common specimen once, at most doubling the sampled rows, and compare just the leader and that challenger again. Never rank unlike workloads or infer throughput solely from an estimate. Failed trials cannot win; repeated shared startup or resource failures do not justify reopening every equivalent recipe. Thorough search explores a wider staged shortlist.
3. **Recheck.** Quick verifies the provisional winner without a timing cache. A credible noisy rival can get one matched recheck with the winner; large noisy differences are not called near ties. Small differences prefer observed memory clearance and verified evidence. When a single microbatch missed an actual accumulation-dependent optimization, the selected layout gets a two-microbatch control and prioritizes an FSDP communication or H2D-overlap comparison. Only the selected fixed-batch recipe then witnesses the actual configured update (one warmup and one timed update, unless the full work was already measured or the extra work is deferred); its measured rate informs the ETA rather than ranking it against shorter screens. A failed actual update invalidates that recipe, with a bounded alternate verification instead of a new sweep. Automatic compiler and checkpoint I/O sweeps remain deferred; explicitly requesting `--compile auto` enables compiler comparisons. Thorough mode retains reverse-order matched finalist rechecks, full-update escalation and its wider execution menu. Charge extra warmup against expected savings. There is no default total elapsed-time cap; use `--budget-seconds` to set one explicitly.

**Conservative deferrals.** For the same devices, precision, CE, fixed workload and feasible activation options, DDP may keep FSDP2 or serial MP as backups when there is extra VRAM headroom and neither layout opens a new capacity or kernel option. CP and CP-FSDP2 use the same matched-rule comparison. Equivalent GPU placements, redundant CE tile sizes, and grouping without any padding benefit or distinct kernel may also be deferred. Distinct GPU capabilities, pipeline overlap, sequence partitioning, larger feasible batches, and memory-saving combinations stay eligible. If the preferred worker fails, exceeds its memory allowance, or cannot improve on a matched single-GPU control, the relevant backup can return under the original budget. Once a measured no-recompute recipe has ample room, additional standalone recomputation or offload is held for memory rescue; identical recipes are not rerun. Explicit layout settings take precedence. The report counts deferrals and restorations and gives their reasons; **an unmeasured backup has not been proven slower**.

Serial MP activation offload does not receive speculative VRAM credit. A near-fit candidate within the chosen process-wide pinned-memory cap can enter a bounded live probe only when persistent state, safety margin and host RAM permit it. Timed transfers and measured GPU peaks must confirm the result.

In thorough search, when two close CPT finalists share a larger training batch than the screening batch, Plan checks whether it can time both at the real accumulation depth. The slower trial must reach 85% of the leader's throughput, or 75% if a pipeline is involved. With sufficient budget, `Full update` measures two or three updates per finalist on matching examples. Full and short updates have separate statistics. Plan can defer a single-GPU control, serial MP or larger microbatches on a tested layout if another launch would leave too little time for the pair. When the pair is too expensive, the terminal shows the estimated cost and remaining seconds. An incomplete pair cannot establish a speedup. Use `--global-batch-size 16` to require the same 16 examples per update from the start.

A single GPU can win when communication outweighs parallel work. Plan may time it as a baseline and reports the fastest measured multi-GPU rate relative to it for matched work. Under a tight budget, the recheck can take priority over this baseline.

For timed CPT throughput searches with automatic chunk size, Plan checks 64 and then 32 rows if the regular CE options down to 128 cannot fit a placement. It stops at the first size that fits the safety margin. Only a successful training trial can recommend that size. Use `--logit-chunk-size N` to pin it.

The default global update starts at 16 times the initial microbatch size, rounding 16 up to a multiple of the GPU count. Trials can use shorter updates. Use `--global-batch-size 16` to target 16 examples in both trials and training. With `--gradient-accumulation` pinned, layouts can have different global batch sizes.

**`--search thorough`** retains the broader staged policy: at most two representative recipes per distinct physical GPU/parallel strategy. A bounded capacity round keeps the largest fitting fixed batch, one useful packing envelope and a distinct memory/kernel path; the measured leader gets up to four recipe refinements, and the runner-up gets up to two. Only a memory-safe or distinctly different rescue is tried when a base control fails; a successful rescue can reopen its capacity round once. An actual OOM defers same-or-larger fixed-batch/tile recipes on the identical memory path. Failed controls can restore up to three additional backups per strategy. Explicitly requested CE comparisons can add one independent probe each. These are count limits, not time caps. The report separates estimated and retained options from planned and actually attempted rounds, and identifies unmeasured deferrals. An explicitly pinned layout or execution option is never replaced by an alternative. A measured winner is the best completed comparison, not proof of a global optimum.

Plan has **no total time limit by default**. Set `--budget-seconds 600` only if you want an explicit cap covering all worker startup, warmup, retries, rechecks and compilation. Initial model metadata, dataset inspection and final cleanup are separate. The finite shortlist, conservative deferrals and bounded refinements still apply. After an unsuccessful worker, an untried viable layout family gets priority rather than repeatedly exhausting the same strategy. Each worker has a genuine-progress inactivity watchdog: 900 seconds during startup/warmup and 120 seconds scaled for microbatches during measurement. Override these with `--benchmark-startup-timeout` and `--benchmark-timeout`. Automatic GDN probing has **no separate hard time limit** unless you specify `--gdn-probe-seconds N`. New autotuner candidate progress renews the watchdog; passive stack/CPU heartbeats never do. Before the first successful measurement, a genuine probe timeout permits a reported PyTorch GDN fallback, unless the total budget ran out. Use `--require-gdn-kernels` to forbid that fallback.

Use `--details` for exclusions, per-GPU memory and rechecks. Read `ce_candidates`, `benchmark.search`, `benchmark.finalists` and `recommended_usage` in `--json`. Results apply to this machine, workload and budget. Data loading, competing processes and longer examples can change real training performance.

To estimate how long each measured layout takes with prepared data:

```bash
./kai plan cpt --data data/cpt --goal throughput --epochs 2 --details
./kai doctor --check-ce --loss-backend fused
./kai plan cpt --data data/cpt --goal throughput --compare-fused --json
```

`doctor --check-ce` verifies native CE loss/gradient parity and reports whether Liger can run on each visible GPU. Use `--no-compare-fused` to disable the comparison. Failed fused trials cannot win, and the recommended command contains the measured CE flags.

The estimate divides the real supervised tokens by each layout's measured synthetic-trial speed. CPT counts each next token once (including document endings); SFT counts the answer and its terminator, not the prompt. With `--max-steps`, the estimate follows training's seeded order and per-layout global batch size, so identical update limits may cover different numbers of tokens. No completed trial means no estimate for that layout. These are approximate **optimizer-update times**, excluding setup, validation, checkpoints, and uploads. With `fit`, each rank defaults to two microbatches per trial update and 16 during training. The actual corpus is used only to count tokens, not to run the training trial.

The default is the pinned [Qwen3.5-0.8B instruction model](https://huggingface.co/Qwen/Qwen3.5-0.8B/tree/2fc06364715b967f1860aea9cf38778875588b17). KAI bundles its text dimensions for offline planning; the pinned Base model has the same dimensions and is also available offline for planning. For another compatible Qwen3.5 Hub model, omitting `--revision` resolves the current default-branch commit. The planner reads only the model config at that SHA and pins it in the recommended command. A local snapshot needs no revision. The planner emits a **fresh CPT/SFT** command; it does not infer a layout for older checkpoints or TPU runs. The trainer still runs normal validation.

### Optimizer selection

The planner keeps any named optimizer fixed. With `--optimizer auto`, it prefers [Muon for CPT](https://arxiv.org/abs/2502.16982) on native BF16 hardware or AdamW for SFT when the same type of layout and GPU count fit. It can choose Adafactor when optimizer state is tight. These are planning preferences, not measured quality or training speed for your data. Synthetic trials only compare layouts using the selected optimizer, precision, and window size.

### Mixed precision and TF32

`./kai plan cpt` and `./kai plan sft` detect native BF16 and TF32 on the selected GPUs and include explicit flags in **Recommended usage**. BF16 is preferred for both stages. On cards without native BF16 (such as T4), plan prefers FP32; CPT can suggest FP16 if no safer layout fits, while SFT requires explicit `--mixed-precision fp16`. FP16 can overflow with a BF16-pretrained model even when GradScaler is in use. TF32 affects eligible FP32 operations and is not a smaller storage dtype. For IEEE FP32 on supported CUDA hardware:

```bash
./kai plan sft --data data/sft --mixed-precision off --tf32 off
```

Omitting the flags on `train` keeps the old defaults for existing commands. Use the same effective precision and TF32 settings when resuming a run.

## Long-context CPT

With `cp`, all ranks on one host share one logical batch. Each rank holds part of the sequence. Attention and GDN exchange tokens for heads, process the full context for their heads, then reverse the exchange. Each rank projects its local targets for CE with a global supervised-token denominator. On two GPUs, `--batch-size 1 --gradient-accumulation 4` still processes four examples per optimizer step. `cp-fsdp2` also shards parameters, gradients and optimizer state.

Use fixed batches of dense Qwen3.5 CPT with default RoPE, zero attention dropout and built-in validation. The worker count must divide the query, linear key and linear value head counts. Leave packing, PLE, MTP, LastKV, FP8 and compilation off. CP with FSDP2 requires FP32 or BF16 without CPU offload. Keep the parallel mode and worker count fixed on resume.

```bash
./kai plan cpt --model Qwen/Qwen3.5-0.8B --data data/cpt --optimizer mix --max-length 4096
./kai verify cpt --focus cp-fsdp2 --nproc 2 --max-length 4096 --optimizer mix
```

Plan considers eligible context splits automatically from 4096 tokens. Pin the mode to evaluate shorter sequences. Each layer adds communication. Compare `--focus cp` against a single GPU or `--focus cp-fsdp2` against FSDP2 with equal total supervised work.

## FSDP2: shard weights, gradients and optimizer state

Direct training uses `--fsdp-policy full`. Use `keep` to retain gathered weights through backward, `accumulate` to defer gradient synchronization to the last microbatch, or `keep-accumulate` for both. These variants need extra VRAM. CPU offload requires `full`. Resume inherits the saved policy, with `full` for older checkpoints. Plan tests feasible variants on FSDP2 finalists unless you pin the policy.

[PyTorch FSDP2](https://docs.pytorch.org/tutorials/intermediate/FSDP_tutorial.html) uses per-parameter shards. It all-gathers each active layer for computation and reduce-scatters the gradients. This saves persistent GPU memory but costs communication; it is not necessarily faster than DDP or the two-GPU layer split.

```bash
CUDA_VISIBLE_DEVICES=0,1 ./kai train cpt --model Qwen/Qwen3.5-2B \
  --loop --data data/cpt --output runs/fsdp2-01 \
  --parallelism fsdp2 --nproc 2 --optimizer adamw
```

- Use full Dense/Loop CPT or SFT. FSDP2 supports AdamW (default if omitted), Adafactor, Muon, Lion, and Mix. Model compute uses BF16 if every card supports it natively, otherwise FP32 by default. Muon also automatically switches its own orthogonalization to FP32 if any rank lacks native BF16. FSDP2 does not offer FP16 without a validated sharded GradScaler. It supports [recurrent MTP](../reference/mtp.md) in full CPT/SFT. It cannot be combined with `--parallelism mp`. Both the one-shot `--checkpoint-after` / `--time-limit` and explicit `--stop-after` safety deadline are supported: every rank gathers the sharded checkpoint and stays through rank-0 write/upload, then receives the synchronized upload result. The one-shot timer continues training. Checkpoint-collective failures close the distributed group so peers fail instead of hanging; each rank also writes a `pause-failure-<start>-<step>-rank-<rank>.json` report in the output directory so every rank can include the originating exception. Use `--save-every` and `--max-steps` to control checkpoint frequency and run length.
- With AdamW, add `--fsdp-cpu-offload` only if GPU memory is too tight and the host has enough RAM. It moves shards, gradients and optimizer state to the host between computations; interconnect and CPU overhead can be substantial. For T4 ×2, try `--parallelism mp` first.
- The launcher reports the selected mode. Check `hardware.distribution=fsdp2`, `hardware.sharded_parameters_per_rank` and the measured GPU peaks in `metrics.jsonl`. The completed run writes `summary.json` and `checkpoint.pt`. Checkpoint gathering also needs host RAM and disk space.
- Same-stage resume requires the same code, optimizer, mode, rank count and offload setting. Completed full FSDP2 runs can supply `--init-full` to a fresh SFT phase; only the weights transfer.
