# KAI command reference

[Home](../../README.md) · **English** · [繁體中文](cli-reference.zh-TW.md)

These tables cover commonly used options. Use `./kai --help`, `./kai chat --help`, `./kai plan --help`, or `./kai train cpt --help` for the full list and current defaults.

<a id="verify"></a>
## GPU ablations with `./kai verify`

Bare `./kai verify cpt` automatically tries the compatible execution-optimization groups on full KAI with `mix`, fitted group layouts, representative mixed-length samples, one warmup, and adaptive two-to-three timed updates per arm. Shared controls have three timed updates. Clearly similar/slower candidates can stop at two (preliminary SCREEN only); promising or uncertain candidates run a third update in the same worker. Explicit `--repeats N` restores full fixed-count measurements and the original default workload; `--examples N` pins sample count. Use `--dense` for the original model or explicit architecture flags for a custom model; the same automatic sweep preserves that architecture. The default groups are `ce checkpoint transfer kernels packing compile`. Independent DDP/FSDP2/MP/CP strategy ablations are not run by default; Plan chooses distributed layouts. Request them with `--checks parallel` or a dedicated `--focus` when needed. Other groups can still use a multi-GPU layout when required by memory. Coverage separates measured matches, FP8 drift, unsupported options, other-layout deferred comparisons, and unfinished comparisons. Time-budget exhaustion does not pass the requested scope. Plan and Train only enable explicitly requested model options. Targeted `--focus` experiments need `--kai` to use the entire backbone. The final benefit diagnosis (also `benefit_diagnostics` in JSON) separates correctness from practical speed/VRAM benefit, highlights measured regressions and otherwise distinguishes no material gain, tradeoffs, uncertain screens and unattended paths. It only interprets existing matched controls; it does not launch more trials or conclude a regression is a software bug.

Retest individual optimizations with `./kai verify cpt --trials streamed compile-block offload-no-recompute`, or omit known-good trials with `--skip-trials NAME ...`. Use `./kai verify --list-trials` for exact names and dependencies (no GPU needed). The selectors are mutually exclusive and can be constrained by `--checks`. Necessary local matched controls are automatically restored; filtered trials are not tested or reported as unsupported. JSON `trial_selection` records the scope, and an explicitly requested trial without a valid comparison does not pass. The same flags work with `%kai` in notebooks. With only `--trials`, compatible single-card groups are balanced together before launching matched controls; explicit `--checks` keeps group ordering. Lane diagnostics report actual examples, decoder lengths, tokens and setup/warmup/timed/phase wall seconds. Screen deltas use the same matched timing prefix, not the longer control’s own-sample rate. No compile payback is extrapolated for a non-material or noisy gain.

When auto layout sees multiple CUDA GPUs and multiple sweep groups, independent groups that fit a single GPU run concurrently on exclusive device lanes. Each lane times its own matched control on that device, with one precision and workload per comparison. Groups that need a multi-GPU layout (including an explicitly requested `parallel` group) run in separate exclusive phases. Explicit `--parallelism single|ddp|fsdp2|mp|mp-pipeline` and focused experiments keep their specified layout. The report shows the lane, GPU indices, precision, input length and local control; do not compare absolute rates across heterogeneous devices. Concurrent trials can still contend for host CPU and I/O; repeat important wins in isolation.

Broad training verification starts at 4096 tokens (and can shorten synthetic workloads if required); focused synthetic diagnostics retain their own test lengths. Run `./kai verify` without a default total time limit; it attempts all applicable comparisons in the selected scope. Add `--budget-seconds N` only if you need a total cap, including worker setup and warmup. The independent `--timeout N` stops a worker after N seconds without genuine progress (default 900); it is not a fixed total trial duration. Optional `--json FILE` saves the evidence. Use `--focus ce` for standard and chunked CE on single GPU and eligible DDP layouts, `--focus long-ce` for one full synthetic sequence on one GPU (default length 2048), or `--focus packing` for grouping and native kernels on one GPU. It measures matched random-weight training updates and checks first-step loss and gradients. CONFIRMED requires a second win with reversed run order. See the [verification guide in Traditional Chinese](../guides/verify.zh-TW.md).

Use `--kai` with CPT or SFT in Plan, Verify and Train. For example, `./kai verify cpt --kai --focus combo --optimizer mix --repeats 3` keeps the entire model including LastKV fixed across execution trials. Only `--kai --focus lastkv` removes LastKV in the control.

### Architecture cost vs execution optimizations

- **Execution:** `./kai verify cpt --kai --json verify.json` keeps the full architecture and its initial weights fixed, compares one training technique at a time, and checks loss/gradient parity alongside peak VRAM and throughput. Inspect `coverage`; skips or incomplete pairs are not evidence of an improvement.
- **Architecture:** `bench-train` loads the same model revision for both arms and runs the same seeded synthetic examples and optimizer-update counts. Omit all baseline model switches for Dense. `--kai` activates the same complete model as `train cpt --kai`, including LastKV. Use an explicit model SHA or unchanged local snapshot for reproducible pairs:

```bash
./kai bench-train --model Qwen/Qwen3.5-0.8B --stage cpt --kai \
  --max-length 1024 --optimizer mix --mixed-precision auto --gdn-kernels off \
  --gradient-accumulation 2 --warmup 1 --repeats 3 --json architecture.json
```

Replace `--kai` with individual model switches to measure their cost against Dense. If one arm uses MTP and the other does not, the default NTP projection chunk is 128 for both; explicitly supplying baseline CE settings can change that. For a marginal ablation within full KAI, retain the other features on the baseline using their `--baseline-*` counterparts (including `--baseline-ple`, `--baseline-mtp`, and `--baseline-lastkv-chunk-size 256`). Loop LoRA requires the corresponding Loop switch on each arm. For serial MP add `--parallelism mp --mp-cuts N` (or comma-separated cuts) from a common feasible Plan layout; use the same devices and precision. If the report says `same_placement`, `same_gdn_backend`, or `same_execution_settings` is false, the cost delta is also affected by placement, kernels or execution settings. `--gdn-kernels off` fixes the reference path; use `--require-gdn-kernels` to require native GDN on both arms instead. Ensure the input spans at least three LastKV chunks to exercise shared history.

Both commands are short synthetic cost comparisons, not model-quality experiments. For quality, train independent Dense and candidate CPT runs from the same base revision over the same prepared split, seed, supervised-token budget, optimizer/LR policy and order, then evaluate both on the same held-out data (for example, `./kai evaluate --checkpoint PATH --validation-config FILE --mode full`). Compare next-token validation loss/perplexity and retained capabilities, not total training loss with MTP enabled. At equal tokens, report GPU time too; equal compute is a distinct comparison.

Use `--focus combo` for a leave-one-out ablation. The default recipe enables chunked CE and alternate checkpointing. For fixed synthetic CUDA trials, Verify estimates VRAM for every arm before choosing a common layout. It can shorten the default length only when both the layout and length are automatic. Pin them with `--parallelism` and `--max-length`. Each control removes one optimization from the same recipe, keeping weights, tokens and device placement fixed. Positive speed and peak savings favor enabling the feature. The overall result compares the combination with all controls disabled. Individual effects need not add up. Use `--ablate checkpoint ce` to run only those removals. Check coverage for OOM or timeouts before interpreting results.

Use [LastKV](architecture-lab.md#lastkv) with `./kai verify cpt --focus lastkv --lastkv-chunk-size 256` to compare training speed, peak memory and evaluation KV storage separately. It checks gradients within each architecture. Loss parity across architectures is not expected.

Run `./kai verify --focus gdn` for two isolated native GDN startup checks with Triton tuning and cache diagnostics. No training weights are allocated. Use `--focus packed-gdn` to compare segmented and native packed GDN training directly with layer checks and tuning diagnostics.

Use `--gdn-kernels off` for a PyTorch-only GDN comparison or `--gdn-probe-seconds N` to adjust the probe budget.

Packed training and Plan share `--varlen-attention` and `--varlen-gdn` with choices `auto`, `native`, and `segmented`. Plan accepts `--benchmark-cache DIR`. Training supports optional `--prefetch-depth N` and `--profile summary`.

Use `./kai verify cpt --checks compile --kai --parallelism single` for isolated matched eager/MLP/block comparisons, or `--focus compile --kai --compile mlp|block` for one scope. For the dense Qwen3.5 text decoder, `mlp` compiles shared tensor-only SwiGLU regions, including Loop's second-visit low-rank projections; `block` adds decoder RMSNorm and gated residual writeback. LastKV chunk/Loop scheduling, native attention/GDN mixers, PLE, MTP, loss and optimizer remain eager. Custom Liger/FP8 operations retain their native paths; an empty compilation scope is rejected. Validation stays eager.

Use `--synthetic-shapes fixed` and `--synthetic-shapes mixed` in separate runs, or `--data DIR` for sampled prepared lengths. Each update repeats the same sampled workload. `--warmup-updates N` applies the same untimed full updates to every arm (default 1, range 1–10); timing and break-even are reported separately. The report includes physical shapes, graph counts, guard failures, graph breaks and actual compiled-region calls/targets, not a percentage of total model FLOPs. A new graph or incomplete tensor-region execution during timing invalidates the trial. Repeat modest speed changes in isolation; longer or different real data can still trigger recompilation.

For CPT, SFT and QAT, `train` accepts `--compile off|mlp|block` on CPU and CUDA. The default is off. Reapply the flag on resume to keep compiling. Module names and checkpoint weights are portable between modes. Floating-point rounding can differ.

With `plan --goal throughput`, `--search quick` is the default. Unpinned workloads start with shorter matched optimizer updates, retaining the longest sampled shape. One nearby batch may receive an enlarged matched control and challenger; Quick does not sweep maximum-capacity batches. It rechecks the provisional winner and at most one credible noisy rival on the same workload. A noisy large rate difference is not a safety tie. Accumulation-dependent communication or transfer tuning needs at least two real microbatches. Only the selected recipe receives an additional full configured update witness (one warmup and one timed update) when this is affordable and not already measured; a larger deferred workload remains a projection, not measured throughput. A genuine full-update failure invalidates that recipe. Failure rescues share a bounded allowance per strategy instead of restarting each retry queue; independent hardware strategies and explicitly requested comparisons remain eligible. Without `--budget-seconds` there is no default total elapsed-time limit. Larger untested batches and runtime variants remain available in thorough search. Use `--search thorough` or explicitly request `--compile auto` to benchmark compiler scopes. A training horizon from prepared data or `--max-steps` is needed to recommend an automatic compiled winner; without it Plan still measures steady-state speed and break-even. Checkpointing, prefetch, FSDP2 communication and compilation share the overall worker budget. Changes must fit each GPU and show a stable speedup that repays extra warmup.

Thorough CPT throughput planning (`--search thorough`) compares compatible execution families without changing the requested model architecture or a pinned setting: standard/chunked/streamed and installed fused/cut CE, native/reference GDN, local FlashAttention and Liger decoder ops, supported FP8 tensorwise/rowwise (Plan-only `--float8 auto`), TF32, selective checkpointing, DDP/FSDP2 communication (including both lookahead depths and AdamW CPU state offload when verified host RAM permits), H2D copies, and prepared-length CPU prefetch. CPU prefetch timings include cached synthetic token decoding; they do not measure the actual corpus disk. If periodic saves occur during the known run and available host RAM, destination disk and remaining budget permit, Plan separately measures a complete synchronous and background checkpoint plus subsequent updates. Use `--prefetch-depth 0`, `--async-checkpoint-mib 0`, or `--float8 off` to pin these off; training defaults are unchanged. The printed `train` command pins the completed measured winner, not an estimate or a claim of a globally exhaustive optimum. The safe automatic mixed-precision/optimizer policies remain distinct from runtime speed switches; FP16 is never silently preferred over safer available precision.

Plan reports destination disk space even with `--no-benchmark`, and will not recommend a command when the estimated retention peak cannot fit. Use `--keep-checkpoints N` to request extra ordinary history or a different `--output` filesystem. A failed write removes only the incomplete temporary file, keeps the last completed checkpoint, and reports the error to all distributed ranks. The estimate does not guarantee quotas or future concurrent disk activity. Separate best checkpoints require additional space; multi-dataset best selection supports at most two ordinary copies to preserve referenced best recovery.

Memory feasibility is evaluated after combining loss, activation storage, compatible attention kernels, packing, placement cuts and replica widths. Narrower CE may unlock additional DDP GPUs; FlashAttention can combine with activation offload or enable no-recompute. If persistent state fits but transient-kernel memory is uncertain, an explicitly configured isolated GPU probe can still be attempted within the budget. Its worker must complete forward/backward/update and confirm actual per-device headroom; an infeasible estimate never becomes a recommendation on its own.


### Command roles and memory options

- `doctor` checks each GPU and its kernels. `--mixed-precision auto` uses native BF16 where supported and FP32 elsewhere. Pass the same `--mixed-precision` as the planned run to check an explicit configuration.
- `doctor` also runs two offline updates of a narrow 24-layer KAI model with `mix` and reference GDN per GPU. It checks ten gradient groups after the zero-initialized Loop gates have learned. `--gpu-smoke` adds checkpoint save, restore and continuation parity. Use `--gpu-smoke off` for environment checks only, `--check-ce` for backend parity and `--output FILE` for an atomic report. The fixtures need no weights or data. `--device cpu --gpu-smoke` runs the portable checks on CPU.
- `doctor --gpu-tests` runs hardware regressions in an isolated process without a default total time limit. Optional `--budget-seconds N` limits the whole suite; `--timeout N` stops a worker without new check progress (default 900 seconds). Select groups in order with `transfer` (async copies), `ce` (gradient and peak memory), `parallel` (two-GPU DDP and pipeline), `attention`, `resume` (native BF16) and `gdn`. Local fixtures need no dataset or weight downloads. Missing optional capabilities appear as skips. Errors, timeouts and a suite with no completed checks return a nonzero exit code. Use `--json FILE` for a report. Run this mode separately from `--gpu-smoke`.
- `verify --focus execution` compares recomputation, prefetch and CPU offload. `verify --focus mp` compares serial and pipelined MP at identical cuts. Recheck affected paths after hardware, precision, kernel or code changes.
- `plan` times training updates, checks per-device memory and estimates warmup payback. Runtime kernel probes and nonfinite guards remain active. Cross-configuration loss and sampled gradient comparisons belong to `verify`.
- `smoke --kai --model MODEL --output DIR` runs a single real full-parameter SFT update with the complete KAI preset, including LastKV. Use `--data DIR` for a reviewed prepared split instead of synthetic examples.
- `restore-run --repo OWNER/PRIVATE_REPO --stage cpt --output DIR` restores a verified completed private-Hub backup for `--init-full DIR`. See [timed runs and recovery](../guides/time-limits.md#restore-a-completed-stage-for-the-next-stage).
- `evaluate --dtype auto --attention-backend sdpa` can reduce validation memory for a trained model. Defaults remain FP32 weight storage and eager attention; hold the settings fixed when comparing losses. Explicit alternate numeric paths do not reuse stored baseline deltas, and the separate capability benchmark uses its own settings.
- `train` defaults to `--activation-checkpointing full`. Use `alternate` for every other layer, `mixer` for attention or GDN only, `mlp` for feed-forward blocks only, `off` to disable decoder recomputation, and `--activation-offload on` independently moves eligible saved activations to pinned CPU memory. Combine `--activation-checkpointing off --activation-offload on` to avoid recomputing the decoder while offloading retained activations. Legacy `--activation-checkpointing offload` means full recomputation plus offload. `--activation-offload-mib` defaults to a 1024 MiB live payload per process; parameter storage, views, unsupported or over-budget saves remain resident. The CUDA allocator's pinned cache and total RSS are not bounded by this payload limit. `--h2d-prefetch on` stages the next microbatch on a CUDA stream. MP pipelines manage their own input transfers. Repeat these options on resume to retain them.
- Throughput planning considers feasible recomputation policies and tests prefetch for multiple microbatches. Automatic saved-activation offload considers eager single-GPU, DDP and serial MP combinations; FSDP2/CP, MP pipelines, FP8 and compilation are not supported with this pool. Plan tests feasible memory-saving combinations before recommending them; no-benchmark estimates do not credit offload. Pin `--activation-offload off` to opt out. Verify compares full+offload and no-recompute+offload against their respective identical recomputation controls and reports pinned peak, actual bytes moved/restored and fallbacks.

<a id="plan"></a>
## Plan: `./kai plan`

The planner picks a layout for the available GPUs and respects an explicit optimizer, precision, context length, or parallelism mode. See [single-GPU, multi-GPU, and synthetic trials](../guides/multi-gpu.md#plan-before-training).

| Option | Default | What it controls |
| --- | --- | --- |
| `cpt` or `sft` | `cpt` | Choose a fresh full-weight training stage. You can omit `cpt`. |
| `--data DIR` | `data/cpt` or `data/sft` | Set the prepared data path. For each successful timed trial, count the supervised tokens here and estimate training-update time. |
| `--output DIR` | `runs/cpt-01` or `runs/sft-01` | If omitted, suggests the first free numbered directory. If supplied and free, uses that exact path; if it already exists, plans the `run-NNNN` child that `kai train` would claim. |
| `--model MODEL` | Pinned `Qwen/Qwen3.5-0.8B` (Instruct) | Specify `Qwen/Qwen3.5-0.8B-Base` for the base model, another compatible Qwen3.5 Hub model, or a local snapshot. |
| `--revision REF` | Built-ins stay pinned; other Hub models use their latest default-branch commit | A Hub commit, tag, or branch can override this. The planner prints the resolved SHA for training. Omit for local snapshots. |
| `--kai` | Off | Enable Loop, Loop LoRA, S₀, Block AttnRes, ESC, gated residual, PLE, MTP and LastKV together. LastKV defaults to 256 tokens per chunk. |
| `--loop` | Off (Dense) | Enable the two repeated central cores for the plan and suggested command. |
| `--loop-layers N` | `8` with `--loop` | Set the fresh central width. N is a multiple of 4, at least 8, and leaves complete groups on both sides; the planner and emitted command use the same width. |
| `--loop-lora` | Off | Requires `--loop`. Apply LoRA to DeltaNet or full attention and the MLP in every core layer on its second visit. Fresh runs also give this visit two independent RMSNorms per layer. |
| `--loop-lora-rank R` | `8` when new | Requires `--loop-lora`. Omit to inherit the saved rank on resume or transfer. |
| `--lastkv-chunk-size N` | `256` with `--kai`, otherwise off | Use LastKV with N decoder tokens per chunk. Changes attention history. Use the same N to resume or transfer. |
| `--s0` | off | Train one zero-initialized recurrent state per Gated DeltaNet layer alongside the backbone. |
| `--block-attnres` | off | Read earlier group updates at four-layer boundaries with a zero-initialized gate. |
| `--esc` | off | Add the normalized input embedding before each layer’s first visit using a separate scalar initialized to zero. |
| `--gated-residual` | off | Apply identity-initialized residual gates on Dense or Loop. |
| `--ple` / `--ple-groups 1,3,5` | off / automatic by depth | Estimate the shared N-gram tables and per-group read-outs; recommend serial MP rather than MP pipeline. |
| `--optimizer {auto,adafactor,adamw,muon,lion,mix}` | `auto` | Prefers Muon for CPT on native BF16 or AdamW for SFT when the same layout fits; can choose Adafactor to save memory. A named optimizer is fixed. |
| `--optimizer-config JSON` | Built-in config | With `--optimizer mix`, set the optimizer, weight decay and learning rates per group. |
| `--mixed-precision {auto,bf16,fp16,off}` | `auto` | Use native BF16 when available. Otherwise prefer FP32; CPT can fall back to FP16 with a warning if needed to fit. For SFT, FP16 is opt-in. |
| `--tf32 {auto,on,off}` | `auto` | Independently allow TF32 for eligible FP32 CUDA operations when the selected GPUs support it. |
| `--goal {auto,fit,throughput}` | `auto` | Defaults to throughput with benchmarks and fit otherwise. Fit favors fewer GPUs. Throughput estimates first, screens promising configurations, then rechecks finalists. |
| `--parallelism MODE` | Unset (automatic) | Pin `ddp`, `fsdp2`, `mp` or `mp-pipeline`. Dense CPT also supports `cp` and `cp-fsdp2`. |
| `--max-length N` | Start at `4096` tokens | Try shorter windows only if no length was specified. |
| `--loss-backend` / `--logit-chunk-size` | `auto` | Timed CPT searches filter CE candidates by precision, installed packages and memory. Pin a backend or a chunk size to narrow the search. |
| `--liger-chunk-mem-const N\|auto` | `auto` | Liger fused CE workspace factor. Auto targets ≤128 projected rows per tile; 1 is legacy. Resumed checkpoints preserve their recorded policy. |
| `--liger-ce-mode {forward,deferred}` | `forward` | Liger forward or deferred gradient schedule. Deferred requires Liger ≥0.8.7, recomputes logits in backward and shares the MTP weight gradient. |
| `--[no-]compare-streamed` | Automatic for CPT | Allow tiled PyTorch gradient precomputation in timed multi-chunk FP32 or BF16 searches with automatic CE. |
| `--[no-]compare-fused` | Auto for CPT | Timed BF16/FP32 CPT plans include installed Liger automatically. An explicit CE or chunk size pins the choice unless you add `--compare-fused`. Use `--no-compare-fused` to disable the extra comparison. |
| `--compare-hybrid` | off | Opt in to experimental FP32 hybrid CE in Plan; requires CUDA, Liger ≥0.8.7 and `--mixed-precision off`. |
| `--batch-size N` | Automatic | Pin examples per GPU. Throughput can test divisors of the global batch when omitted. |
| `--packing {off,bucket,bfd}` | Automatic | Throughput can compare bucketing and packing on prepared lengths. Both `bucket` and `bfd` require `--token-budget`. [Grouping rules](variable-length.md) |
| `--token-budget N` | Unset | Set decoder tokens per microbatch and choose its example count automatically. |
| `--token-budget-scope {rank,global}` | `rank` | `global` divides the requested budget by data-parallel ranks and gradient accumulation. |
| `--packing-shuffle` / `--no-packing-shuffle` | On | Control seeded per-epoch repacking and bin shuffling. |
| `--epochs N` | `1` | Estimate these full passes and include the setting in the suggested command. |
| `--max-steps N` | Unset | Cap optimizer updates. Layouts can process different token counts for the same cap. |
| `--global-batch-size N` | Automatic | Fix total examples per update in trials and training. Only layouts where N is divisible by batch size times data parallel replicas qualify. |
| `--gradient-accumulation N` | Depends on layout | Pin microbatches per rank. Global batches can differ between layouts. Mutually exclusive with `--global-batch-size`. |
| `--warmup` | Off | Pass automatic LR warmup to the recommended train command. Does not change benchmark warmup. |
| `--seed N` | `42` | Match the training shuffle when estimating a capped, partial epoch. |
| `--search {quick,thorough}` | `quick` | Prioritize a usable measured recommendation; thorough compares a broader batch, CE and runtime shortlist. Neither proves a global optimum. |
| `--budget-seconds N` | no total limit | Optional total worker seconds including startup, warmup, retries, rechecks and compilation. Independent per-worker timeouts remain. |
| `--benchmark-startup-timeout N` | `900` | Maximum seconds without genuine setup/warm-up progress. |
| `--benchmark-timeout N` | `120`, scaled for accumulation | Maximum seconds without timed update progress. |
| `--gdn-probe-seconds N` | no hard probe limit | Explicit hard Gated DeltaNet probe cap, independent of the inactivity watchdog. |
| `--fsdp-policy` | Automatic | With `--parallelism fsdp2`, pin `full`, `keep`, `accumulate` or `keep-accumulate`. |
| `--no-benchmark` | Off | Estimate VRAM and skip all synthetic trials. |
| `--details` | Off | Show memory estimates, candidate layouts, and trial diagnostics. |
| `--json` | Off | Print machine-readable output instead of text. |
| `-h` / `--help` | Off | Show help without probing GPUs. |

With token batching enabled and a prepared `train.jsonl` under `--data`, the JSON plan also includes `batching` (the resolved policy) and `batching_metrics` (`packed_batches`, `valid_tokens`, `padding_ratio`, and `packing_utilization` for epoch 0). The suggested command keeps the requested budget, scope, and shuffle setting. Token batching excludes MP pipeline; use one GPU, DDP, FSDP2, or serial MP. See [variable-length packing](variable-length.md) for isolation and validation details.

During Layout trials (stage 4), the live dashboard shows completed worker attempts by phase, the currently queued count (future candidates are adaptive), the provisional measured leader, and the current worker and step elapsed time. Only timed update counts have a known denominator; the search has no fixed overall percentage. A successful terminal or Notebook run removes the dashboard and leaves the final report.

<a id="rl-data"></a>
## RL task data: `./kai rl-data`

Generate or audit offline zh-TW code-update tasks without network access or model calls. Each row contains `family_id`, `prompt`, and a strict JSON-object `answer`; related event sequences stay in the same family.

| Command | Purpose |
| --- | --- |
| `./kai rl-data generate --output PATH --families 40 --variants 2 [--seed 42]` | Write a new `.jsonl` file. Use 2–64 independent families and 1–8 variants per family. Existing outputs are not replaced. |
| `./kai rl-data check --input PATH` | Replay the visible events backwards, independently of the generator, and reject invalid families, duplicate prompts, or wrong answers. |

The generated answers are intended for `./kai train rl --verifier json`. Keep the source JSONL outside the Git checkout, then use `./kai prepare rl` to create the train/validation split.

<a id="train"></a>
## Train: `./kai train`

In Jupyter/Kaggle, from the KAI checkout, initialize the notebook extension once per kernel:

```python
%load_ext training.notebook
```

Then use the same CLI arguments in dedicated cells (replace `!./kai` with `%kai`):

```python
%kai verify cpt --kai
```

Other examples: `%kai doctor`, `%kai plan cpt --data data/cpt`, or `%kai bench-train --model Qwen/Qwen3.5-0.8B`.

The magic uses the existing notebook helper to launch the normal CLI in the checkout's `.venv` if available (otherwise the kernel's Python). It streams logs while running, then clears the cell and renders the report after successful Doctor, Verify, Plan with a recommendation, or Bench-train. Failures retain their diagnostic output; exit codes and requested JSON files are unchanged. For Python code, the underlying helper remains available as `run_in_notebook([...])` from `training.progress_style`.

A real interactive terminal also replaces the visible screen with the same final report on success, without erasing scrollback. Pipes, redirected output, noninteractive terminals, and failed commands are never cleared.

Ordinary `!./kai …` shell cells still stream live logs; they can update a progress row when the frontend supports it, but a shell subprocess cannot reliably clear the whole cell. Use `%kai` for full cell replacement. `plan --json` remains raw JSON. The magic also supports `train`, including FSDP2 / DDP (rank 0 supplies progress), without clearing its training logs. `clean`, `prepare` and `train` keep the same progress bars, final summaries and metrics; `--log-format json` and `metrics.jsonl` are unaffected.

For a fresh full-weight CPT or SFT run, copy the planner's command. If you build the command yourself, specify a model and an output path. If the output directory already exists, a fresh run uses a new `run-NNNN/` child. When resuming or starting from an earlier stage, keep the recorded model source. To reuse an existing output with DDP or FSDP2, let KAI launch the workers. With an external `torchrun`, pass an unused output path.

| Option | Default | How to change it |
| --- | --- | --- |
| `--model MODEL` | None; required for a fresh run | Pick a compatible Qwen3.5 Hub model or a local snapshot directory. Omit when continuing from a KAI checkpoint or a parent run. |
| `--revision REF` | Built-in Qwen models use their pinned commit | Omit for [built-in Qwen3.5 models](architecture-lab.md) and local snapshots. Use it to override a pin or select a revision of another Hub model. Continuing runs inherit their pin. |
| `--resume CHECKPOINT_OR_REPO` | Unset | `--resume runs/cpt-01/checkpoint.pt` or `--resume OWNER/PRIVATE_MODEL_REPO` resumes the **same stage and optimizer state** with the recorded model version. Use the original settings. An existing `--output` directory gets a new `resume-NNNN/` child. |
| `--init-full RUN_DIR` | Unset | `./kai train sft … --init-full runs/cpt-01` starts a **new stage** with the prior weights and recorded base revision, but a fresh optimizer. |
| `--epochs` | `1` full pass | `--epochs 2` runs two passes. |
| `--max-steps` | Unset (no step cap) | `--max-steps 2000` stops at 2,000 total optimizer updates or the epoch limit, whichever comes first. |
| `--max-length` | `4096` tokens | `--max-length 1024` uses shorter windows; resume retains the checkpoint’s recorded length. For [SFT/QAT](../guides/training-stages.md#sft), the limit includes the dialogue history and final answer. |
| `--loss-backend {auto,standard,chunked,fused,streamed,cut,fused-hybrid}` | `auto` | CPU and CUDA default to PyTorch chunks. TPU supports only `standard`. |
| `--liger-chunk-mem-const N\|auto` | `auto` | Liger fused CE workspace factor. Auto targets ≤128 projected rows per tile; 1 is legacy. Resumed checkpoints preserve their recorded policy. |
| `--liger-ce-mode {forward,deferred}` | `forward` | Liger forward or deferred gradient schedule. Deferred requires Liger ≥0.8.7, recomputes logits in backward and shares the MTP weight gradient. |
| `--logit-chunk-size N` | `auto` | Up to 256 supervised positions per projection, or 128 with MTP. Available with `auto`, `chunked` and `streamed`. |
| `--attention-backend` | `auto` (SDPA on CUDA) | Pin `eager`, `sdpa` or a compatible local `flash_attention_2`, `flash_attention_3` or `flash_attention_4`. For packing use `--varlen-attention`. |
| `--fused-ops {torch,liger}` | `torch` | Select Qwen3.5 RMSNorm and SwiGLU for CUDA CPT/SFT independently of CE. Plan also accepts `auto`. |
| `--float8 {off,tensorwise,rowwise}` | `off` | Opt in on supported SM90+ NVIDIA GPUs with BF16, compatible torchao and single-GPU or DDP dense CPT. Converts eligible large projections and keeps FP32 master weights. |
| `--async-checkpoint-mib N` | `0` | Limit extra host snapshot tensors for periodic saves. Oversized saves run synchronously. Plan forwards the flag and excludes writes from timing. |
| `--batch-size` | `1` per GPU | `--batch-size 2` processes two windows at a time per GPU. |
| `--packing {off,bucket,bfd}` | Automatic | New runs with only a budget use buckets. Both `bucket` and `bfd` require `--token-budget`. [Grouping rules](variable-length.md) |
| `--token-budget N` | Unset | Choose each microbatch's example count from decoder-token lengths. Without `bfd`, use padded token-budget batches. |
| `--token-budget-scope {rank,global}` | `rank` | `global` treats the budget as one optimizer step and divides it by data-parallel ranks and gradient accumulation. |
| `--packing-shuffle` / `--no-packing-shuffle` | On | Control seeded per-epoch repacking and bin shuffling. Resume inherits the recorded policy when omitted. |
| `--gradient-accumulation` | `16` batches | `--gradient-accumulation 32` doubles the number of batches per update without raising `--batch-size`. |
| `--optimizer` | `adafactor` for full training | `--optimizer lion`, `--optimizer muon`, or `--optimizer adamw`. See [optimizer settings](optimizers.md). |
| `--optimizer-config JSON` | Built-in config | With `--optimizer mix`, set the optimizer, weight decay and learning rates per group. |
| `--mixed-precision`, `--tf32` | Existing behavior when omitted | Copy the planner's explicit settings. For FP32 without TF32, pass `--mixed-precision off --tf32 off`. |
| `--learning-rate` | CPT: `3e-4` Adafactor relative cap, `2e-5` Muon/AdamW | `--optimizer adamw --learning-rate 1e-5` overrides the AdamW rate. See [defaults by stage](optimizers.md#learning-rate). |
| `--warmup` | Off | Pick a warmup length from prepared data, global batch, accumulation, epochs and the update cap. Logs the chosen length and ratio. |
| `--warmup-steps N` | `0` (off) | Linearly raise LR from `LR/N` on update 1 to full LR on update `N`, then keep it there. Counts optimizer updates, not microbatches. For Adafactor, this ramps its relative-step cap. Omit on `--resume` to continue the checkpoint schedule. |
| `--wsd` | Off | Automatically plan warmup, stable LR and final decay. No manual percentages required. |
| `--skip-bad-batch` | Off (fail fast) | Discard an entire non-finite optimizer attempt, including all accumulated microbatches. Never advance weights, LR or MTP schedule for it. |
| `--max-consecutive-bad-batches N` | `3` | Abort at the Nth consecutive non-finite attempt. Requires `--skip-bad-batch`. |
| `--max-bad-batch-ratio R` | `0.05` | Refuse a skip if cumulative skipped attempts including it exceed R × max(20, total attempts including it). Requires `--skip-bad-batch`; R is in (0, 1]. |
| `--save-every` | `50` optimizer updates | `--save-every 100` writes the rolling checkpoint every 100 updates. The run still saves at the end. |
| `--keep-checkpoints N` | `1` | Retain N ordinary completed checkpoints (CPT/SFT/QAT), including `checkpoint.pt`. Writing requires a separate staged copy. `plan` checks the destination capacity before timing, and `train` rechecks before the first update and each write. |
| `--validation-windows N` | `128` | Maximum validation rows for CPT, SFT and QAT. New runs use deterministic supervised-length quartiles, SHA-256 ordering and proportional largest-remainder allocation, then batch in original row order. The cap, seed, strata, selected-ID digest and selected supervised-token count are part of the resume signature. Legacy CPT resumes keep their saved prefix; legacy SFT resumes keep the complete split. |
| `--validation-config PATH` | Unset (legacy validation) | Opt into [multi-level, multi-dataset validation](validation.md) from YAML. Dataset paths resolve relative to the YAML; Quick defaults to a 3% recurring cost budget and Full to 2%. |
| `--validation-tokens N` | YAML Quick setting | Hard supervised-token cap for Quick validation. Requires `--validation-config` or a resumable validation checkpoint. Over-budget rows are skipped whole. |
| `--eval-batch-size N\|auto` | YAML setting | Validation-only batch size, independent of training. `auto` probes complete transformed batches and falls back to 1 on OOM. The effective value is saved for resume. |
| `--eval-every N` / `--eval-every auto` | `auto` | `auto` measures initial validation and the first three successful optimizer updates, aggregates them with `median` (or `ema`), then chooses an interval targeting about 5% recurring-validation overhead (minimum interval: 1). It recalibrates once after the first completed periodic validation. The interval counts successful updates since the current run started; if it exceeds the remaining run, only initial/final validation runs. `--eval-every 100` validates every 100 updates; `--eval-every 0` disables periodic validation. Initial and final validation still run. Calibration inputs and the resolved interval are recorded in metrics, `run.json` and `summary.json`; periodic rows include `validation_loss`, timing, overhead and `validation_kind="periodic"`. With a validation YAML, `auto` uses the configured Quick/Full budgets; `0` disables both periodic levels. Resume inherits the saved policy when omitted. |
| `--calibration-method {median,ema}` | `median` | Aggregate auto-calibration samples. `ema` uses a fixed smoothing factor of `0.5`; both methods wait for three successful updates. |
| `--save-best` | Off | `--save-best` writes a post-write-verified `checkpoint.best.pt` and atomic `checkpoint.best.json` checksum sidecar when the selected validation score improves. Requires `--eval-every > 0` or `auto`; `summary.json` records raw `best_validation_loss`/`best_step` and the selection `best_score`. Best state is local to each output run. With a validation YAML, only complete, finite, comparable Full results are eligible and `validation.selection` is required. |
| `--best-loss-ema ALPHA` | `0` | With `--save-best`, select by an EMA of validation loss. `0` uses raw loss and `1` is equivalent to raw loss; values between smooth selection only. Raw best loss and step remain authoritative. Requires `--save-best`. Legacy-only; multi-dataset selection uses the raw configured objective. |
| `--keep-best-previous` | Off | With `--save-best`, rotate the replaced best checkpoint and sidecar to `checkpoint.best.prev.pt` / `.json`. A corrupt primary can then fall back to the previous verified best. Multi-dataset validation automatically retains the previous best for ordinary checkpoint recovery. |
| `--restore-best PATH` | Unset | Start from the best weights with a fresh optimizer, scaler and data cursor. For PLE, use `--ple` with the original model and architecture. Omit `--ple-groups` to inherit the saved groups. The trainer verifies and reuses the original n-gram index. The mixed optimizer uses trained PLE rates. `run.json` records the loaded path, SHA-256 and step. Incompatible with `--resume`, `--init-full` and `--dry-run`. |
| `--kai` | Off | Enable Loop, Loop LoRA, S₀, Block AttnRes, ESC, gated residual, PLE, MTP and LastKV together. LastKV defaults to 256 tokens per chunk. |
| `--loop` | Off (Dense) | Enable Loop Transformer. |
| `--loop-layers N` | `8` for a fresh Loop; inherited on resume | Adjust the central width (multiple of 4, minimum 8). Resume and same-type transfer omit it to keep the exact saved interval; an explicit conflicting width is rejected. |
| `--ple` | Off | Enable N-gram gated injection; set reader sites with `--ple-groups`. |
| `--loop-lora` | Off | Requires `--loop`. Apply LoRA to DeltaNet or full attention and the MLP in every core layer on its second visit. Fresh runs also give this visit two independent RMSNorms per layer. |
| `--loop-lora-rank R` | `8` when new | Requires `--loop-lora`. Omit to inherit the saved rank on resume or transfer. |
| `--lastkv-chunk-size N` | `256` with `--kai`, otherwise off | Use LastKV with N decoder tokens per chunk. Changes attention history. Use the same N to resume or transfer. |
| `--s0` | off | Train one zero-initialized recurrent state per Gated DeltaNet layer alongside the backbone. |
| `--block-attnres` | off | Read earlier group updates at four-layer boundaries with a zero-initialized gate. |
| `--esc` | off | Add the normalized input embedding before each layer’s first visit using a separate scalar initialized to zero. |
| `--gated-residual` | Off | Enable layer-level residual gates. |
| `--mtp` | Off | Reuse the pretrained Qwen3.5 MTP block for sequential future-token losses. [MTP settings](mtp.md). |
| `--mtp-min-depth` | `1` | Lower bound of the sampled extra prediction steps. |
| `--mtp-max-depth` | `2` | Upper bound of the sampled extra prediction steps; the supported range is 1–3. |
| `--mtp-depth N` | Unset | Fix the depth instead of sampling. Do not combine with the bounds. |
| `--mtp-weight` | `0.3` when MTP is on | `--mtp --mtp-weight 0.1` reduces the auxiliary loss weight. |
| `--parallelism {ddp,fsdp2,mp,mp-pipeline,cp,cp-fsdp2}` | Unset (one device) | Long-context CPT also supports `cp` and `cp-fsdp2`. See [multi-GPU options](../guides/multi-gpu.md). |
| `--ddp-batched-grad-copy` | Off | Batch gradient copies within reduction buckets in DDP or CP. |
| `--fsdp-prefetch-depth {0,1,2}` | `0` | Keep PyTorch defaults at 0 or prefetch 1 or 2 layers in dense FSDP2 at additional memory cost. |
| `--nproc N` | 2 with multiple processes | Set local worker count for DDP, FSDP2 or CP. MP uses one process with at least two GPUs. Limit the width with `--mp-size N`. |
| `--hf-repo` | `HF_CHECKPOINT_REPO` if set; otherwise no uploads | `--hf-repo OWNER/PRIVATE_MODEL_REPO` enables periodic and final backup and overrides the shell setting. |
| `--hf-upload-every N` | 1 when backup enabled | Upload every N scheduled saves; 0 uploads only on completion, an insurance checkpoint or timed pause. |
| `--wandb-project PROJECT` | `WANDB_PROJECT` if set; otherwise no tracking for a fresh run | `--wandb-project kai-training` enables monitoring. `--resume` reuses the recorded W&B run. |
| `--checkpoint-after` / `--time-limit` | Unset | One insurance checkpoint at the first safe update boundary after the duration; force upload if a private repo is configured, then keep training. |
| `--stop-after` | Unset | Explicitly pause before a wall-time deadline, requiring a private Hub repo. Mutually exclusive with the insurance timer. See [timers](../guides/time-limits.md). |
| `--upload-buffer` | Only with `--stop-after`: min(15m, 20% of limit) | Reserve time for saving and uploading before the explicit stop deadline. |

### RL-only options

`./kai train rl` uses `--max-steps 100`, `--max-length 512`, `--max-new-tokens 32`, `--group-size 4`, `--save-every 10`, `--validation-prompts 32`, and `--eval-every 0` by default. Initial and final greedy validation still run.

| Option | Default | How to change it |
| --- | --- | --- |
| `--verifier {exact,json}` | `exact` | `exact` trims surrounding whitespace and compares text. `json` requires one strict JSON object with unique keys on both sides and compares fields and JSON types. |
| `--probe-groups N` | Unset | Sample up to N distinct training prompts from frozen SFT weights, with no optimizer updates, uploads, time limit, or W&B. Cannot be combined with `--dry-run`, `--resume`, or `--finalize-only`. `--output` is optional; when supplied, `metrics.jsonl` and `summary.json` are written. |
| `--rollout-batch-size N` | `1` | Draw up to N answers concurrently within one group on CPU/CUDA. Must be between 1 and `--group-size`; TPU requires 1. |
| `--max-new-tokens N` | `32` | Per-answer generation budget including the stop token. Must satisfy `2 <= N < --max-length`. |
| `--group-size N` | `4` | Independent samples per training prompt; minimum 2. Equal-reward groups are skipped and consume an attempt but not an optimizer update. |
| `--validation-prompts N` | `32` | Maximum number of greedy validation prompts; minimum 1. |
| `--eval-every N` | `0` | Greedy validation every N successful optimizer updates. Use 0 for initial/final validation only. Unlike supervised training, RL does not support `auto`. |

RL dry-run output includes the verifier, group and rollout batch sizes, maximum groups, `max_sampled_tokens`, and planned optimizer updates. Probe and training summaries aggregate rollout outcomes and token counts without storing prompts or generated text.

With `--warmup`, 100 planned updates use 10 warmup updates, and 1,000 use 55. The fraction tapers as the plan gets longer, with a cap of 1,000 warmup updates. A one-update run uses its normal learning rate. Use `--warmup --dry-run` to preview the choice; `--resume` keeps the original warmup even if you extend the run.

Non-finite loss/gradient normally stops training and saves diagnostics and the latest checkpoint without consuming the failed attempt. FP16 overflow first retries the same examples at lower scale. With `--skip-bad-batch`, a permitted skip consumes a data attempt only. At a safety-limit stop the offending attempt remains unconsumed; investigate `failure.json` (prepared row/window indices and non-finite parameter names) before resuming. Skipped counts and consecutive skips persist in new checkpoints; when resuming an older skip-enabled checkpoint, the unknown previous streak starts at zero, while cumulative skipped count remains intact. W&B uses attempt as the history index, with `optimizer_step`, `skipped` and cumulative skipped counts as separate metrics. If all attempts were skipped, training fails rather than publishing completion. Do not use this option to hide systematic numerical instability.

### Vocabulary projection and cross-entropy

CPT, SFT, QAT and validation score the entire vocabulary. `standard` projects the full target batch in one pass. `chunked` skips right padding, splits supervised positions and retains the global primary token denominator. A single chunk runs directly for regular training. Multiple chunks and MTP training recompute projections during backward to reduce logits memory at extra compute cost. The automatic caps are fixed and do not require benchmarking.

`fused` requires CUDA BF16 or FP32, [Liger Kernel](https://github.com/linkedin/Liger-Kernel) with `accum_dtype` support, and Triton. Timed CPT searches estimate workspace using Liger’s default tiles plus input and weight gradients. Measured peaks must satisfy each GPU’s safety margin. Explicit fused estimates with `--no-benchmark` still allow for a full projection. A new training run launched directly with `auto` still uses PyTorch.

Run `./kai verify cpt --focus long-ce --streamed --fused --cut` on a single long sequence. `streamed` uses PyTorch to compute first-order input and head gradients per tile for FP32 or BF16. It avoids rematerializing projections in backward and retains the full weight gradient. `cut` uses [Cut Cross-Entropy](https://github.com/apple-aiml-research/ml-cross-entropy) on compatible SM80+ CUDA GPUs with BF16, FP32 accumulation and gradient filtering disabled. Use `--focus kernels` to check decoder kernels separately. For opt-in FP8, `--focus float8` reports speed and drift relative to BF16. Check validation quality separately.

`doctor --check-ce` compares loss, hidden-state gradients and tied-head gradients. It lists the status of standard, chunked, streamed, fused and cut. Standard, chunked and the explicitly requested backend must pass. Other unavailable kernels are reported separately.

```sh
./kai doctor --gpu-tests
./kai doctor --gpu-tests transfer ce parallel --budget-seconds 180
./kai doctor --gpu-smoke --output gpu-smoke.json
./kai doctor --gpu-smoke --check-ce --output gpu-smoke-ce.json
./kai doctor --device cpu --gpu-smoke --output cpu-smoke.json
./kai doctor --check-ce
./kai doctor --check-ce --loss-backend streamed --mixed-precision off
./kai doctor --check-ce --loss-backend fused
./kai plan cpt --goal throughput --compare-fused --json
```

The last command compares eligible CE and GPU layouts within the trial budget. Run `recommended_usage` to use the selected backend and chunk size. SFT still requires `--compare-fused` to add Liger as a challenger.

`--resume` inherits the checkpoint policy and rejects changes to the backend, chunk size or recorded Liger version. Omit both flags to keep the original math when resuming older checkpoints.

Run these checks on a GPU where both configurations fit. Compare `losses`, `peak_allocated_bytes_by_device` and `effective_tokens_per_second` in the JSON. To compare two caps, use `--baseline-loss-backend chunked --baseline-logit-chunk-size 128`.

```sh
python -m unittest -v tests.test_linear_ce
./kai bench-train --model Qwen/Qwen3.5-2B --stage cpt --device cuda \
  --max-length 2048 --gradient-accumulation 1 --baseline-loss-backend standard \
  --loss-backend chunked --logit-chunk-size 256 --json ce.json
```

Pass `--lengths` or `--chunks` to `./kai bench-train` for a CE sweep. Omit both for the usual paired comparison. Sweeps default to lengths 1024 and 2048 and chunk size 256. For one length, use `--max-length 1024 --chunks 128 256`. All cases share model and training options. Omit `--baseline-*`, `--loss-backend` and `--logit-chunk-size`. CUDA sweeps use two GPUs by default. For one GPU, add `--parallelism single`. Each update defaults to one microbatch. The terminal shows each trial and a final table of per-device peak GiB, tokens/s, and first loss. Changes are relative to `standard` at the same length. A dash indicates no comparison is available. Add `--json ce.json` to save a running report after each trial.

On two GPUs, this sweep uses pinned Qwen3.5-0.8B, FP32, serial MP, Adafactor and matched synthetic CPT batches. Each length starts with `standard` followed by the requested chunk sizes. A sweep reuses its worker and matching GDN probe results. Each trial reloads the starting weights, resets the seed and creates a fresh optimizer. CUDA OOMs, non-finite updates or an increase in live PyTorch GPU allocations after cleanup trigger a fresh worker for the next trial. The terminal reports setup and warmup times separately. Throughput excludes both. Compare `initial_loss` before any updates, per-device peaks and throughput after warmup. For a half-precision run, add `--mixed-precision fp16`.

```sh
./kai bench-train --model Qwen/Qwen3.5-0.8B --parallelism mp \
  --lengths 1024 2048 --chunks 256 512
```

### Token-budget batching plans

`kai bench-train` accepts the same `--packing`, `--token-budget`, `--token-budget-scope`, and `--packing-shuffle` options, plus `--baseline-*` counterparts. Each JSON result records its `batching` policy and `batching_metrics` when enabled. These are token-only epoch plans over the synthetic lengths, not GPU kernel measurements; timed updates still use the matched legacy fixed batches.

```sh
./kai bench-train --model Qwen/Qwen3.5-2B --device cuda --max-length 2048 \
  --packing bfd --token-budget 4096 --token-budget-scope global --json batching.json
```

`kai doctor` accepts the same batching flags to validate their combinations before probing GPUs.

## Training records and resumption

`--async-checkpoint-mib` allows one frozen CPU snapshot to be written in the background. Transfers and FSDP2 collection remain synchronous. Budget host memory separately for the original state, Python objects and page cache. The next save, consumers of the file and shutdown wait for pending work. The `async_checkpoint` section of `summary.json` records staging and wait times, peak staged tensor bytes and synchronous fallbacks. Background write time can overlap training.

- The output directory contains per-update `metrics.jsonl` and final validation results in `summary.json`. Validation rows report supervised tokens, tokens/second, elapsed time, checkpoint time, wall time and overhead; deferred optional work is marked `periodic_deferred` or `best_checkpoint_deferred`. `summary.json` totals validation/checkpoint time and records calibration inputs, deferrals and the best score. For machine-readable console output, use `--log-format json` or `KAI_LOG_FORMAT=json`.
- With full 4,096-token CPT windows, batch size 1, and 16 accumulated batches, each GPU processes about 64K tokens per update. Check `metrics.jsonl` for the actual counts.
- [Backups and resume](../guides/time-limits.md#retry-or-resume) covers same-stage resume, data checks, and Hugging Face backups. To start SFT from CPT, use [`--init-full`](../guides/training-stages.md#sft), not `--resume`.
- For curves, see [Weights & Biases](../guides/wandb.md); for a local runtime check, see [GPU setup](../guides/environment.md).

## Standalone multi-dataset evaluation

`./kai evaluate` runs Quick or Full validation against a saved KAI checkpoint without creating an optimizer:

```sh
./kai evaluate --checkpoint runs/cpt-01/checkpoint.best.pt \
  --validation-config configs/validation.yaml --mode full \
  --output reports/cpt-01-full --device cuda
```

`--mode quick|full` and `--validation-config` are required. `--batch-size N|auto` controls validation batching, `--max-length N` overrides checkpoint tokenization length, and `--benchmark` runs the YAML capability benchmark. See [multi-dataset validation](validation.md) for the schema, metrics, selection, reports, and resume behavior.

<a id="chat"></a>

## Interactive checkpoint chat

`./kai chat` serves a saved full-parameter KAI checkpoint through an optional Gradio UI. Install the UI dependency separately; training and `./kai chat --help` do not require Gradio:

```sh
uv pip install -r training/requirements-chat.txt
./kai chat --checkpoint runs/sft-01 --device cuda
./kai chat --checkpoint runs/sft-01/checkpoint.best.pt --device cpu --port 7861
```

The command accepts a checkpoint file or run directory. A directory prefers `checkpoint.pt` over `checkpoint.best.pt`. It reconstructs the recorded architecture, PLE index and MTP modules, restores complete FP32 checkpoint weights directly into the selected inference storage precision, and never creates an optimizer. The original base snapshot or pinned Hub revision must remain available for configuration and tokenizer files. Local snapshot and chat-template hashes are checked when recorded by the checkpoint.

| Option | Default | What it controls |
| --- | --- | --- |
| `--checkpoint PATH` | Required | Checkpoint file or run directory. |
| `--device {auto,cpu,cuda}` | `auto` | Use CUDA when available, otherwise CPU. Use `CUDA_VISIBLE_DEVICES` to control which GPUs are visible. |
| `--dtype {auto,fp32,fp16,bf16}` | `auto` | BF16 on supported CUDA GPUs, FP16 on older CUDA GPUs, FP32 on CPU. QAT uses FP32. |
| `--attention-backend {sdpa,eager}` | `sdpa` | Attention backend. |
| `--parallelism {single,dual,auto}` | `single` | Single GPU; optionally shard Dense MLP and vocabulary output across two CUDA GPUs. Auto benchmarks actual generation and selects dual only on a confirmed gain. |
| `--no-prefix-cache` | Off | Disable exact-prefix reuse across turns of the same browser session. |
| `--host HOST` | `127.0.0.1` | Bind address. The default keeps the UI local; use `0.0.0.0` only on a trusted network. |
| `--port N` | `7860` | HTTP port. |
| `--share` | Off | Create a public Gradio share link; enable only for trusted use. |
| `--system-prompt TEXT` | Unset | Prepend a system message to every rendered conversation. |
| `--max-new-tokens N` | `256` | Default UI generation limit, from 1 to 4096. Prompts that would exceed model context are rejected. |
| `--temperature T` | `0.7` | Default UI sampling temperature in `[0, 2]`; `0` selects greedy decoding. |
| `--top-p P` | `0.9` | Default UI nucleus sampling probability in `[0.05, 1]`. |
| `--seed N` | `42` | Seed applied before each generation for reproducible requests. |

Use an SFT checkpoint for dialogue. Responses stream while generating; the launch terminal reports time to first generated token, decode tokens/s and exact reused prompt tokens. Short cold prompts go directly through native generation without an extra prefill; longer conversations retain a completed-message prefix. A request can reuse only an exactly matching token prefix from its own browser session; edits, retry, session switches and cancellation discard incompatible state. With `--parallelism auto` the launch terminal and UI report the selected mode and measured single/dual end-to-end and decode rates if both completed. Auto requires cached-logit and greedy-argmax parity, plus at least 5% improvement with non-overlapping measured trials for both rates. Explicit dual still checks logits but is not a speed guarantee, and the current implementation must first fit the full model on the primary GPU. CPU execution is intended for local tests.

## Evaluation and reviewed release

`./kai eval` accepts `--full-run`, optional `--prepared-data`, and an optional preregistered `--seal`. With `--full-run`, add `--probe-writes` to save ESC and PLE update magnitudes for the first prompt in `full/writes.json`. `--write-seal PATH` writes the current benchmark/decoding protocol without loading Torch or a model. A sealed Studio canary must use paired `base/full` variants, bind the exact prepared manifest, and complete every blind-review label before release.

`./kai release verify|approve|check` verifies the offline chain from a strict two-conversation `kai_sft_export_v3` export through prepared data, completed SFT training, checkpoint checksum, sealed evaluation, and human review. `approve` writes a new immutable receipt; `check` rejects any artifact chain that does not match an approved receipt. See the [SFT Studio guide](../sft-studio.zh-TW.md) for full commands.
