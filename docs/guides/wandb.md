# Weights & Biases training monitoring

[Home](../../README.md) · **English** · [繁體中文](wandb.zh-TW.md)

[Timed runs and checkpoint backups](time-limits.md)

## Enable monitoring

Create a private W&B project, activate the KAI environment, then sign in:

```bash
uv pip install -r training/requirements-wandb.txt
wandb login
export WANDB_PROJECT=YOUR_PRIVATE_PROJECT
# Optional for team projects: export WANDB_ENTITY=YOUR_TEAM
```

You can instead pass `--wandb-project YOUR_PRIVATE_PROJECT` and `--wandb-entity YOUR_TEAM` for one run. With no project configured, a new run writes only the local `metrics.jsonl`. Monitoring sends loss, gradient magnitude, throughput and validation summaries to W&B. DDP logs only from the main process. KAI does not send the corpus or checkpoint to W&B; model backups go separately to Hugging Face.

The compact CPT/SFT/QAT dashboard plots total loss, NTP/MTP loss (when active), periodic validation loss, learning rate, gradient norm, supervised tokens/s and peak device memory in GiB (the highest allocated peak across GPUs, not just rank 0). RL plots policy loss, rollout exact/ended rates, validation rates, learning rate, gradient norm and device memory. The existing metric names are retained for the loss and throughput curves. `optimizer_step` is a hidden X-axis for the training curves; skip counters and active MTP depth are hidden metadata. Epoch, row indices, token counts, calibration and per-step timing diagnostics remain in the local `metrics.jsonl`, not separate online charts. Run summaries still record initial/final validation, total validation/checkpoint time, overhead fraction, calibration inputs, deferrals and best-checkpoint score/step. The terminal ETA still uses wall time.

The SDK's hidden setting prevents automatic plots for those metrics. Existing panels already saved in a W&B workspace may need to be hidden manually; KAI does not delete historical metrics or alter the workspace. Existing runs retain their run ID and previous history.

## Learning rate with the mixed optimizer

Each successful optimizer update records `learning_rate`, even when warmup and WSD are disabled. For Mix, this is the reference LR, not a claim that every group uses the same value. Each active group's configured LR **after scheduling** is also recorded in `metrics.jsonl` under `learning_rate_groups` and sent to W&B as `learning_rate_group/<role>` (for example, `learning_rate_group/attention` and `learning_rate_group/lastkv_gates`). Inactive groups have no points. Failed or skipped updates do not upload LR points.

The per-group series are hidden from automatic panels to keep a compact dashboard. To see the actual LRs together, edit your existing Learning Rate line plot in the workspace (or add a single line plot), use `optimizer_step` for X, and select the desired `learning_rate_group/...` metrics together as Y values. You can retain `learning_rate` as a reference line. This is a one-time workspace configuration; KAI does not change your saved workspace layout. See [W&B workspace documentation](https://docs.coreweave.com/products/wandb/track/workspaces). Older history without these logged series is not backfilled.

## Resume the same chart

For the same stage, use `--resume OWNER/PRIVATE_MODEL_REPO` or `--resume runs/cpt-01/checkpoint.pt` with a new output directory. Keep the original data, training settings and KAI revision. On another machine, install W&B and sign in to the authorized account. The checkpoint already records the original project and run ID.

```bash
CUDA_VISIBLE_DEVICES=0 ./kai train cpt --data data/cpt --output runs/cpt-02 \
  --resume OWNER/PRIVATE_MODEL_REPO --epochs 2 --max-steps 200
```

If the checkpoint is at update 100, normal resumption adds update 101 to the previous chart. When W&B already received points beyond the most recent checkpoint before an interruption, replayed updates still write local metrics but do not overwrite remote history. The chart resumes at a step beyond the previous maximum. Login or connection failures do not stop local training, and KAI does not substitute a different run ID.

`--no-wandb` keeps one session local without erasing the recorded run ID. `--init-full` begins a new stage, so monitoring starts a separate run instead of mixing the two step counts.
