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

Validation charts include `validation_loss`, `validation_tokens`, `validation_tokens_per_second`, `validation_seconds`, `checkpoint_seconds`, `wall_seconds` and `validation_overhead_fraction` when available. Run summaries add total validation/checkpoint time, overhead fraction, calibration inputs, deferral counts and best-checkpoint score/step. The terminal ETA uses wall time, so validation and checkpoint work is not hidden from the projected finish.

## Resume the same chart

For the same stage, use `--resume OWNER/PRIVATE_MODEL_REPO` or `--resume runs/cpt-01/checkpoint.pt` with a new output directory. Keep the original data, training settings and KAI revision. On another machine, install W&B and sign in to the authorized account. The checkpoint already records the original project and run ID.

```bash
CUDA_VISIBLE_DEVICES=0 ./kai train cpt --data data/cpt --output runs/cpt-02 \
  --resume OWNER/PRIVATE_MODEL_REPO --epochs 2 --max-steps 200
```

If the checkpoint is at update 100, normal resumption adds update 101 to the previous chart. When W&B already received points beyond the most recent checkpoint before an interruption, replayed updates still write local metrics but do not overwrite remote history. The chart resumes at a step beyond the previous maximum. Login or connection failures do not stop local training, and KAI does not substitute a different run ID.

`--no-wandb` keeps one session local without erasing the recorded run ID. `--init-full` begins a new stage, so monitoring starts a separate run instead of mixing the two step counts.
