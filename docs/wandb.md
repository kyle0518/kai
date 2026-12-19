# Weights & Biases training monitoring

[Home](../README.md) · **English** · [繁體中文](wandb.zh-TW.md)

[Timed runs and checkpoint backups](time-limits.md)

## Enable monitoring

Create a private W&B project, activate the Kai environment, then sign in:

```bash
uv pip install -r training/requirements-wandb.txt
wandb login
export KAI_WANDB_PROJECT=YOUR_PRIVATE_PROJECT
# Optional for team projects: export KAI_WANDB_ENTITY=YOUR_TEAM
```

You can instead pass `--wandb-project YOUR_PRIVATE_PROJECT` and `--wandb-entity YOUR_TEAM` for one run. With no project configured, a new run writes only the local `metrics.jsonl`. Monitoring sends loss, gradient magnitude, throughput and validation summaries to W&B. DDP logs only from the main process. Kai does not send the corpus or checkpoint to W&B; model backups go separately to Hugging Face.

## Resume the same chart

For the same stage, use a new output directory and `--resume /path/to/previous/checkpoint.pt`. Keep the original training settings and Kai revision. On another machine, install and sign in to W&B in that environment. The checkpoint already records the account, project and run ID.

```bash
CUDA_VISIBLE_DEVICES=0 ./kai train cpt --data data/cpt --output runs/cpt-02 \
  --resume runs/cpt-01/checkpoint.pt --epochs 2
```

If the checkpoint is at update 100, normal resumption adds update 101 to the previous chart. When W&B already received points beyond the most recent checkpoint before an interruption, replayed updates still write local metrics but do not overwrite remote history. The chart resumes at a step beyond the previous maximum. Login or connection failures do not stop local training, and Kai does not substitute a different run ID.

`--no-wandb` keeps one session local without erasing the recorded run ID. `--init-full` or `--init-adapter` begins a new stage, so monitoring starts a separate run instead of mixing the two step counts.
