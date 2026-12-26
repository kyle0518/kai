# Automatic checkpoint backups and timed runs

[Home](../../README.md) · **English** · [繁體中文](time-limits.zh-TW.md)

## Set up Hugging Face (optional)

Create a **private** model repo first. Sign in with a token that has write access to it, then set the destination in your training shell:

```bash
hf auth login
export HF_CHECKPOINT_REPO=YOUR_ACCOUNT/YOUR_PRIVATE_MODEL_REPO
```

Successful CPT, SFT, RL and QAT runs then upload the final local `checkpoint.pt` once. Backups go to `kai-checkpoints/<stage>/latest/<stage>-checkpoint.pt`. The latest file for that stage is replaced; the commit in each receipt keeps older versions retrievable. Local filenames are unchanged. A run can use `--hf-repo OWNER/PRIVATE_MODEL_REPO` instead, or `--no-hf-upload` to skip the shell's repo for one run. Authentication alone does not enable uploads. KAI checks that the destination is an existing private model repo before training, and again before upload. It sends only the checkpoint, not the dataset or entire run directory. Periodic checkpoints remain local.

## Limit a training session

For a GPU allocation that ends after four hours, reserve time for the final disk write and upload:

```bash
./kai train cpt --model Qwen/Qwen3.5-2B --data data/cpt --output runs/cpt-01 \
  --time-limit 4h --upload-buffer 20m
```

The command uses the repo set above; pass `--hf-repo` instead if the environment variable is unset. The timer starts when the training command starts, not after the first update. Setup performed by a separate shell command is outside this budget. The `--nproc` launcher forwards its original start time to its workers. Accepted durations: `7200`, `90s`, `20m`, `4h`, `1:30:00`. The default upload reserve is the smaller of 15 minutes or 20% of the budget.

When the reserve approaches, KAI stops starting additional work, atomically saves a resumable `checkpoint.pt`, and uploads it once. A timed pause is not a completed stage. If the run finishes normally first, it uploads the final checkpoint instead. In DDP, only rank 0 writes and uploads. In FSDP2, every rank must gather the sharded state and stay through rank-0 write/upload; the upload result is broadcast to every rank. A checkpoint-collective failure closes the distributed group so peers fail instead of hanging. Each rank writes a `pause-failure-<start>-<step>-rank-<rank>.json` report in the output directory, allowing every rank to report the originating exception as well as its local collective error. Use the `remote` entry in `pause.json` for a timed pause or `backup.json` for a finished run; KAI adds it only after verifying the remote commit, file path and size.

A computed step, startup/model download, or slow filesystem cannot be forcibly interrupted safely. KAI checks between updates (also between validation batches or RL sampling calls) and uses earlier step times to avoid starting work too late. If the first step or the upload itself takes longer than the buffer, no hard deadline can be guaranteed. Cache the model beforehand and reserve time based on measured upload speed. A 7 GiB checkpoint needs about 10 minutes at a sustained 100 Mbit/s just for transfer, before disk writes and verification.

Optional periodic validation and best-checkpoint writes are also budget-gated on every DDP/FSDP2 rank. If the measured estimate cannot fit, KAI marks the work `periodic_deferred` or `best_checkpoint_deferred` and continues training; an estimate-only miss does not by itself trigger a pause. Until a checkpoint write has provided a timing sample, an optional best-checkpoint write is deferred rather than guessed. Normal and terminal checkpoint saves are unchanged. Final validation remains outside training-time budget enforcement, though an optional final best-checkpoint write may be deferred.

## Retry or resume

If upload or verification fails, the command reports the error and leaves the local checkpoint. A completed stage also keeps its local summary. Retry without repeating training:

```bash
./kai upload-checkpoint --checkpoint runs/cpt-01/checkpoint.pt --hf-repo YOUR_ACCOUNT/YOUR_PRIVATE_MODEL_REPO
```

Retry reads the stage from `run.json` beside the checkpoint. If you moved the checkpoint without that file, add `--stage cpt`, `--stage sft`, `--stage rl` or `--stage qat` to match its original run. Existing backups stay at their recorded paths.

For a new session, authenticate, check out the same KAI Git revision and provide the same prepared data and compatible device settings:

```bash
hf auth login
./kai train cpt --resume YOUR_ACCOUNT/YOUR_PRIVATE_MODEL_REPO \
  --data data/cpt --output runs/cpt-02 --epochs 2 --max-steps 200
```

Use a new output directory. KAI pins the repo's current commit, downloads the checkpoint for the requested stage, and restores the recorded base model, architecture, optimizer and step. By default the next backup updates the same repo. The step limit is cumulative. If the original run has a parent, pass the same `--init-full`. Choose a compatible device and DDP/FSDP2 setup and repeat any custom settings not recorded in the checkpoint. Add a new `--time-limit` if needed, or `--no-hf-upload` to skip publishing.

To restore an older version, use the receipt's repo, path and commit: `hf download OWNER/REPO CHECKPOINT_PATH --revision COMMIT --local-dir restored`, then pass its local path to `--resume`. Use the code revision that produced the checkpoint. The current CLI does not discover backups outside the current namespace. Keep the backup repo private and use only trusted checkpoints. KAI does not upload training data or Git source.
