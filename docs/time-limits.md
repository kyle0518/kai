# Automatic checkpoint backups and timed runs

[Home](../README.md) · **English** · [繁體中文](time-limits.zh-TW.md)

## Set up Hugging Face (optional)

Create a **private** model repo first. Sign in with a token that has write access to it, then set the destination in your training shell:

```bash
hf auth login
export KAI_HF_REPO=YOUR_ACCOUNT/YOUR_PRIVATE_MODEL_REPO
```

Successful CPT, SFT, RL and QAT runs then upload the final local `checkpoint.pt` once. Backups go to `kai-checkpoints/<stage>/<backup ID>/<stage>-checkpoint.pt`, for example `kai-checkpoints/cpt/<backup ID>/cpt-checkpoint.pt`. Local filenames are unchanged. A run can use `--hf-repo OWNER/PRIVATE_MODEL_REPO` instead, or `--no-hf-upload` to skip the shell's repo for one run. Authentication alone does not enable uploads. Kai checks that the destination is an existing private model repo before training, and again before upload. It sends only the checkpoint, not the dataset or entire run directory. Periodic checkpoints remain local.

## Limit a training session

For a GPU allocation that ends after four hours, reserve time for the final disk write and upload:

```bash
./kai train cpt --model Qwen/Qwen3.5-2B --data data/cpt --output runs/cpt-01 \
  --time-limit 4h --upload-buffer 20m
```

The command uses the repo set above; pass `--hf-repo` instead if the environment variable is unset. The timer starts when the training command starts, not after the first update. Setup performed by a separate shell command is outside this budget. The `--nproc` launcher forwards its original start time to its workers. Accepted durations: `7200`, `90s`, `20m`, `4h`, `1:30:00`. The default upload reserve is the smaller of 15 minutes or 20% of the budget.

When the reserve approaches, Kai stops starting additional work, atomically saves a resumable `checkpoint.pt`, and uploads it once. A timed pause is not a completed stage. If the run finishes normally first, it uploads the final checkpoint instead. In DDP, only rank 0 writes and uploads. Use the `remote` entry in `pause.json` for a timed pause or `backup.json` for a finished run; Kai adds it only after verifying the remote commit, file path and size.

A computed step, startup/model download, or slow filesystem cannot be forcibly interrupted safely. Kai checks between updates (also between validation batches or RL sampling calls) and uses earlier step times to avoid starting work too late. If the first step or the upload itself takes longer than the buffer, no hard deadline can be guaranteed. Cache the model beforehand and reserve time based on measured upload speed. A 7 GiB checkpoint needs about 10 minutes at a sustained 100 Mbit/s just for transfer, before disk writes and verification.

## Retry or resume

If upload or verification fails, the command reports the error and leaves the local checkpoint. A completed stage also keeps its local summary. Retry without repeating training:

```bash
./kai upload-checkpoint --checkpoint runs/cpt-01/checkpoint.pt --hf-repo YOUR_ACCOUNT/YOUR_PRIVATE_MODEL_REPO
```

Retry reads the stage from `run.json` beside the checkpoint. If you moved the checkpoint without that file, add `--stage cpt`, `--stage sft`, `--stage rl` or `--stage qat` to match its original run. Existing backups stay at their recorded paths.

For a new session, use the same Kai code revision, data and optimizer settings, a new output directory and `--resume /path/to/checkpoint.pt`. The checkpoint selects the original base model and revision; you do not need to pass either again. Download from the Hub using the repo, path and revision in the verified receipt: `hf download OWNER/REPO kai-checkpoints/cpt/ID/cpt-checkpoint.pt --revision COMMIT --local-dir restored`. Add a new `--time-limit` only if needed; it always starts from the new invocation. Checkpoints include model and optimizer state. Keep the repo private and use trusted files only.
