# Timed runs and private checkpoint backups

For a GPU allocation that ends after four hours, reserve time for both the disk write and the upload:

```bash
hf auth login                    # or set HF_TOKEN outside the command line
./kai train cpt --data data/cpt --output runs/cpt-01 \
  --time-limit 4h --upload-buffer 20m --hf-repo YOUR_ACCOUNT/YOUR_PRIVATE_MODEL_REPO
```

Create the private model repo first and use a token allowed to write to it. The timer starts when the training command starts, not after the first update. Setup performed by a separate shell command is outside this budget. The `--nproc` launcher forwards its original start time to its workers. Accepted durations: `7200`, `90s`, `20m`, `4h`, `1:30:00`. The default upload reserve is the smaller of 15 minutes or 20% of the budget.

When the reserve approaches, Kai stops starting additional work, atomically saves the latest complete optimizer state to `checkpoint.pt`, then uploads **only that file** to a unique path in the specified private repo. In DDP, rank 0 makes the decision and is the only writer/uploader. The receipt in `pause.json` records the exact Hub commit/path only after its remote size is verified. A timed pause is not a completed training stage. A run that finishes normally before the reserve does not upload. Without the flags, training never changes its stopping behavior or uploads a checkpoint.

A computed step, startup/model download, or slow filesystem cannot be forcibly interrupted safely. Kai checks between updates (also between validation batches or RL sampling calls) and uses earlier step times to avoid starting work too late. If the first step or the upload itself takes longer than the buffer, no hard deadline can be guaranteed. Cache the model beforehand and reserve time based on measured upload speed. A 7 GiB checkpoint needs about 10 minutes at a sustained 100 Mbit/s **just for transfer**, before disk writes and verification.

If upload or verification fails, the command exits nonzero and leaves the local checkpoint. Retry without repeating training:

```bash
./kai upload-checkpoint --checkpoint runs/cpt-01/checkpoint.pt --hf-repo YOUR_ACCOUNT/YOUR_PRIVATE_MODEL_REPO
```

For a new session, use the same code revision, model, data and optimizer settings, a new output directory and `--resume /path/to/checkpoint.pt`. The new invocation starts its own wall-clock budget. To download a verified remote checkpoint, take its repo, path and revision from `pause.json`, e.g. `hf download OWNER/REPO kai-checkpoints/ID/checkpoint.pt --revision COMMIT --local-dir restored`. Checkpoints include model/optimizer state and a training signature; keep the repo private and use trusted files only.
