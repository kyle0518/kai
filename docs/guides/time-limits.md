# Automatic checkpoint backups and timed runs

[Home](../../README.md) · **English** · [繁體中文](time-limits.zh-TW.md)

## Set up Hugging Face (optional)

Create a **private** model repo first. Sign in with a token that has write access to it, then set the destination in your training shell:

```bash
hf auth login
export HF_CHECKPOINT_REPO=YOUR_ACCOUNT/YOUR_PRIVATE_MODEL_REPO
```

With this private backup enabled, CPT, SFT, RL and QAT publish the durable local `checkpoint.pt` as one atomic Hub commit after scheduled checkpoint saves, a one-shot insurance checkpoint, normal completion, or an explicit timed pause. Backups go to `kai-checkpoints/<stage>/latest/<stage>-checkpoint.pt`, with a SHA-256/size manifest (`checkpoint.backup.json`). If the checkpoint records a best model, the matching verified `checkpoint.best.pt` and `checkpoint.best.json` are included in that same commit. A newer backup without a best removes the previous best pair from the latest namespace; receipts retain the commit and exact paths of older generations. Local filenames are unchanged. A run can use `--hf-repo OWNER/PRIVATE_MODEL_REPO` instead, or `--no-hf-upload` to skip the shell's repo for one run. Authentication alone does not enable uploads. KAI checks that the destination is an existing private model repo before training, and again before upload. It sends only the checkpoint generation, not the dataset or entire run directory. Completed stages also atomically publish the verified training signature (as a minimal `run.json`) and `summary.json` to support stage transfer after the original session disappears. Every scheduled save is backed up by default. Use `--hf-upload-every 2` for every other scheduled save (every 100 updates with `--save-every 50`), or `--hf-upload-every 0` for completion, insurance-checkpoint and timed-pause uploads only. Distributed workers wait for rank zero to upload, without duplicating the model-sized checkpoint on disk. A failed periodic upload warns, preserves the local checkpoint and retries at the next due save; a previously confirmed remote generation remains recoverable. See `backup.periodic.json` for the last confirmed periodic receipt and `backup.periodic-attempt.json` for the latest attempt. An optional periodic upload is deferred before the timed-pause reserve.

## One-shot insurance checkpoint (keeps training)

Use `--checkpoint-after 4h` (or its alias `--time-limit 4h`) to make one durable checkpoint at the first safe successful optimizer-update boundary after four hours from command startup. It does **not** stop training or reserve time in advance. It works without Hugging Face; if a private repo is enabled, it forces an upload even when the normal `--hf-upload-every` cadence is not due. When a scheduled or terminal pre-validation save already wrote the same state, KAI reuses it instead of writing a second copy. If an ordinary upload already confirmed that same snapshot, KAI reuses that remote receipt too. Checkpoint retention still applies; the timer does not pin an extra model-sized file.

```bash
./kai train cpt --model Qwen/Qwen3.5-2B --data data/cpt --output runs/cpt-01 \
  --checkpoint-after 4h
```

The checkpoint and any configured Hub upload complete before training advances. See `backup.timer.json` and the `checkpoint_timer` metric/summary for the actual optimizer step, elapsed time and verified remote revision. If upload fails, the local checkpoint remains valid and training continues; the previous confirmed Hub receipt remains valid. If training ends first, normal final checkpoint publication suffices. A resumed command starts a new timer only when you pass the option again. An in-flight update cannot be interrupted, so the actual save may be later than the specified time.

## Explicitly pause before a deadline

For a GPU allocation that ends after four hours, reserve time for the final disk write and upload:

```bash
./kai train cpt --model Qwen/Qwen3.5-2B --data data/cpt --output runs/cpt-01 \
  --stop-after 4h --upload-buffer 20m
```

The command uses the repo set above; pass `--hf-repo` instead if the environment variable is unset. The timer starts when the training command starts, not after the first update. Setup performed by a separate shell command is outside this budget. The `--nproc` launcher forwards its original start time to its workers. Accepted durations: `7200`, `90s`, `20m`, `4h`, `1:30:00`. The default upload reserve **only for `--stop-after`** is the smaller of 15 minutes or 20% of the budget. The older combination `--time-limit ... --upload-buffer ...` is rejected with a migration message: use `--stop-after` for that behavior. The two timer modes are mutually exclusive.

When the reserve approaches, KAI stops starting additional work, atomically saves a resumable `checkpoint.pt`, and publishes its checkpoint generation once. A timed pause is not a completed stage. If the run finishes normally first, it uploads the final checkpoint instead. In DDP, only rank 0 writes and uploads. In FSDP2, every rank must gather the sharded state and stay through rank-0 write/upload; the upload result is broadcast to every rank. A checkpoint-collective failure closes the distributed group so peers fail instead of hanging. Each rank writes a `pause-failure-<start>-<step>-rank-<rank>.json` report in the output directory, allowing every rank to report the originating exception as well as its local collective error. Use the `remote` entry in `pause.json` for a timed pause or `backup.json` for a finished run; KAI adds it only after verifying the remote commit, all file paths and sizes (and the Hub's content digest when reported).

A computed step, startup/model download, or slow filesystem cannot be forcibly interrupted safely. KAI checks between updates (also between validation batches or RL sampling calls) and uses earlier step times to avoid starting work too late. If the first step or the upload itself takes longer than the buffer, no hard deadline can be guaranteed. Cache the model beforehand and reserve time based on measured upload speed. A 7 GiB checkpoint needs about 10 minutes at a sustained 100 Mbit/s just for transfer, before disk writes and verification. A matching best checkpoint may roughly double the bytes, so reserve additional time and download-cache disk space when using `--save-best`.

Optional periodic validation and best-checkpoint writes are also budget-gated on every DDP/FSDP2 rank. If the measured estimate cannot fit, KAI marks the work `periodic_deferred` or `best_checkpoint_deferred` and continues training; an estimate-only miss does not by itself trigger a pause. Until a checkpoint write has provided a timing sample, an optional best-checkpoint write is deferred rather than guessed. Normal and terminal checkpoint saves are unchanged. Final validation remains outside training-time budget enforcement, though an optional final best-checkpoint write may be deferred.

## Retry or resume

If upload or verification fails, the command reports the error and leaves the local checkpoint. A completed stage also keeps its local summary. Retry without repeating training:

```bash
./kai upload-checkpoint --checkpoint runs/cpt-01/checkpoint.pt --hf-repo YOUR_ACCOUNT/YOUR_PRIVATE_MODEL_REPO
```

Retry reads the stage from `run.json` beside the checkpoint. If you moved the checkpoint without that file, add `--stage cpt`, `--stage sft`, `--stage rl` or `--stage qat` to match its original run. Keep the referenced best checkpoint and its sidecar beside the ordinary checkpoint when moving or retrying a run; KAI refuses to publish a generation with a missing or mismatched best.

For a new session, authenticate, check out the same KAI Git revision and provide the same prepared data and compatible device settings:

```bash
hf auth login
./kai train cpt --resume YOUR_ACCOUNT/YOUR_PRIVATE_MODEL_REPO \
  --data data/cpt --output runs/cpt-02 --epochs 2 --max-steps 200
```

Use a new output directory. KAI pins the repo's current commit, downloads and SHA-256-verifies all files in that stage's generation at the same commit, and restores the recorded base model, architecture, optimizer and step. By default the next backup updates the same repo. The step limit is cumulative. If the original run has a parent, its verified lineage is already recorded in the checkpoint; you do not need its original weights again for same-stage resume. An explicitly supplied `--init-full` must still match. Recorded explicit CUDA mixed precision and TF32 settings are restored when omitted. Choose a compatible device and DDP/FSDP2 setup and repeat any custom settings not recorded in the checkpoint. Add a fresh `--checkpoint-after` insurance timer or `--stop-after` safety-stop deadline if needed, or `--no-hf-upload` to skip publishing.

## Restore a completed stage for the next stage

After a session disappears, restore a completed backup as a new canonical local run directory:

```bash
mkdir -p runs
./kai restore-run --repo YOUR_ACCOUNT/YOUR_PRIVATE_MODEL_REPO --stage cpt --output runs/cpt-restored

./kai train sft --data data/sft --init-full runs/cpt-restored --output runs/sft-01
```

Add `--revision COMMIT` to select the exact completed generation recorded in its receipt. The restore checks the manifest, metadata and checkpoint checksum, then publishes the copied directory as a unit. A periodic checkpoint or timed pause is not a completed stage. Older checkpoint-only backups can still be resumed but cannot supply a verified completed run directory without the original metadata. Keep room for the downloaded cache and restored checkpoint files.

For FSDP2, GPU fit is not sufficient: before CUDA sharding, each rank loads a complete FP32 text model on the host; the portable checkpoint gather also needs host RAM. Plan filters layouts when the estimated prerequisite exceeds available host RAM, and Train checks again before any rank loads the weights.

To restore an older generation manually, use the receipt's repo, commit and every path in `remote.files` (plus `remote.manifest`) with `hf download OWNER/REPO CHECKPOINT_PATH [BEST_PATH SIDECAR_PATH] [RUN_PATH SUMMARY_PATH] MANIFEST_PATH --revision COMMIT --local-dir restored`; replace placeholders with the recorded paths and omit the best arguments only when absent. Keep those files together and pass the ordinary checkpoint's local path to `--resume`. The manual download bypasses KAI's Hub-generation verification. Legacy backups without a manifest still restore using the recorded file size when they need no validation-engine best state. A legacy backup that records a validation-engine best must be repaired by re-uploading the original local checkpoint and its matching best files; KAI will not choose a best from a different generation. Use the code revision that produced the checkpoint. The current CLI does not discover backups outside the current namespace. Keep the backup repo private and use only trusted checkpoints. KAI does not upload training data or Git source.
