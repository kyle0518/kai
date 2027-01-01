# Training stages and acceptance checks

[Home](../../README.md) · **English** · [繁體中文](training-stages.zh-TW.md) · [Data formats](../data-formats.md) · [GPU options](multi-gpu.md) · [Timed runs and private Hub backups](time-limits.md) · [Multi-token prediction](../reference/mtp.md)

Run these commands from the checkout. Keep data and training outputs on persistent storage.

For a fresh run, use the command from `./kai plan` or pass `--model` directly. The recommended start is the Qwen3.5-2B instruction model. KAI automatically pins both built-in Qwen3.5-2B models (Instruct and Base), so omit `--revision` unless you want another revision. Other Hub models require a commit, tag or branch that KAI resolves to a commit. For local weights, KAI records the path and file hashes. `--resume` and `--init-full` recover the recorded model identity and reject a different model or revision. A movable branch name in an old record is not evidence of the original commit.

<a id="cpt"></a>
## 01 · Continued pretraining (CPT): Taiwan Traditional Chinese text

**Data:** Use one UTF-8 TXT file per book or article, at least two independent source families, and unique filenames. Keep files you have permission to train on in a folder of your choice and pass its actual path as `--input`. Keep source, version, and permission records separately.

```bash
D="$PWD/work"
./kai clean --input "/path/to/your/txt-folder" --output data/books.jsonl --manifest data/books-clean.json
./kai prepare cpt --input data/books.jsonl --output data/cpt
./kai train cpt --model Qwen/Qwen3.5-2B --data data/cpt --output "$D/runs/cpt" \
  --epochs 1
```

`clean` removes non-prose such as page numbers. Spot-check the rejection reasons. If you already have JSONL with `doc_id` and `text` on each line, skip cleaning. Assign chapters from the same book the same `family_id` so they cannot leak into validation. On GPU Linux, CPT defaults to 2,048-token windows; the example trains one full pass. Long documents are split into successive windows, and context does not carry across windows. See [training options](../reference/cli-reference.md#train) for sequence length, batch size, learning rate and GPU settings.

### Continue CPT with another dataset

Finish the current run first. `--resume` restores the optimizer, schedule, cursor, and W&B run for **the same prepared data**; changing its dataset is rejected. To continue on new data B, `--init-full` uses the completed A weights and pinned model, but starts B at step zero with a fresh optimizer, learning-rate schedule, and data cursor. The complete saved architecture, including LastKV, MTP and the trained PLE index, is inherited; incompatible feature changes are refused. Select the new stage's optimizer/runtime flags as usual.

```bash
./kai prepare cpt --input books-B.jsonl --fixed-validation data/cpt-A --output data/cpt-B
./kai train cpt --data data/cpt-B --init-full runs/cpt-A --output runs/cpt-B --optimizer mix --epochs 1
# If B is interrupted, resume its checkpoint with unchanged B data and original model/runtime switches.
./kai train cpt --data data/cpt-B --resume runs/cpt-B/checkpoint.pt --output runs/cpt-B-resumed --optimizer mix --epochs 1
# After B completes, repeat with C and the completed B directory.
```

`--fixed-validation` copies only the earlier validation file byte-for-byte, excludes matching training families, and does not copy A's training corpus. Legacy splits without family aliases cannot guarantee every renamed family is identified; rebuild that reference from its original inputs when that guarantee is needed. Keep the same validation window cap, context length and seed to compare losses directly.

W&B continues the direct parent's existing run for B/C with a cumulative optimizer-step chart, while the local optimizer and data cursors reset. Resuming B retains its run ID and saved offsets. Older already-distinct run histories are not merged. Set `--no-wandb` to pause uploads without losing inherited tracking identity. For Hugging Face, use `--hf-repo OWNER/PRIVATE_REPO` or the existing environment setting. The new CPT dataset updates `latest` in that private repo; the checkpoint records its data fingerprint, lineage, and any verified parent Hub revision. Restore an earlier completed stage with `./kai restore-run --repo OWNER/PRIVATE_REPO --stage cpt --revision COMMIT --output runs/parent`, then use that folder with `--init-full`. Retain the immutable revision from each `backup.json`.

<a id="sft"></a>
## 02 · Supervised fine-tuning (SFT): demonstrate good replies

**Data:** Use one reviewed conversation per line. The default 2,048-token limit includes the history, chat template and final assistant answer. Only that final answer contributes to loss. An example that exceeds the limit is rejected, not silently truncated.

```json
{"family_id":"meeting","messages":[{"role":"user","content":"會議改到四點了，請幫我重述。"},{"role":"assistant","content":"會議改到下午四點。"}]}
```

```bash
D="$PWD/work"
./kai prepare sft --input "$D/private/dialogues.jsonl" --reviewed --output "$D/data/sft"
./kai train sft --data "$D/data/sft" --init-full "$D/runs/cpt" --output "$D/runs/sft" \
  --max-length 2048 --epochs 1
```

**Learning rate:** Start with the defaults for the first run. The full Adafactor relative-step cap is `2e-4`. AdamW and Muon use `1e-5` automatically. See [stage defaults and published recipes](../reference/optimizers.md#learning-rate).

**Run a direct-SFT baseline first.** Omit `--init-full`, pass `--model Qwen/Qwen3.5-2B`, and choose a different output directory. With the same data and budget, keep the simpler path if adding CPT does not help.

**Resuming a stage is not the same as starting another stage.** Keep the KAI revision, base model, split, architecture, hyperparameters and parent model fixed. If the output directory already exists, the KAI CLI saves the resumed session to a fresh `resume-NNNN/` child without overwriting it. Pass the previous `checkpoint.pt`, not the run directory. A step cap is **absolute**. If you have completed one epoch, increase `--epochs` before resuming. For example:

```bash
./kai train sft --data "$D/data/sft" --init-full "$D/runs/cpt" --output "$D/runs/sft-resumed" \
  --resume "$D/runs/sft/checkpoint.pt" --max-length 2048 --epochs 2
```

Keep `run.json`, `summary.json`, `metrics.jsonl` and `checkpoint.pt`. Training uses `--eval-every auto` by default: it measures initial validation and the first three successful updates, aggregates update time with `median` (or `--calibration-method ema`, fixed alpha `0.5`), then chooses `ceil(validation_seconds / (update_seconds * 0.05))` with a minimum of 1 and a fallback of 50. It recalibrates once after the first completed periodic validation. The interval counts successful updates since the current run started; use `--eval-every N` to set it manually or `--eval-every 0` to disable periodic validation. Initial and final validation still run. Calibration inputs, resolved interval, validation/checkpoint timing, overhead and deferrals are recorded in metrics and summaries.

Validation is bounded by `--validation-windows` (default 128). New runs select a deterministic supervised-length-quartile sample using the run seed, SHA-256 ordering and proportional largest-remainder allocation, then batch in original row order. The selection spec and digest are part of the resume signature; legacy CPT resumes reproduce their saved prefix and legacy SFT resumes keep the complete split. Add `--save-best` to keep a verified `checkpoint.best.pt` plus `checkpoint.best.json` checksum sidecar. `--best-loss-ema ALPHA` smooths selection while raw `best_validation_loss`/`best_step` remain authoritative. `--keep-best-previous` retains one verified fallback; `--restore-best PATH` starts a fresh weights-only run without restoring optimizer or cursor state. Best-checkpoint state is local to each output run, so a resumed run starts a new best selection. A checkpoint from an older KAI revision may be rejected because its source signature differs. Use the original checkout to finish that stage. A full 2B checkpoint is approximately 7 GiB. Atomic replacement may require room for two copies of a checkpoint; `--save-best` adds another full checkpoint and its temporary file, in addition to the model cache.

<a id="rl"></a>
## 03 · Reinforcement learning (RL): reward verifiable answers

Use `prompt` and `answer` on each line, and group related questions by `family_id`. The default verifier compares trimmed text exactly. Use `--verifier json` when both sides are strict JSON objects with unique keys; fields and JSON types must match. Start from a finished SFT run:

```bash
./kai prepare rl --input "$D/private/rl.jsonl" --output "$D/data/rl"
./kai train rl --data "$D/data/rl" --init-full "$D/runs/sft" --output "$D/runs/rl" --max-steps 20
```

For offline code-update tasks, `./kai rl-data generate` creates JSON-answer families and `./kai rl-data check` independently replays them. Before training, `--probe-groups 8` samples frozen SFT weights without updates or uploads and reports whether groups have mixed rewards. `--rollout-batch-size N` batches samples within a group on CPU/CUDA, and `--eval-every N` adds periodic greedy validation.

A sampling group with all correct or all incorrect answers does not produce an update. A `no_signal` run is not completed training. Judge gains on unseen questions compared with SFT, not by training reward alone.

<a id="qat"></a>
## 04 · Quantization-aware training (QAT): recover quality after 4-bit quantization

Use the reviewed SFT split and the same 2,048-token limit. This example starts from SFT. To start from RL, select its completed run directory instead:

```bash
./kai train qat --data "$D/data/sft" --init-full "$D/runs/sft" --output "$D/runs/qat" \
  --max-length 2048 --epochs 1
```

## 05 · Evaluate the checkpoint

Compare the original model and the trained checkpoint using the [same prompts and decoding settings](../research/stages/04-evaluation.md).

```bash
./kai eval --device cuda --full-run "$D/runs/sft" --output "$D/runs/eval-sft"
```

<a id="loop"></a>
## Dense and Loop

Omit `--loop` for the stock control or pass it for the two independent repeated cores (8 layers by default; adjust a fresh run with `--loop-layers N`). Use `--init-full` to transfer weights into SFT; same-type transfer inherits the saved interval, and an explicit conflicting width is rejected. See [Loop training and speed](../reference/dual-loop.md) and [Gated Residual, PLE and MTP comparisons](../reference/architecture-lab.md).

**Further reading:** [Roadmap](../../ROADMAP.en.md). Use only material you created or are authorized to train on. Do not commit private texts, weights or credentials.
