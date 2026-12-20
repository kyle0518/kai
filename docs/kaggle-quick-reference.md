# Kaggle quick reference

[Home](../README.md) · **English** · [繁體中文完整指南](kaggle-manual.zh-TW.md) · [Training stages](training-stages.md)

Kaggle is optional; the same local training entry points work on a Linux CUDA host. Start with the [official Kaggle CLI](https://github.com/Kaggle/kaggle-cli/blob/main/docs/README.md), check `kaggle --version` and `kaggle kernels push --help`, then sign in outside the notebook. Do not put credentials in notebook source, scripts or metadata. Substitute your Kaggle username (not necessarily your GitHub username) and choose a fresh notebook slug. New notebook versions are private by default; upload only authorized data to a private dataset.

<a id="gpu-smoke"></a>
## Dense CUDA smoke run

Build and inspect the one-update run before submitting. The default T4 allocation has two GPUs; the build below explicitly uses them for layer splitting, not DDP. For a single L4, set `--accelerator NvidiaL4` for both build and push and omit `--split-model`. Use the optional `--no-run` line only to register a version; use the normal push to start a quota-consuming run.

```bash
owner=YOUR_KAGGLE_USERNAME
python3 -m training.kaggle_cli build \
  --kernel "$owner/lai-gpu-smoke" --device cuda --split-model \
  --output runs/kaggle/gpu-smoke
```

```bash
# Optional: register a version without starting it.
kaggle kernels push -p runs/kaggle/gpu-smoke --accelerator NvidiaTeslaT4 --no-run
# Start this run; this uses quota.
kaggle kernels push -p runs/kaggle/gpu-smoke --accelerator NvidiaTeslaT4
kaggle kernels status "$owner/lai-gpu-smoke"
kaggle kernels logs "$owner/lai-gpu-smoke"
kaggle kernels output "$owner/lai-gpu-smoke" -p runs/kaggle/gpu-smoke-output
```

Confirm `train/summary.json` reports `step=1`, finite validation loss and `format=lai-full-text-v1`. Keep the complete `train/` directory with `run.json`, `metrics.jsonl` and `checkpoint.pt`. For the split build, verify two partitions and per-GPU peaks. That is a runtime smoke check, not evidence that a model improved. For evaluation, pass the actual downloaded `train/` directory to `--full-run`.

<a id="loop"></a>
## Single-GPU LoopRes smoke run

Specify `--architecture loopres` from the first CPT or direct SFT stage. Use one CUDA GPU, not two-device layer splitting. SFT can inherit a LoopRes CPT checkpoint. Limit the LoopRes run to supported stages and unquantized evaluation; see the [architecture guide](architecture-lab.md).

```bash
owner=YOUR_KAGGLE_USERNAME
python3 -m training.kaggle_cli build \
  --kernel "$owner/lai-loopres-smoke" --device cuda --accelerator NvidiaL4 \
  --architecture loopres --model Qwen/Qwen3.5-2B \
  --output runs/kaggle/loopres-smoke
kaggle kernels push -p runs/kaggle/loopres-smoke --accelerator NvidiaL4
```

## Measure Dense vs LoopRes generation speed

Run `./lai bench-generate --architecture loopres --device cuda` in a Kaggle notebook to measure first-token and decode speed. See the [copy-and-paste notebook recipe](forward-speed.zh-TW.md) for setup and how to read the speed ratio.

## Continue a private run

Use a reviewed and prepared data split and keep the model revision, architecture, training settings and code revision identical for an exact resume. Save the full output and pin the downloaded checkpoint to its recorded backup revision. For Hub backups, timeout handling and resume, see [timed runs and checkpoints](time-limits.md).

<a id="edit"></a>
## Optional local adapter edit

The edit tool starts from a dense SFT or RL adapter. Prepare separate reviewed fixes and retention examples in the SFT format, with at least two independent families each and a maximum of 128 examples per file. Keep additional test prompts outside layer selection and tuning. Check that fix validation NLL improves, retention NLL rises by no more than 0.01, and disabling the edit reproduces the pre-edit result. This is a screen, not proof of correct answers; compare parent and edited replies before keeping it. Use external lookups for facts that change, not a weight edit.
