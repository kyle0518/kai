# Training stages and acceptance checks

[Home](../README.md) · **English** · [繁體中文](training-stages.zh-TW.md) · [Data formats](data-formats.md) · [GPU options](multi-gpu.md) · [Timed runs and private Hub backups](time-limits.md) · [Multi-token prediction](mtp.md)

Run these commands from the checkout. Keep data and training outputs on persistent storage.

For a fresh run, use the command from `./lai plan` or pass `--model` directly. The recommended start is the Qwen3.5-2B instruction model. Lai automatically pins both built-in Qwen3.5-2B models (Instruct and Base), so omit `--revision` unless you want another revision. Other Hub models require a commit, tag or branch that Lai resolves to a commit. For local weights, Lai records the path and file hashes. `--resume`, `--init-full` and `--init-adapter` recover the recorded model identity and reject a different model or revision. A movable branch name in an old record is not evidence of the original commit.

<a id="cpt"></a>
## 01 · Continued pretraining (CPT): Taiwan Traditional Chinese text

**Data:** Use one UTF-8 TXT file per book or article, at least two independent source families, and unique filenames. Keep files you have permission to train on in a folder of your choice and pass its actual path as `--input`. Keep source, version, and permission records separately.

```bash
D="$PWD/work"
./lai clean --input "/path/to/your/txt-folder" --output data/books.jsonl --manifest data/books-clean.json
./lai prepare cpt --input data/books.jsonl --output data/cpt
./lai train cpt --model Qwen/Qwen3.5-2B --data data/cpt --output "$D/runs/cpt" \
  --epochs 1
```

`clean` removes non-prose such as page numbers. Spot-check the rejection reasons. If you already have JSONL with `doc_id` and `text` on each line, skip cleaning. Assign chapters from the same book the same `family_id` so they cannot leak into validation. On GPU Linux, CPT defaults to 2,048-token windows; the example trains one full pass. Long documents are split into successive windows, and context does not carry across windows. See [training options](cli-reference.md#train) for sequence length, batch size, learning rate and GPU settings.

<a id="sft"></a>
## 02 · Supervised fine-tuning (SFT): demonstrate good replies

**Data:** Use one reviewed conversation per line. The default 2,048-token limit includes the history, chat template and final assistant answer. Only that final answer contributes to loss. An example that exceeds the limit is rejected, not silently truncated.

```json
{"family_id":"meeting","messages":[{"role":"user","content":"會議改到四點了，請幫我重述。"},{"role":"assistant","content":"會議改到下午四點。"}]}
```

```bash
D="$PWD/work"
./lai prepare sft --input "$D/private/dialogues.jsonl" --reviewed --output "$D/data/sft"
./lai train sft --data "$D/data/sft" --init-full "$D/runs/cpt" --output "$D/runs/sft" \
  --max-length 2048 --epochs 1
```

**Learning rate:** Start with the defaults for the first run. The full Adafactor relative-step cap is `2e-4`. AdamW and Muon use `1e-5` automatically. See [stage defaults and published recipes](optimizers.md#learning-rate).

**Run a direct-SFT baseline first.** Omit `--init-full`, pass `--model Qwen/Qwen3.5-2B`, and choose a different output directory. With the same data and budget, keep the simpler path if adding CPT does not help.

**Resuming a stage is not the same as starting another stage.** Keep the Lai revision, base model, split, architecture, hyperparameters and parent model fixed. If the output directory already exists, the Lai CLI saves the resumed session to a fresh `resume-NNNN/` child without overwriting it. Pass the previous `checkpoint.pt`, not the run directory. A step cap is **absolute**. If you have completed one epoch, increase `--epochs` before resuming. For example:

```bash
./lai train sft --data "$D/data/sft" --init-full "$D/runs/cpt" --output "$D/runs/sft-resumed" \
  --resume "$D/runs/sft/checkpoint.pt" --max-length 2048 --epochs 2
```

Keep `run.json`, `summary.json`, `metrics.jsonl` and `checkpoint.pt`. A checkpoint from an older Lai revision may be rejected because its source signature differs. Use the original checkout to finish that stage. A full 2B checkpoint is approximately 7 GiB. Atomic replacement may require room for two copies, in addition to the model cache.

<a id="rl"></a>
## 03 · Reinforcement learning (RL): reward verifiable answers

Use `prompt` and `answer` on each line, and group related questions by `family_id`. Start from a finished SFT run:

```bash
./lai prepare rl --input "$D/private/rl.jsonl" --output "$D/data/rl"
./lai train rl --data "$D/data/rl" --init-full "$D/runs/sft" --output "$D/runs/rl" --max-steps 20
```

A sampling group with all correct or all incorrect answers does not produce an update. A `no_signal` run is not completed training. Judge gains on unseen questions compared with SFT, not by training reward alone.

<a id="qat"></a>
## 04 · Quantization-aware training (QAT): recover quality after 4-bit quantization

Use the reviewed SFT split and the same 2,048-token limit. This example starts from SFT. To start from RL, select its completed run directory instead:

```bash
./lai train qat --data "$D/data/sft" --init-full "$D/runs/sft" --output "$D/runs/qat" \
  --max-length 2048 --epochs 1
```

<a id="cpu"></a>
## 05 · Evaluation and quantized deployment

Train first, then choose the quantization recipe and deployment format. The commands below show the current GGUF/llama.cpp path; they are not prerequisites for training.

```bash
./lai eval --device cuda --full-run "$D/runs/sft" --output "$D/runs/eval-sft"
# Run the export with the pinned llama.cpp, Python converter dependencies and CPU tools.
./lai export --full-run "$D/runs/sft" --llama-dir /path/to/llama.cpp --output "$D/runs/gguf" --bench
```

Export the QAT and parent checkpoints using **the same quantization recipe**. See [paired evaluation and CPU acceptance](stages/04-evaluation.md) and the [llama.cpp build guide](https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md). These CPU tools are not required for GPU training. The GGUF path applies to supported models, not LoopRes.

<a id="loop"></a>
**DualLoop (default planner):** See [DualLoop training, evaluation and speed](dual-loop.md).

**Loop Transformer (LoopRes):** Use `--architecture loopres` in the first stage, then `--init-full` to inherit it in SFT. Layers 6–17 share weights across three passes. Train and evaluate it without quantization first. LoopRes does not currently support RL or quantized export. [LoopRes training commands](../README.md#loop) · [Architecture guide](architecture-lab.md)

<a id="edit"></a>
**Further reading:** [Local adapter editing](kaggle-quick-reference.md#edit) · [Development roadmap](../ROADMAP.en.md) · [Optional Kaggle workflow](kaggle-quick-reference.md). Use only material you created or have permission to train on. Do not commit private texts, weights or credentials. Third-party models and tools retain their licenses; this repository has no project-wide license grant.
