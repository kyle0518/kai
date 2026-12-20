# Data formats

[Home](../README.md) · **English** · [繁體中文](data-formats.zh-TW.md)

All inputs below are your own local files. No dataset upload is required. Each split directory contains `train.jsonl`, `validation.jsonl` and `manifest.json`. Keep independent sources on opposite sides; documents or prompts from the same family belong together. Keep source, version, and permission records separately.

`--check` reads an existing output without modifying it. Add `--overwrite` to rerun cleaning or replace an existing prepared split from the same stage. The tool refuses to replace a directory with unrelated files. Keep the old data in a separate location if you need it to resume a previous run.

| Stage | Input |
|---|---|
| CPT | UTF-8 TXT books via `./lai clean`, or JSONL with `text` and a unique `doc_id`. Use the same `family_id` for chapters of one book. |
| SFT / QAT | Reviewed conversations as JSONL, with a `messages` array. Only the last assistant answer is supervised. |
| RL | One verifiable `prompt` and exact `answer` per line. Group related variants with `family_id`. |

### CPT: several TXT books

Put one book or article per file in a folder of your choice, with unique filenames. Pass the actual folder path as `--input`. Use at least two independent families; do not concatenate books into one file.

Lai scans subfolders recursively, skipping directories named `.git`, `.hg`, `.svn`, `.venv`, `venv`, `.conda`, `.tox`, `.nox`, `node_modules`, `__pycache__`, `.cache`, `.pytest_cache`, `.mypy_cache`, and `.ruff_cache`. TXT filenames must be unique across the scanned folders because the filename stem becomes `doc_id` and `family_id`. If names clash, Lai prints the full paths before writing any output.

```bash
./lai clean --input "/path/to/your/txt-folder" --output data/books.jsonl --manifest data/books-clean.json
./lai prepare cpt --input data/books.jsonl --output data/cpt
```

### SFT: conversations

For local SFT and QAT, the default 2,048-token limit covers the entire formatted dialogue, including history and the final answer. Overlength examples are rejected rather than silently truncated.

```json
{"family_id":"meeting","messages":[{"role":"user","content":"會議改到四點，請重述。"},{"role":"assistant","content":"會議改到下午四點。"}]}
```

```bash
./lai prepare sft --input private/dialogues.jsonl --reviewed --output data/sft
```

### RL: exact answers

```json
{"family_id":"arithmetic","prompt":"只回覆 19 加 24 的阿拉伯數字結果。","answer":"43"}
```

```bash
./lai prepare rl --input private/tasks.jsonl --output data/rl
```

### Prepare whole-document tokens for CPT

With a pinned tokenizer, CPT can tokenize on a CPU before you start a paid GPU job:

```bash
./lai prepare cpt --input data/books.jsonl --output data/cpt \
  --tokenizer Qwen/Qwen3.5-2B
```

If you have an audited JSONL split without portable tokens, use `./lai prepare cpt --tokenize-existing --output data/cpt --tokenizer Qwen/Qwen3.5-2B`. This adds `cpt-tokens/` without rewriting JSONL or its manifest. Use `--revision` to override the Instruct pin or to select the revision of another Hub tokenizer, including Base. Omit it for a local tokenizer snapshot. Without `--tokenizer`, the original JSONL-only route still works.

The portable files hold complete documents and their boundaries without truncation or padding. Train with the same tokenizer and any supported `--max-length`; changing the window size or validation-window limit does not tokenize the corpus again. This does not change which options an existing checkpoint allows on resume. The trainer validates the split, tokenizer, and file digests. If your existing portable tokens were prepared for Qwen3.5-2B-Base, rebuild from the original JSONL with the Instruct tokenizer into a new output directory, or pass `--no-data-cache` to train from JSONL directly. Keep the old data if you need it to resume a Base checkpoint. For Kaggle, `stage-data --include-token-cache` copies these CPT files into a new local staging directory for a private dataset. Treat these files as privately as the source text.

### Parallel preparation and reusable tokens

`clean` and `prepare {cpt,sft,rl,qat}` automatically use the available CPU cores for larger inputs, taking container quotas into account. Use `--jobs N` to set the worker count, or `--jobs 1` to compare with a single CPU. Jobs keep the original output order and the same train/validation family split. Fast Qwen tokenizers also batch work across CPU threads; `RAYON_NUM_THREADS` can override the default.

Lai stores cleaned TXT documents and tokenized training splits locally under `~/.cache/lai/data` (or `$XDG_CACHE_HOME/lai/data`). Override the location with `LAI_DATA_CACHE_DIR` or `--data-cache-dir` on `clean` and `train`. Use `--no-data-cache` to bypass them. Training checks input content before reuse. A new data version, tokenizer, window length, or incompatible processing change rebuilds the cache. DDP and FSDP2 ranks read one shared cache, and Kaggle does not do a separate tokenizing dry run before training.

For repeated Kaggle jobs or a move to another machine, optionally seed a portable cache locally. No model weights are loaded; the tokenizer must be available:

```bash
./lai train cpt --dry-run --data data/cpt --model Qwen/Qwen3.5-2B \
  --max-length 2048 \
  --no-hf-upload --data-cache-dir data/cpt/token-cache
```

Use the same tokenizer, processing code, and window size when you train. If you mount this prepared dataset, Lai can read its `token-cache/` even when it is read-only. When staging a private Kaggle dataset with `stage-data`, add `--include-token-cache` and use a new staging directory to include the cache. A missing or nonmatching portable cache is rebuilt in a writable local cache, not on the mounted dataset. The cache can be deleted and rebuilt; it contains your text or token IDs and should stay as private as the corpus. It is not included in Hugging Face checkpoint backups.

[Stage commands and acceptance criteria](training-stages.md)
