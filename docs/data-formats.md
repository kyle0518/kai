# Data formats

[Home](../README.md) · **English** · [繁體中文](data-formats.zh-TW.md)

All inputs below are your own local files. No dataset upload is required. Each split is a new directory with `train.jsonl`, `validation.jsonl` and `manifest.json`. Keep independent sources on opposite sides; documents or prompts from the same family belong together. Record the actual source/version/training permission in place of the examples.

| Stage | Input |
|---|---|
| CPT | UTF-8 TXT books via `./kai clean`, or JSONL with `text` and a unique `doc_id`. Use the same `family_id` for chapters of one book. |
| SFT / QAT | Reviewed conversations as JSONL, with a `messages` array. Only the last assistant answer is supervised. |
| RL | One verifiable `prompt` and exact `answer` per line. Group related variants with `family_id`. |

### CPT: several TXT books

Put one book or article per file in a folder of your choice, with unique filenames. Pass the actual folder path as `--input`. Use at least two independent families; do not concatenate books into one file.

Kai scans subfolders recursively, skipping directories named `.git`, `.hg`, `.svn`, `.venv`, `venv`, `.conda`, `.tox`, `.nox`, `node_modules`, `__pycache__`, `.cache`, `.pytest_cache`, `.mypy_cache`, and `.ruff_cache`. TXT filenames must be unique across the scanned folders because the filename stem becomes `doc_id` and `family_id`. If names clash, Kai prints the full paths before writing any output.

```bash
./kai clean --input "/path/to/your/txt-folder" --output data/books.jsonl --manifest data/books-clean.json
./kai prepare cpt --input data/books.jsonl --license 'source/version/training permission' --output data/cpt
```

### SFT: conversations

For local SFT and QAT, the default 2,048-token limit covers the entire formatted dialogue, including history and the final answer. Overlength examples are rejected rather than silently truncated.

```json
{"family_id":"meeting","messages":[{"role":"user","content":"會議改到四點，請重述。"},{"role":"assistant","content":"會議改到下午四點。"}]}
```

```bash
./kai prepare sft --input private/dialogues.jsonl --reviewed --license 'source/version/training permission' --output data/sft
```

### RL: exact answers

```json
{"family_id":"arithmetic","prompt":"只回覆 19 加 24 的阿拉伯數字結果。","answer":"43"}
```

```bash
./kai prepare rl --input private/tasks.jsonl --license 'source/version/training permission' --output data/rl
```

[Stage commands and acceptance criteria](training-stages.md)
