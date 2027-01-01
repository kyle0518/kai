# Data formats

[Home](../README.md) · **English** · [繁體中文](data-formats.zh-TW.md)

All inputs below are your own local files. No dataset upload is required. Each split directory contains `train.jsonl`, `validation.jsonl` and `manifest.json`. Keep independent sources on opposite sides; documents or prompts from the same family belong together. Keep source, version, and permission records separately.

`--check` reads an existing output without modifying it. Add `--overwrite` to rerun cleaning or replace an existing prepared split from the same stage. The tool refuses to replace a directory with unrelated files. Keep the old data in a separate location if you need it to resume a previous run.

| Stage | Input |
|---|---|
| CPT | UTF-8 TXT books via `./kai clean`, or JSONL with `text` and a unique `doc_id`. Use the same `family_id` for chapters of one book. |
| SFT / QAT | Reviewed conversations as JSONL, with a `messages` array. Only the last assistant answer is supervised. |
| RL | One verifiable `prompt` and exact `answer` per line. Group related variants with `family_id`. |

### CPT: several TXT books

Put one book or article per file in a folder of your choice, with unique filenames. Pass the actual folder path as `--input`. Use at least two independent families; do not concatenate books into one file.

KAI scans subfolders recursively, skipping directories named `.git`, `.hg`, `.svn`, `.venv`, `venv`, `.conda`, `.tox`, `.nox`, `node_modules`, `__pycache__`, `.cache`, `.pytest_cache`, `.mypy_cache`, and `.ruff_cache`. TXT filenames must be unique across the scanned folders because the filename stem becomes `doc_id` and `family_id`. If names clash, KAI prints the full paths before writing any output.

```bash
./kai clean --input "/path/to/your/txt-folder" --output data/books.jsonl --manifest data/books-clean.json
./kai clean --check --output data/books.jsonl --manifest data/books-clean.json
./kai prepare cpt --input data/books.jsonl --output data/cpt
```

#### Cross-document containment

`clean` reports `containment.matches` in the JSON summary and cleaning manifest. It keeps all individually accepted documents by default. Run `clean --check --output data/books.jsonl` to rescan existing cleaned JSONL without writing files. Supply the original `--manifest` to replay custom rules and check the output hash.

KAI compares paragraph fingerprints after NFKC normalization, case folding and removal of punctuation and whitespace. Repeated paragraphs count up to the smaller occurrence count across the pair. A pair qualifies when at least three distinct paragraphs match and cover at least 20% of the shorter document's normalized characters. Identical normalized paragraph sequences and continuous matches of at least 1,500 normalized characters also qualify. Rewriting or changing paragraph breaks can hide matches. Shared prefaces or publisher notices can produce matches.

- `shorter` and `longer` identify documents by normalized character count. Each coverage field gives the fraction of that document's characters matched by the other.
- `shared_paragraphs` counts all matched paragraphs. `longest_run` gives the longest consecutive match and its starting paragraph in each cleaned document, counting from 1.
- The in-memory fingerprint index grows with paragraph count. Pass `--no-containment` to skip it and return `null` for `containment`.

#### Automatic deduplication and validation expansion

`--containment-mode auto` excludes duplicates from the new JSONL and preserves the raw TXT files. Besides identical normalized paragraph sequences, candidates must meet `--containment-threshold` (default 0.90, range 0.90 to 1) and share a continuous run covering at least 100 characters and half the shorter document. If both directions qualify, prefer fewer replacement characters in the original, then more normalized text, then the lower document ID. For one-way containment, keep the longer document and exclude the shorter only if the longer has no more replacement characters. Each excluded file must match a retained file directly. Check `dropped` for the decision, retained ID and both input hashes.

`prepare cpt` groups explicit volume suffixes such as `書名. 上`, `書名. 下`, and `書名. 2`. It also groups detected pairs with at least 50% shorter-document coverage or a continuous match of 1,500 normalized characters. The split check recomputes cross-split matches. Assign the same `family_id` to related works with different titles or rewritten content that these rules may miss.

This example pins prior validation rows and keeps old training documents and detected related versions out of validation. New CPT manifests retain hashed family, document and volume-series aliases, including historical training families omitted from later inputs. A legacy reference without lineage can still be read; if its original training rows are absent, the existing validation rows are preserved but its validation cannot safely be enlarged. Rebuild that reference from its original inputs before enlarging the holdout. Omit `--keep-validation` on the first split.

```bash
./kai clean --input data/zh-tw/raw --containment-mode auto \
  --output data/zh-tw/prepared/books-v2.jsonl --manifest data/zh-tw/prepared/books-v2.manifest.json
./kai prepare cpt --input data/zh-tw/prepared/books-v2.jsonl --output data/cpt-v2 \
  --tokenizer Qwen/Qwen3.5-2B --keep-validation data/cpt \
  --validation-families 10 --validation-tokens 550000
./kai prepare cpt --check --output data/cpt-v2 --keep-validation data/cpt
```

With `--tokenizer`, preparation counts body tokens before splitting and checks both totals against the encoded files. Otherwise it estimates lengths from Han characters. `--validation-families` selects whole families near an equal share of the token budget and fails if the requested count cannot fit with existing validation rows pinned. This balances lengths only. Check `validation_family_tokens` in the split manifest. Use `--data data/cpt-v2` for new training runs and keep the old split for existing checkpoints.

### SFT: conversations

For local SFT and QAT, the default 2,048-token limit covers the entire formatted dialogue, including history and the final answer. Overlength examples are rejected rather than silently truncated.

```json
{"family_id":"meeting","messages":[{"role":"user","content":"會議改到四點，請重述。"},{"role":"assistant","content":"會議改到下午四點。"}]}
```

```bash
./kai prepare sft --input private/dialogues.jsonl --reviewed --output data/sft
```

### RL: exact answers

```json
{"family_id":"arithmetic","prompt":"只回覆 19 加 24 的阿拉伯數字結果。","answer":"43"}
```

```bash
./kai prepare rl --input private/tasks.jsonl --output data/rl
```

### Prepare whole-document tokens for CPT

With a pinned tokenizer, CPT can tokenize on a CPU before you start a paid GPU job:

```bash
./kai prepare cpt --input data/books.jsonl --output data/cpt \
  --tokenizer Qwen/Qwen3.5-2B
```

If you have an audited JSONL split without portable tokens, use `./kai prepare cpt --tokenize-existing --output data/cpt --tokenizer Qwen/Qwen3.5-2B`. This adds `cpt-tokens/` without rewriting JSONL or its manifest. Use `--revision` to override the Instruct pin or to select the revision of another Hub tokenizer, including Base. Omit it for a local tokenizer snapshot. Without `--tokenizer`, the original JSONL-only route still works.

The portable files hold complete documents and their boundaries without truncation or padding. Train with the same tokenizer and any supported `--max-length`; changing the window size or validation-window limit does not tokenize the corpus again. This does not change which options an existing checkpoint allows on resume. The trainer validates the split, tokenizer, and file digests. If your existing portable tokens were prepared for Qwen3.5-2B-Base, rebuild from the original JSONL with the Instruct tokenizer into a new output directory, or pass `--no-data-cache` to train from JSONL directly. Keep the old data if you need it to resume a Base checkpoint. Treat these files as privately as the source text.

### Parallel preparation and reusable tokens

`clean` and `prepare {cpt,sft,rl,qat}` automatically use the available CPU cores for larger inputs, taking container quotas into account. Use `--jobs N` to set the worker count, or `--jobs 1` to compare with a single CPU. Jobs keep the original output order and the same train/validation family split. Fast Qwen tokenizers also batch work across CPU threads; `RAYON_NUM_THREADS` can override the default.

KAI stores cleaned TXT documents and tokenized training splits locally under `~/.cache/kai/data` (or `$XDG_CACHE_HOME/kai/data`). Override the location with `KAI_DATA_CACHE_DIR` or `--data-cache-dir` on `clean` and `train`. Use `--no-data-cache` to bypass them. Training checks input content before reuse. A new data version, tokenizer, window length, or incompatible processing change rebuilds the cache. DDP and FSDP2 ranks read one shared cache.

To reuse a prepared dataset on another machine, optionally build a portable cache first. No model weights are loaded; the tokenizer must be available:

```bash
./kai train cpt --dry-run --data data/cpt --model Qwen/Qwen3.5-2B \
  --max-length 2048 \
  --no-hf-upload --data-cache-dir data/cpt/token-cache
```

Use the same tokenizer, processing code, and window size when you train. If you mount this prepared dataset, KAI can read its `token-cache/` even when it is read-only. A missing or nonmatching portable cache is rebuilt in a writable local cache, not on the mounted dataset. The cache can be deleted and rebuilt; it contains your text or token IDs and should stay as private as the corpus. It is not included in Hugging Face checkpoint backups.

[Stage commands and acceptance criteria](guides/training-stages.md)
