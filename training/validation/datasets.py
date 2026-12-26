"""Validation dataset loading, content fingerprints and token caching."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from hashlib import sha256
import gzip
import json
import os
from pathlib import Path
import tempfile

from .config import DatasetSpec


IGNORED_PARTS = {"token-cache", ".git", "__pycache__"}


def file_digest(path):
    digest = sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def fingerprint_path(path):
    """Fingerprint source files, including names so moves/renames are visible."""
    path = Path(path).expanduser()
    if path.is_file():
        return file_digest(path)
    if not path.is_dir():
        raise FileNotFoundError(f"Validation dataset does not exist: {path}")
    digest = sha256()
    files = []
    for root, directories, names in os.walk(path):
        directories[:] = sorted(name for name in directories if name not in IGNORED_PARTS)
        for name in sorted(names):
            candidate = Path(root) / name
            if candidate.is_symlink() or not candidate.is_file() or candidate.suffix == ".sqlite3":
                continue
            files.append(candidate)
    if not files:
        raise ValueError(f"Validation dataset contains no files: {path}")
    for candidate in files:
        relative = candidate.relative_to(path).as_posix().encode("utf-8")
        digest.update(len(relative).to_bytes(8, "big"))
        digest.update(relative)
        digest.update(bytes.fromhex(file_digest(candidate)))
    return digest.hexdigest()


def _tokenizer_fingerprint(tokenizer):
    if tokenizer is None:
        return None
    try:
        from .. import data_cache

        return data_cache.tokenizer_key(tokenizer)
    except (ImportError, AttributeError, TypeError, ValueError):
        return None


def resolve_file(spec):
    path = spec.path.expanduser()
    if path.is_file():
        return path
    if not path.is_dir():
        raise FileNotFoundError(f"Validation dataset does not exist: {path}")
    candidate = path / spec.file if spec.file else path / "validation.jsonl"
    if candidate.is_file():
        return candidate
    # Evaluation-only folders commonly contain a single split with another name.
    if spec.file is None:
        candidates = sorted(path.glob("*.jsonl"))
        if len(candidates) == 1:
            return candidates[0]
    raise FileNotFoundError(f"Validation dataset split does not exist: {candidate}")


def infer_kind(path):
    manifest = path.parent / "manifest.json" if path.is_file() else path / "manifest.json"
    if manifest.is_file():
        try:
            value = json.loads(manifest.read_text(encoding="utf-8"))
            schema = value.get("schema") if isinstance(value, dict) else None
        except (OSError, ValueError):
            schema = None
        if schema == "kai-cpt-v1":
            return "cpt"
        if schema == "kai-chat-sft-v1":
            return "sft"
    with path.open(encoding="utf-8") as handle:
        for raw in handle:
            if not raw.strip():
                continue
            try:
                row = json.loads(raw)
            except ValueError:
                return "cpt"
            return "cpt" if "text" in row else "sft"
    raise ValueError(f"Validation dataset is empty: {path}")


def _encode(tokenizer, texts):
    backend = getattr(tokenizer, "backend_tokenizer", None)
    if backend is None:
        return [tokenizer.encode(text, add_special_tokens=False) for text in texts]
    return tokenizer(texts, add_special_tokens=False, padding=False, truncation=False,
                     verbose=False)["input_ids"]


def read_rows(path, tokenizer, kind, max_length):
    """Tokenize a validation split without requiring a training sibling split."""
    if kind == "cpt":
        from .. import cpt
        from ..train import Example

        eod = tokenizer.convert_tokens_to_ids("<|endoftext|>")
        if not isinstance(eod, int) or tokenizer.convert_ids_to_tokens(eod) != "<|endoftext|>":
            raise ValueError("Missing Qwen document separator")
        rows = []
        texts = []
        with path.open(encoding="utf-8") as handle:
            for line_no, raw in enumerate(handle, 1):
                if not raw.strip():
                    continue
                try:
                    value = json.loads(raw)
                except ValueError:
                    value = {"text": raw.rstrip("\n")}
                text = value.get("text") if isinstance(value, Mapping) else None
                if not isinstance(text, str) or not text:
                    raise ValueError(f"{path}:{line_no}: CPT validation rows need non-empty text")
                texts.append((line_no, text))
                if len(texts) == 64:
                    rows.extend(_cpt_rows(tokenizer, texts, eod, cpt.windows, max_length, path))
                    texts = []
        rows.extend(_cpt_rows(tokenizer, texts, eod, cpt.windows, max_length, path))
        return rows

    from .. import prepare_sft
    from ..train import encode

    rows = []
    with path.open(encoding="utf-8") as handle:
        for line_no, raw in enumerate(handle, 1):
            if not raw.strip():
                continue
            try:
                example = encode(tokenizer, prepare_sft.messages(json.loads(raw)))
            except (ValueError, KeyError, TypeError) as error:
                raise ValueError(f"{path}:{line_no}: invalid SFT validation row: {error}") from error
            if example.length > max_length:
                raise ValueError(f"{path}:{line_no} has {example.length} tokens; increase max_length")
            rows.append(example)
    return rows


def _cpt_rows(tokenizer, texts, eod, windows, max_length, path):
    from ..train import Example

    rows = []
    for (line_no, _), tokens in zip(texts, _encode(tokenizer, [text for _, text in texts]), strict=True):
        if not tokens or eod in tokens:
            raise ValueError(f"{path}:{line_no}: empty document or unexpected document separator")
        for block in windows([eod, *tokens, eod], max_length):
            rows.append(Example([block[0]], block[1:]))
    return rows


class ValidationDataset(Sequence):
    def __init__(self, name, rows, *, kind, source_fingerprint, tokenizer_fingerprint=None, role="retention",
                 max_length=None):
        self.name = name
        self.rows = tuple(rows)
        self.kind = kind
        self.role = role
        self.source_fingerprint = source_fingerprint
        self.tokenizer_fingerprint = tokenizer_fingerprint
        self.max_length = max_length
        identity = {"source": source_fingerprint, "tokenizer": tokenizer_fingerprint,
                    "kind": kind, "max_length": max_length,
                    "max_observed_length": max((row.length for row in self.rows), default=0)}
        self.fingerprint = sha256(json.dumps(identity, sort_keys=True).encode("utf-8")).hexdigest()

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        if isinstance(index, slice):
            return list(self.rows[index])
        return self.rows[index]

    def supervised_lengths(self):
        return tuple(len(row.target) for row in self.rows)

    def example_lengths(self):
        return tuple(row.length for row in self.rows)

    def supervised_tokens(self):
        return sum(len(row.target) for row in self.rows)


def _cache_path(cache_dir, name):
    return Path(cache_dir) / (sha256(name.encode("utf-8")).hexdigest() + ".json.gz")


def _read_cache(path, key):
    if not path.is_file():
        return None
    try:
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            payload = json.load(handle)
        if not isinstance(payload, dict) or payload.get("key") != key:
            return None
        rows = payload.get("rows")
        if not isinstance(rows, list):
            return None
        for row in rows:
            if (not isinstance(row, list) or len(row) != 2
                    or any(not isinstance(part, list) for part in row)
                    or any(type(token) is not int or token < 0 for part in row for token in part)):
                return None
        return rows
    except (OSError, ValueError, TypeError):
        return None


def _write_cache(path, key, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"key": key, "rows": [[list(row.prompt), list(row.target)] for row in rows]}
    encoded = gzip.compress(json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8"),
                            mtime=0)
    descriptor, temporary = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(encoded)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def load_dataset(spec, tokenizer, max_length, *, cache_dir=None):
    path = resolve_file(spec)
    source = fingerprint_path(path)
    kind = spec.kind or infer_kind(path)
    tokenizer_id = _tokenizer_fingerprint(tokenizer)
    key = sha256(json.dumps({"source": source, "split": str(path.resolve()), "file": spec.file,
                             "kind": kind, "tokenizer": tokenizer_id, "max_length": max_length},
                            sort_keys=True).encode("utf-8")).hexdigest()
    cache = _cache_path(cache_dir, spec.name) if cache_dir is not None else None
    cached = _read_cache(cache, key) if cache is not None else None
    if cached is not None:
        from ..train import Example

        rows = [Example(prompt, target) for prompt, target in cached]
    else:
        rows = read_rows(path, tokenizer, kind, max_length)
        if cache is not None:
            _write_cache(cache, key, rows)
    if not rows:
        raise ValueError(f"Validation dataset is empty: {path}")
    return ValidationDataset(spec.name, rows, kind=kind, source_fingerprint=source,
                             tokenizer_fingerprint=tokenizer_id, role=spec.role, max_length=max_length)


def load_datasets(config, tokenizer, max_length, *, cache_dir=None):
    result = {}
    cache_dir = cache_dir if config.token_cache else None
    for spec in config.datasets:
        result[spec.name] = load_dataset(spec, tokenizer, max_length, cache_dir=cache_dir)
    return result


__all__ = ["ValidationDataset", "file_digest", "fingerprint_path", "load_dataset", "load_datasets",
           "resolve_file"]
