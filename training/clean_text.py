"""Clean raw TXT corpora into CPT documents: drop template noise, keep the prose."""
from __future__ import annotations

import argparse
from collections import Counter
from fnmatch import fnmatch
import json
import os
from pathlib import Path
import re
import unicodedata

from .prepare_sft import CONTROL, PRIVATE, file_hash
from .zh_tw import HAN, SIMPLIFIED

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RULES = ROOT / 'training/rules/non_prose.txt'
EXCLUDED_SOURCE_DIRS = frozenset({
    '.git', '.hg', '.svn', '.venv', 'venv', '.conda', '.tox', '.nox', 'node_modules',
    '__pycache__', '.cache', '.pytest_cache', '.mypy_cache', '.ruff_cache',
})

# Structural rules: they hold for any source, so they stay in code.
PERCENT = re.compile(r'^\d+(?:\.\d+)?\s*%$')
NUMERIC = re.compile(r'^[\d\s.,:\-–—/]+$')
FOOTNOTE = re.compile(r'\[\d{1,3}\]')
LINK = re.compile(r'https?://|www\.|\S+@\S+\.\S+')
SHORT = 80


def load_rules(paths):
    """Read rule files: one regex per line, `#` comments, `search:` for substring matching."""
    patterns = []
    for path in paths:
        path = Path(path)
        for number, raw in enumerate(path.read_text(encoding='utf-8').splitlines(), 1):
            line = raw.strip()
            if not line or line.startswith('#'):
                continue
            mode, short = 'full', False
            while True:
                if line.startswith('search:'):
                    mode, line = 'search', line[len('search:'):].strip()
                elif line.startswith('short:'):
                    short, line = True, line[len('short:'):].strip()
                else:
                    break
            if not line:
                raise ValueError(f'{path.name}:{number}: empty pattern')
            try:
                patterns.append((path.name, number, mode, short, re.compile(line), line))
            except re.error as exc:
                raise ValueError(f'{path.name}:{number}: invalid regex {line!r}: {exc}') from exc
    return tuple(patterns)


def clean_line(raw, min_ratio=0.3, rules=()):
    """Normalise one paragraph, or say why it is dropped."""
    line = unicodedata.normalize('NFC', raw).replace('\u3000', ' ').strip()
    line = re.sub(r'[ \t]+', ' ', line)
    line = FOOTNOTE.sub('', line).strip()
    if not line:
        return '', 'blank'
    for _, _, mode, short, pattern, _ in rules:
        # A notice or a credit line inside a long paragraph is prose, not front matter.
        if short and len(line) >= SHORT:
            continue
        if (pattern.fullmatch(line) if mode == 'full' else pattern.search(line)):
            return '', 'template_rule'
    if PERCENT.fullmatch(line) or NUMERIC.fullmatch(line):
        return '', 'numeric'
    if LINK.search(line):
        return '', 'url_or_contact'
    if CONTROL.search(line):
        return '', 'control_token'
    if PRIVATE.search(line):
        return '', 'possible_private_data'
    han = len(HAN.findall(line))
    # A short quoted reply like 「對。」 is prose; a bare …… or 結束 is not. Long lines still
    # have to clear the ratio, so a mostly-Latin paragraph cannot ride on one quote mark.
    dialogue = ('「' in line or '」' in line) and len(line) < 30
    if han < (1 if dialogue else 2):
        return '', 'insufficient_han'
    if not dialogue and han < len(line) * min_ratio:
        return '', 'low_han_ratio'
    if not SIMPLIFIED.isdisjoint(line):
        return '', 'simplified_text'
    return line, 'accepted'


def fingerprint(line):
    return re.sub(r'[\W_]+', '', unicodedata.normalize('NFKC', line).casefold())


def document(path, *, min_ratio=0.3, dedup_min=45, min_paragraphs=3, rules=(), hits=None):
    """Read one file into a single document, reporting every paragraph it dropped."""
    counters, seen, kept = Counter(), set(), []
    text = path.read_text(encoding='utf-8', errors='replace')
    for raw in text.splitlines():
        line, reason = clean_line(raw, min_ratio, rules)
        if line:
            key = fingerprint(line)
            if len(line) >= dedup_min and key in seen:
                reason = 'duplicate_paragraph'
            else:
                seen.add(key)
                kept.append(line)
                if hits is not None:
                    hits['kept'] = hits.get('kept', 0) + 1
        elif reason == 'template_rule' and hits is not None:
            hits['template_rule'] = hits.get('template_rule', 0) + 1
        counters[reason] += 1
    if len(kept) < min_paragraphs:
        return '', counters, 'too_few_paragraphs'
    return '\n'.join(kept), counters, 'accepted'


def estimate_tokens(text):
    return round(len(HAN.findall(text)) / 1.5)


def txt_sources(input_dir):
    """Find corpus files without descending into environment, VCS or cache directories."""
    for folder, dirs, files in os.walk(input_dir, topdown=True, followlinks=False):
        dirs[:] = [name for name in dirs if name.casefold() not in EXCLUDED_SOURCE_DIRS]
        for name in files:
            if fnmatch(name, '*.txt'):
                path = Path(folder) / name
                if path.is_file():
                    yield path


def build(input_dir, output, *, min_ratio=0.3, dedup_min=45, min_paragraphs=3,
          rules=(), rule_files=()):
    input_dir, output = Path(input_dir), Path(output)
    if not input_dir.is_dir():
        raise FileNotFoundError(f'No such input directory: {input_dir}')
    if output.exists() or output.is_symlink():
        raise FileExistsError(f'Choose a new output file: {output}')
    sources = sorted(txt_sources(input_dir))
    if not sources:
        raise ValueError(f'No .txt files under {input_dir.absolute()} '
                         '(environment and cache directories are skipped)')
    by_stem = {}
    for path in sources:
        by_stem.setdefault(path.stem, []).append(path)
    duplicates = [(stem, paths) for stem, paths in sorted(by_stem.items()) if len(paths) > 1]
    if duplicates:
        lines = ['Duplicate document names (TXT filenames must be unique across subfolders):']
        for stem, paths in duplicates:
            lines.append(f'  {stem!r}:')
            lines.extend(f'    {path.absolute()}' for path in paths)
        lines.append('Rename the conflicting files or move unwanted copies outside --input.')
        raise ValueError('\n'.join(lines))
    output.parent.mkdir(parents=True, exist_ok=True)
    totals, rows, dropped, hits = Counter(), Counter(), [], Counter()
    with output.open('x', encoding='utf-8') as dest:
        for path in sources:
            text, counters, verdict = document(path, min_ratio=min_ratio, dedup_min=dedup_min,
                                               min_paragraphs=min_paragraphs, rules=rules, hits=hits)
            totals.update(counters)
            totals[verdict] += 1
            if verdict != 'accepted':
                dropped.append(dict(file=path.name, reason=verdict, **dict(counters)))
                continue
            # One source file is one family, so the validation split cannot share it with train.
            row = dict(doc_id=path.stem, family_id=path.stem,
                       source=str(path.relative_to(input_dir)),
                       paragraphs=text.count('\n') + 1, chars=len(text),
                       tokens=estimate_tokens(text), text=text)
            dest.write(json.dumps(row, ensure_ascii=False) + '\n')
            rows[verdict] += 1
    lines = output.read_text(encoding='utf-8').splitlines()
    report = dict(input=str(input_dir), output=str(output), files=len(sources),
                  documents=rows['accepted'], dropped=dropped,
                  reasons={k: v for k, v in sorted(totals.items())},
                  rules=[dict(file=Path(f).name, path=str(Path(f).resolve()), sha256=file_hash(Path(f)))
                         for f in rule_files],
                  chars=sum(json.loads(line)['chars'] for line in lines),
                  tokens=sum(json.loads(line)['tokens'] for line in lines),
                  output_sha256=file_hash(output))
    return report


def recorded_rules(manifest):
    """The rule files a build used, refusing one that changed or vanished since."""
    rows = json.loads(Path(manifest).read_text(encoding='utf-8'))['rules']
    paths = []
    for row in rows:
        if 'path' not in row:
            raise ValueError(f'{manifest}: no rule file paths recorded, rebuild or pass --rules')
        path = Path(row['path'])
        if not path.is_file():
            raise ValueError(f'{manifest}: rule file is gone: {path}')
        if file_hash(path) != row['sha256']:
            raise ValueError(f'{manifest}: rule file changed since that build: {path}')
        paths.append(path)
    return paths


def verify(path, *, min_ratio=0.3, rules=()):
    """Re-check a produced file: no template noise may survive and no document may be empty."""
    path, seen, paragraphs = Path(path), set(), 0
    for line in path.read_text(encoding='utf-8').splitlines():
        row = json.loads(line)
        if set(row) != {'doc_id', 'family_id', 'source', 'paragraphs', 'chars', 'tokens', 'text'}:
            raise ValueError('Unexpected JSONL fields')
        if row['doc_id'] != row['family_id'] or row['doc_id'] in seen:
            raise ValueError(f'Duplicate or unbound document: {row["doc_id"]}')
        seen.add(row['doc_id'])
        for raw in row['text'].splitlines():
            cleaned, reason = clean_line(raw, min_ratio, rules)
            if cleaned != raw:
                raise ValueError(f'Dirty paragraph survived in {row["doc_id"]}: {reason}')
            paragraphs += 1
        if not row['text'].strip() or row['tokens'] <= 0:
            raise ValueError(f'Empty document: {row["doc_id"]}')
    return dict(documents=len(seen), paragraphs=paragraphs)


def rule_paths(args):
    """The given rule files, otherwise the project's own."""
    return [*(args.rules or [DEFAULT_RULES])]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, metavar='TXT_DIR',
                   help='required when cleaning: recursively search your .txt folder, '
                        'skipping environment and cache directories such as .venv and .git')
    p.add_argument('--output', type=Path, help='new JSONL file to write')
    p.add_argument('--manifest', type=Path,
                   help='manifest to write after a build, or to read back with --check')
    p.add_argument('--rules', type=Path, action='append',
                   help='rule file to use instead of training/rules/non_prose.txt; repeatable. '
                        'One regex per line, prefix search: for substring match')
    p.add_argument('--min-han-ratio', type=float, default=0.3,
                   help='drop a paragraph when fewer than this share of its characters are Han')
    p.add_argument('--dedup-min', type=int, default=45,
                   help='drop exact repeats of paragraphs at least this long')
    p.add_argument('--min-paragraphs', type=int, default=3)
    p.add_argument('--check', action='store_true', help='verify an existing output instead of building')
    args = p.parse_args(argv)
    if not args.check and args.input is None:
        p.error('--input is required when cleaning; specify the folder containing your .txt files')
    try:
        # --check can replay the rules a build recorded, so the flag is not retyped.
        if args.check and args.manifest and not args.rules:
            files = recorded_rules(args.manifest)
        else:
            files = rule_paths(args)
        rules = load_rules(files) if files else ()
        if args.check:
            if not args.output:
                p.error('--check needs --output')
            result = verify(args.output, min_ratio=args.min_han_ratio, rules=rules)
            print(json.dumps(result, ensure_ascii=False))
            return result
        if not args.output:
            p.error('--output is required')
        report = build(args.input, args.output, min_ratio=args.min_han_ratio,
                       dedup_min=args.dedup_min, min_paragraphs=args.min_paragraphs,
                       rules=rules, rule_files=files)
    except (ValueError, FileNotFoundError) as exc:
        p.error(str(exc))
    if args.manifest:
        args.manifest.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({k: report[k] for k in ('files', 'documents', 'chars', 'tokens', 'reasons')},
                     ensure_ascii=False))
    if report['dropped']:
        print(f"dropped {len(report['dropped'])} files:")
        for item in report['dropped']:
            print(f"  {item['file']}: {item['reason']}")
    return report


if __name__ == '__main__':
    main()
