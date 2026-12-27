"""Clean raw TXT corpora into CPT documents: drop template noise, keep the prose."""
from __future__ import annotations

import argparse
from collections import Counter
from functools import partial
from fnmatch import fnmatch
from hashlib import sha256
import json
import os
from pathlib import Path
import re
from shutil import copyfileobj
from tempfile import NamedTemporaryFile, TemporaryFile
import unicodedata

from . import prep_workers, prepared_output
from .containment import ContainmentIndex, exclusions, fingerprint, signature, text_signature
from .data_progress import DataProgress, add_progress_option
from .data_preview import add_preview_option, show_clean_preview
from .prepare_sft import CONTROL, PRIVATE, digest, file_hash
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


def document(path, *, min_ratio=0.3, dedup_min=45, min_paragraphs=3, rules=(), hits=None):
    """Read one file into a single document, reporting every paragraph it dropped."""
    return clean_document(path.read_text(encoding='utf-8', errors='replace'), min_ratio=min_ratio,
                          dedup_min=dedup_min, min_paragraphs=min_paragraphs, rules=rules, hits=hits)


def clean_document(text, *, min_ratio, dedup_min, min_paragraphs, rules, hits=None):
    counters, seen, kept = Counter(), set(), []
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


def clean_source(path, *, cache=None, policy=None, **kwargs):
    if cache is None:
        return path, *document(path, **kwargs)
    raw = path.read_bytes()
    key = digest([policy, sha256(raw).hexdigest()])
    entry = cache / (key + '.json')
    if entry.is_file():
        try:
            record = json.loads(entry.read_bytes())
            result = record['result']
            if record['key'] == key and record['sha256'] == digest(result):
                text, counters, verdict = result
                return path, text, counters, verdict
        except (OSError, TypeError, KeyError, ValueError):
            pass
    result = clean_document(raw.decode('utf-8', errors='replace'), **kwargs)
    # Two launchers may compute the same deterministic document; neither can expose a partial entry.
    with NamedTemporaryFile(dir=cache, prefix='.clean-', delete=False) as temp:
        part = Path(temp.name)
        try:
            temp.write(json.dumps(dict(key=key, result=result, sha256=digest(result)),
                                  ensure_ascii=False, separators=(',', ':')).encode('utf-8'))
            temp.close()
            os.replace(part, entry)
        finally:
            part.unlink(missing_ok=True)
    return path, *result


def build(input_dir, output, *, min_ratio=0.3, dedup_min=45, min_paragraphs=3,
          rules=(), rule_files=(), jobs=None, cache=None, progress=False,
          overwrite=False, manifest=None, on_kept=None, containment=True, auto_threshold=None):
    if auto_threshold is not None and (not containment or not .90 <= auto_threshold <= 1):
        raise ValueError('Automatic containment threshold must be between 0.90 and 1')
    input_dir, output = Path(input_dir), Path(output)
    if not input_dir.is_dir():
        raise FileNotFoundError(f'No such input directory: {input_dir}')
    prepared_output.check_file(output, overwrite)
    if manifest is not None:
        prepared_output.check_file(manifest, overwrite)
        prepared_output.check_inputs(manifest, [output])
    sources = sorted(txt_sources(input_dir))
    if not sources:
        raise ValueError(f'No .txt files under {input_dir.absolute()} '
                         '(environment and cache directories are skipped)')
    protected = [*sources, *rule_files]
    prepared_output.check_inputs(output, protected)
    if manifest is not None:
        prepared_output.check_inputs(manifest, protected)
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
    totals, rows, dropped = Counter(), Counter(), []
    index = ContainmentIndex() if containment else None
    metadata, previews = {}, {}
    chars = tokens = 0
    policy = None
    if cache is not None:
        cache.mkdir(parents=True, exist_ok=True, mode=0o700)
        policy = digest([file_hash(Path(__file__)), file_hash(Path(__file__).with_name('zh_tw.py')),
                         file_hash(Path(__file__).with_name('containment.py')),
                         CONTROL.pattern, CONTROL.flags, PRIVATE.pattern, PRIVATE.flags,
                         [[mode, short, regex.pattern, regex.flags] for _, _, mode, short, regex, _ in rules],
                         min_ratio, dedup_min, min_paragraphs, unicodedata.unidata_version])
    work = partial(clean_source, min_ratio=min_ratio, dedup_min=dedup_min,
                   min_paragraphs=min_paragraphs, rules=rules, cache=cache, policy=policy)
    sizes = {path: path.stat().st_size for path in sources}
    workers = min(len(sources), prep_workers.select(jobs, sum(sizes.values())))
    results = prep_workers.ordered(work, sources, workers, size_of=sizes.__getitem__, rows=1)
    with prepared_output.staged_file(output, overwrite) as part:
        with (part.open('w', encoding='utf-8') as dest,
              DataProgress('Clean | TXT files', len(sources), unit='files', enabled=progress) as meter):
            for path, text, counters, verdict in meter.steps(results):
                totals.update(counters)
                if verdict != 'accepted':
                    totals[verdict] += 1
                    dropped.append(dict(file=path.name, reason=verdict, **dict(counters)))
                    continue
                if index is not None:
                    index.add(path.stem, text_signature(text))
                if auto_threshold is not None:
                    # Cleaning removes damaged lines, so measure corruption on the original.
                    raw = path.read_bytes()
                    metadata[path.stem] = dict(file=path.name, sha256=sha256(raw).hexdigest(),
                                               replacement_chars=raw.decode('utf-8', errors='replace').count('\ufffd'))
                row = dict(doc_id=path.stem, family_id=path.stem,
                           source=str(path.relative_to(input_dir)),
                           paragraphs=text.count('\n') + 1, chars=len(text),
                           tokens=estimate_tokens(text), text=text)
                dest.write(json.dumps(row, ensure_ascii=False) + '\n')
                if on_kept is not None:
                    previews[path.stem] = counters
                rows[verdict] += 1
                chars += row['chars']
                tokens += row['tokens']
        removed = exclusions(index, metadata, auto_threshold) if auto_threshold is not None else {}
        if removed:
            # Decide after the last file so a later anthology can replace an earlier volume.
            with TemporaryFile(dir=part.parent) as filtered:
                with part.open('rb') as source:
                    for line in source:
                        row = json.loads(line)
                        if row['doc_id'] not in removed:
                            filtered.write(line)
                            continue
                        item = removed[row['doc_id']]
                        dropped.append(item)
                        totals[item['reason']] += 1
                        totals['accepted'] -= row['paragraphs']
                        rows['accepted'] -= 1
                        chars -= row['chars']
                        tokens -= row['tokens']
                filtered.seek(0)
                with part.open('wb') as dest:
                    copyfileobj(filtered, dest)
        for doc, counters in previews.items():
            if doc not in removed:
                on_kept(counters)
        report = dict(input=str(input_dir), output=str(output), files=len(sources),
                      documents=rows['accepted'], dropped=dropped,
                      reasons={k: v for k, v in sorted(totals.items())},
                      rules=[dict(file=Path(f).name, path=str(Path(f).resolve()), sha256=file_hash(Path(f)))
                             for f in rule_files],
                      chars=chars, tokens=tokens, token_count_method='estimated_han',
                      auto_threshold=auto_threshold,
                      containment=index.report() if index is not None else None,
                      output_sha256=file_hash(part))
    if manifest is not None:
        with prepared_output.staged_file(manifest, overwrite) as part:
            part.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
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


def verify_row(min_ratio, rules, raw, *, containment=True):
    row = json.loads(raw)
    if set(row) != {'doc_id', 'family_id', 'source', 'paragraphs', 'chars', 'tokens', 'text'}:
        raise ValueError('Unexpected JSONL fields')
    if row['doc_id'] != row['family_id']:
        raise ValueError(f'Duplicate or unbound document: {row["doc_id"]}')
    paragraphs = row['text'].splitlines()
    for text in paragraphs:
        cleaned, reason = clean_line(text, min_ratio, rules)
        if cleaned != text:
            raise ValueError(f'Dirty paragraph survived in {row["doc_id"]}: {reason}')
    if not row['text'].strip() or row['tokens'] <= 0:
        raise ValueError(f'Empty document: {row["doc_id"]}')
    keys = signature(map(fingerprint, paragraphs)) if containment else None
    return row['doc_id'], len(paragraphs), keys


def verify(path, *, min_ratio=0.3, rules=(), jobs=None, progress=False, containment=True):
    """Re-check a produced file: no template noise may survive and no document may be empty."""
    path, seen, paragraphs = Path(path), set(), 0
    index = ContainmentIndex() if containment else None
    work = partial(verify_row, min_ratio, rules, containment=containment)
    with (path.open(encoding='utf-8') as stream,
          DataProgress('Clean | Verifying JSONL', enabled=progress) as meter):
        results = prep_workers.ordered(work, stream, prep_workers.select(jobs, path.stat().st_size),
                                       size_of=len)
        for doc, count, keys in meter.steps(results):
            if doc in seen:
                raise ValueError(f'Duplicate or unbound document: {doc}')
            seen.add(doc)
            if index is not None:
                index.add(doc, keys)
            paragraphs += count
    return dict(documents=len(seen), paragraphs=paragraphs,
                containment=index.report() if index is not None else None)


def rule_paths(args):
    """The given rule files, otherwise the project's own."""
    return [*(args.rules or [DEFAULT_RULES])]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, metavar='TXT_DIR',
                   help='required when cleaning: recursively search your .txt folder, '
                        'skipping environment and cache directories such as .venv and .git')
    p.add_argument('--output', type=Path, help='JSONL file to write')
    p.add_argument('--manifest', type=Path,
                   help='manifest to write after a build, or to read back with --check')
    p.add_argument('--rules', type=Path, action='append',
                   help='rule file to use instead of training/rules/non_prose.txt; repeatable. '
                        'One regex per line, prefix search: for substring match')
    p.add_argument('--min-han-ratio', type=float, default=0.3,
                   help='drop a paragraph when fewer than this share of its characters are Han')
    p.add_argument('--dedup-min', type=int, default=45,
                   help='drop exact repeats of paragraphs at least this long')
    policy = p.add_mutually_exclusive_group()
    policy.add_argument('--containment-mode', choices=('report', 'auto', 'off'), default='report',
                        help='report overlap (default), exclude high-confidence matches, or skip')
    policy.add_argument('--no-containment', dest='containment_mode', action='store_const', const='off')
    p.add_argument('--containment-threshold', type=float, help='auto mode only, 0.90 to 1 (default 0.90)')
    p.add_argument('--min-paragraphs', type=int, default=3)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--check', action='store_true', help='verify an existing output instead of building')
    mode.add_argument('--overwrite', action='store_true', help='replace existing output and manifest files')
    from . import data_cache

    data_cache.add_options(p)
    prep_workers.job_count(p)
    add_progress_option(p)
    add_preview_option(p, what='show filtering and cleaned paragraphs for the first N documents')
    args = p.parse_args(argv)
    prep_workers.check_jobs(p, args.jobs)
    auto = args.containment_mode == 'auto'
    if args.containment_threshold is not None and not auto:
        p.error('--containment-threshold requires --containment-mode auto')
    if args.check and auto:
        p.error('--check is read-only; omit --containment-mode auto')
    threshold = .90 if args.containment_threshold is None else args.containment_threshold
    if not args.check and args.input is None:
        p.error('--input is required when cleaning; specify the folder containing your .txt files')
    sample_stats = []

    def track_sample(counters):
        if len(sample_stats) < args.preview:
            sample_stats.append(counters)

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
            result = verify(args.output, min_ratio=args.min_han_ratio, rules=rules,
                            jobs=args.jobs, progress=not args.no_progress, containment=args.containment_mode != 'off')
            if args.manifest and file_hash(args.output) != json.loads(args.manifest.read_text())['output_sha256']:
                raise ValueError('Cleaning manifest checksum mismatch')
            print(json.dumps(result, ensure_ascii=False))
            show_clean_preview(args.output, args.preview)
            return result
        if not args.output:
            p.error('--output is required')
        cache = data_cache.location(args)
        report = build(args.input, args.output, min_ratio=args.min_han_ratio,
                       dedup_min=args.dedup_min, min_paragraphs=args.min_paragraphs,
                       rules=rules, rule_files=files, jobs=args.jobs,
                       cache=cache / 'clean-v1' if cache is not None else None,
                       progress=not args.no_progress, overwrite=args.overwrite, manifest=args.manifest,
                       on_kept=track_sample if args.preview else None, containment=args.containment_mode != 'off',
                       auto_threshold=threshold if auto else None)
    except (ValueError, OSError) as exc:
        p.error(str(exc))
    print(json.dumps({k: report[k] for k in ('files', 'documents', 'chars', 'tokens', 'reasons', 'containment')},
                     ensure_ascii=False))
    if report['dropped']:
        print(f"dropped {len(report['dropped'])} files:")
        for item in report['dropped']:
            print(f"  {item['file']}: {item['reason']}")
    show_clean_preview(args.output, args.preview, stats=sample_stats)
    return report


if __name__ == '__main__':
    main()
