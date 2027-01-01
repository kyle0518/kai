"""Stream reviewed CPT documents or verifiable RL tasks into disjoint, audited JSONL splits."""
from __future__ import annotations

import argparse
from collections import Counter
from functools import partial
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import unicodedata

from . import prepare_sft as audit, prep_workers, prepared_output
from . import containment
from .data_progress import DataProgress, add_progress_option
from .data_preview import add_preview_option, show_split_preview
from .zh_tw import HAN, SIMPLIFIED

SCHEMA = {'cpt': 'kai-cpt-v1', 'rl': 'kai-rlvr-v1'}
# Backward-compatible budget when the caller does not set a target.
DEFAULT_VALIDATION_TOKENS = 100000
# Explicit volume suffixes only. Do not conflate unrelated titles containing numbers.
VOLUME = re.compile(r'(.{2,}?)(?:[.。_ ]+|[(【\[]\s*)'
                    r'(?:[上中下](?:冊|卷)?|\d{1,3}|第[一二三四五六七八九十百零〇\d]+[冊卷部])'
                    r'[)】\]]?(?:[,、].*)?')
# Smoke data only. No web scrape, answer model, hidden instruction or external API.
SEEDS = {
    'cpt': [
        {'doc_id': str(i), 'text': text} for i, text in enumerate((
            '清晨的市場飄著豆漿香，攤商忙著整理當季蔬果，把價牌放到架子上。',
            '圖書館的還書箱全天開放。閉館後歸還的書籍，館員會在次日處理。',
            '社區步道沿著溪岸蜿蜒，雨季容易積水，出發前記得先查天氣預報。',
            '若要搭區間車前往小鎮，請先看清楚停靠車站，並預留轉乘的時間。',
            '雨後山林雲霧繚繞，陽光穿過樹梢，照亮蕨類葉片上的水珠。',
            '寫會議紀錄時，應分清楚提案與決議，列出每項工作的負責人及期限。',
        ))
    ],
    'rl': [
        {'prompt': prompt, 'answer': answer} for prompt, answer in (
            ('一週有幾天？只填阿拉伯數字。', '7'),
            ('請只輸出大寫英文字母 A。', 'A'),
            ('從「山、海、花」選出第二個字，只回覆該字。', '海'),
            ('請只寫出十進位的 3 加 4 的結果。', '7'),
            ('只回覆「晴」這個字，不要引號。', '晴'),
            ('排序 4、2、5，僅輸出最小的阿拉伯數字。', '2'),
        )
    ],
}


def clean(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError('missing_text')
    value = unicodedata.normalize('NFC', value.replace('\r\n', '\n').replace('\r', '\n')).strip()
    if audit.CONTROL.search(value):
        raise ValueError('control_token')
    if audit.PRIVATE.search(value):
        raise ValueError('possible_private_data')
    return value


def tokens(text):
    """Token estimate matching clean_text, so budgets line up with the manifest."""
    return round(len(HAN.findall(text)) / 1.5)


def fields(stage, row):
    if not isinstance(row, dict):
        raise ValueError('bad_schema')
    if stage == 'cpt':
        text = clean(row.get('text'))
        if len(HAN.findall(text)) < 12:
            raise ValueError('insufficient_han')
        if not SIMPLIFIED.isdisjoint(text):
            raise ValueError('simplified_text')
        return {'text': text}
    prompt, answer = clean(row.get('prompt')), clean(row.get('answer'))
    if not HAN.search(prompt) or not SIMPLIFIED.isdisjoint(answer):
        raise ValueError('script')
    return {'prompt': prompt, 'answer': answer}


def identity(stage, payload):
    # Punctuation is meaningful in exact-format tasks. Do not flatten "1.2" to "12".
    if stage == 'rl':
        return audit.digest(' '.join(payload['prompt'].split()))
    return audit.digest(audit.key(payload['text']))


def sample(stage, path, source, *, progress=False, label='Read input'):
    if path is None:
        rows = SEEDS[stage]
        source.update(sha256=audit.digest(rows), rows=len(rows))
        with DataProgress(label, len(rows), enabled=progress) as meter:
            yield from meter.steps(enumerate(rows, 1))
    else:
        yield from audit.read_rows(path, None, 0, source, progress=progress, label=label)


def screen(stage, reserved, item):
    line, raw = item
    try:
        row = json.loads(raw) if isinstance(raw, bytes) else raw
        payload = fields(stage, row)
        doc = clean(row.get('doc_id')) if stage == 'cpt' else None
        label = clean(row['family_id']) if 'family_id' in row else None
    except (json.JSONDecodeError, UnicodeDecodeError):
        return line, 'invalid_json', None
    except ValueError as exc:
        return line, str(exc), None
    uid = identity(stage, payload)
    blocked = reserved.overlaps([audit.key(value) for value in payload.values()])
    weight = tokens(payload.get('text') or payload.get('prompt') or '')
    return line, None, (payload, doc, label, uid, blocked, weight)


def prior_training(path, index):
    """Include old books absent from today's corpus when testing new validation candidates."""
    ids = set()
    if path is not None:
        with path.open(encoding='utf-8') as src:
            for row in map(json.loads, src):
                uid = row['id']
                ids.add(uid)
                if uid not in index.documents:
                    index.add(uid, containment.text_signature(row['text']))
    return ids


def prior_lineage(path, groups=None):
    """Recover stable hashed family aliases, even for absent earlier volumes.

    Old v1 manifests predate this metadata. They remain readable, but absent
    training rows cannot establish safe new evaluation-family membership.
    """
    if path is None:
        return set(), False, False
    folder = path.parent
    manifest = json.loads((folder / 'manifest.json').read_text(encoding='utf-8'))
    lineage = manifest.get('family_lineage')
    historical = set(manifest.get('historical_train_aliases', ()))
    old_train = set(historical)
    for split in ('train', 'validation'):
        with (folder / f'{split}.jsonl').open(encoding='utf-8') as source:
            for row in map(json.loads, source):
                uid, family = row['id'], row['family_id']
                aliases = lineage[family] if lineage is not None else (uid, family)
                if split == 'train':
                    old_train.update(aliases)
                if groups is not None:
                    for alias in aliases:
                        groups.link(uid, alias)
    return old_train, lineage is None, bool(manifest.get('legacy_prior_lineage_incomplete'))


def checked_lineage(manifest, family_rows):
    """Validate the persisted alias index independently of preparation."""
    lineage = manifest.get('family_lineage')
    if lineage is None:
        return None  # Read compatibility for splits made before the alias index.
    if not isinstance(lineage, dict) or set(lineage) != set(family_rows):
        raise ValueError('CPT family lineage does not cover the saved families')
    seen = set()
    for group, aliases in lineage.items():
        if (not isinstance(aliases, list) or not aliases
                or any(not isinstance(alias, str) or not re.fullmatch('[0-9a-f]{64}', alias) for alias in aliases)
                or aliases != sorted(set(aliases)) or group != aliases[0]
                or not family_rows[group] <= set(aliases) or seen.intersection(aliases)):
            raise ValueError('Invalid or overlapping CPT family lineage')
        seen.update(aliases)
    history = manifest.get('historical_train_aliases', [])
    if (not isinstance(history, list)
            or any(not isinstance(alias, str) or not re.fullmatch('[0-9a-f]{64}', alias) for alias in history)
            or history != sorted(set(history))):
        raise ValueError('Invalid historical CPT training lineage')
    return lineage


def spool(stage, inputs, tmp, reserved, jobs=None, *, progress=False, previous_train=None, fixed_validation=None):
    # Keep text on disk. Linked documents, aliases, duplicate prompts and declared
    # near-duplicate families cannot bridge the two splits.
    groups, seen, blocked = audit.Families(), {}, set()
    counts, sources, row_weights = Counter(), [], {}
    overlaps = containment.ContainmentIndex() if stage == 'cpt' else None
    paths = inputs or [None]
    with tmp.open('w', encoding='utf-8') as dest:
        for index, path in enumerate(paths):
            if path and path.suffix.lower() != '.jsonl':
                raise ValueError('Expected newline-delimited .jsonl input')
            source = {'file': path.name if path else 'synthetic-smoke'}
            sources.append(source)
            work = partial(screen, stage, reserved)
            workers = prep_workers.select(jobs, path.stat().st_size) if path else 1
            raw = sample(stage, path, source, progress=progress,
                         label=f'{stage.upper()} | Reading input {index + 1}/{len(paths)}')
            for line, reason, result in prep_workers.ordered(work, raw, workers, size_of=audit.raw_size):
                counts['sampled'] += 1
                if reason:
                    counts[reason] += 1
                    continue
                payload, doc, label, uid, is_blocked, weight = result
                if stage == 'cpt':
                    groups.link(uid, audit.digest(['doc_id', doc]))
                    volume = VOLUME.fullmatch(unicodedata.normalize('NFKC', doc))
                    if volume:
                        groups.link(uid, audit.digest(['volume_series', volume[1].strip()]))
                if label:
                    groups.link(uid, audit.digest(['family_id', label]))
                if is_blocked:
                    blocked.add(uid)
                    counts['held_out'] += 1
                    continue
                if uid in seen:
                    if stage == 'rl' and seen[uid] != payload['answer']:
                        raise ValueError(f'Conflicting answers for the same prompt at source {index}:{line}')
                    counts['duplicate'] += 1
                    continue
                seen[uid] = payload.get('answer')
                if overlaps is not None:
                    overlaps.add(uid, containment.text_signature(payload['text']))
                row_weights[uid] = weight
                record = dict(id=uid, source=index, row=line, **payload)
                dest.write(json.dumps(record, ensure_ascii=False) + '\n')
    links = []
    fixed_nodes = set()
    previous = set()
    historical, legacy = set(), False
    if overlaps is not None:
        previous = prior_training(previous_train, overlaps)
        historical, missing_aliases, inherited_incomplete = prior_lineage(previous_train, groups)
        # A legacy reference missing its original training rows has no reliable
        # alias index. Never let that uncertainty enlarge the old holdout.
        legacy = inherited_incomplete or missing_aliases and bool(previous.difference(seen))
        if fixed_validation is not None:
            fixed_manifest, fixed_rows = fixed_validation
            fixed_nodes.update(fixed_manifest.get('fixed_validation_aliases', ()))
            for row in fixed_rows:
                uid = row['id']
                fixed_nodes.add(uid)
                if uid not in overlaps.documents:
                    overlaps.add(uid, containment.text_signature(row['text']))
        for match in overlaps.matches:
            if containment.related(match):
                groups.link(match['shorter'], match['longer'])
                links.append(match)
    fixed_roots = {groups.root(uid) for uid in fixed_nodes}
    if fixed_roots.intersection(groups.root(uid) for uid in previous | historical):
        raise ValueError('New CPT data links the fixed validation family to previous training; rebuild a clean holdout')
    excluded = {groups.root(uid) for uid in blocked} | fixed_roots
    if fixed_validation is not None:
        counts['fixed_validation_excluded'] = sum(groups.root(uid) in fixed_roots for uid in seen)
    kept = {uid: groups.root(uid) for uid in seen if groups.root(uid) not in excluded}
    # Later duplicate rows can connect two families after their weights were counted.
    # Aggregate only after all unions, using the final roots of accepted rows.
    weight = Counter()
    for uid, group in kept.items():
        weight[group] += row_weights[uid]
    counts.update(accepted=len(kept), held_out_family=len(seen) - len(kept))
    manifest = dict(counts=dict(counts), sources=sources)
    if overlaps is not None:
        # Persist every stable node (document ID, volume-series ID, declared
        # family ID, row ID and inherited aliases) for each retained root.
        active = set(kept.values())
        lineage = {g: [] for g in active}
        for alias in list(groups.parent):
            g = groups.root(alias)
            if g in active:
                lineage[g].append(alias)
        if fixed_validation is not None:
            fixed_manifest, fixed_rows = fixed_validation
            for row in fixed_rows:
                family = row['family_id']
                aliases = (fixed_manifest.get('family_lineage') or {}).get(family, [family, row['id']])
                lineage.setdefault(family, []).extend(aliases)
            manifest['fixed_validation_aliases'] = sorted(alias for alias in groups.parent if groups.root(alias) in fixed_roots)
            manifest['fixed_validation_sha256'] = fixed_manifest['files']['validation']['sha256']
        manifest.update(overlap_links=links, containment_sha256=audit.file_hash(Path(containment.__file__)),
                        previous_train_sha256=audit.file_hash(previous_train) if previous_train else None,
                        family_lineage={g: sorted(set(aliases)) for g, aliases in sorted(lineage.items())},
                        historical_train_aliases=sorted(historical | previous),
                        legacy_prior_lineage_incomplete=legacy)
    return kept, weight, manifest, {groups.root(uid) for uid in previous | historical}


def verify_row(stage, reserved, line):
    row = json.loads(line)
    payload = fields(stage, row)
    uid = identity(stage, payload)
    if (set(row) != {'id', 'source', 'row', 'family_id', *payload}
            or not payload.items() <= row.items() or uid != row['id']
            or reserved.overlaps([audit.key(t) for t in payload.values()])):
        raise ValueError('Unexpected fields, duplicate or held-out example')
    return uid, row['family_id'], containment.text_signature(payload['text']) if stage == 'cpt' else None


def verify(folder, stage, *, previous_ids=(), previous_train=None, jobs=None, progress=False):
    manifest = json.loads((folder / 'manifest.json').read_text(encoding='utf-8'))
    reserved = audit.Holdout()
    if (manifest.get('schema') != SCHEMA[stage] or manifest.get('review_required') is not False
            or manifest.get('held_out_sha256') != reserved.sha256):
        raise ValueError('Wrong stage, unreviewed examples or changed holdout')
    ids, groups = set(), set()
    overlaps = containment.ContainmentIndex() if stage == 'cpt' else None
    validation = set()
    family_rows, validation_groups = {}, set()
    missing = set(previous_ids)
    for split in ['train', 'validation']:
        file = folder / f'{split}.jsonl'
        metadata = manifest['files'][split]
        if audit.file_hash(file) != metadata['sha256']:
            raise ValueError(f'Checksum mismatch: {split}')
        families = set()
        with (file.open(encoding='utf-8') as stream,
              DataProgress(f'{stage.upper()} | Verifying {split}', metadata['rows'],
                           enabled=progress) as meter):
            n = 0
            work = partial(verify_row, stage, reserved)
            results = prep_workers.ordered(work, stream, prep_workers.select(jobs, file.stat().st_size),
                                           size_of=len)
            for n, (uid, family, keys) in enumerate(meter.steps(results), 1):
                if uid in ids:
                    raise ValueError('Unexpected fields, duplicate or held-out example')
                families.add(family)
                family_rows.setdefault(family, set()).add(uid)
                ids.add(uid)
                if overlaps is not None:
                    overlaps.add(uid, keys)
                if split == 'validation':
                    validation.add(uid)
                    validation_groups.add(family)
                    missing.discard(uid)
        if groups & families or n != metadata['rows'] or not n:
            raise ValueError('Train/validation leakage, empty split or wrong row count')
        groups |= families
    if len(ids) != manifest['counts']['accepted']:
        raise ValueError('Wrong total count')
    if missing:
        raise ValueError(f'{len(missing)} previous validation rows are not in validation')
    if overlaps is not None:
        previous = prior_training(previous_train, overlaps)
        if previous & validation:
            raise ValueError('Previous training rows in validation')
        for match in overlaps.matches:
            a, b = match['shorter'], match['longer']
            if (a in validation) != (b in validation) and containment.related(match):
                raise ValueError(f'Cross-split document overlap: {a} and {b}')
        lineage = checked_lineage(manifest, family_rows)
        history, missing_aliases, inherited_incomplete = prior_lineage(previous_train)
        if lineage is not None:
            fixed_aliases = manifest.get('fixed_validation_aliases')
            if fixed_aliases is not None:
                if (not isinstance(fixed_aliases, list) or any(not isinstance(v, str) or not re.fullmatch('[0-9a-f]{64}', v) for v in fixed_aliases)
                        or fixed_aliases != sorted(set(fixed_aliases))
                        or manifest.get('fixed_validation_sha256') != manifest['files']['validation']['sha256']
                        or any(not set(lineage[g]) <= set(fixed_aliases) for g in validation_groups)
                        or any(set(fixed_aliases).intersection(lineage[g]) for g in family_rows if g not in validation_groups)
                        or set(fixed_aliases).intersection(history | set(manifest.get('historical_train_aliases', ())))):
                    raise ValueError('Invalid fixed evaluation lineage or training overlap')
            history.update(manifest.get('historical_train_aliases', ()))
            if any(history.intersection(lineage[g]) for g in validation_groups):
                raise ValueError('Previously trained CPT family in validation')
        if inherited_incomplete or missing_aliases and previous.difference(ids):
            if validation.difference(previous_ids):
                raise ValueError('Legacy CPT reference lacks family lineage; cannot safely enlarge validation')
    return manifest


def previous_validation(folder, stage, *, jobs=None, progress=False):
    """Verified old row IDs and their old families, not unstable union-find roots alone."""
    folder = Path(folder)
    verify(folder, stage, jobs=jobs, progress=progress)
    with (folder / 'validation.jsonl').open(encoding='utf-8') as stream:
        return {row['id']: row['family_id'] for row in map(json.loads, stream)}


def hold_out(groups, weight, *, fraction=None, budget=None, keep=None, excluded=()):
    """Whole families for validation, never more than the trainer will actually score."""
    pinned = set(keep or ())
    chosen = [g for g in groups if g in pinned]
    if len(chosen) == len(groups):
        raise ValueError('Previous validation families now cover every usable family; no training split')
    held = sum(weight.get(g, 0) for g in chosen)
    size = None if fraction is None else max(1, min(len(groups) - 1, round(fraction * len(groups))))
    # Never put more than half the corpus out of reach, however small the budget is.
    limit = max(1, len(groups) // 2)
    for group in groups:
        if group in chosen or group in excluded:
            continue
        if size is not None and len(chosen) >= size:
            break
        # A book that would overshoot the budget is skipped, not truncated.
        if size is None and len(chosen) >= limit:
            break
        if size is None and held + weight.get(group, 0) > budget:
            continue
        chosen.append(group)
        held += weight.get(group, 0)
    if not chosen:
        # A single book bigger than the budget would be scored only in part, so take the
        # smallest one that still fits; fall back to the smallest of all if none does.
        pool = [g for g in groups if g not in excluded]
        if not pool:
            raise ValueError('No validation candidates outside previous training')
        chosen = [min(pool, key=lambda g: weight.get(g, 0))]
    return chosen, sum(weight.get(g, 0) for g in chosen)


def balanced_holdout(groups, weight, target, budget, pinned):
    """Choose whole families near an equal token share, reserving space for later picks."""
    chosen = [g for g in groups if g in pinned]
    candidates = [g for g in groups if g not in pinned]
    remaining = budget - sum(weight[g] for g in chosen)
    slots = target - len(chosen)
    if not 0 <= slots <= len(candidates) or sum(sorted(weight[g] for g in candidates)[:slots]) > remaining:
        raise ValueError('Cannot fit requested validation families within budget with prior rows pinned')
    # Any of the smallest 'slots' families fits. For every larger pick,
    # leave room for the smallest 'slots - 1'. Seeded order breaks size ties.
    candidates.sort(key=weight.get)
    while slots:
        target_size = remaining / slots
        reserve = sum(weight[g] for g in candidates[:slots-1])
        feasible = [g for i, g in enumerate(candidates)
                    if i < slots or weight[g] + reserve <= remaining]
        pick = min(feasible, key=lambda g: abs(weight[g] - target_size))
        candidates.remove(pick)
        remaining -= weight[pick]
        chosen.append(pick)
        slots -= 1
    return chosen, budget - remaining


def exact_weights(tmp, kept, model, revision, progress):
    from . import data_cache, qwen

    data_cache.fast_threads()
    tok = qwen.load_tokenizer(model, revision)
    weights = Counter()
    with (tmp.open(encoding='utf-8') as rows,
          DataProgress('CPT | Counting tokens', len(kept), enabled=progress) as meter):
        for batch in prep_workers.chunked(rows, len, max_rows=64):
            documents = [row for row in map(json.loads, batch) if row['id'] in kept]
            if not documents:
                continue
            encoded = data_cache.ids(tok, [row['text'] for row in documents])
            for row, ids in zip(documents, encoded, strict=True):
                weights[kept[row['id']]] += len(ids)
                meter.advance()
    return weights


def prepare(stage, output, inputs=None, *, fraction=None, seed=42, keep=None, budget=None, jobs=None,
            tokenizer=None, revision=None, progress=False, overwrite=False, validation_families=None,
            previous_train=None, fixed_validation=None):
    fixed = None
    if fixed_validation is not None:
        if stage != 'cpt' or keep or previous_train is not None or fraction is not None or validation_families is not None:
            raise ValueError('--fixed-validation is a separate CPT mode; it cannot select or enlarge validation families')
        prior = Path(fixed_validation)
        previous_train = prior / 'train.jsonl'
        meta = verify(prior, 'cpt', jobs=jobs, progress=progress)
        with (prior / 'validation.jsonl').open(encoding='utf-8') as stream:
            fixed_rows = list(map(json.loads, stream))
        fixed = meta, fixed_rows
    if validation_families is not None and (stage != 'cpt' or fraction is not None or validation_families < 1):
        raise ValueError('Use a positive --validation-families with CPT token budgets only')
    if (tokenizer is not None and stage != 'cpt') or (revision is not None and tokenizer is None):
        raise ValueError('CPT --tokenizer is required to prepare token IDs or use --revision')
    if fraction is not None and not 0 < fraction < 1:
        raise ValueError('Expected 0 < validation fraction < 1')
    if fraction is None and budget is None:
        budget = DEFAULT_VALIDATION_TOKENS
    if budget is not None and budget < 1:
        raise ValueError('Expected a positive validation token budget')
    files = {'manifest.json', 'train.jsonl', 'validation.jsonl'}
    nested = {}
    if stage == 'cpt':
        from . import cpt_tokens

        token_files = (cpt_tokens.MANIFEST, *cpt_tokens.FILES)
        nested[cpt_tokens.SUBDIR] = token_files
        files.update(cpt_tokens.PREFIX + name for name in token_files)
    protected = list(inputs or ())
    if fixed_validation is not None:
        protected.append(Path(fixed_validation))
    if tokenizer and Path(tokenizer).is_dir():
        protected.append(tokenizer)
    prepared_output.check_inputs(output, protected, directory=True)
    prepared_output.check_split(output, overwrite, SCHEMA[stage], files, nested)
    output.parent.mkdir(parents=True, exist_ok=True)
    reserved = audit.Holdout()
    # Named so a killed run leaves something recognisable next to --output.
    with TemporaryDirectory(dir=output.parent, prefix='.kai-split-') as td:
        tmp, folder = Path(td) / 'rows', Path(td) / 'ready'
        folder.mkdir()
        kept, weight, manifest, excluded = spool(stage, inputs, tmp, reserved, jobs, progress=progress,
                                                previous_train=previous_train, fixed_validation=fixed)
        groups = sorted(set(kept.values()), key=lambda g: audit.digest([seed, g]))
        if len(groups) < (1 if fixed is not None else 2):
            raise ValueError('Need usable independent training families: ' + str(manifest['counts']) if fixed is not None
                             else 'Need at least two usable independent families: ' + str(manifest['counts']))
        if fixed is not None:
            # No prior training documents are copied. Keep the validation file
            # byte-for-byte, including order, and only train on the new inputs.
            fixed_manifest, fixed_rows = fixed
            previous_ids = {r['id'] for r in fixed_rows}
            val_ids = {r['id']: r['family_id'] for r in fixed_rows}
            val_weight = Counter()
            if tokenizer is not None:
                from . import qwen
                revision = qwen.training_revision(tokenizer, revision)
                weight = exact_weights(tmp, kept, tokenizer, revision, progress)
                val_weight = exact_weights(Path(fixed_validation) / 'validation.jsonl', val_ids, tokenizer, revision, progress)
            else:
                for r in fixed_rows:
                    val_weight[r['family_id']] += tokens(r['text'])
            manifest.update(token_count_method='tokenizer' if tokenizer else 'estimated_han',
                            train_tokens=sum(weight.values()), validation_families=len(val_weight), train_families=len(groups),
                            validation_family_tokens=dict(val_weight))
            # Source/row fields in the byte-identical validation file refer to
            # its original reference, not to B's fresh train source indices.
            manifest['fixed_validation_source_manifest_sha256'] = fixed_manifest.get(
                'fixed_validation_source_manifest_sha256', audit.file_hash(Path(fixed_validation) / 'manifest.json'))
            manifest['fixed_validation_sources'] = fixed_manifest.get('fixed_validation_sources', fixed_manifest['sources'])
            manifest['counts']['fixed_validation_rows'] = len(fixed_rows)
            manifest['counts']['accepted'] += len(fixed_rows)
            manifest.update(schema=SCHEMA[stage], seed=seed, validation_fraction=None, validation_budget=None,
                            validation_tokens=sum(val_weight.values()), kept_from_previous=len(val_weight),
                            kept_from_previous_rows=len(previous_ids), held_out_sha256=reserved.sha256,
                            review_required=False, files={}, pipeline_sha256=audit.file_hash(Path(__file__)))
            import shutil
            shutil.copyfile(Path(fixed_validation) / 'validation.jsonl', folder / 'validation.jsonl')
            with (tmp.open(encoding='utf-8') as rows, (folder / 'train.jsonl').open('w', encoding='utf-8') as train,
                  DataProgress('CPT | Writing new training split', len(kept), enabled=progress) as meter):
                for line in rows:
                    row = json.loads(line)
                    if row['id'] in kept:
                        row['family_id'] = kept[row['id']]
                        train.write(json.dumps(row, ensure_ascii=False) + '\n')
                        meter.advance()
            for name, count in (('train', len(kept)), ('validation', len(fixed_rows))):
                manifest['files'][name] = dict(rows=count, sha256=audit.file_hash(folder / f'{name}.jsonl'))
            (folder / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
            verify(folder, stage, previous_ids=previous_ids, previous_train=previous_train, jobs=jobs, progress=progress)
            if tokenizer is not None:
                from . import cpt_tokens
                meta = cpt_tokens.build(folder, tokenizer, revision, verified=manifest, progress=progress)
                if any(meta['splits'][s]['tokens'] != manifest[s + '_tokens'] for s in ('train', 'validation')):
                    raise ValueError('CPT token count changed between splitting and encoding')
            prepared_output.publish_split(folder, output, overwrite, SCHEMA[stage], files, nested)
            return manifest
        # More chapters or aliases can change the canonical root. Resolve each old
        # validation row against the new graph, then preserve its entire family.
        previous_ids = set(keep or ())
        missing = previous_ids.difference(kept)
        if missing:
            raise ValueError(f'{len(missing)} previous validation rows are missing from usable input; '
                             'provide the prior rows or start a separately tracked split')
        pinned = {kept[uid] for uid in previous_ids}
        if pinned & excluded:
            raise ValueError('Previous training and validation now overlap in one family')
        if manifest.get('legacy_prior_lineage_incomplete'):
            if any(g in pinned and uid not in previous_ids for uid, g in kept.items()):
                raise ValueError('Legacy CPT reference lacks family lineage; cannot safely enlarge validation')
            if validation_families is not None and validation_families != len(pinned):
                raise ValueError('Legacy CPT reference lacks family lineage; rebuild the prior split from its original inputs before enlarging validation')
            excluded.update(set(groups) - pinned)
        eligible = [g for g in groups if g not in excluded]
        if tokenizer is not None:
            from . import qwen
            revision = qwen.training_revision(tokenizer, revision)
            weight = exact_weights(tmp, kept, tokenizer, revision, progress)
        if validation_families is not None:
            if validation_families >= len(groups):
                raise ValueError('Validation families must leave a training family')
            order, held_tokens = balanced_holdout(eligible, weight, validation_families, budget, pinned)
        else:
            order, held_tokens = hold_out(groups, weight, fraction=fraction, budget=budget, keep=pinned,
                                          excluded=excluded)
        held = set(order)
        if stage == 'cpt':
            manifest.update(token_count_method='tokenizer' if tokenizer else 'estimated_han',
                            train_tokens=sum(weight.values()) - held_tokens,
                            validation_families=len(held), train_families=len(groups) - len(held),
                            validation_family_tokens={g: weight[g] for g in order})
        manifest.update(schema=SCHEMA[stage], seed=seed, validation_fraction=fraction,
                        validation_budget=budget, validation_tokens=held_tokens,
                        kept_from_previous=len(pinned), kept_from_previous_rows=len(previous_ids),
                        held_out_sha256=reserved.sha256, review_required=False, files={},
                        pipeline_sha256=audit.file_hash(Path(__file__)))
        counts = Counter()
        with (tmp.open(encoding='utf-8') as rows,
              (folder / 'train.jsonl').open('w', encoding='utf-8') as train,
              (folder / 'validation.jsonl').open('w', encoding='utf-8') as validation,
              DataProgress(f'{stage.upper()} | Writing splits', len(kept), enabled=progress) as meter):
            for line in rows:
                row = json.loads(line)
                if row['id'] not in kept:
                    continue
                row['family_id'] = kept[row['id']]
                name, dest = ('validation', validation) if row['family_id'] in held else ('train', train)
                dest.write(json.dumps(row, ensure_ascii=False) + '\n')
                counts[name] += 1
                meter.advance()
        for name in ['train', 'validation']:
            manifest['files'][name] = dict(rows=counts[name], sha256=audit.file_hash(folder / f'{name}.jsonl'))
        (folder / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n',
                                               encoding='utf-8')
        verify(folder, stage, previous_ids=previous_ids, previous_train=previous_train, jobs=jobs, progress=progress)
        if tokenizer is not None:
            from . import cpt_tokens

            meta = cpt_tokens.build(folder, tokenizer, revision, verified=manifest, progress=progress)
            if any(meta['splits'][s]['tokens'] != manifest[s + '_tokens'] for s in ('train', 'validation')):
                raise ValueError('CPT token count changed between splitting and encoding')
        prepared_output.publish_split(folder, output, overwrite, SCHEMA[stage], files, nested)
    return manifest


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=SCHEMA)
    p.add_argument('--output', type=Path, required=True)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--input', type=Path, nargs='+')
    mode.add_argument('--smoke', action='store_true', help='use tiny synthetic data for plumbing only')
    mode.add_argument('--check', action='store_true', help='verify an existing output without changing it')
    p.add_argument('--overwrite', action='store_true', help='replace an existing KAI split for this stage')
    mode.add_argument('--tokenize-existing', action='store_true',
                      help='CPT only: append whole-document tokens to an audited split')
    p.add_argument('--tokenizer', help='CPT only: local tokenizer snapshot or Hugging Face model ID')
    p.add_argument('--revision', help='immutable tokenizer revision, for Hugging Face snapshots')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--validation-fraction', type=float,
                   help='hold out this share of families instead of a token budget')
    p.add_argument('--validation-tokens', type=int, default=DEFAULT_VALIDATION_TOKENS,
                   help='token budget for whole families (estimated without --tokenizer); prior validation can exceed it '
                        '(default 100000)')
    p.add_argument('--validation-families', type=int,
                   help='CPT: balance this many whole families within --validation-tokens')
    holdouts = p.add_mutually_exclusive_group()
    holdouts.add_argument('--keep-validation', type=Path,
                          help='retain previous validation rows and keep old CPT training content out of validation')
    holdouts.add_argument('--fixed-validation', type=Path,
                          help='CPT: copy only the exact prior validation split; train on new inputs, excluding related families')
    prep_workers.job_count(p)
    add_progress_option(p)
    add_preview_option(p, what='show split sizes and the first N samples in each split')
    args = p.parse_args(argv)
    prep_workers.check_jobs(p, args.jobs)
    if args.fixed_validation is not None and (args.stage != 'cpt' or args.input is None
            or args.validation_fraction is not None or args.validation_families is not None):
        p.error('--fixed-validation requires CPT --input and cannot select new validation families')
    if args.validation_families is not None and (args.check or args.tokenize_existing):
        p.error('--validation-families is only for creating a split')
    if args.overwrite and (args.check or args.tokenize_existing):
        p.error('--overwrite is for rebuilding, not --check or --tokenize-existing')
    if args.stage != 'cpt' and (args.tokenizer or args.revision or args.tokenize_existing):
        p.error('Portable tokenizer preparation is only for CPT')
    if (args.revision or args.tokenize_existing) and not args.tokenizer:
        p.error('--revision and --tokenize-existing require --tokenizer')
    if args.check and args.tokenizer:
        p.error('--check validates the saved tokenizer identity without loading a tokenizer')
    budget = None if args.validation_fraction else args.validation_tokens
    previous_train = args.keep_validation / 'train.jsonl' if args.keep_validation and args.stage == 'cpt' else None
    tokenization = None
    progress = not args.no_progress
    try:
        if args.keep_validation and args.stage == 'cpt' and not (args.check or args.tokenize_existing):
            old = json.loads((args.keep_validation / 'manifest.json').read_text(encoding='utf-8'))
            if old.get('fixed_validation_aliases'):
                raise ValueError('This reference has a fixed validation family history; use --fixed-validation to preserve it')
        prior = previous_validation(args.keep_validation, args.stage, jobs=args.jobs,
                                    progress=progress) if args.keep_validation else {}
        if args.tokenize_existing:
            from . import cpt_tokens

            manifest = verify(args.output, 'cpt', previous_ids=prior, previous_train=previous_train,
                              jobs=args.jobs, progress=progress)
            tokenization = cpt_tokens.build(args.output, args.tokenizer, args.revision, verified=manifest, progress=progress)
        elif args.check:
            manifest = verify(args.output, args.stage, previous_ids=prior, previous_train=previous_train,
                              jobs=args.jobs, progress=progress)
            if args.stage == 'cpt':
                from . import cpt_tokens

                prepared = cpt_tokens.inspect(args.output)
                tokenization = prepared[1] if prepared is not None else None
        else:
            manifest = prepare(args.stage, args.output, args.input, fraction=args.validation_fraction,
                               seed=args.seed, keep=prior, budget=budget, jobs=args.jobs,
                               tokenizer=args.tokenizer, revision=args.revision, progress=progress,
                               overwrite=args.overwrite, validation_families=args.validation_families,
                               previous_train=previous_train, fixed_validation=args.fixed_validation)
            if args.tokenizer:
                from . import cpt_tokens

                tokenization = cpt_tokens.inspect(args.output, verify_payload=False)[1]
    except (ValueError, OSError) as exc:
        p.error(str(exc))
    result = {k: manifest[k] for k in ('schema', 'counts', 'files')}
    if 'validation_family_tokens' in manifest:
        result['validation'] = dict(families=manifest['validation_families'],
                                    tokens=manifest['validation_tokens'], method=manifest['token_count_method'],
                                    largest_family_tokens=max(manifest['validation_family_tokens'].values()))
    if args.fixed_validation is not None and manifest.get('legacy_prior_lineage_incomplete'):
        result['warning'] = ('Legacy reference lacks complete family aliases; exact validation and known text overlaps are checked, '
                             'but rebuild original reference lineage to identify every renamed family.')
    if tokenization is not None:
        result['tokenization'] = {k: tokenization[k] for k in ('model', 'revision', 'splits')}
    print(json.dumps(result, ensure_ascii=False))
    show_split_preview(args.output, manifest, args.preview)



if __name__ == '__main__':
    main()
