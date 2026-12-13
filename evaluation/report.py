"""Rebuild per-dataset scores from saved results without loading a model."""
import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import mean, median

from .benchmarks.memory import score as memory_score
from .benchmarks.sources import ROOT, digest


def summarize(records):
    done = [r for r in records if 'skipped' not in r]
    ll = [r['likelihood'] for r in done if r.get('likelihood')]
    generated = [r for r in done if 'generated_correct' in r]
    paired = [r for r in generated if r.get('likelihood')]
    stats = dict(processed=len(records), skipped=len(records) - len(done),
                 review=sum('review' in r for r in done))
    if ll:
        stats['likelihood'] = dict(correct=sum(x['correct'] for x in ll), n=len(ll),
                                mean_target_nll=-mean(x['target_logp'] for x in ll),
                                mean_conditional_confidence=mean(max(x['conditional_p'].values()) for x in ll))
    if generated:
        stats['generate'] = dict(correct=sum(r['generated_correct'] for r in generated), n=len(generated),
                                invalid_format=sum(r.get('format_valid') is False for r in generated))
    if paired:
        joint = Counter((r['likelihood']['correct'], r['generated_correct']) for r in paired)
        stats['paired'] = dict(both=joint[True, True], likelihood_only=joint[True, False],
                               generate_only=joint[False, True], neither=joint[False, False],
                               different_answers=sum(r['likelihood']['prediction'] != r['answers'][-1].strip()
                                                     for r in paired))
    recalls = [r['recall'] for r in done if 'recall' in r]
    if recalls:
        stats['mean_recall'] = mean(recalls)
    if done:
        stats['median_case_s'] = round(median(r['seconds'] for r in done), 3)
        stats['length_stops'] = sum(t['stop'] == 'limit' for r in done for t in r['calls'])
    return stats


def ratio(stat, method):
    if method not in stat:
        return '—'
    result = stat[method]
    return f"{result['correct']}/{result['n']} ({result['correct']/result['n']:.1%})"


def load_reviews(folder):
    verdicts = {}
    path = folder / 'review.jsonl'
    if path.is_file():
        with path.open() as f:
            for row in map(json.loads, f):
                uid = row['id']
                if uid in verdicts or (row['correct'] is not None and type(row['correct']) is not bool):
                    raise ValueError(f'Invalid or duplicate review: {uid}')
                verdicts[uid] = row
    return verdicts


def report(folder):
    config = json.loads((folder / 'config.json').read_text())
    manifest_path = ROOT / 'v01/manifest.json'
    if config['manifest'] != digest(manifest_path):
        raise ValueError('Prepared data changed since this run')
    manifest = json.loads(manifest_path.read_text())['sets']
    summary = {}
    reviews = load_reviews(folder)
    differences = []
    title = f"Kai · {config['engine']['weights']} · {config['mode']}"
    if 'profile' in config:
        title += ' · ' + config['profile'].title()
    lines = [f'# {title}', '']
    timing = folder / 'timing.json'
    if timing.exists():
        elapsed = json.loads(timing.read_text())['elapsed_s']
        lines += [f'累計執行時間 {elapsed:.1f} 秒（含模型載入與服務關閉）。', '']
    lines += ['選項機率只在候選間比較。生成回答按題型判分，待複核及超長題另列。',
             '', '| 題庫 | 已處理 / 預定 | 最高機率 | 生成答對 | 格式錯誤 | 待複核 | 超長 |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for name in config['sets']:
        spec = manifest[name]
        total = spec['count'] if config['full'] else len(spec['pilot'])
        total = min(total, config['limit'] or total)
        selected = config.get('selected', {}).get(name)
        if selected is not None:
            total = len(selected)
        records = [json.loads(p.read_text()) for p in sorted((folder / name).glob('*.json'))]
        if len({r['id'] for r in records}) != len(records) or len(records) > total:
            raise ValueError('Unexpected or duplicate records in ' + name)
        if selected is not None and [r['id'] for r in records] != selected[:len(records)]:
            raise ValueError('Result IDs do not match profile for ' + name)
        reviewed = 0
        for row in records:
            if row['id'] in reviews:
                verdict = reviews.pop(row['id'])
                if not row.get('review') or verdict['answers'] != row['answers']:
                    raise ValueError('Review must match saved answers for ' + row['id'])
                if verdict['correct'] is not None:
                    row['generated_correct'] = verdict['correct']
                    row.pop('review')
                    reviewed += 1
        stats = summarize(records)
        stats['reviewed'] = reviewed
        stats['planned'] = total
        if name == 'kai_memory' and len(records) == 84 and not stats['skipped']:
            if 'generate' in stats:
                stats['memory_generate'] = memory_score({r['id']: r['answers'][0] for r in records})
            if 'likelihood' in stats:
                stats['memory_likelihood'] = memory_score({r['id']: r['likelihood']['prediction'] for r in records})
            # Distinguish explicit abstentions on answerable cases from missing evidence.
            known = [r for r in records if r['group'] != 'unknown']
            if 'memory_generate' in stats:
                stats['memory_generate']['abstained_known'] = [
                    sum(r['answers'][0].strip() == 'UNKNOWN' for r in known), len(known)]
            if 'memory_likelihood' in stats:
                stats['memory_likelihood']['abstained_known'] = [
                    sum(r['likelihood']['prediction'] == 'UNKNOWN' for r in known), len(known)]
        summary[name] = stats
        invalid = stats['generate']['invalid_format'] if any('format_valid' in r for r in records) else '—'
        lines.append(f"| {name} | {len(records)}/{total} | {ratio(stats, 'likelihood')} | "
                     f"{ratio(stats, 'generate')} | {invalid} | {stats['review']} | {stats['skipped']} |")
        for r in records:
            if r.get('likelihood') and r.get('answers') and r['answers'][-1].strip() != r['likelihood']['prediction']:
                differences.append(r['id'])
    if reviews:
        raise ValueError('Unmatched review IDs')
    if differences:
        lines += ['', '## 兩種方式答案不同的題號', '', ', '.join(differences)]
    for name, stats in summary.items():
        if 'paired' in stats:
            d = stats['paired']
            lines += ['', f"**{name}**　兩者皆對 {d['both']}，僅選項機率答對 {d['likelihood_only']}，"
                      f"僅生成答對 {d['generate_only']}，兩者皆錯 {d['neither']}。"]
        if stats['reviewed']:
            lines += ['', f"{name} 已採用 {stats['reviewed']} 筆外部複核結果。"]
        for metric, label in [('memory_likelihood', '機率'), ('memory_generate', '生成')]:
            if metric in stats:
                scores = stats[metric]
                items = dict(scores['by_kind'], both_correct=scores['both_correct'],
                             unknown_guesses=scores['unknown_guesses'], abstained_known=scores['abstained_known'])
                lines += ['', f"記憶題（{label}）　" + '，'.join(
                    f"{k} {a}/{b}" for k, (a, b) in items.items())]
    rendered = '\n'.join(lines) + '\n'
    (folder / 'report.md').write_text(rendered)
    (folder / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
    print(rendered)
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    report(parser.parse_args().folder)
