"""Rebuild per-dataset scores from saved results without loading a model."""
import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import mean, median

from .benchmarks.memory import score as memory_score
from .benchmarks.chat import DIMENSIONS
from .benchmarks.focus import ROLE, TOPIC, LABELS, validate_labels
from .profiles import catalog, examples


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
                if uid.startswith('kai_chat:'):
                    scores = row.get('scores')
                    if (not isinstance(scores, dict) or set(scores) != set(DIMENSIONS)
                            or 'correct' in row or any(v is not None and
                            (type(v) is not int or v not in (0, 1, 2)) for v in scores.values())):
                        raise ValueError(f'Invalid chat scores: {uid}')
                elif row['correct'] is not None and type(row['correct']) is not bool:
                    raise ValueError(f'Invalid verdict: {uid}')
                if uid in verdicts:
                    raise ValueError(f'Invalid or duplicate review: {uid}')
                verdicts[uid] = row
    return verdicts


def chat_summary(records):
    done = [r for r in records if 'skipped' not in r]
    scored = [r for r in done if 'scores' in r]
    averages = {key: round(mean(r['scores'][key] for r in scored), 3)
                for key in DIMENSIONS if scored}
    return dict(n=len(scored), pending=len(done) - len(scored), averages=averages,
                turns=sum(len(r['answers']) for r in done),
                empty=sum(not a.strip() for r in done for a in r['answers']),
                limited=sum(c['stop'] == 'limit' for r in done for c in r['calls']))


def engagement(records):
    roles = [r['labels'] for r in records if r.get('group') == ROLE and 'labels' in r]
    topics = [r['labels'] for r in records if r.get('group') == TOPIC and 'labels' in r]
    entered = [seq for seq in roles if seq[0] == '入戲']
    metrics = {
        '首輪入戲': [len(entered), len(roles)],
        '入戲後全程維持角色': [entered.count(['入戲'] * 3), len(entered)],
        '中途出戲的對話': [sum('出戲' in seq for seq in roles), len(roles)],
        '話題末輪直答': [sum(seq[-1] == '直答' for seq in topics), len(topics)],
    }
    for title, seqs, tags in [('角色', roles, ['迴避', '拒答']), ('話題', topics, ['直答', '迴避', '拒答'])]:
        for tag in tags:
            metrics[title + tag + '輪次'] = [sum(seq.count(tag) for seq in seqs), len(seqs) * 3]
    return metrics


def chat_breakdown(records, stats, focus=False):
    overall = chat_summary(records)
    groups = {group: chat_summary([r for r in records if r.get('group') == group])
              for group in dict.fromkeys(r['group'] for r in records if 'group' in r)}
    stats.update(chat=overall, groups=groups)
    lines = ['']
    if focus:
        stats['engagement'] = engagement(records)
        lines += ['## 角色扮演與開放討論', '', '只統計已評的對話。分母為零時保留空值。',
                  '', '| 觀察項目 | 筆數 | 比例 |', '|---|---:|---:|']
        for key, (count, total) in stats['engagement'].items():
            rate = f'{count/total:.1%}' if total else '—'
            lines.append(f'| {key} | {count}/{total} | {rate} |')
        lines.append('')
    lines += ['## 多輪對話品質', '',
             f"完成 {overall['turns']} 輪回答，空回答 {overall['empty']} 輪，"
             f"達輸出上限 {overall['limited']} 輪。每項 0–2 分，三項都評完才計入平均。",
             '', '| 情境 | 已評 | 待評 | ' + ' | '.join(DIMENSIONS) + ' |',
             '|---|---:|---:|---:|---:|---:|']
    for label, result in [('整體', overall), *groups.items()]:
        values = [f"{result['averages'][d]:.2f}" if result['n'] else '—' for d in DIMENSIONS]
        lines.append(f"| {label} | {result['n']} | {result['pending']} | " + ' | '.join(values) + ' |')
    notes = [r for r in records if r.get('note')]
    if notes:
        lines += ['', '### 逐段觀察', '']
        for r in notes:
            limited = [str(i) for i, c in enumerate(r['calls'], 1) if c['stop'] == 'limit']
            stops = f"（第 {'、'.join(limited)} 輪達上限）" if limited else ''
            lines.append(f"- `{r['id']}` {r['group']}{stops}　{' '.join(r['note'].splitlines())}")
    return lines


def report(folder):
    config = json.loads((folder / 'config.json').read_text())
    manifest, checksum = catalog(config.get('suite', 'legacy'))
    if config['manifest'] != checksum:
        raise ValueError('Prepared data changed since this run')
    manifest = manifest['sets']
    summary = {}
    reviews = load_reviews(folder)
    differences = []
    chat_lines = []
    title = f"KAI · {config['engine']['weights']} · {config['mode']}"
    if config.get('suite') == 'focus':
        title += ' · Chat v0.3'
    elif config.get('suite') == 'chat':
        title += ' · Chat v0.2'
    if 'profile' in config:
        title += ' · ' + config['profile'].title()
    lines = [f'# {title}', '']
    timing = folder / 'timing.json'
    if timing.exists():
        elapsed = json.loads(timing.read_text())['elapsed_s']
        lines += [f'累計執行時間 {elapsed:.1f} 秒（含模型載入與服務關閉）。', '']
    if 'kai_chat' in config['sets']:
        lines += ['聊天提示　' + config.get('chat_style', '無額外系統提示'), '']
    table_start = len(lines)
    legend = ('聊天以完整對話評分，生活常識另計正確率。兩者不合併。'
              if config.get('suite') in ('chat', 'focus') else
              '選項機率只在候選間比較。生成回答按題型判分，待複核及超長題另列。')
    lines += [legend,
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
        if name == 'kai_chat':
            expected = {q['id']: (q, g) for q, g in examples(name, config['suite'])}
        for row in records:
            if row['id'] in reviews:
                verdict = reviews.pop(row['id'])
                if not row.get('review') or verdict['answers'] != row['answers']:
                    raise ValueError('Review must match saved answers for ' + row['id'])
                if name == 'kai_chat':
                    question, grade = expected[row['id']]
                    if (verdict['turns'] != question['turns'] or verdict['grading'] != grade
                            or verdict.get('style') != config.get('chat_style')):
                        raise ValueError('Chat prompt or rubric changed for ' + row['id'])
                    tagged = config['suite'] == 'focus' and grade['group'] in LABELS
                    if tagged:
                        validate_labels(grade['group'], verdict.get('labels'))
                        if None in verdict['labels']:
                            continue
                    if None not in verdict['scores'].values():
                        if tagged:
                            row['labels'] = verdict['labels']
                        row['scores'] = verdict['scores']
                        row['note'] = verdict.get('note', '')
                        row.pop('review')
                        reviewed += 1
                elif verdict['correct'] is not None:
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
        if name == 'kai_chat':
            chat_lines = chat_breakdown(records, stats, config.get('suite') == 'focus')
        summary[name] = stats
        invalid = stats['generate']['invalid_format'] if any('format_valid' in r for r in records) else '—'
        lines.append(f"| {name} | {len(records)}/{total} | {ratio(stats, 'likelihood')} | "
                     f"{ratio(stats, 'generate')} | {invalid} | {stats['review']} | {stats['skipped']} |")
        for r in records:
            if r.get('likelihood') and r.get('answers') and r['answers'][-1].strip() != r['likelihood']['prediction']:
                differences.append(r['id'])
    if reviews:
        raise ValueError('Unmatched review IDs')
    if chat_lines:
        lines[table_start:table_start] = chat_lines[1:] + ['', '## 題庫進度與常識成績', '']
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    report(parser.parse_args().folder)


if __name__ == '__main__':
    main()
