"""Explicit Mistral teacher choices and standard-rate comparisons, without API calls."""
from .config import digest, parse_config

TEACHERS = {
    'flash': 'mistral-5-flash',
    'deepseek': 'deepseek-v4-1-flash-1214',
    'glm54': 'zai-glm-5-4',
    'large4': 'mistral-large-4',
}

# USD per million uncached input / output tokens, global standard tier.
# https://docs.mistral.ai/inference/pricing?currency=usd
# The listed DeepSeek 1017 rates are not evidence of the 1214 rates.
PRICE_DATE = '2026-12-26'
RATES = {
    TEACHERS['flash']: (.21, .60),
    TEACHERS['large4']: (.70, 2.10),
    TEACHERS['glm54']: (1.40, 4.40),
}


def with_teacher(config, teacher, effort=None):
    if not teacher:
        if effort:
            raise ValueError('--teacher-effort requires --teacher')
        return config
    if teacher == 'large4' and effort == 'max':
        raise ValueError('Large 4 does not support max effort')
    # Reparse the effective config so the audit snapshot, cache and export agree.
    generator = dict(config.raw['generator'], provider='mistral', model=TEACHERS[teacher],
                     reasoning_effort=effort or 'high')
    return parse_config(dict(config.raw, generator=generator))


def cost_report(rows, approved=None, deepseek_rates=None):
    """Use only known token splits. Do not treat unknown prices/usage as free."""
    rates = RATES.copy()
    if deepseek_rates:
        rates[TEACHERS['deepseek']] = tuple(deepseek_rates)
    items = []
    for row in rows:
        rate = rates.get(row['model']) if row['provider'] == 'mistral' else None
        cost = None
        if rate and not row.get('unknown_usage'):
            cost = round((row['input_tokens'] * rate[0] + row['output_tokens'] * rate[1]) / 1e6, 10)
        items.append(dict(row, usd_per_million=rate, estimated_usd=cost))
    total = None
    if items and all(item['estimated_usd'] is not None for item in items):
        total = round(sum(item['estimated_usd'] for item in items), 10)
    report = dict(standard_rates_as_of=PRICE_DATE, usage=items, estimated_usd=total)
    if approved is not None:
        report['usd_per_approved'] = round(total / approved, 10) if approved and total is not None else None
    return report


def teacher_summary(runs, outcomes):
    """Compare consistent decisions on identical scenarios, keeping all attempt costs."""
    groups = {}
    for run in runs:
        if run['plan'].get('local_only'):
            continue
        config = run['config'].get('value') or {}
        role = config.get('generator') or {}
        model = role.get('model')
        if role.get('provider') != 'mistral' or model not in TEACHERS.values():
            continue
        effort = role.get('reasoning_effort')
        key = (model, effort)
        group = groups.setdefault(key, dict(model=model, effort=effort, runs=0, pending=0, approved=0,
                                            rejected=0, failed=0, estimated_usd=0, decisions={}))
        group['runs'] += 1
        for status, count in run['current_sessions'].items():
            group[status] += count
        cost = run['cost']['estimated_usd']
        if cost is None and run['request_count'] == 0:
            cost = 0
        if cost is None or group['estimated_usd'] is None:
            group['estimated_usd'] = None
        else:
            group['estimated_usd'] += cost
        comparable = {k: v for k, v in config.items() if k not in ('budget', 'generator')}
        comparable['generator'] = {k: v for k, v in role.items() if k not in ('model', 'reasoning_effort')}
        context = digest(comparable)
        for scenario, status in outcomes[run['id']]:
            # Different prompt versions and character definitions are different trials.
            # For duplicate tasks with conflicting outcomes, do not pick a winner.
            task = (run['pipeline_version'], run['prompt_version'], run['character'].get('sha256'), scenario,
                    context)
            decisions = group['decisions']
            if task in decisions and decisions[task] != status:
                decisions[task] = None
            else:
                decisions[task] = status
    common = set.intersection(*[
        {task for task, status in group['decisions'].items() if status in ('approved', 'rejected')}
        for group in groups.values()
    ]) if len(groups) > 1 else set()
    for group in groups.values():
        decisions = group.pop('decisions')
        passed = sum(decisions[task] == 'approved' for task in common)
        total = group['approved'] + group['rejected']
        cost = group['estimated_usd']
        if cost is not None:
            group['estimated_usd'] = round(cost, 10)
        group.update(approval_rate=group['approved'] / total if total else None,
                     common_approved=passed, common_approval_rate=passed / len(common) if common else None,
                     usd_per_approved=round(cost / group['approved'], 10)
                     if group['approved'] and cost is not None else None)
    return dict(common_tasks=len(common), teachers=list(groups.values()))
