"""Command line interface for the local, review-first SFT Studio."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from dataclasses import replace
from collections import Counter
import json
import math
from pathlib import Path
import shlex
import sqlite3
import sys

from . import PIPELINE_VERSION, PROMPT_VERSION
from .budget import OPENAI_QUOTA_LIMITS, OpenAIQuotaBudget
from .cards import import_card as import_character_card
from .config import default_workspace, fingerprint, init_workspace, load_workspace
from .guards import assert_no_secrets
from .pipeline import (
    audit_snapshot, code_fingerprint, export_approved, generate_all, plan_generation,
    review_context, scenario_run_key, validate_messages,
)
from .quality import analyze, quality_flags, session_metrics
from .secrets import ROOT, default_env_file, find_tracked_secrets, load_secrets
from .store import Store
from .tasks import PROFILES, task_pack
from .teachers import TEACHERS, cost_report, teacher_summary, with_teacher


def _positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError('must be at least 1')
    return number


def _nonnegative(value):
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError('must be at least 0')
    return number


def _concurrency(value):
    number = _positive(value)
    if number > 16:
        raise argparse.ArgumentTypeError('must not exceed 16')
    return number


def _threshold(value):
    number = float(value)
    if not math.isfinite(number) or not 0 <= number <= 1:
        raise argparse.ArgumentTypeError('must be a finite number between 0 and 1')
    return number


def _workspace_option(parser):
    parser.add_argument('--workspace', type=Path, default=default_workspace(),
                        help=f'external workspace (default: {default_workspace()})')


def _secrets_option(parser):
    parser.add_argument('--env-file', type=Path,
                        help=f'external secrets file (default: {default_env_file()})')


def _teacher_options(parser):
    parser.add_argument('--teacher', choices=TEACHERS, help='override only the generator using Mistral')
    parser.add_argument('--teacher-effort', choices=['low', 'high', 'max'],
                        help='reasoning effort for --teacher (default: high)')


def _usd(value):
    number = float(value)
    if not math.isfinite(number) or not 1e-6 <= number <= 1e6:
        raise argparse.ArgumentTypeError('expected a USD amount between 0.000001 and 1000000')
    return number


def _price_option(parser, *, preflight=True):
    parser.add_argument('--deepseek-rates', type=_usd, nargs=2, metavar=('INPUT', 'OUTPUT'),
                        help='DeepSeek 1214 USD per million tokens for reporting only')
    if preflight:
        parser.add_argument('--max-estimated-usd', type=_usd, metavar='USD',
                            help='reject unpriced or over-budget plans including retries, not a billing limit')


def _selection_options(parser, *, design=False):
    source = parser.add_mutually_exclusive_group()
    if not design:
        parser.add_argument('--allow-slang', action='store_true', help='enable reviewed slang exercises only')
        source.add_argument('--scenario-file', type=Path, help='external tasks JSONL from design')
        parser.add_argument('--retry-failed', action='store_true', help='include failed scenarios as new attempts')
    source.add_argument('--pack', choices=['tw-dialogue', 'social', 'orders', 'mixed'],
                        help='select built-in scenarios instead of the workspace list')
    parser.add_argument('--seed', type=_nonnegative, default=42)
    parser.add_argument('--variants', type=_positive, default=1, help='variants per generated event, up to 64')
    parser.add_argument('--persona', choices=sorted(PROFILES), help='fix the private simulated user profile')
    parser.add_argument('--limit', type=_positive, help='use at most N scenarios')
    parser.add_argument('--scenario', action='append', help='use only this scenario ID; repeatable')


def build_parser():
    parser = argparse.ArgumentParser(
        prog='kai sft-data',
        description='Generate reviewable multi-turn SFT dialogues using local models or external API providers.',
    )
    commands = parser.add_subparsers(dest='command', required=True)

    init = commands.add_parser('init', help='create an external workspace and mode-0600 secrets template')
    _workspace_option(init)
    _secrets_option(init)
    init.set_defaults(handler=_init)

    doctor = commands.add_parser('doctor', help='validate configuration, credentials and Git hygiene')
    _workspace_option(doctor)
    _secrets_option(doctor)
    _teacher_options(doctor)
    doctor.set_defaults(handler=_doctor)

    estimate = commands.add_parser('estimate', help='estimate tokens and OpenAI quota use without API calls')
    _workspace_option(estimate)
    _selection_options(estimate)
    _teacher_options(estimate)
    _price_option(estimate)
    estimate.add_argument('--json', action='store_true', dest='json', help='emit machine-readable JSON')
    estimate.set_defaults(handler=_estimate)

    generate = commands.add_parser('generate', help='generate scenarios with bounded concurrency and cache')
    _workspace_option(generate)
    _secrets_option(generate)
    _selection_options(generate)
    _teacher_options(generate)
    _price_option(generate)
    generate.add_argument('--concurrency', type=_concurrency, help='override configured workers (1-16)')
    generate.add_argument('--dry-run', action='store_true', help='show estimates without credentials or API calls')
    generate.set_defaults(handler=_generate)

    compare = commands.add_parser('compare', allow_abbrev=False,
                                  help='preview the same tasks for multiple teachers, or run with --execute')
    _workspace_option(compare)
    _secrets_option(compare)
    _selection_options(compare)
    _price_option(compare)
    compare.add_argument('--teachers', choices=TEACHERS, nargs='+', default=['flash', 'deepseek', 'glm54'],
                         help='Mistral teachers in order (default: flash deepseek glm54)')
    compare.add_argument('--teacher-effort', choices=['low', 'high', 'max'], default='high')
    compare.add_argument('--concurrency', type=_concurrency, help='workers per teacher (1-16)')
    compare.add_argument('--max-attempts', type=_positive,
                         help='abort before any calls if the combined plan including retries exceeds this count')
    mode = compare.add_mutually_exclusive_group()
    mode.add_argument('--execute', action='store_true', help='send paid requests (default: offline preview)')
    mode.add_argument('--dry-run', action='store_true', help='offline preview (default)')
    compare.set_defaults(handler=_compare, limit=2)
    compare.epilog = 'Default: first 2 scenarios per teacher. Use --limit to change this.'

    design = commands.add_parser('design', help='design reusable tasks and private simulator goals')
    _selection_options(design, design=True)
    _secrets_option(design)
    design.add_argument('--model', type=Path, help='use a local model to design social tasks')
    design.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    design.add_argument('--output', type=Path, help='save reusable tasks to a new external JSONL file')
    design.set_defaults(handler=_design, pack='mixed')

    expand = commands.add_parser('expand', help='build a scenario matrix or slang exercises from one card')
    _secrets_option(expand)
    expand.add_argument('--card', required=True, type=Path, help='KAI JSON, single-character JSONL or SillyTavern card')
    expand.add_argument('--situations', type=_positive, help='1–50 event families (default 5)')
    expand.add_argument('--personas', type=_positive, help='1–8 user styles (default 2)')
    expand.add_argument('--variants', type=_positive, help='1–5 dialogue paths per event (default 1)')
    expand.add_argument('--theme', choices=['auto', 'daily', 'partner'], default='auto')
    expand.add_argument('--seed', type=_nonnegative, default=42)
    expand.add_argument('--model', type=Path, help='optional local model to tailor each event and path')
    expand.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    expand.add_argument('--slang-file', type=Path, help='build targeted one-turn exercises from reviewed usage notes')
    destination = expand.add_mutually_exclusive_group()
    destination.add_argument('--output', type=Path, help='new external JSONL, defaults to the expanded directory')
    destination.add_argument('--preview', type=_positive, help='show N examples and totals without writing a file')
    expand.set_defaults(handler=_expand)

    play = commands.add_parser('self-play', help='run local Transformers chat models without network calls')
    _workspace_option(play)
    _secrets_option(play)
    _selection_options(play)
    play.add_argument('--model', type=Path, required=True, help='local model and tokenizer directory')
    play.add_argument('--simulator', type=Path, help='optional separate local user model')
    play.add_argument('--magpie', action='store_true', help='sample user messages directly from the user chat prefix')
    play.add_argument('--turns', type=_positive, help='exact round count (orders use four, slang exercises one)')
    play.add_argument('--max-new-tokens', type=_positive, default=256)
    play.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    play.add_argument('--dry-run', action='store_true')
    play.set_defaults(handler=_play)

    rank = commands.add_parser('rank', help='score pending sessions with a local judge for human review')
    _workspace_option(rank)
    _secrets_option(rank)
    rank.add_argument('--model', type=Path, required=True)
    rank.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    rank.add_argument('--output', type=Path, required=True, help='new private JSON ranking outside checkout')
    rank.add_argument('--limit', type=_positive)
    rank.set_defaults(handler=_rank)

    audit = commands.add_parser('audit-overlap', help='check cross-dataset reuse by role and turn')
    audit.add_argument('--input', required=True, type=Path, help='training messages JSONL')
    audit.add_argument('--against', type=Path, help='validation JSONL, defaults to reserved benchmark prompts')
    audit.add_argument('--role', choices=['user', 'assistant', 'both'], default='user')
    audit.add_argument('--ngram', type=_positive, default=4)
    audit.add_argument('--threshold', type=_threshold, default=.8, help='minimum character n-gram containment')
    audit.add_argument('--embedding-model', type=Path, help='optional local Transformers encoder directory')
    audit.add_argument('--cosine', type=_threshold, default=.92)
    audit.add_argument('--output', type=Path, help='new JSONL outside checkout with per-turn evidence')
    audit.add_argument('--fail-on-match', action='store_true')
    audit.set_defaults(handler=_audit)

    card = commands.add_parser('import-card', help='import a SillyTavern V2/V3 JSON or PNG character card')
    _workspace_option(card)
    _secrets_option(card)
    card.add_argument('path', type=Path, help='character card JSON or PNG to read')
    card.add_argument('--scenario-id', help='optional unique scenario ID')
    card.add_argument('--opening', help='user opening message; first_mes is not used as this field')
    card.add_argument('--user-goal', help='private goal for the independent user simulator')
    card.add_argument('--include-examples', action='store_true',
                      help='also import mes_example as style reference (only with permission)')
    card.add_argument('--allow-unsupported', action='store_true',
                      help='explicitly drop unsupported fields and record them in the import report')
    card.add_argument('--allow-injection-risk', action='store_true',
                      help='allow a reviewed adversarial card with high-risk injection indicators')
    card.set_defaults(handler=_import_card)

    status = commands.add_parser('status', help='show session, cache and token counters')
    _workspace_option(status)
    status.add_argument('--json', action='store_true', help='emit machine-readable JSON')
    status.set_defaults(handler=_status)

    quality = commands.add_parser('quality', help='report quality, duplicates, rejection reasons and diversity')
    _workspace_option(quality)
    quality.add_argument('--threshold', type=_threshold, default=0.85,
                         help='near-duplicate trigram threshold (default: 0.85)')
    quality.add_argument('--json', action='store_true', help='emit machine-readable JSON')
    quality.add_argument('--tokenizer', help='check training lengths with a cached Qwen model ID or local tokenizer')
    quality.add_argument('--max-length', type=_positive, default=2048, help='prompt and target budget (default 2048)')
    quality.set_defaults(handler=_quality)

    runs = commands.add_parser('runs', help='show generation run provenance and summaries')
    _workspace_option(runs)
    _price_option(runs, preflight=False)
    runs.add_argument('--limit', type=_positive, default=20, help='maximum runs (default: 20)')
    runs.add_argument('--run', action='append', help='only inspect these run IDs (repeatable, ignores --limit)')
    runs.add_argument('--by-teacher', action='store_true', help='compare Mistral teachers on shared scenarios')
    runs.add_argument('--json', action='store_true', help='emit machine-readable JSON')
    runs.add_argument('--include-snapshots', action='store_true',
                      help='include stored config/character/scenario snapshots (may contain sensitive workspace text)')
    runs.set_defaults(handler=_runs)

    budget = commands.add_parser('budget', help='show or reset persistent OpenAI token quotas')
    _workspace_option(budget)
    budget.add_argument('--reset', choices=('astra_sol', 'terra_luna', 'all'),
                        help='manually clear accumulated usage for a quota group')
    budget.add_argument('--force', action='store_true', help='clear active reservations when resetting')
    budget.add_argument('--json', action='store_true', help='emit machine-readable JSON')
    budget.set_defaults(handler=_budget)

    review = commands.add_parser('review', help='interactively approve or reject pending dialogues')
    _workspace_option(review)
    _secrets_option(review)
    review.add_argument('--limit', type=_positive, default=20, help='maximum pending sessions (default: 20)')
    review.add_argument('--offset', type=_nonnegative, default=0,
                        help='skip this many pending sessions (default: 0)')
    review.add_argument('--after', help='resume after a created_at|id cursor from a prior review queue')
    review.add_argument('--reviewer', default='local', help='reviewer label stored with the decision')
    review.add_argument('--blind', action='store_true',
                        help='group by scenario, mix teacher order and hide reasoning records')
    review.add_argument('--run', action='append', help='only review these run IDs (repeatable)')
    review.add_argument('--ranking', type=Path, help='order and filter the pending queue using a rank report')
    review.add_argument('--min-score', type=_threshold, default=0, help='minimum normalized judge score (0..1)')
    review.add_argument('--hide-reasoning', action='store_true',
                        help='hide provider-exposed reasoning audit records during review')
    review.set_defaults(handler=_review)

    export = commands.add_parser('export', help='export unique approved dialogues as messages JSONL')
    _workspace_option(export)
    _secrets_option(export)
    _teacher_options(export)
    export.add_argument('--run', action='append', help='only export these run IDs (repeatable)')
    export.add_argument('--output', type=Path, required=True, help='new JSONL path outside the KAI checkout')
    export.add_argument('--force', action='store_true', help='replace an existing export and manifest')
    export.add_argument('--include-near-duplicates', action='store_true',
                        help='keep near duplicates; exact duplicates are always skipped')
    export.add_argument('--allow-mixed-provenance', action='store_true',
                        help='include legacy or incompatible sessions and mark the manifest as mixed')
    export.add_argument('--min-families', type=_positive, default=1,
                        help='minimum distinct families in the exported set (default: 1)')
    export.add_argument('--max-family-share', type=_threshold, default=1.0,
                        help='maximum share of rows from one family, 0..1 (default: 1.0)')
    export.add_argument('--max-repeated-assistant-turns', type=_nonnegative, default=0,
                        help='maximum repeated assistant turns across exported rows (default: 0)')
    export.set_defaults(handler=_export)
    return parser


def _init(args):
    result = init_workspace(args.workspace, args.env_file)
    if result['workspace_reused']:
        state = 'kept existing; valid, no workspace files changed'
    elif result['workspace_created']:
        state = 'created'
    else:
        state = 'initialized empty directory'
    print(f"Workspace: {result['workspace']} ({state})")
    print(f"Secrets:   {result['env_file']} ({'created' if result['secrets_created'] else 'kept existing'})")
    if result['workspace_reused']:
        print('\nNext: ./kai sft-data doctor')
        return
    print('\nNext:')
    print(f"1. Edit {result['env_file']} and keep it mode 600; never copy it into the checkout.")
    print(f"2. Edit {result['workspace'] / 'config.json'} and choose models available to your accounts.")
    print('3. Run ./kai sft-data doctor, then ./kai sft-data estimate.')


def _load(args):
    config, character, scenarios = load_workspace(args.workspace)
    config = with_teacher(config, getattr(args, 'teacher', None), getattr(args, 'teacher_effort', None))
    if getattr(args, 'allow_slang', False):
        config = replace(config, allow_slang=True)
    return config, character, scenarios


def _doctor(args):
    config, character, scenarios = _load(args)
    secrets, path = load_secrets(args.env_file)
    print(f'Workspace: {args.workspace.resolve()}')
    print(f'Scenarios: {len(scenarios)}')
    print(f"Generator: {config.generator.provider}/{config.generator.model}")
    print(f"User simulator: {config.user_simulator.provider}/{config.user_simulator.model}")
    print(f'OpenAI quota astra_sol: {config.openai_budget_limits["astra_sol"]} tokens '
          f'(persistent; manual reset)')
    print(f'OpenAI quota terra_luna: {config.openai_budget_limits["terra_luna"]} tokens '
          f'(persistent; manual reset)')
    print(f'Estimate safety factor: {config.estimate_safety_factor}')
    print(f'Secrets file: {path} ({"present" if path.is_file() else "not present"})')
    required = []
    for label, role in (('generator', config.generator), ('user_simulator', config.user_simulator)):
        from .providers import PROVIDER_CLASSES
        env_key = PROVIDER_CLASSES[role.provider].ENV_KEY
        required.append(env_key)
        print(f'{label} credential {env_key}: {"configured" if secrets.get(env_key) else "MISSING"}')
    hits = find_tracked_secrets(secrets, repo_root=ROOT)
    if hits:
        print('Tracked files containing exact credential values: ' + ', '.join(hits), file=sys.stderr)
        raise SystemExit(1)
    print('Git working tree/index/HEAD secret scan: clean (not a full history scan)')
    if any(not secrets.get(key) for key in required):
        raise SystemExit(1)


def _selected_scenarios(args, scenarios):
    if args.pack in ('social', 'orders', 'mixed'):
        scenarios = task_pack(args.pack, args.seed, args.variants, args.persona)
    elif getattr(args, 'variants', 1) != 1 or getattr(args, 'persona', None):
        raise ValueError('--variants and --persona require a generated task pack')
    elif args.pack:
        from .scenarios import dialogue_pack
        scenarios = dialogue_pack()
    elif getattr(args, 'scenario_file', None):
        from .config import _read_scenarios, checked_scenarios
        from .secrets import external_path
        scenarios = checked_scenarios(_read_scenarios(external_path(args.scenario_file, 'Scenario file')))
    if not args.scenario:
        selected = scenarios
    else:
        by_id = {row['id']: row for row in scenarios}
        unknown = set(args.scenario) - set(by_id)
        if unknown:
            raise ValueError('Unknown scenario IDs: ' + ', '.join(sorted(unknown)))
        selected = [by_id[name] for name in dict.fromkeys(args.scenario)]
    if args.limit is not None:
        selected = selected[:args.limit]
    return selected


def _expand(args):
    from .expand import expand
    expand(args)


def _design(args):
    selected = _selected_scenarios(args, [])
    if args.model:
        from .local import design_tasks
        selected = design_tasks(args, selected)
    report = dict(count=len(selected), families=len({s['family_id'] for s in selected}),
                  skills=Counter(s.get('skill', 'dialogue') for s in selected),
                  profiles=Counter(s['profile'] for s in selected if 'profile' in s))
    if args.output:
        from .reports import write_report
        write_report(args.output, selected)
    else:
        report['scenarios'] = selected
    print(json.dumps(report, ensure_ascii=False))


def _play(args):
    from .local import self_play
    config, character, scenarios = _load(args)
    selected = [] if args.magpie else _selected_scenarios(args, scenarios)
    self_play(args, config, character, selected)


def _rank(args):
    from .local import rank
    _load(args)
    rank(args)


def _audit(args):
    from .overlap import audit
    report = audit(args)
    print(json.dumps(report, sort_keys=True))
    if args.fail_on_match and report['matches']:
        raise SystemExit(1)


def _empty_quota_status(config):
    return {
        group: {
            'group': group, 'limit': limit, 'used': 0, 'reserved': 0,
            'remaining': limit, 'overrun': 0, 'exhausted': False, 'reset_at': None,
        }
        for group, limit in config.openai_budget_limits.items()
    }


def _pending(store, selected, config, character, retry_failed, report=None):
    pending = []
    for scenario in selected:
        existing = store.get_latest_by_root_run_key(scenario_run_key(config, character, scenario))
        if existing is None or (existing['status'] == 'failed' and retry_failed):
            pending.append(scenario)
        elif report is not None:
            if existing['status'] == 'failed':
                report({'status': 'failed', 'session': existing,
                        'error': existing['metadata'].get('error', 'previous generation failed')})
            else:
                report({'status': 'skipped', 'session': existing})
    return pending


def _make_plan(args, config, character, scenarios):
    selected = _selected_scenarios(args, scenarios)
    return _plan_selected(args, config, character, selected)


def _plan_selected(args, config, character, selected):
    database = args.workspace.resolve() / 'sft-studio.db'
    pending, quota = selected, _empty_quota_status(config)
    if database.exists():
        with Store(database, read_only=True) as store:
            pending = _pending(store, selected, config, character, args.retry_failed)
            quota = store.quota_status(config.openai_budget_limits)
    plan = plan_generation(config, character, pending, quota, deepseek_rates=args.deepseek_rates)
    plan.update(selected=len(selected), skipped=len(selected) - len(pending),
                pending_families=len({s['family_id'] for s in pending}))
    return pending, plan


def _print_plan(plan):
    _print_cost(plan['cost'])
    print('Plan assumes maximum turns/output and no discounts. Not a spending cap.')
    print(f"Selected: {plan['selected']}, skipped: {plan['skipped']}, "
          f"remaining families: {plan['pending_families']}")
    for item in plan['scenarios']:
        print(f"{item['scenario_id']}: estimated={item['estimated_tokens']} "
              f"reserve={item['reserve_tokens']} calls={item['calls']} "
              f"max_attempts={item['max_http_attempts']}")
    print(f"TOTAL: estimated={plan['estimated_tokens']} reserve={plan['reserve_tokens']} "
          f"within_openai_quota={plan['within_quota']}")
    for group, check in plan['quota_checks'].items():
        status = (plan['quota_status'] or {}).get(group, {})
        print(f"OPENAI {group}: estimated_reserve={check['estimated_reserve']} "
              f"used={status.get('used', 0)} reserved={status.get('reserved', 0)} "
              f"remaining={check['remaining']} within_quota={check['within_quota']}")


def _print_cost(cost):
    for item in cost['usage']:
        effort = f" effort={item['reasoning_effort']}" if item.get('reasoning_effort') else ''
        print(f"{item['role']} {item['provider']}/{item['model']} "
              f"input={item['input_tokens']} output={item['output_tokens']}{effort} "
              f"estimated_usd={item['estimated_usd'] if item['estimated_usd'] is not None else 'n/a'}")
    print('Standard-rate estimate (USD):', cost['estimated_usd'] if cost['estimated_usd'] is not None else 'n/a')
    if 'with_retries_usd' in cost:
        print('Estimate with all retries (USD):',
              cost['with_retries_usd'] if cost['with_retries_usd'] is not None else 'n/a')
    if 'usd_per_approved' in cost:
        print('USD per approved so far:', cost['usd_per_approved'] if cost['usd_per_approved'] is not None else 'n/a')


def _check_estimate(args, amount):
    if args.max_estimated_usd is None:
        return
    if amount is None:
        raise ValueError('Missing price for --max-estimated-usd. For DeepSeek 1214 provide verified '
                         '--deepseek-rates INPUT OUTPUT. No API calls made.')
    if amount > args.max_estimated_usd:
        raise ValueError(f'Estimate including retries {amount} exceeds --max-estimated-usd '
                         f'{args.max_estimated_usd}. No API calls made.')


def _estimate(args):
    config, character, scenarios = _load(args)
    _, plan = _make_plan(args, config, character, scenarios)
    _check_estimate(args, plan['cost']['with_retries_usd'])
    if args.json:
        print(json.dumps(plan, ensure_ascii=False, sort_keys=True))
    else:
        _print_plan(plan)
        print('Estimate only: no credentials read, no API calls, no generation data written.')
    if not plan['within_quota']:
        raise SystemExit(1)


def _budget(args):
    if args.force and not args.reset:
        raise ValueError('--force requires --reset')
    config, _, _ = _load(args)
    database = args.workspace.resolve() / 'sft-studio.db'
    groups = ()
    if args.reset == 'all':
        groups = tuple(OPENAI_QUOTA_LIMITS)
    elif args.reset:
        groups = (args.reset,)
    if not database.exists() and not groups:
        status = _empty_quota_status(config)
    else:
        with Store(database) as store:
            if groups:
                store.reset_quotas(groups, force=args.force)
            status = store.quota_status(config.openai_budget_limits)
    if args.json:
        print(json.dumps(status, ensure_ascii=False, sort_keys=True))
        return
    print('OpenAI quotas (persistent; manual reset):')
    for group, item in status.items():
        reset = item['reset_at'] or 'never'
        print(f"{group}: used={item['used']} reserved={item['reserved']} "
              f"limit={item['limit']} remaining={item['remaining']} overrun={item['overrun']} "
              f"last_reset={reset}")
    if groups:
        print('Reset: ' + ', '.join(groups))


def _compare(args):
    if len(set(args.teachers)) != len(args.teachers):
        raise ValueError('Choose distinct teachers')
    base, character, scenarios = load_workspace(args.workspace)
    selected = _selected_scenarios(args, scenarios)
    batches = []
    attempts = calls = 0
    total, priced = 0, True
    for name in args.teachers:
        config = replace(with_teacher(base, name, args.teacher_effort), allow_slang=args.allow_slang)
        pending, plan = _plan_selected(args, config, character, selected)
        print(f"{name}: selected={len(selected)} pending={len(pending)} skipped={plan['skipped']}")
        if not pending:
            continue
        _print_cost(plan['cost'])
        price = plan['cost']['estimated_usd']
        if price is None:
            priced = False
        else:
            total += price
        attempts += sum(item['max_http_attempts'] for item in plan['scenarios'])
        calls += sum(item['calls'] for item in plan['scenarios'])
        batches.append((config, pending))
    print(f"Combined: calls={calls} max_attempts={attempts} estimated_usd={round(total, 10) if priced else 'n/a'}")
    retry_total = round(total * (base.retries + 1), 10) if priced else None
    print('Combined estimate with all retries (USD):', retry_total if priced else 'n/a')
    _check_estimate(args, retry_total)
    if args.max_attempts is not None and attempts > args.max_attempts:
        raise ValueError('Combined plan exceeds --max-attempts. No API calls made.')
    if not args.execute:
        print('Preview only: no credentials read or API calls. Add --execute to send paid requests.')
        return
    if not batches:
        print('Nothing pending. Use runs to inspect previous results or --retry-failed for failures.')
        return
    ids = []
    try:
        for config, pending in batches:
            # Freeze the task selection and effective settings from preflight.
            ids.append(_run_generation(args, config, character, pending))
    finally:
        if ids:
            review = ['./kai', 'sft-data', 'review', '--blind', '--workspace', str(args.workspace)]
            if args.env_file:
                review.extend(['--env-file', str(args.env_file)])
            for run_id in ids:
                review.extend(['--run', run_id])
            print('Blind review: ' + shlex.join(review))


def _generate(args):
    config, character, scenarios = _load(args)
    if args.dry_run:
        selected, plan = _make_plan(args, config, character, scenarios)
        _check_estimate(args, plan['cost']['with_retries_usd'])
        _print_plan(plan)
        print(f'Dry run only: {len(selected)} scenario(s); no credentials read, no API calls, no sessions written.')
        if not plan['within_quota']:
            raise SystemExit(1)
        return

    selected = _selected_scenarios(args, scenarios)
    if args.max_estimated_usd is not None:
        _, plan = _plan_selected(args, config, character, selected)
        _check_estimate(args, plan['cost']['with_retries_usd'])
    _run_generation(args, config, character, selected)


def _run_generation(args, config, character, selected):
    secrets, _ = load_secrets(args.env_file)
    database = args.workspace.resolve() / 'sft-studio.db'
    failures = deferred = 0
    result_counts = {}
    run_id = None
    run_finished = False

    def report(result):
        nonlocal failures, deferred
        session = result['session']
        scenario = session['scenario_id']
        result_counts[result['status']] = result_counts.get(result['status'], 0) + 1
        if result['status'] == 'failed':
            failures += 1
            print(f"FAIL {scenario} [{session['id']}]: {result['error']}", flush=True)
        elif result['status'] == 'rejected':
            print(f"REJECT {scenario} [{session['id']}]: {result['error']}", flush=True)
        elif result['status'] == 'deferred':
            deferred += 1
            print(f"BUDGET {scenario} [{session['id']}]: {result['error']}", flush=True)
        else:
            print(f"{result['status'].upper()} {scenario} [{session['id']}]: "
                  f"{session['status']}, {session['metadata'].get('turns', '?')} turns", flush=True)

    try:
        with ExitStack() as stack:
            store = stack.enter_context(Store(database))
            store.set_secrets(secrets)
            pending = _pending(store, selected, config, character, args.retry_failed, report)
            quota_state = store.quota_status(config.openai_budget_limits)
            plan = plan_generation(config, character, pending, quota_state, deepseek_rates=args.deepseek_rates)
            _check_estimate(args, plan['cost']['with_retries_usd'])
            selection = {
                'limit': args.limit, 'scenario': args.scenario, 'pack': args.pack,
                'seed': args.seed, 'variants': args.variants, 'persona': args.persona,
                'allow_slang': config.allow_slang,
                'deepseek_rates': args.deepseek_rates,
                'max_estimated_usd': args.max_estimated_usd,
                'concurrency': args.concurrency or config.concurrency,
                'retry_failed': bool(args.retry_failed),
            }
            run_id = store.create_run(
                config=audit_snapshot(config.raw), character=audit_snapshot(character),
                scenarios=[audit_snapshot(item) for item in selected],
                selection=selection, plan=plan, pipeline_version=PIPELINE_VERSION,
                prompt_version=PROMPT_VERSION, config_fingerprint=fingerprint(config, character),
                code_sha256=code_fingerprint(),
            )
            print(f'Run: {run_id}', flush=True)
            _print_cost(plan['cost'])
            if not plan['within_quota']:
                exceeded = [
                    f"{group}: estimated reserve {check['estimated_reserve']}, remaining {check['remaining']}"
                    for group, check in plan['quota_checks'].items() if not check['within_quota']
                ]
                if store.stats()['cache_entries']:
                    print('WARNING: conservative estimate exceeds OpenAI quota; existing cache may cover calls. '
                          'Continuing with runtime per-attempt enforcement.', file=sys.stderr)
                else:
                    store.finish_run(run_id, 'failed', {
                        'reason': 'quota_preflight', 'exceeded': exceeded,
                        'sessions': store.stats(run_id=run_id)['sessions'],
                    })
                    run_finished = True
                    raise ValueError(
                        'OpenAI quota preflight failed: ' + '; '.join(exceeded)
                        + '; no API calls were made in this run. Reduce --limit/--scenario, lower '
                        'max_turns/max_tokens, or manually reset the quota if appropriate.'
                    )
            budget = OpenAIQuotaBudget(
                config.openai_budget_limits, store, safety_factor=config.estimate_safety_factor)
            if pending:
                results = generate_all(
                    config, character, pending, secrets=secrets, store=store,
                    concurrency=args.concurrency, retry_failed=args.retry_failed, budget=budget,
                    run_id=run_id,
                )
                for result in results:
                    report(result)
            stats = store.stats(run_id=run_id)
            run_sessions = store.list_sessions(run_id=run_id)
            quality_report = analyze(run_sessions, include_pairs=False)
            quota_snapshot = budget.snapshot()
            overrun = any(bool(status['overrun']) for status in quota_snapshot['groups'].values())
            store.finish_run(run_id, 'failed' if failures or deferred or overrun else 'completed', {
                'sessions': stats['sessions'], 'result_statuses': result_counts,
                'calls': stats['calls'], 'cached_calls': stats['cached_calls'],
                'billable_tokens': stats['billable_tokens'], 'quota': quota_snapshot['groups'],
                'quality': quality_report,
            })
            run_finished = True
    except BaseException as error:
        if run_id is not None and not run_finished:
            with Store(database) as store:
                store.finish_run(run_id, 'interrupted', {'error_type': type(error).__name__})
        raise
    print(f"Done: {stats['sessions']}; API calls {stats['calls']} "
          f"({stats['cached_calls']} cached), billable tokens {stats['billable_tokens']}.")
    print(f'Run: {run_id}')
    for group, status in quota_snapshot['groups'].items():
        print(f"OpenAI quota {group}: used={status['used']} reserved={status['reserved']} "
              f"limit={status['limit']} remaining={status['remaining']} overrun={status['overrun']}")
    if overrun:
        print('WARNING: provider usage exceeded an OpenAI quota; further unreserved requests will be blocked.',
              file=sys.stderr)
    if failures or deferred or overrun or (result_counts.get('rejected') and not result_counts.get('generated')):
        raise SystemExit(1)
    return run_id


def _import_card(args):
    secrets, _ = load_secrets(args.env_file)
    result = import_character_card(
        args.workspace, args.path, scenario_id=args.scenario_id,
        opening=args.opening, user_goal=args.user_goal,
        include_examples=args.include_examples,
        allow_unsupported=args.allow_unsupported,
        allow_injection_risk=args.allow_injection_risk,
        secrets=secrets,
    )
    scenario = result['scenario']
    print(f'Imported SillyTavern {result["version"].upper()} card as {scenario["id"]}')
    print(f'Workspace: {args.workspace.resolve() / "scenarios.jsonl"}')
    print(f'Original card: {result["archive_path"]}')
    print(f'Import report: {result["report_path"]}')
    print(f'Kept fields: {", ".join(result["report"]["kept_fields"])}')
    if result['report']['dropped_fields']:
        print('Explicitly dropped: ' + ', '.join(
            item['field'] for item in result['report']['dropped_fields']))
    print('first_mes is retained as character/style data, not relabeled as a user turn.')


def _status(args):
    _load(args)
    with Store(args.workspace.resolve() / 'sft-studio.db') as store:
        stats = store.stats()
        stats['quality'] = analyze(store.list_sessions(), include_pairs=False)
    if args.json:
        print(json.dumps(stats, ensure_ascii=False, sort_keys=True))
        return
    print('Sessions: ' + ', '.join(f'{name}={count}' for name, count in stats['sessions'].items()))
    print('Runs: ' + ', '.join(f'{name}={count}' for name, count in stats['runs'].items()))
    print(f"API calls: {stats['calls']} ({stats['cached_calls']} cached); "
          f"cache entries: {stats['cache_entries']}; billable tokens: {stats['billable_tokens']}; "
          f"cached-response tokens: {stats['cached_tokens']}")
    print(f"Reasoning records: {stats['reasoning_records']} "
          f"({stats['reasoning_text_records']} with text); billable reasoning tokens: "
          f"{stats['reasoning_tokens']}; cached-response reasoning tokens: "
          f"{stats['cached_reasoning_tokens']}")
    quality = stats['quality']
    print(f"Quality: sessions={quality['total_sessions']} families={quality['unique_families']} "
          f"scenarios={quality['unique_scenarios']} duplicate_groups={len(quality['duplicate_groups'])} "
          f"near_pairs={len(quality['near_duplicate_pairs'])}")
    if quality['quality_flags']:
        print('Quality flags: ' + ', '.join(
            f'{name}={count}' for name, count in quality['quality_flags'].items()))


def _quality(args):
    _, _, scenarios = _load(args)
    database = args.workspace.resolve() / 'sft-studio.db'
    with (Store(database, read_only=True) if database.exists() else Store(':memory:')) as store:
        sessions = store.list_sessions()
        stats = store.stats()
    report = analyze(sessions, threshold=args.threshold)
    report['workspace_scenarios'] = len(scenarios)
    report['workspace_families'] = len({s['family_id'] for s in scenarios})
    for key in ('skill', 'profile'):
        report[key + '_counts'] = Counter(s['metadata'].get(key, 'unspecified') for s in sessions)
    if args.tokenizer:
        from .token_report import cached_tokenizer, token_report
        report['token_preview'] = token_report(sessions, cached_tokenizer(args.tokenizer),
                                               args.max_length, args.threshold, stats['billable_tokens'])
    if args.json:
        print(json.dumps(report, ensure_ascii=False, sort_keys=True))
        return
    print(f"Workspace scenarios: {report['workspace_scenarios']}, families: {report['workspace_families']}")
    print(f"Sessions: {report['total_sessions']}")
    print('Skills: ' + json.dumps(report['skill_counts'], ensure_ascii=False))
    print('User profiles: ' + json.dumps(report['profile_counts'], ensure_ascii=False))
    if args.tokenizer:
        preview = report['token_preview']
        for status in ('approved', 'pending'):
            counts = preview[status]
            print(f"{status} preview: within_limit={counts['within_limit']} over_length={counts['over_length']} "
                  f"invalid={counts['invalid']} duplicates={counts['duplicates']} "
                  f"prompt_tokens={counts['prompt_tokens']} supervised_tokens={counts['supervised_tokens']}")
        ratio = preview['api_tokens_per_1000_approved_target_tokens']
        print(f"Uncached API tokens: {preview['uncached_api_tokens']}, "
              f"per 1000 approved target tokens: {ratio if ratio is not None else 'n/a'}")
    print('Statuses: ' + ', '.join(f'{name}={count}' for name, count in report['status_counts'].items()))
    print(f"Families: {report['unique_families']}; scenarios: {report['unique_scenarios']}")
    print(f"Duplicate groups: {len(report['duplicate_groups'])}; "
          f"near-duplicate pairs: {len(report['near_duplicate_pairs'])}")
    print(f"Max family share: {report['diversity']['family_concentration_max_share']:.3f}; "
          f"max scenario share: {report['diversity']['scenario_concentration_max_share']:.3f}")
    if report['rejection_reasons']:
        print('Rejection reasons: ' + ', '.join(
            f'{name}={count}' for name, count in report['rejection_reasons'].items()))
    if report['quality_flags']:
        print('Quality flags: ' + ', '.join(
            f'{name}={count}' for name, count in report['quality_flags'].items()))


def _runs(args):
    _load(args)
    if args.by_teacher and args.include_snapshots:
        raise ValueError('--by-teacher cannot include snapshots')
    outcomes = {}
    with Store(args.workspace.resolve() / 'sft-studio.db') as store:
        if args.run:
            runs = [store.get_run(run_id) for run_id in dict.fromkeys(args.run)]
            if None in runs:
                raise ValueError('Unknown run ID')
        else:
            runs = store.list_runs(limit=args.limit)
        for run in runs:
            stats = store.stats(run_id=run['id'])
            run['request_count'] = stats['calls'] - stats['cached_calls']
            run['current_sessions'] = stats['sessions']
            rates = args.deepseek_rates or run['selection'].get('deepseek_rates')
            run['cost'] = cost_report(store.run_usage(run['id']), stats['sessions']['approved'], rates)
            if stats['cached_calls'] and stats['cached_calls'] == stats['calls']:
                run['cost']['estimated_usd'] = 0
                if stats['sessions']['approved']:
                    run['cost']['usd_per_approved'] = 0
            if args.by_teacher:
                outcomes[run['id']] = [
                    (s['metadata']['scenario_sha256'], s['status'])
                    for s in store.list_sessions(run_id=run['id']) if s['metadata'].get('scenario_sha256')
                ]
    if args.by_teacher:
        report = teacher_summary(runs, outcomes)
        if args.json:
            print(json.dumps(report, sort_keys=True))
            return
        print(f"Selected runs: {len(runs)} | shared decided tasks: {report['common_tasks']}")
        for row in report['teachers']:
            price = row['usd_per_approved']
            rate = row['approval_rate']
            shared = f"{row['common_approved']}/{report['common_tasks']}" if report['common_tasks'] else 'n/a'
            print(f"{row['model']} ({row['effort'] or 'default'}) "
                  f"approved={row['approved']} rejected={row['rejected']} "
                  f"pending={row['pending']} failed={row['failed']} "
                  f"approval={format(rate, '.1%') if rate is not None else 'n/a'} shared={shared} "
                  f"usd_per_approved={price if price is not None else 'n/a'}")
        return
    if args.json:
        if not args.include_snapshots:
            runs = [{key: value for key, value in run.items() if key not in {
                'config', 'character', 'scenarios', 'selection', 'plan',
            }} for run in runs]
        print(json.dumps(runs, ensure_ascii=False, sort_keys=True))
        return
    if not runs:
        print('No generation runs.')
        return
    for run in runs:
        print(f"{run['id']} | {run['status']} | {run['created_at']} | "
              f"pipeline={run['pipeline_version']} prompt={run['prompt_version']} | "
              f"sessions={run['current_sessions']}")
        _print_cost(run['cost'])


def _print_reasoning(store, session_id):
    records = [call for call in store.list_calls(session_id)
               if call['reasoning_text'] or call['reasoning_tokens'] is not None]
    if not records:
        print('\nReasoning：provider 未暴露可記錄的文字或 token 數。')
        return
    print('\n=== Reasoning 稽核（provider 暴露內容；不進入 SFT messages）===')
    for call in records:
        source = '本機快取' if call['cached'] else 'API'
        tokens = call['reasoning_tokens']
        token_text = '未提供' if tokens is None else str(tokens)
        print(f"\n[第 {call['turn']} 輪｜{call['role']}｜{call['provider']}/{call['model']}｜"
              f"{source}｜reasoning_tokens={token_text}]")
        print(call['reasoning_text'] or '（provider 未提供 reasoning 文字）')


def _selected_runs(store, args):
    selected = set(args.run or [])
    for run_id in selected:
        if store.get_run(run_id) is None:
            raise ValueError(f'Unknown run: {run_id}')
    return selected


def _review(args):
    _load(args)
    secrets, _ = load_secrets(args.env_file)
    with Store(args.workspace.resolve() / 'sft-studio.db') as store:
        store.set_secrets(secrets)
        cursor = tuple(args.after.split('|', 1)) if args.after else None
        if cursor is not None and (len(cursor) != 2 or not all(cursor)):
            raise ValueError('--after must use created_at|id format')
        selected = _selected_runs(store, args)
        if args.blind or selected:
            if cursor or args.ranking or args.min_score:
                raise ValueError('--blind and --run cannot use a ranking or --after cursor')
            queue = [s for s in store.list_sessions('pending') if not selected or s['run_id'] in selected]
            if args.blind:
                # Session IDs are random UUID4s, independent of teacher and creation order.
                queue.sort(key=lambda s: (s['metadata'].get('scenario_sha256') or s['scenario_id'], s['id']))
            queue = queue[args.offset:args.offset + args.limit]
        elif args.ranking:
            from .local import ranked_queue
            if cursor:
                raise ValueError('Ranking uses score order. Use --offset instead of --after')
            queue = ranked_queue(store.list_sessions('pending'), args.ranking,
                                 args.min_score)[args.offset:args.offset + args.limit]
        else:
            if args.min_score:
                raise ValueError('--min-score requires --ranking')
            queue = store.list_sessions('pending', limit=args.limit, offset=args.offset, after=cursor)
        if not queue:
            print('No pending sessions.')
            return
        duplicates = analyze(store.list_sessions(), include_pairs=False)
        contexts = review_context(store, [s for s in queue if s['metadata'].get('slang_mode')])
        previous_system = None
        for position, session in enumerate(queue, 1):
            assert_no_secrets(session, secrets, 'review session')
            if args.blind:
                print(f'\n盲審 {position}/{len(queue)}')
            print(f"\n=== {session['id']} | {session['scenario_id']} ===")
            if 'judge' in session:
                print('Local judge: ' + json.dumps(session['judge'], sort_keys=True))
            metadata = session['metadata']
            if metadata.get('slang_mode'):
                print(f"用語審核　{metadata['slang_term']}　{metadata['slang_mode']}　{metadata['slang_as_of']}")
                hint = contexts[session['id']].get('slang')
                if hint:
                    print(f"本題語境　{hint['meaning']}\n參考來源　{hint['source']}")
                else:
                    print('WARNING: 缺少可核對的用語快照，請確認語境後再審核。')
            metrics = session_metrics(session)
            exact_id = duplicates['exact_canonical_by_id'].get(session['id'])
            exact = exact_id is not None and exact_id != session['id']
            canonical = exact_id if exact else duplicates['canonical_by_id'][session['id']]
            flags = quality_flags(session, {
                'canonical_id': canonical, 'exact': exact,
            })
            print(f"Quality: turns={metrics['turns']} characters={metrics['characters']} "
                  f"languages={','.join(metrics['languages']) or 'unknown'} "
                  f"flags={','.join(flags) or 'none'}")
            if canonical != session['id']:
                print(f"Duplicate: {'exact' if exact else 'near'} of {canonical}")
            if metadata.get('source_sha256'):
                print(f"Card: {metadata.get('source_format')} sha256={metadata['source_sha256']} "
                      f"normalization={metadata.get('normalization_version')}")
            security = metadata.get('security', {})
            if security.get('prompt_injection_summary'):
                print('Injection review indicators: ' + json.dumps(
                    security['prompt_injection_summary'], ensure_ascii=False, sort_keys=True))
            errors, warnings = validate_messages(session['messages'])
            for warning in dict.fromkeys([*metadata.get('validation_warnings', []), *warnings]):
                print('WARNING: ' + warning)
            for error in dict.fromkeys([*metadata.get('validation_errors', []), *errors]):
                print('ERROR: ' + error)
            for index, message in enumerate(session['messages']):
                if args.blind and index == 0 and message['role'] == 'system':
                    if message['content'] == previous_system:
                        print('系統規則與上一筆相同。')
                        continue
                    previous_system = message['content']
                if args.blind and index == 1 and message['role'] == 'user':
                    from .dialogue import opening_text
                    opening = opening_text(message['content'])
                    if opening != message['content']:
                        public = json.loads(message['content'])
                        assert_no_secrets(public, secrets, 'review opening')
                        for key, label in (('character_card', '角色卡'), ('setting', '情境'), ('user_goal', '目標')):
                            if key in public:
                                print(label + '　' + json.dumps(public[key], ensure_ascii=False, indent=2))
                        print('使用者　' + json.dumps(opening, ensure_ascii=False))
                        continue
                name = {'system': '系統', 'user': '使用者', 'assistant': 'KAI'}[message['role']]
                print(f"\n{name}：{message['content']}")
            if not args.hide_reasoning and not args.blind:
                _print_reasoning(store, session['id'])
            while True:
                try:
                    decision = input('\n[a]核准 [r]拒絕 [s]略過 [q]離開 > ').strip().lower()
                except EOFError:
                    print()
                    return
                if decision in ('s', 'q'):
                    break
                if decision not in ('a', 'r'):
                    continue
                if decision == 'a':
                    if errors:
                        print('Cannot approve invalid conversation: ' + '; '.join(errors))
                        continue
                try:
                    note = input('備註／拒絕原因（可留空）> ').strip()
                except EOFError:
                    print()
                    return
                store.set_review(session['id'], 'approved' if decision == 'a' else 'rejected', note,
                                 reviewer=args.reviewer, expected_status='pending',
                                 expected_content_hash=session['content_hash'])
                print('Saved: ' + ('approved' if decision == 'a' else 'rejected'))
                break
            if decision == 'q':
                return
    if queue and not (args.ranking or args.blind or selected):
        last = queue[-1]
        print(f'Next cursor: {last["created_at"]}|{last["id"]}')


def _export(args):
    if args.teacher and args.allow_mixed_provenance:
        raise ValueError('--teacher cannot be combined with --allow-mixed-provenance')
    config, character, _ = _load(args)
    secrets, _ = load_secrets(args.env_file)
    with Store(args.workspace.resolve() / 'sft-studio.db') as store:
        result = export_approved(store, args.output, config=config, character=character,
                                 run_ids=_selected_runs(store, args), match_teacher=bool(args.teacher),
                                 force=args.force, secrets=secrets,
                                 include_near_duplicates=args.include_near_duplicates,
                                 allow_mixed_provenance=args.allow_mixed_provenance,
                                 min_families=args.min_families,
                                 max_family_share=args.max_family_share,
                                 max_repeated_assistant_turns=args.max_repeated_assistant_turns)
    print(f"Exported {result['rows']} approved dialogue(s) to {result['output']}")
    if result['provenance_skipped']:
        print(f"Skipped {result['provenance_skipped']} due to provenance. Check the model, effort and run status.")
    print(f"Manifest: {result['manifest']}")
    print(f"SHA-256: {result['sha256']}")


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.handler(args)
    except (ValueError, OSError, sqlite3.Error) as error:
        parser.exit(2, f'kai sft-data: error: {error}\n')


if __name__ == '__main__':
    main()
