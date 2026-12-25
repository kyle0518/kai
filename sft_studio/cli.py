"""Command line interface for the local, review-first SFT Studio."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import json
import math
from pathlib import Path
import sys

from . import PIPELINE_VERSION, PROMPT_VERSION
from .budget import OPENAI_QUOTA_LIMITS, OpenAIQuotaBudget
from .cards import import_card as import_character_card
from .config import default_workspace, fingerprint, init_workspace, load_workspace
from .guards import assert_no_secrets
from .pipeline import (
    audit_snapshot, code_fingerprint, export_approved, generate_all, plan_generation,
    scenario_run_key, validate_messages,
)
from .quality import analyze, duplicate_map, quality_flags, session_metrics
from .secrets import ROOT, default_env_file, find_tracked_secrets, load_secrets
from .store import Store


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


def _selection_options(parser):
    parser.add_argument('--limit', type=_positive, help='use at most N scenarios')
    parser.add_argument('--scenario', action='append', help='use only this scenario ID; repeatable')


def build_parser():
    parser = argparse.ArgumentParser(
        prog='kai sft-data',
        description='Generate reviewable multi-turn SFT dialogues with external API credentials.',
    )
    commands = parser.add_subparsers(dest='command', required=True)

    init = commands.add_parser('init', help='create an external workspace and mode-0600 secrets template')
    _workspace_option(init)
    _secrets_option(init)
    init.set_defaults(handler=_init)

    doctor = commands.add_parser('doctor', help='validate configuration, credentials and Git hygiene')
    _workspace_option(doctor)
    _secrets_option(doctor)
    doctor.set_defaults(handler=_doctor)

    estimate = commands.add_parser('estimate', help='estimate tokens and OpenAI quota use without API calls')
    _workspace_option(estimate)
    _selection_options(estimate)
    estimate.add_argument('--json', action='store_true', dest='json', help='emit machine-readable JSON')
    estimate.set_defaults(handler=_estimate)

    generate = commands.add_parser('generate', help='generate scenarios with bounded concurrency and cache')
    _workspace_option(generate)
    _secrets_option(generate)
    _selection_options(generate)
    generate.add_argument('--concurrency', type=_concurrency, help='override configured workers (1-16)')
    generate.add_argument('--retry-failed', action='store_true', help='retry failed scenarios as new sessions')
    generate.add_argument('--dry-run', action='store_true', help='show estimates without credentials or API calls')
    generate.set_defaults(handler=_generate)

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
    quality.set_defaults(handler=_quality)

    runs = commands.add_parser('runs', help='show generation run provenance and summaries')
    _workspace_option(runs)
    runs.add_argument('--limit', type=_positive, default=20, help='maximum runs (default: 20)')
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
    review.add_argument('--hide-reasoning', action='store_true',
                        help='hide provider-exposed reasoning audit records during review')
    review.set_defaults(handler=_review)

    export = commands.add_parser('export', help='export unique approved dialogues as messages JSONL')
    _workspace_option(export)
    _secrets_option(export)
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
    return load_workspace(args.workspace)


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


def _empty_quota_status(config):
    return {
        group: {
            'group': group, 'limit': limit, 'used': 0, 'reserved': 0,
            'remaining': limit, 'overrun': 0, 'exhausted': False, 'reset_at': None,
        }
        for group, limit in config.openai_budget_limits.items()
    }


def _quota_status(args, config):
    database = args.workspace.resolve() / 'sft-studio.db'
    if not database.exists():
        return _empty_quota_status(config)
    with Store(database) as store:
        return store.quota_status(config.openai_budget_limits)


def _make_plan(args, config, character, scenarios):
    selected = _selected_scenarios(args, scenarios)
    return selected, plan_generation(config, character, selected, _quota_status(args, config))


def _print_plan(plan):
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


def _estimate(args):
    config, character, scenarios = _load(args)
    _, plan = _make_plan(args, config, character, scenarios)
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


def _generate(args):
    config, character, scenarios = _load(args)
    selected = _selected_scenarios(args, scenarios)
    if args.dry_run:
        plan = plan_generation(config, character, selected, _quota_status(args, config))
        _print_plan(plan)
        print(f'Dry run only: {len(selected)} scenario(s); no credentials read, no API calls, no sessions written.')
        if not plan['within_quota']:
            raise SystemExit(1)
        return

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
        if result['status'] in ('failed', 'rejected'):
            failures += 1
            print(f"FAIL {scenario} [{session['id']}]: {result['error']}", flush=True)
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
            pending = []
            for scenario in selected:
                existing = store.get_latest_by_root_run_key(scenario_run_key(config, character, scenario))
                if existing is None or (existing['status'] == 'failed' and args.retry_failed):
                    pending.append(scenario)
                elif existing['status'] == 'failed':
                    report({'status': 'failed', 'session': existing,
                            'error': existing['metadata'].get('error', 'previous generation failed')})
                else:
                    report({'status': 'skipped', 'session': existing})
            quota_state = store.quota_status(config.openai_budget_limits)
            plan = plan_generation(config, character, pending, quota_state)
            selection = {
                'limit': args.limit, 'scenario': args.scenario,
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
    if failures or deferred or overrun:
        raise SystemExit(1)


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
    _load(args)
    with Store(args.workspace.resolve() / 'sft-studio.db') as store:
        report = analyze(store.list_sessions(), threshold=args.threshold)
    if args.json:
        print(json.dumps(report, ensure_ascii=False, sort_keys=True))
        return
    print(f"Sessions: {report['total_sessions']}")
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
    with Store(args.workspace.resolve() / 'sft-studio.db') as store:
        runs = store.list_runs(limit=args.limit)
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
        summary = run['summary']
        print(f"{run['id']} | {run['status']} | {run['created_at']} | "
              f"pipeline={run['pipeline_version']} prompt={run['prompt_version']} | "
              f"sessions={summary.get('sessions', {})}")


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


def _review(args):
    _load(args)
    secrets, _ = load_secrets(args.env_file)
    with Store(args.workspace.resolve() / 'sft-studio.db') as store:
        store.set_secrets(secrets)
        cursor = tuple(args.after.split('|', 1)) if args.after else None
        if cursor is not None and (len(cursor) != 2 or not all(cursor)):
            raise ValueError('--after must use created_at|id format')
        queue = store.list_sessions('pending', limit=args.limit, offset=args.offset, after=cursor)
        if not queue:
            print('No pending sessions.')
            return
        all_sessions = store.list_sessions()
        by_id = {session['id']: session for session in all_sessions}
        canonical_by_id = duplicate_map(all_sessions)
        for session in queue:
            assert_no_secrets(session, secrets, 'review session')
            print(f"\n=== {session['id']} | {session['scenario_id']} ===")
            metadata = session['metadata']
            metrics = session_metrics(session)
            canonical = canonical_by_id.get(session['id'], session['id'])
            exact = None
            if canonical != session['id'] and canonical in by_id:
                exact = by_id[canonical]['content_hash'] == session['content_hash']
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
            for warning in metadata.get('validation_warnings', []):
                print('WARNING: ' + warning)
            for error in metadata.get('validation_errors', []):
                print('ERROR: ' + error)
            for message in session['messages']:
                name = {'system': '系統', 'user': '使用者', 'assistant': 'KAI'}[message['role']]
                print(f"\n{name}：{message['content']}")
            if not args.hide_reasoning:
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
                    errors, _ = validate_messages(session['messages'])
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
    if queue:
        last = queue[-1]
        print(f'Next cursor: {last["created_at"]}|{last["id"]}')


def _export(args):
    config, character, _ = _load(args)
    secrets, _ = load_secrets(args.env_file)
    with Store(args.workspace.resolve() / 'sft-studio.db') as store:
        result = export_approved(store, args.output, config=config, character=character,
                                 force=args.force, secrets=secrets,
                                 include_near_duplicates=args.include_near_duplicates,
                                 allow_mixed_provenance=args.allow_mixed_provenance,
                                 min_families=args.min_families,
                                 max_family_share=args.max_family_share,
                                 max_repeated_assistant_turns=args.max_repeated_assistant_turns)
    print(f"Exported {result['rows']} approved dialogue(s) to {result['output']}")
    print(f"Manifest: {result['manifest']}")
    print(f"SHA-256: {result['sha256']}")


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.handler(args)
    except (ValueError, OSError, json.JSONDecodeError) as error:
        parser.exit(2, f'kai sft-data: error: {error}\n')


if __name__ == '__main__':
    main()
