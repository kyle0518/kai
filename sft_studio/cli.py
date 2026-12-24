"""Command line interface for the local, review-first SFT Studio."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import sys

from .budget import TokenBudget
from .cards import import_card as import_character_card
from .config import default_workspace, init_workspace, load_workspace
from .guards import assert_no_secrets
from .pipeline import (
    export_approved, generate_all, plan_generation, scenario_run_key, validate_messages,
)
from .secrets import ROOT, default_env_file, find_tracked_secrets, load_secrets
from .store import Store


def _positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError('must be at least 1')
    return number


def _concurrency(value):
    number = _positive(value)
    if number > 16:
        raise argparse.ArgumentTypeError('must not exceed 16')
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


def _budget_option(parser):
    parser.add_argument('--budget-tokens', '--budget', dest='budget_tokens', type=_positive,
                        help='maximum new input+output tokens for this run (overrides config)')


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

    estimate = commands.add_parser('estimate', help='estimate tokens and check a budget without API calls')
    _workspace_option(estimate)
    _selection_options(estimate)
    _budget_option(estimate)
    estimate.add_argument('--json', action='store_true', help='emit machine-readable JSON')
    estimate.set_defaults(handler=_estimate)

    generate = commands.add_parser('generate', help='generate scenarios with bounded concurrency and cache')
    _workspace_option(generate)
    _secrets_option(generate)
    _selection_options(generate)
    _budget_option(generate)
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
    card.set_defaults(handler=_import_card)

    status = commands.add_parser('status', help='show session, cache and token counters')
    _workspace_option(status)
    status.add_argument('--json', action='store_true', help='emit machine-readable JSON')
    status.set_defaults(handler=_status)

    review = commands.add_parser('review', help='interactively approve or reject pending dialogues')
    _workspace_option(review)
    _secrets_option(review)
    review.add_argument('--limit', type=_positive, default=20, help='maximum pending sessions (default: 20)')
    review.set_defaults(handler=_review)

    export = commands.add_parser('export', help='export unique approved dialogues as messages JSONL')
    _workspace_option(export)
    _secrets_option(export)
    export.add_argument('--output', type=Path, required=True, help='new JSONL path outside the KAI checkout')
    export.add_argument('--force', action='store_true', help='replace an existing export and manifest')
    export.set_defaults(handler=_export)
    return parser


def _init(args):
    result = init_workspace(args.workspace, args.env_file)
    print(f"Workspace: {result['workspace']}")
    print(f"Secrets:   {result['env_file']} ({'created' if result['secrets_created'] else 'kept existing'})")
    print('\nNext:')
    print(f"1. Edit {result['env_file']} and keep it mode 600; never copy it into the checkout.")
    print(f"2. Edit {result['workspace'] / 'config.json'} and choose models available to your accounts.")
    print('3. Run ./kai sft-data doctor, then ./kai sft-data estimate --budget-tokens 50000.')


def _load(args):
    return load_workspace(args.workspace)


def _doctor(args):
    config, character, scenarios = _load(args)
    secrets, path = load_secrets(args.env_file)
    print(f'Workspace: {args.workspace.resolve()}')
    print(f'Scenarios: {len(scenarios)}')
    print(f"Generator: {config.generator.provider}/{config.generator.model}")
    print(f"User simulator: {config.user_simulator.provider}/{config.user_simulator.model}")
    print(f'Budget per run: {config.budget_tokens or "unlimited"} tokens; '
          f'estimate safety factor: {config.estimate_safety_factor}')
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


def _make_plan(args, config, character, scenarios):
    selected = _selected_scenarios(args, scenarios)
    limit = args.budget_tokens if args.budget_tokens is not None else config.budget_tokens
    return selected, limit, plan_generation(config, character, selected, limit)


def _print_plan(plan):
    for item in plan['scenarios']:
        print(f"{item['scenario_id']}: estimated={item['estimated_tokens']} "
              f"reserve={item['reserve_tokens']} calls={item['calls']} "
              f"max_attempts={item['max_http_attempts']}")
    budget = plan['budget_tokens'] if plan['budget_tokens'] is not None else 'unlimited'
    print(f"TOTAL: estimated={plan['estimated_tokens']} reserve={plan['reserve_tokens']} "
          f"budget={budget} within_budget={plan['within_budget']}")


def _estimate(args):
    config, character, scenarios = _load(args)
    _, _, plan = _make_plan(args, config, character, scenarios)
    if args.json:
        print(json.dumps(plan, ensure_ascii=False, sort_keys=True))
    else:
        _print_plan(plan)
        print('Estimate only: no credentials read, no API calls, no data written.')
    if not plan['within_budget']:
        raise SystemExit(1)


def _generate(args):
    config, character, scenarios = _load(args)
    selected = _selected_scenarios(args, scenarios)
    limit = args.budget_tokens if args.budget_tokens is not None else config.budget_tokens
    if args.dry_run:
        plan = plan_generation(config, character, selected, limit)
        _print_plan(plan)
        print(f'Dry run only: {len(selected)} scenario(s); no credentials read, no API calls, no data written.')
        if not plan['within_budget']:
            raise SystemExit(1)
        return

    secrets, _ = load_secrets(args.env_file)
    database = args.workspace.resolve() / 'sft-studio.db'
    failures = deferred = 0
    budget = TokenBudget(limit, safety_factor=config.estimate_safety_factor)

    def report(result):
        nonlocal failures, deferred
        session = result['session']
        scenario = session['scenario_id']
        if result['status'] == 'failed':
            failures += 1
            print(f"FAIL {scenario} [{session['id']}]: {result['error']}", flush=True)
        elif result['status'] == 'deferred':
            deferred += 1
            print(f"BUDGET {scenario} [{session['id']}]: {result['error']}", flush=True)
        else:
            print(f"{result['status'].upper()} {scenario} [{session['id']}]: "
                  f"{session['status']}, {session['metadata'].get('turns', '?')} turns", flush=True)

    with ExitStack() as stack:
        store = stack.enter_context(Store(database)) if database.exists() else None
        pending = selected
        if store is not None:
            store.set_secrets(secrets)
            pending = []
            for scenario in selected:
                existing = store.get_by_run_key(scenario_run_key(config, character, scenario))
                if existing is None or (existing['status'] == 'failed' and args.retry_failed):
                    pending.append(scenario)
                elif existing['status'] == 'failed':
                    report({'status': 'failed', 'session': existing,
                            'error': existing['metadata'].get('error', 'previous generation failed')})
                else:
                    report({'status': 'skipped', 'session': existing})
        plan = plan_generation(config, character, pending, limit)
        if not plan['within_budget']:
            if store is not None and store.stats()['cache_entries']:
                print('WARNING: conservative estimate exceeds budget; existing cache may cover calls. '
                      'Continuing with runtime per-attempt enforcement.', file=sys.stderr)
            else:
                raise ValueError(
                    f"estimated reserve {plan['reserve_tokens']} exceeds budget {limit}; "
                    'no API calls were made in this run. Reduce --limit/--scenario, lower '
                    'max_turns/max_tokens, or raise --budget-tokens.'
                )
        if store is None:
            store = stack.enter_context(Store(database))
            store.set_secrets(secrets)
        if pending:
            results = generate_all(
                config, character, pending, secrets=secrets, store=store,
                concurrency=args.concurrency, retry_failed=args.retry_failed, budget=budget,
            )
            for result in results:
                report(result)
        stats = store.stats()
    snapshot = budget.snapshot()
    print(f"Done: {stats['sessions']}; API calls {stats['calls']} "
          f"({stats['cached_calls']} cached), billable tokens {stats['billable_tokens']}.")
    print(f"Budget: used={snapshot['used']} reserved={snapshot['reserved']} "
          f"limit={snapshot['limit']} remaining={snapshot['remaining']} overrun={snapshot['overrun']} "
          f"reserve_overrun={snapshot['reserve_overrun']} invalid_usage={snapshot['invalid_usage']}")
    if snapshot['overrun']:
        print('WARNING: provider usage exceeded the conservative reserve; no new requests will be started.',
              file=sys.stderr)
    if snapshot['reserve_overrun'] and snapshot['limit'] is not None:
        print('WARNING: actual usage exceeded a request reserve; generation stopped conservatively.',
              file=sys.stderr)
    if snapshot['invalid_usage']:
        print('WARNING: invalid or missing provider usage was conservatively billed.', file=sys.stderr)
    if (failures or deferred or snapshot['overrun'] or snapshot['invalid_usage']
            or (snapshot['limit'] is not None and snapshot['reserve_overrun'])):
        raise SystemExit(1)


def _import_card(args):
    secrets, _ = load_secrets(args.env_file)
    scenario, version = import_character_card(
        args.workspace, args.path, scenario_id=args.scenario_id,
        opening=args.opening, user_goal=args.user_goal,
        include_examples=args.include_examples, secrets=secrets,
    )
    print(f'Imported SillyTavern {version.upper()} card as {scenario["id"]}')
    print(f'Workspace: {args.workspace.resolve() / "scenarios.jsonl"}')
    print('first_mes is retained as character/style data, not relabeled as a user turn.')


def _status(args):
    _load(args)
    with Store(args.workspace.resolve() / 'sft-studio.db') as store:
        stats = store.stats()
    if args.json:
        print(json.dumps(stats, ensure_ascii=False, sort_keys=True))
        return
    print('Sessions: ' + ', '.join(f'{name}={count}' for name, count in stats['sessions'].items()))
    print(f"API calls: {stats['calls']} ({stats['cached_calls']} cached); "
          f"cache entries: {stats['cache_entries']}; billable tokens: {stats['billable_tokens']}; "
          f"cached-response tokens: {stats['cached_tokens']}")


def _review(args):
    _load(args)
    secrets, _ = load_secrets(args.env_file)
    with Store(args.workspace.resolve() / 'sft-studio.db') as store:
        store.set_secrets(secrets)
        queue = store.list_sessions('pending', limit=args.limit)
        if not queue:
            print('No pending sessions.')
            return
        for session in queue:
            assert_no_secrets(session, secrets, 'review session')
            print(f"\n=== {session['id']} | {session['scenario_id']} ===")
            metadata = session['metadata']
            for warning in metadata.get('validation_warnings', []):
                print('WARNING: ' + warning)
            for error in metadata.get('validation_errors', []):
                print('ERROR: ' + error)
            for message in session['messages']:
                name = {'system': '系統', 'user': '使用者', 'assistant': 'KAI'}[message['role']]
                print(f"\n{name}：{message['content']}")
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
                store.set_review(session['id'], 'approved' if decision == 'a' else 'rejected', note)
                print('Saved: ' + ('approved' if decision == 'a' else 'rejected'))
                break
            if decision == 'q':
                return


def _export(args):
    config, character, _ = _load(args)
    secrets, _ = load_secrets(args.env_file)
    with Store(args.workspace.resolve() / 'sft-studio.db') as store:
        result = export_approved(store, args.output, config=config, character=character,
                                 force=args.force, secrets=secrets)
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
