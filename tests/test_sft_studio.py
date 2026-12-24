"""No-external-network tests for SFT Studio security, providers and data flow."""
from copy import deepcopy
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import stat
import subprocess
from tempfile import TemporaryDirectory
import threading
import time
import unittest

from sft_studio import config as config_module
from sft_studio.budget import BudgetExceeded, TokenBudget
from sft_studio.guards import SecretDetected
from sft_studio.pipeline import (
    export_approved, generate_all, generate_session, plan_generation, validate_messages,
)
from sft_studio.providers import (
    GeminiProvider, OpenAIProvider, ProviderError, create_provider,
)
from sft_studio.secrets import (
    ENV_KEYS, external_path, find_tracked_secrets, load_secrets, parse_env,
)
from sft_studio.store import Store

REPO = Path(__file__).resolve().parents[1]
ENTRY = REPO / 'kai'
FAKE_SECRETS = {
    'OPENAI_API_KEY': 'test-openai-key-123456',
    'MISTRAL_API_KEY': 'test-mistral-key-123456',
    'GEMINI_API_KEY': 'test-gemini-key-123456',
}


def openai_raw(text):
    return {
        'choices': [{'message': {'role': 'assistant', 'content': text}}],
        'usage': {'prompt_tokens': 11, 'completion_tokens': 7, 'total_tokens': 18},
    }


def gemini_raw(text):
    return {
        'candidates': [{'content': {'role': 'model', 'parts': [{'text': text}]}}],
        'usageMetadata': {'promptTokenCount': 13, 'candidatesTokenCount': 5, 'totalTokenCount': 18},
    }


def test_config():
    raw = deepcopy(config_module.DEFAULT_CONFIG)
    raw['generation'].update(min_turns=2, max_turns=3, retries=0)
    raw['providers'] = {
        'openai': {'base_url': 'https://openai.test/v1'},
        'mistral': {'base_url': 'https://mistral.test/v1'},
        'gemini': {'base_url': 'https://gemini.test/v1beta'},
    }
    raw['generator']['model'] = 'generator-test'
    raw['user_simulator'].update(provider='gemini', model='simulator test')
    return config_module.parse_config(raw)


def character():
    return deepcopy(config_module.DEFAULT_CHARACTER)


def scenario():
    return deepcopy(config_module.DEFAULT_SCENARIOS[0])


class DialogueTransport:
    """Deterministic OpenAI generator and Gemini user simulator."""
    def __init__(self):
        self.calls = []
        self.lock = threading.Lock()

    def __call__(self, url, headers, payload, timeout):
        with self.lock:
            self.calls.append((url, headers, payload, timeout))
        if 'openai.test' in url:
            turn = sum(m['role'] == 'assistant' for m in payload['messages']) + 1
            return openai_raw(f'第{turn}輪，KAI 以新細節推進情節。')
        if 'gemini.test' in url:
            prompt = payload['contents'][-1]['parts'][0]['text']
            turn = prompt.count('KAI：')
            allow_end = '如果目前已經自然告一段落' in prompt
            text = '[END]' if allow_end and turn >= 2 else f'使用者補充第{turn}個線索。'
            return gemini_raw(text)
        raise AssertionError('Unexpected URL: ' + url)


class SlowDialogueTransport(DialogueTransport):
    def __call__(self, url, headers, payload, timeout):
        time.sleep(0.03)
        return super().__call__(url, headers, payload, timeout)


class SecretTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory(prefix='kai-sft-secrets-')
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.repo = self.root / 'repo'
        self.repo.mkdir()
        self.external = self.root / 'external'
        self.external.mkdir()

    def test_external_workspace_permissions_and_environment_precedence(self):
        result = config_module.init_workspace(
            self.external / 'workspace', self.external / 'secrets.env', repo_root=self.repo)
        self.assertTrue(result['secrets_created'])
        self.assertEqual(stat.S_IMODE(result['env_file'].stat().st_mode), 0o600)
        config, char, scenarios = config_module.load_workspace(result['workspace'])
        self.assertEqual(config.max_turns, 8)
        self.assertEqual(char['id'], 'kai')
        self.assertEqual(len(scenarios), 2)
        result['env_file'].write_text('OPENAI_API_KEY=file-key-123456\nGEMINI_API_KEY=file-gemini-123456\n')
        values, _ = load_secrets(
            result['env_file'], environ={'OPENAI_API_KEY': 'environment-key-123456'}, repo_root=self.repo)
        self.assertEqual(values['OPENAI_API_KEY'], 'environment-key-123456')
        self.assertEqual(values['GEMINI_API_KEY'], 'file-gemini-123456')
        with self.assertRaisesRegex(ValueError, 'outside'):
            external_path(self.repo / '.env', 'Secrets file', repo_root=self.repo)
        with self.assertRaisesRegex(ValueError, 'outside'):
            config_module.init_workspace(self.repo / 'workspace', repo_root=self.repo)

    def test_permission_parser_and_config_credential_guards(self):
        path = self.external / 'secrets.env'
        path.write_text('OPENAI_API_KEY=file-key-123456\n')
        path.chmod(0o644)
        with self.assertRaisesRegex(ValueError, 'chmod 600'):
            load_secrets(path, environ={}, repo_root=self.repo)
        with self.assertRaisesRegex(ValueError, 'unsupported'):
            parse_env('UNKNOWN_KEY=value\n')
        with self.assertRaisesRegex(ValueError, 'expected NAME=value'):
            parse_env('not a assignment\n')
        raw = deepcopy(config_module.DEFAULT_CONFIG)
        raw['generator']['api_key'] = 'must-not-be-here'
        with self.assertRaisesRegex(ValueError, 'external secrets file'):
            config_module.parse_config(raw)
        raw = deepcopy(config_module.DEFAULT_CONFIG)
        raw['policy'] = {'enabled': False}
        with self.assertRaisesRegex(ValueError, 'cannot be disabled'):
            config_module.parse_config(raw)

    def test_tracked_secret_scan_reports_path_not_value(self):
        subprocess.run(['git', 'init', '-q', str(self.repo)], check=True)
        secret = 'test-tracked-key-123456'
        (self.repo / 'leak.txt').write_text('prefix ' + secret + ' suffix')
        subprocess.run(['git', '-C', str(self.repo), 'add', 'leak.txt'], check=True)
        hits = find_tracked_secrets({'OPENAI_API_KEY': secret}, repo_root=self.repo)
        self.assertEqual(hits, ['leak.txt'])
        self.assertNotIn(secret, ''.join(hits))

    def test_tracked_secret_scan_crosses_chunk_boundary(self):
        subprocess.run(['git', 'init', '-q', str(self.repo)], check=True)
        secret = 'chunk-boundary-key-123456'
        content = b'x' * (1024 * 1024 - 4) + secret.encode() + b' tail'
        (self.repo / 'large-leak.bin').write_bytes(content)
        subprocess.run(['git', '-C', str(self.repo), 'add', 'large-leak.bin'], check=True)
        self.assertEqual(find_tracked_secrets({'OPENAI_API_KEY': secret}, repo_root=self.repo),
                         ['large-leak.bin'])

    def test_tracked_secret_scan_includes_head_only_paths(self):
        subprocess.run(['git', 'init', '-q', str(self.repo)], check=True)
        secret = 'head-only-key-123456'
        path = self.repo / 'head-leak.txt'
        path.write_text(secret)
        subprocess.run(['git', '-C', str(self.repo), 'add', 'head-leak.txt'], check=True)
        subprocess.run(['git', '-C', str(self.repo), '-c', 'user.name=Test',
                        '-c', 'user.email=test@example.invalid', 'commit', '-qm', 'fixture'], check=True)
        subprocess.run(['git', '-C', str(self.repo), 'rm', '--cached', '-q', 'head-leak.txt'], check=True)
        path.unlink()
        self.assertEqual(find_tracked_secrets({'OPENAI_API_KEY': secret}, repo_root=self.repo),
                         ['head-leak.txt'])


class ProviderTests(unittest.TestCase):
    def test_openai_request_parse_and_header_redaction(self):
        key = FAKE_SECRETS['OPENAI_API_KEY']
        seen = []

        def transport(url, headers, payload, timeout):
            seen.append((url, headers, payload, timeout))
            return openai_raw('你好，這是測試。')

        provider = OpenAIProvider(model='test-model', api_key=key,
                                  base_url='https://openai.test/v1', transport=transport, retries=0)
        prepared = provider.prepare([{'role': 'user', 'content': '你好'}], 0.7, 100)
        raw = provider.execute(prepared)
        result = provider.parse(raw)
        self.assertEqual(result.text, '你好，這是測試。')
        self.assertEqual(result.usage['total_tokens'], 18)
        self.assertEqual(seen[0][3], 60)
        self.assertEqual(seen[0][1]['Authorization'], 'Bearer ' + key)
        self.assertNotIn(key, repr(prepared))
        self.assertNotIn(key, prepared.cache_key)
        self.assertNotIn(key, json.dumps(prepared.payload))

    def test_gemini_role_mapping_and_usage(self):
        provider = GeminiProvider(model='simulator test', api_key='gemini-secret-123456',
                                  base_url='https://gemini.test/v1beta', retries=0)
        prepared = provider.prepare([
            {'role': 'system', 'content': '規則'},
            {'role': 'user', 'content': '問題'},
            {'role': 'assistant', 'content': '回答'},
            {'role': 'user', 'content': '下一句'},
        ], 0.8, 200)
        self.assertIn('simulator%20test:generateContent', prepared.url)
        self.assertEqual(prepared.payload['contents'][1]['role'], 'model')
        self.assertEqual(prepared.payload['systemInstruction']['parts'][0]['text'], '規則')
        self.assertEqual(prepared.headers['x-goog-api-key'], 'gemini-secret-123456')
        result = provider.parse(gemini_raw('模擬使用者'))
        self.assertEqual(result.text, '模擬使用者')
        self.assertEqual(result.usage, {'prompt_tokens': 13, 'completion_tokens': 5, 'total_tokens': 18})

    def test_retry_backoff_nonretryable_and_secret_redaction(self):
        key = 'test-retry-key-123456'
        delays = []
        attempts = []

        def flaky(url, headers, payload, timeout):
            attempts.append(1)
            if len(attempts) == 1:
                raise ProviderError('http', 'busy', status=429, retryable=True, retry_after=0)
            return openai_raw('成功')

        provider = OpenAIProvider(model='test', api_key=key, base_url='https://openai.test/v1',
                                  transport=flaky, sleep=delays.append, retries=1)
        prepared = provider.prepare([{'role': 'user', 'content': '測試'}], 0.7, 50)
        self.assertEqual(provider.parse(provider.execute(prepared)).text, '成功')
        self.assertEqual(len(attempts), 2)
        self.assertEqual(len(delays), 1)

        def unauthorized(url, headers, payload, timeout):
            raise ProviderError('http', 'bad credential ' + key, status=401)

        provider = OpenAIProvider(model='test', api_key=key, base_url='https://openai.test/v1',
                                  transport=unauthorized, retries=3)
        with self.assertRaises(ProviderError) as caught:
            provider.execute(prepared)
        self.assertNotIn(key, str(caught.exception))
        self.assertIn('<redacted>', str(caught.exception))


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory(prefix='kai-sft-pipeline-')
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.repo = self.root / 'repo'
        self.repo.mkdir()
        self.config = test_config()
        self.transport = DialogueTransport()
        self.generator = create_provider(self.config.generator, self.config, FAKE_SECRETS,
                                         transport=self.transport)
        self.simulator = create_provider(self.config.user_simulator, self.config, FAKE_SECRETS,
                                         transport=self.transport)

    def generate(self, store, row=None, **kwargs):
        return generate_session(
            self.config, character(), row or scenario(), generator=self.generator,
            simulator=self.simulator, store=store, secrets=FAKE_SECRETS, **kwargs)

    def test_long_turn_cache_review_and_atomic_deduped_export(self):
        with Store(':memory:') as store:
            first = self.generate(store)
            self.assertEqual(first['status'], 'generated')
            session = first['session']
            self.assertEqual(session['status'], 'pending')
            self.assertEqual(session['metadata']['turns'], 2)
            self.assertEqual(session['metadata']['stop_reason'], 'natural_end')
            self.assertEqual([m['role'] for m in session['messages']],
                             ['system', 'user', 'assistant', 'user', 'assistant'])
            self.assertEqual(len(self.transport.calls), 4)
            calls_before = len(self.transport.calls)
            self.assertEqual(self.generate(store)['status'], 'skipped')
            self.assertEqual(len(self.transport.calls), calls_before)

            other = scenario()
            other['id'] = 'sky-library-02'
            second = self.generate(store, other)
            self.assertEqual(second['status'], 'generated')
            self.assertEqual(len(self.transport.calls), calls_before, 'identical requests should hit cache')
            self.assertEqual(store.stats()['cached_calls'], 4)
            with self.assertRaisesRegex(ValueError, 'No valid approved'):
                export_approved(store, self.root / 'early.jsonl', config=self.config,
                                character=character(), repo_root=self.repo)
            for item in (session, second['session']):
                store.set_review(item['id'], 'approved', '測試核准')
            output = self.root / 'export' / 'approved.jsonl'
            result = export_approved(store, output, config=self.config, character=character(),
                                     repo_root=self.repo)
            self.assertEqual(result['rows'], 1)
            self.assertEqual(result['duplicates'], 1)
            lines = output.read_text(encoding='utf-8').splitlines()
            self.assertEqual(len(lines), 1)
            row = json.loads(lines[0])
            self.assertEqual(row['family_id'], 'sky-library')
            self.assertEqual(row['messages'], session['messages'])
            self.assertNotIn(FAKE_SECRETS['OPENAI_API_KEY'], output.read_text())
            manifest = json.loads(result['manifest'].read_text())
            self.assertEqual(manifest['sha256'], hashlib.sha256(output.read_bytes()).hexdigest())
            with self.assertRaises(FileExistsError):
                export_approved(store, output, config=self.config, character=character(), repo_root=self.repo)
            replaced = export_approved(store, output, config=self.config, character=character(),
                                       force=True, repo_root=self.repo)
            self.assertEqual(replaced['sha256'], result['sha256'])
            with self.assertRaisesRegex(ValueError, 'outside'):
                export_approved(store, self.repo / 'leak.jsonl', config=self.config,
                                character=character(), repo_root=self.repo)

    def test_failed_content_is_not_forwarded_and_can_be_retried(self):
        class PrivateThenGood:
            def __init__(self):
                self.calls = 0
                self.simulator_calls = 0
            def __call__(self, url, headers, payload, timeout):
                self.calls += 1
                if self.calls == 1:
                    return openai_raw('sk-abcdefghijklmnop')
                if 'openai.test' in url:
                    return openai_raw('安全的繁體中文回覆。')
                self.simulator_calls += 1
                return gemini_raw('[END]' if self.simulator_calls >= 2 else '使用者繼續提問。')

        transport = PrivateThenGood()
        generator = create_provider(self.config.generator, self.config, FAKE_SECRETS, transport=transport)
        simulator = create_provider(self.config.user_simulator, self.config, FAKE_SECRETS, transport=transport)
        with Store(':memory:') as store:
            failed = generate_session(self.config, character(), scenario(), generator=generator,
                                      simulator=simulator, store=store, secrets=FAKE_SECRETS)
            self.assertEqual(failed['status'], 'failed')
            self.assertEqual(store.stats()['sessions']['failed'], 1)
            self.assertEqual(transport.calls, 1, 'blocked output must not go to the simulator')
            not_retried = generate_session(self.config, character(), scenario(), generator=generator,
                                           simulator=simulator, store=store, secrets=FAKE_SECRETS)
            self.assertEqual(not_retried['status'], 'failed')
            self.assertEqual(transport.calls, 1)
            retried = generate_session(self.config, character(), scenario(), generator=generator,
                                       simulator=simulator, store=store, secrets=FAKE_SECRETS,
                                       retry_failed=True)
            self.assertEqual(retried['status'], 'generated')
            self.assertEqual(store.stats()['sessions']['failed'], 1)
            self.assertEqual(store.stats()['sessions']['pending'], 1)

    def test_preflight_estimate_and_zero_call_budget_rejection(self):
        plan = plan_generation(self.config, character(), [scenario()], budget_tokens=1)
        self.assertFalse(plan['within_budget'])
        self.assertGreater(plan['reserve_tokens'], 1)
        self.assertEqual(plan['scenarios'][0]['calls'], 5)
        enough = plan_generation(self.config, character(), [scenario()],
                                 budget_tokens=plan['reserve_tokens'])
        self.assertTrue(enough['within_budget'])
        with Store(':memory:') as store:
            result = generate_session(
                self.config, character(), scenario(), generator=self.generator,
                simulator=self.simulator, store=store, secrets=FAKE_SECRETS,
                budget=TokenBudget(1),
            )
            self.assertEqual(result['status'], 'deferred')
            self.assertEqual(len(self.transport.calls), 0)
            self.assertEqual(store.stats()['calls'], 0)
            self.assertEqual(store.stats()['sessions']['failed'], 0)

    def test_actual_usage_is_reconciled_and_cache_is_free(self):
        budget = TokenBudget(100000)
        with Store(':memory:') as store:
            first = generate_session(
                self.config, character(), scenario(), generator=self.generator,
                simulator=self.simulator, store=store, secrets=FAKE_SECRETS, budget=budget,
            )
            self.assertEqual(first['status'], 'generated')
            used = budget.snapshot()['used']
            self.assertEqual(used, 72)
            other = scenario()
            other['id'] = 'sky-library-02'
            second = generate_session(
                self.config, character(), other, generator=self.generator,
                simulator=self.simulator, store=store, secrets=FAKE_SECRETS, budget=budget,
            )
            self.assertEqual(second['status'], 'generated')
            self.assertEqual(budget.snapshot()['used'], used)
            self.assertEqual(store.stats()['billable_tokens'], used)
            self.assertGreater(store.stats()['cached_tokens'], 0)

    def test_budget_reservation_releases_unused_amount(self):
        budget = TokenBudget(100)
        reservation = budget.reserve(60)
        self.assertEqual(budget.snapshot()['reserved'], 60)
        budget.complete(reservation, {'total_tokens': 20})
        self.assertEqual(budget.snapshot()['used'], 20)
        self.assertEqual(budget.snapshot()['remaining'], 80)
        with self.assertRaises(BudgetExceeded):
            budget.reserve(81)

    def test_singleflight_prevents_duplicate_billable_calls(self):
        transport = SlowDialogueTransport()
        other = scenario()
        other['id'] = 'sky-library-02'
        with Store(':memory:') as store:
            results = list(generate_all(
                self.config, character(), [scenario(), other], secrets=FAKE_SECRETS,
                store=store, concurrency=2, transport=transport, budget=TokenBudget(100000),
            ))
            self.assertEqual([result['status'] for result in results], ['generated', 'generated'])
            self.assertEqual(len(transport.calls), 4)
            self.assertEqual(store.stats()['cached_calls'], 4)

    def test_interprocess_singleflight_between_store_instances(self):
        database = self.root / 'shared.db'
        transport = SlowDialogueTransport()
        barrier = threading.Barrier(2)

        def worker():
            with Store(database) as store:
                generator = create_provider(self.config.generator, self.config, FAKE_SECRETS,
                                            transport=transport)
                simulator = create_provider(self.config.user_simulator, self.config, FAKE_SECRETS,
                                            transport=transport)
                barrier.wait()
                return generate_session(self.config, character(), scenario(), generator=generator,
                                        simulator=simulator, store=store, secrets=FAKE_SECRETS)

        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(lambda _: worker(), range(2)))
        self.assertEqual(len(transport.calls), 4)
        self.assertEqual(sorted(result['status'] for result in results), ['generated', 'skipped'])

    def test_ambiguous_retry_and_invalid_usage_are_conservative(self):
        raw = deepcopy(self.config.raw)
        raw['generation'].update(min_turns=1, max_turns=1, retries=0)
        one_turn = config_module.parse_config(raw)
        attempts = []

        def flaky(url, headers, payload, timeout):
            attempts.append(1)
            if len(attempts) == 1:
                raise ProviderError('http', 'timeout after send', retryable=True, sent=None)
            return openai_raw('安全回覆。')

        generator = OpenAIProvider(model='generator-test', api_key=FAKE_SECRETS['OPENAI_API_KEY'],
                                   base_url='https://openai.test/v1', transport=flaky,
                                   retries=1, sleep=lambda _: None)
        with Store(':memory:') as store:
            budget = TokenBudget(100000)
            result = generate_session(one_turn, character(), scenario(), generator=generator,
                                      simulator=self.simulator, store=store, secrets=FAKE_SECRETS,
                                      budget=budget)
            self.assertEqual(result['status'], 'generated')
            self.assertEqual(len(attempts), 2)
            self.assertGreater(budget.snapshot()['used'], 18)
            self.assertEqual(budget.snapshot()['invalid_usage'], 0)

        def invalid_usage(url, headers, payload, timeout):
            response = openai_raw('安全回覆。')
            response['usage']['total_tokens'] = -4
            return response

        generator = OpenAIProvider(model='generator-test', api_key=FAKE_SECRETS['OPENAI_API_KEY'],
                                   base_url='https://openai.test/v1', transport=invalid_usage, retries=0)
        with Store(':memory:') as store:
            budget = TokenBudget(100000)
            result = generate_session(one_turn, character(), scenario(), generator=generator,
                                      simulator=self.simulator, store=store, secrets=FAKE_SECRETS,
                                      budget=budget)
            self.assertEqual(result['status'], 'failed')
            self.assertEqual(budget.snapshot()['invalid_usage'], 1)
            self.assertGreater(budget.snapshot()['used'], 0)
            self.assertEqual(store.stats()['cache_entries'], 0)

    def test_proven_unsent_failure_releases_reservation(self):
        raw = deepcopy(self.config.raw)
        raw['generation'].update(min_turns=1, max_turns=1, retries=0)
        one_turn = config_module.parse_config(raw)

        def unsent(url, headers, payload, timeout):
            raise ProviderError('http', 'connection refused before send', sent=False)

        generator = OpenAIProvider(model='generator-test', api_key=FAKE_SECRETS['OPENAI_API_KEY'],
                                   base_url='https://openai.test/v1', transport=unsent, retries=0)
        with Store(':memory:') as store:
            budget = TokenBudget(100000)
            result = generate_session(one_turn, character(), scenario(), generator=generator,
                                      simulator=self.simulator, store=store, secrets=FAKE_SECRETS,
                                      budget=budget)
            self.assertEqual(result['status'], 'failed')
            self.assertEqual(budget.snapshot()['used'], 0)
            self.assertEqual(budget.snapshot()['reserved'], 0)

    def test_exact_secret_guard_blocks_input_and_response(self):
        row = scenario()
        row['id'] = FAKE_SECRETS['MISTRAL_API_KEY']
        row['family_id'] = FAKE_SECRETS['MISTRAL_API_KEY']
        row['user_goal'] = FAKE_SECRETS['MISTRAL_API_KEY']
        with Store(':memory:') as store:
            result = generate_session(self.config, character(), row, generator=self.generator,
                                      simulator=self.simulator, store=store, secrets=FAKE_SECRETS)
            self.assertEqual(result['status'], 'failed')
            self.assertEqual(len(self.transport.calls), 0)
            self.assertEqual(store.stats()['sessions']['failed'], 0)
            self.assertNotIn(FAKE_SECRETS['MISTRAL_API_KEY'], json.dumps(result, ensure_ascii=False))
            self.assertEqual(result['session']['scenario_id'], 'withheld')

        raw = deepcopy(self.config.raw)
        raw['generation'].update(min_turns=1, max_turns=1, retries=0)
        one_turn = config_module.parse_config(raw)

        def leaking_response(url, headers, payload, timeout):
            return openai_raw('opaque ' + FAKE_SECRETS['MISTRAL_API_KEY'])

        generator = OpenAIProvider(model='generator-test', api_key=FAKE_SECRETS['OPENAI_API_KEY'],
                                   base_url='https://openai.test/v1', transport=leaking_response, retries=0)
        with Store(':memory:') as store:
            result = generate_session(one_turn, character(), scenario(), generator=generator,
                                      simulator=self.simulator, store=store, secrets=FAKE_SECRETS,
                                      budget=TokenBudget(100000))
            self.assertEqual(result['status'], 'failed')
            self.assertEqual(store.stats()['cache_entries'], 0)
            self.assertEqual(store.stats()['sessions']['failed'], 0)
            self.assertNotIn(FAKE_SECRETS['MISTRAL_API_KEY'], result['error'])

    def test_legacy_secret_is_blocked_at_review_and_export(self):
        key = FAKE_SECRETS['MISTRAL_API_KEY']
        with Store(':memory:') as store:
            store.save_session({
                'id': 'legacy', 'run_key': 'legacy', 'content_hash': 'legacy',
                'scenario_id': 'legacy', 'family_id': 'legacy', 'status': 'approved',
                'messages': [{'role': 'system', 'content': '規則'},
                             {'role': 'user', 'content': '問題'},
                             {'role': 'assistant', 'content': '測試 ' + key}],
                'metadata': {}, 'review_note': '',
            })
            store.set_secrets(FAKE_SECRETS)
            with self.assertRaises(SecretDetected):
                store.list_sessions('approved')
            output = self.root / 'legacy-export.jsonl'
            with self.assertRaises(SecretDetected):
                export_approved(store, output, config=self.config, character=character(),
                                repo_root=self.repo, secrets=FAKE_SECRETS)
            self.assertFalse(output.exists())

    def test_actual_usage_over_reserve_stops_future_work(self):
        budget = TokenBudget(100)
        reservation = budget.reserve(60)
        budget.complete(reservation, {'total_tokens': 70})
        snapshot = budget.snapshot()
        self.assertEqual(snapshot['reserve_overrun'], 10)
        self.assertTrue(snapshot['exhausted'])
        with self.assertRaises(BudgetExceeded):
            budget.reserve(1)

    def test_missing_credentials_fail_before_any_api_call(self):
        class NoCall:
            def __call__(self, *args):
                raise AssertionError('API must not be called')
        with Store(':memory:') as store:
            with self.assertRaisesRegex(ValueError, 'MISTRAL_API_KEY|GEMINI_API_KEY'):
                list(generate_all(test_config(), character(), [scenario()],
                                  secrets={'OPENAI_API_KEY': 'only-one-key'}, store=store,
                                  transport=NoCall()))

    def test_validation_rejects_bad_roles_and_private_data(self):
        errors, _ = validate_messages([
            {'role': 'user', 'content': '問題'},
            {'role': 'assistant', 'content': 'test@example.org'},
        ])
        self.assertTrue(any('private data' in error for error in errors))
        simplified, _ = validate_messages([
            {'role': 'system', 'content': '規則'}, {'role': 'user', 'content': '問題'},
            {'role': 'assistant', 'content': '这是简体回答'},
        ])
        self.assertTrue(any('simplified Chinese' in error for error in simplified))
        mixed, _ = validate_messages([
            {'role': 'system', 'content': '規則'}, {'role': 'user', 'content': 'Hello'},
            {'role': 'assistant', 'content': 'Hello'}, {'role': 'user', 'content': '再見'},
            {'role': 'assistant', 'content': '好的'},
        ])
        self.assertNotIn('no_han_answer', mixed)
        latin, _ = validate_messages([
            {'role': 'system', 'content': 'rules'}, {'role': 'user', 'content': 'Hello'},
            {'role': 'assistant', 'content': 'Hello'},
        ])
        self.assertIn('no_han_answer', latin)
        self.assertIn('conversation has too few messages', validate_messages([])[0])


class EntryPointTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory(prefix='kai-sft-entry-')
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.env = {key: value for key, value in os.environ.items()
                    if key not in ENV_KEYS and key != 'KAI_SFT_ENV_FILE'}

    def command(self, *args):
        return subprocess.run([str(ENTRY), 'sft-data', *map(str, args)], cwd=self.root,
                              env=self.env, text=True, capture_output=True)

    def test_init_dry_run_doctor_and_status(self):
        workspace = self.root / 'external' / 'workspace'
        secrets = self.root / 'external' / 'secrets.env'
        result = self.command('init', '--workspace', workspace, '--env-file', secrets)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertTrue((workspace / 'config.json').is_file())
        self.assertEqual(stat.S_IMODE(secrets.stat().st_mode), 0o600)
        result = self.command('generate', '--workspace', workspace, '--dry-run', '--limit', 1)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn('Dry run only: 1 scenario', result.stdout)
        self.assertFalse((workspace / 'sft-studio.db').exists())
        result = self.command('estimate', '--workspace', workspace, '--budget-tokens', 1, '--json')
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertFalse(json.loads(result.stdout)['within_budget'])
        result = self.command('generate', '--workspace', workspace, '--budget-tokens', 1)
        self.assertEqual(result.returncode, 2)
        self.assertIn('no API calls were made', result.stderr)
        self.assertFalse((workspace / 'sft-studio.db').exists())
        result = self.command('doctor', '--workspace', workspace, '--env-file', secrets)
        self.assertEqual(result.returncode, 1)
        self.assertIn('MISSING', result.stdout)
        result = self.command('status', '--workspace', workspace, '--json')
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(json.loads(result.stdout)['sessions']['pending'], 0)
        help_result = subprocess.run([str(ENTRY), '--help'], cwd=self.root, env=self.env,
                                     text=True, capture_output=True)
        self.assertIn('sft-data', help_result.stdout)


if __name__ == '__main__':
    unittest.main()
