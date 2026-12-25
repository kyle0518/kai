"""Focused security regressions for SFT Studio provider adapters."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading
import unittest
from unittest.mock import patch

from sft_studio.providers import (
    TRANSPORT_METADATA_KEY,
    GeminiProvider,
    MistralProvider,
    OpenAIProvider,
    ProviderError,
    _usage,
    post_json,
)

_MISSING = object()


def openai_raw(text='visible response', finish_reason=_MISSING):
    choice = {'message': {'role': 'assistant', 'content': text}}
    if finish_reason is not _MISSING:
        choice['finish_reason'] = finish_reason
    return {
        'model': 'gpt-response-model',
        'choices': [choice],
        'usage': {'prompt_tokens': 11, 'completion_tokens': 7, 'total_tokens': 18},
    }


def gemini_raw(text='visible response', finish_reason=_MISSING):
    parts = text if isinstance(text, list) else [{'text': text}]
    candidate = {'content': {'role': 'model', 'parts': parts}}
    if finish_reason is not _MISSING:
        candidate['finishReason'] = finish_reason
    return {
        'modelVersion': 'gemini-response-model',
        'candidates': [candidate],
        'usageMetadata': {
            'promptTokenCount': 13, 'candidatesTokenCount': 5, 'totalTokenCount': 18,
        },
    }


def make_provider(cls, **kwargs):
    return cls(
        model='test-model', api_key='test-provider-key-123456',
        base_url='https://provider.test/v1', retries=0, **kwargs,
    )


class ProviderParseSecurityTests(unittest.TestCase):
    def test_openai_and_mistral_reject_explicit_non_stop_finish_reasons(self):
        for cls in (OpenAIProvider, MistralProvider):
            for reason in ('length', 'content_filter', 'tool_calls', 'function_call', 'STOP', '', True, 7):
                with self.subTest(provider=cls.NAME, reason=reason):
                    raw = openai_raw('partial but visible', reason)
                    raw[TRANSPORT_METADATA_KEY] = {'request_id': 'req-finish'}
                    with self.assertRaises(ProviderError) as caught:
                        make_provider(cls).parse(raw)
                    error = caught.exception
                    self.assertEqual(error.request_id, 'req-finish')
                    self.assertEqual(error.response_model, 'gpt-response-model')
                    self.assertEqual(
                        error.response_metadata['finish_reason'],
                        reason if isinstance(reason, str) and reason else '<invalid>',
                    )
                    self.assertNotIn(TRANSPORT_METADATA_KEY, raw)

    def test_openai_and_mistral_allow_missing_or_null_finish_reason(self):
        for cls in (OpenAIProvider, MistralProvider):
            for reason in (_MISSING, None):
                with self.subTest(provider=cls.NAME, reason=reason):
                    result = make_provider(cls).parse(openai_raw('complete', reason))
                    self.assertEqual(result.text, 'complete')
                    self.assertIsNone(result.finish_reason)

    def test_openai_and_mistral_reject_refusal_and_content_filter_with_visible_text(self):
        cases = (
            ('message', {'refusal': 'private refusal text'}, 'refusal'),
            ('message', {'content_filter': {'blocked': True}}, 'content_filter'),
            ('choice', {'content_filter': {'blocked': True}}, 'content_filter'),
        )
        for cls in (OpenAIProvider, MistralProvider):
            for location, outcome, metadata_key in cases:
                with self.subTest(provider=cls.NAME, location=location, outcome=outcome):
                    raw = openai_raw('visible but filtered', 'stop')
                    target = raw['choices'][0] if location == 'choice' else raw['choices'][0]['message']
                    target.update(outcome)
                    raw[TRANSPORT_METADATA_KEY] = {'request_id': 'req-refusal'}
                    with self.assertRaises(ProviderError) as caught:
                        make_provider(cls).parse(raw)
                    error = caught.exception
                    self.assertTrue(error.response_metadata[metadata_key])
                    self.assertEqual(error.request_id, 'req-refusal')
                    self.assertNotIn('private refusal text', json.dumps(error.response_metadata))

    def test_gemini_rejects_prompt_block_reason_with_visible_candidate(self):
        raw = gemini_raw('visible but blocked', 'STOP')
        raw['promptFeedback'] = {'blockReason': 'SAFETY'}
        raw[TRANSPORT_METADATA_KEY] = {'request_id': 'req-blocked'}
        with self.assertRaises(ProviderError) as caught:
            make_provider(GeminiProvider).parse(raw)
        error = caught.exception
        self.assertEqual(error.response_metadata['prompt_block_reason'], 'SAFETY')
        self.assertEqual(error.request_id, 'req-blocked')
        self.assertEqual(error.response_model, 'gemini-response-model')

    def test_gemini_rejects_explicit_non_stop_finish_reason(self):
        for reason in ('MAX_TOKENS', 'SAFETY', 'RECITATION', 'OTHER', 'stop', '', None, True):
            with self.subTest(reason=reason):
                raw = gemini_raw('partial but visible', reason)
                with self.assertRaises(ProviderError) as caught:
                    make_provider(GeminiProvider).parse(raw)
                self.assertEqual(
                    caught.exception.response_metadata['finish_reason'],
                    reason if isinstance(reason, str) and reason else '<invalid>',
                )

    def test_gemini_allows_missing_or_stop_finish_reason(self):
        for reason in (_MISSING, 'STOP'):
            with self.subTest(reason=reason):
                result = make_provider(GeminiProvider).parse(gemini_raw('complete', reason))
                self.assertEqual(result.text, 'complete')
                self.assertEqual(result.finish_reason, None if reason is _MISSING else 'STOP')

    def test_gemini_rejects_blocked_and_high_safety_outcomes(self):
        ratings = (
            {'category': 'HARM_CATEGORY_HARASSMENT', 'blocked': True},
            {'category': 'HARM_CATEGORY_HATE_SPEECH', 'probability': 'HIGH'},
            {'category': 'HARM_CATEGORY_SEXUALLY_EXPLICIT', 'severity': 'HIGH'},
            {'category': 'HARM_CATEGORY_DANGEROUS_CONTENT', 'probability': ' high '},
        )
        for rating in ratings:
            with self.subTest(rating=rating):
                raw = gemini_raw('visible but unsafe', 'STOP')
                raw['candidates'][0]['safetyRatings'] = [rating]
                with self.assertRaises(ProviderError) as caught:
                    make_provider(GeminiProvider).parse(raw)
                metadata = caught.exception.response_metadata
                self.assertEqual(metadata['safety_outcome'], 'blocked_or_high')
                self.assertEqual(metadata['safety_ratings'][0]['category'], rating['category'])

    def test_gemini_allows_lower_safety_ratings_and_retains_safe_audit_data(self):
        raw = gemini_raw('safe response', 'STOP')
        raw['candidates'][0]['safetyRatings'] = [{
            'category': 'HARM_CATEGORY_HARASSMENT',
            'probability': 'LOW',
            'severity': 'MEDIUM',
            'blocked': False,
        }]
        result = make_provider(GeminiProvider).parse(raw)
        self.assertEqual(result.response_metadata['safety_ratings'], [{
            'category': 'HARM_CATEGORY_HARASSMENT',
            'probability': 'LOW',
            'severity': 'MEDIUM',
            'blocked': False,
        }])

    def test_visible_fragment_whitespace_is_preserved_and_reasoning_keeps_newlines(self):
        expected_reasoning = 'first \n second'
        for cls in (OpenAIProvider, MistralProvider):
            with self.subTest(provider=cls.NAME):
                raw = openai_raw([
                    {'type': 'thinking', 'thinking': [
                        {'type': 'text', 'text': ' first '},
                        {'type': 'text', 'text': ' second '},
                    ]},
                    {'type': 'text', 'text': '  Hello\t'},
                    {'type': 'text', 'text': '\nworld  '},
                ], 'stop')
                raw['choices'][0]['message']['reasoning_content'] = '  final thought  '
                result = make_provider(cls).parse(raw)
                self.assertEqual(result.text, 'Hello\t\nworld')
                self.assertEqual(result.reasoning_text, expected_reasoning)

        raw = gemini_raw([
            {'thought': True, 'text': ' first '},
            {'thought': True, 'text': ' second '},
            {'text': '  Hello\t'},
            {'text': '\nworld  '},
        ], 'STOP')
        result = make_provider(GeminiProvider).parse(raw)
        self.assertEqual(result.text, 'Hello\t\nworld')
        self.assertEqual(result.reasoning_text, expected_reasoning)

    def test_usage_rejects_non_integer_boolean_and_negative_counts(self):
        invalid = (
            (1.0, 2), (1, 2.0), ('1', 2), (1, '2'),
            (True, 2), (1, False), (-1, 2), (1, -2),
            (1, 2, 3.0), (1, 2, '3'), (1, 2, True), (1, 2, -1),
            (None, 2), (1, None),
        )
        for args in invalid:
            with self.subTest(args=args), self.assertRaisesRegex(ValueError, 'non-negative integer'):
                _usage(*args)
        self.assertEqual(_usage(0, 0), {
            'prompt_tokens': 0, 'completion_tokens': 0, 'total_tokens': 0,
        })
        self.assertEqual(_usage(1, 2)['total_tokens'], 3)
        self.assertEqual(_usage(1, 2, 4)['total_tokens'], 4)

    def test_provider_parses_reject_invalid_usage_without_coercion(self):
        for cls, raw_factory, fields in (
            (OpenAIProvider, openai_raw, ('prompt_tokens', 'completion_tokens', 'total_tokens')),
            (MistralProvider, openai_raw, ('prompt_tokens', 'completion_tokens', 'total_tokens')),
            (GeminiProvider, gemini_raw, ('promptTokenCount', 'candidatesTokenCount', 'totalTokenCount')),
        ):
            for field in fields:
                for value in (1.0, '1', True, -1):
                    with self.subTest(provider=cls.NAME, field=field, value=value):
                        raw = raw_factory()
                        usage = raw['usage'] if cls is not GeminiProvider else raw['usageMetadata']
                        usage[field] = value
                        with self.assertRaisesRegex(ProviderError, 'non-negative integer'):
                            make_provider(cls).parse(raw)

    def test_successful_openai_parse_exposes_bounded_audit_metadata(self):
        raw = openai_raw('complete', 'stop')
        raw[TRANSPORT_METADATA_KEY] = {
            'request_id': 'req-success',
            'headers': {'authorization': 'never-retain-this'},
        }
        result = make_provider(OpenAIProvider).parse(raw)
        self.assertEqual(result.finish_reason, 'stop')
        self.assertEqual(result.response_model, 'gpt-response-model')
        self.assertEqual(result.request_id, 'req-success')
        self.assertEqual(result.response_metadata['finish_reason'], 'stop')
        self.assertEqual(result.response_metadata['request_id'], 'req-success')
        self.assertLessEqual(len(result.response_metadata), 32)
        self.assertNotIn('never-retain-this', json.dumps(result.response_metadata))
        self.assertNotIn(TRANSPORT_METADATA_KEY, raw)

    def test_gemini_audit_metadata_is_bounded(self):
        raw = gemini_raw('complete', 'STOP')
        raw['candidates'][0]['safetyRatings'] = [
            {'category': 'HARM_CATEGORY_' + str(index), 'probability': 'LOW', 'severity': 'MEDIUM'}
            for index in range(100)
        ]
        raw[TRANSPORT_METADATA_KEY] = {'request_id': 'req-gemini'}
        result = make_provider(GeminiProvider).parse(raw)
        self.assertEqual(result.request_id, 'req-gemini')
        self.assertEqual(result.response_model, 'gemini-response-model')
        self.assertEqual(len(result.response_metadata['safety_ratings']), 16)
        self.assertLessEqual(len(result.response_metadata), 32)
        self.assertTrue(all(
            len(value) <= 256
            for rating in result.response_metadata['safety_ratings']
            for value in rating.values()
        ))

    def test_execute_preserves_provider_error_audit_metadata(self):
        key = 'test-provider-key-123456'

        def transport(url, headers, payload, timeout):
            raise ProviderError(
                'http', 'failed with ' + key, retryable=False,
                response_metadata={'finish_reason': 'length', 'request_id': 'req-error'},
                finish_reason='length', request_id='req-error',
            )

        provider = make_provider(OpenAIProvider, transport=transport)
        prepared = provider.prepare([{'role': 'user', 'content': 'hello'}], 0.7, 10)
        with self.assertRaises(ProviderError) as caught:
            provider.execute(prepared)
        self.assertEqual(caught.exception.request_id, 'req-error')
        self.assertEqual(caught.exception.response_metadata['finish_reason'], 'length')
        self.assertNotIn(key, str(caught.exception))


class _ProviderHandler(BaseHTTPRequestHandler):
    def do_POST(self):
        length = int(self.headers.get('Content-Length', '0'))
        self.rfile.read(length)
        with self.server.state_lock:
            self.server.hits.append(self.path)

        if self.path == '/redirect':
            self.send_response(302)
            self.send_header('Location', '/target')
            self.send_header('Content-Length', '0')
            self.end_headers()
            return
        if self.path == '/large':
            body = b'x' * 65
        elif self.path == '/spoof':
            body = json.dumps({TRANSPORT_METADATA_KEY: {'request_id': 'body-spoof'}}).encode()
        else:
            body = json.dumps(openai_raw('loopback response', 'stop')).encode()

        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body)))
        if self.path != '/spoof':
            self.send_header('X-Request-Id', 'req-loopback')
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def log_message(self, format, *args):
        pass


class ProviderTransportSecurityTests(unittest.TestCase):
    def setUp(self):
        self.server = ThreadingHTTPServer(('127.0.0.1', 0), _ProviderHandler)
        self.server.hits = []
        self.server.state_lock = threading.Lock()
        self.thread = threading.Thread(
            target=self.server.serve_forever, kwargs={'poll_interval': 0.05}, daemon=True,
        )
        self.thread.start()

        def stop_server():
            self.server.shutdown()
            self.server.server_close()
            self.thread.join(timeout=5)

        self.addCleanup(stop_server)
        self.base_url = f'http://127.0.0.1:{self.server.server_port}'

    def test_loopback_http_is_allowed_and_request_id_reaches_chat_result(self):
        raw = post_json(
            self.base_url + '/ok', {'Authorization': 'Bearer test-key'}, {'request': True}, 5,
        )
        self.assertEqual(raw[TRANSPORT_METADATA_KEY]['request_id'], 'req-loopback')
        result = make_provider(OpenAIProvider).parse(raw)
        self.assertEqual(result.text, 'loopback response')
        self.assertEqual(result.request_id, 'req-loopback')
        self.assertNotIn(TRANSPORT_METADATA_KEY, raw)

    def test_redirect_is_not_followed(self):
        with self.assertRaises(ProviderError) as caught:
            post_json(
                self.base_url + '/redirect', {'Authorization': 'Bearer test-key'}, {}, 5,
            )
        self.assertEqual(caught.exception.status, 302)
        self.assertNotIn('/target', self.server.hits)

    def test_plaintext_non_loopback_url_is_rejected_before_network(self):
        with patch('sft_studio.providers.build_opener') as opener:
            with self.assertRaisesRegex(ValueError, 'HTTPS'):
                post_json('http://example.test/v1', {}, {}, 5)
            opener.assert_not_called()

    def test_userinfo_query_and_fragment_urls_are_rejected_before_network(self):
        urls = (
            'https://user:pass@example.test/v1',
            'https://example.test/v1?token=secret',
            'https://example.test/v1#fragment',
            'https://example.test/v1?',
            'https://example.test/v1#',
        )
        with patch('sft_studio.providers.build_opener') as opener:
            for url in urls:
                with self.subTest(url=url), self.assertRaises(ValueError):
                    post_json(url, {}, {}, 5)
            opener.assert_not_called()

    def test_oversized_response_is_rejected(self):
        with patch('sft_studio.providers.MAX_RESPONSE_BYTES', 64):
            with self.assertRaisesRegex(ProviderError, 'size limit') as caught:
                post_json(self.base_url + '/large', {}, {}, 5)
        self.assertTrue(caught.exception.sent)
        self.assertEqual(caught.exception.request_id, 'req-loopback')

    def test_transport_overwrites_provider_body_metadata(self):
        raw = post_json(self.base_url + '/spoof', {}, {}, 5)
        self.assertIsNone(raw[TRANSPORT_METADATA_KEY]['request_id'])


if __name__ == '__main__':
    unittest.main()
