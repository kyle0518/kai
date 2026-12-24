"""Small stdlib HTTP adapters for OpenAI, Mistral and Gemini chat completions."""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import random
import time
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen

from .config import DEFAULT_BASE_URLS, RoleConfig
from .secrets import redact


class ProviderError(RuntimeError):
    def __init__(self, provider, message, *, status=None, retryable=False, retry_after=None, sent=None):
        self.provider = provider
        self.message = str(message)
        self.status = status
        self.retryable = retryable
        self.retry_after = retry_after
        # True: request reached a server; False: proven unsent; None: ambiguous.
        self.sent = sent
        super().__init__(f'{provider}: {self.message}')


@dataclass
class PreparedRequest:
    provider: str
    model: str
    url: str
    payload: dict
    cache_key: str
    headers: dict = field(repr=False)


@dataclass
class ChatResult:
    text: str
    usage: dict
    raw: dict
    cached: bool = False
    cache_key: str = ''


def _retry_after(value):
    try:
        return max(0.0, float(value)) if value is not None else None
    except (TypeError, ValueError):
        return None


def post_json(url, headers, payload, timeout):
    """One HTTP request; authentication headers are never included in logs or cache keys."""
    request = Request(
        url, data=json.dumps(payload, ensure_ascii=False).encode(),
        headers={'Content-Type': 'application/json', **headers}, method='POST',
    )
    try:
        with urlopen(request, timeout=timeout) as response:
            raw = response.read()
    except HTTPError as error:
        body = error.read(65536).decode('utf-8', errors='replace')
        try:
            parsed = json.loads(body)
            message = parsed.get('error', {}).get('message') or parsed.get('message') or body[:500]
        except (json.JSONDecodeError, AttributeError):
            message = body[:500]
        status = error.code
        raise ProviderError(
            'http', message or f'HTTP {status}', status=status,
            retryable=status == 429 or status >= 500,
            retry_after=_retry_after(error.headers.get('Retry-After')),
            sent=True,
        ) from error
    except (URLError, TimeoutError, OSError) as error:
        raise ProviderError('http', f'Network error: {error}', retryable=True) from error
    try:
        result = json.loads(raw)
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        raise ProviderError('http', 'Provider returned invalid JSON', retryable=True, sent=True) from error
    if not isinstance(result, dict):
        raise ProviderError('http', 'Provider returned a non-object JSON response', sent=True)
    return result


def _usage(prompt, completion, total=None):
    prompt, completion = int(prompt or 0), int(completion or 0)
    return {
        'prompt_tokens': prompt,
        'completion_tokens': completion,
        'total_tokens': int(total if total is not None else prompt + completion),
    }


def _text_content(content):
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        return ''.join(part.get('text', '') for part in content if isinstance(part, dict)).strip()
    return ''


class Provider:
    NAME = ''
    ENV_KEY = ''
    DEFAULT_BASE_URL = ''

    def __init__(self, *, model, api_key, base_url=None, timeout=60, retries=2,
                 transport=None, sleep=None):
        self.model = model
        self.api_key = api_key or ''
        self.base_url = (base_url or self.DEFAULT_BASE_URL).rstrip('/')
        self.timeout = timeout
        self.retries = retries
        self.transport = transport or post_json
        self.sleep = sleep or time.sleep

    def _prepare(self, messages, temperature, max_tokens):
        raise NotImplementedError

    def prepare(self, messages, temperature, max_tokens):
        url, payload, headers = self._prepare(messages, temperature, max_tokens)
        material = json.dumps(
            {'provider': self.NAME, 'model': self.model, 'url': url, 'payload': payload},
            ensure_ascii=False, sort_keys=True, separators=(',', ':'),
        ).encode()
        key = hashlib.sha256(material).hexdigest()
        return PreparedRequest(self.NAME, self.model, url, payload, key, headers)

    def execute(self, prepared, *, attempt_handler=None):
        if not self.api_key:
            raise ProviderError(self.NAME, f'missing {self.ENV_KEY} in the external secrets file', sent=False)
        for attempt in range(self.retries + 1):
            if attempt_handler is not None:
                attempt_handler('start', attempt)
            try:
                raw = self.transport(prepared.url, prepared.headers, prepared.payload, self.timeout)
            except ProviderError as error:
                safe = ProviderError(
                    self.NAME, redact(error.message, {self.ENV_KEY: self.api_key}),
                    status=error.status, retryable=error.retryable,
                    retry_after=error.retry_after, sent=error.sent,
                )
                if attempt_handler is not None:
                    attempt_handler('error', attempt, safe)
                if attempt >= self.retries or not error.retryable:
                    raise safe from error
                delay = min(60.0, 0.5 * (2 ** attempt))
                if error.retry_after is not None:
                    delay = max(delay, min(60.0, error.retry_after))
                self.sleep(delay + random.random() * 0.25)
            except OSError as error:
                safe = ProviderError(self.NAME, redact(error, {self.ENV_KEY: self.api_key}),
                                     retryable=True, sent=None)
                if attempt_handler is not None:
                    attempt_handler('error', attempt, safe)
                if attempt >= self.retries:
                    raise safe from error
                self.sleep(min(60.0, 0.5 * (2 ** attempt)))
            else:
                if attempt_handler is not None:
                    attempt_handler('success', attempt, raw)
                return raw
        raise AssertionError('unreachable')

    def parse(self, raw):
        raise NotImplementedError


class OpenAIProvider(Provider):
    NAME = 'openai'
    ENV_KEY = 'OPENAI_API_KEY'
    DEFAULT_BASE_URL = DEFAULT_BASE_URLS['openai']

    def _prepare(self, messages, temperature, max_tokens):
        payload = {
            'model': self.model, 'messages': messages,
            'temperature': temperature, 'max_tokens': max_tokens,
        }
        return (f'{self.base_url}/chat/completions', payload,
                {'Authorization': f'Bearer {self.api_key}'})

    def parse(self, raw):
        try:
            choice = raw['choices'][0]
            text = _text_content(choice['message']['content'])
            usage = raw.get('usage', {})
            normalized = _usage(usage.get('prompt_tokens'), usage.get('completion_tokens'),
                                usage.get('total_tokens'))
        except (KeyError, IndexError, TypeError) as error:
            raise ProviderError(self.NAME, 'Response has no choices[0].message.content') from error
        if not text:
            raise ProviderError(self.NAME, 'Provider returned an empty message')
        return ChatResult(text, normalized, raw)


class MistralProvider(OpenAIProvider):
    NAME = 'mistral'
    ENV_KEY = 'MISTRAL_API_KEY'
    DEFAULT_BASE_URL = DEFAULT_BASE_URLS['mistral']


class GeminiProvider(Provider):
    NAME = 'gemini'
    ENV_KEY = 'GEMINI_API_KEY'
    DEFAULT_BASE_URL = DEFAULT_BASE_URLS['gemini']

    def _prepare(self, messages, temperature, max_tokens):
        system = [m['content'] for m in messages if m.get('role') == 'system']
        contents = []
        for message in messages:
            role = message.get('role')
            if role == 'system':
                continue
            if role not in ('user', 'assistant') or not isinstance(message.get('content'), str):
                raise ProviderError(self.NAME, 'Gemini messages must contain user/assistant text')
            contents.append({
                'role': 'model' if role == 'assistant' else 'user',
                'parts': [{'text': message['content']}],
            })
        if not contents or contents[0]['role'] != 'user':
            raise ProviderError(self.NAME, 'Gemini conversation must start with a user message')
        payload = {
            'contents': contents,
            'generationConfig': {'temperature': temperature, 'maxOutputTokens': max_tokens},
        }
        if system:
            payload['systemInstruction'] = {'parts': [{'text': '\n\n'.join(system)}]}
        url = f'{self.base_url}/models/{quote(self.model, safe="")}:generateContent'
        return url, payload, {'x-goog-api-key': self.api_key}

    def parse(self, raw):
        try:
            candidate = raw['candidates'][0]
            text = _text_content(candidate['content']['parts'])
            usage = raw.get('usageMetadata', {})
            normalized = _usage(usage.get('promptTokenCount'), usage.get('candidatesTokenCount'),
                                usage.get('totalTokenCount'))
        except (KeyError, IndexError, TypeError) as error:
            raise ProviderError(self.NAME, 'Response has no candidates[0].content.parts') from error
        if not text:
            raise ProviderError(self.NAME, 'Provider returned an empty candidate')
        return ChatResult(text, normalized, raw)


PROVIDER_CLASSES = {
    'openai': OpenAIProvider,
    'mistral': MistralProvider,
    'gemini': GeminiProvider,
}


def required_credentials(config):
    result = []
    for label, role in (('generator', config.generator), ('user_simulator', config.user_simulator)):
        cls = PROVIDER_CLASSES[role.provider]
        result.append((label, role.provider, cls.ENV_KEY))
    return result


def create_provider(role: RoleConfig, config, secrets, *, transport=None, sleep=None):
    cls = PROVIDER_CLASSES[role.provider]
    api_key = secrets.get(cls.ENV_KEY, '')
    if not api_key:
        raise ValueError(f'Missing {cls.ENV_KEY}; add it to the external secrets file or environment')
    return cls(
        model=role.model, api_key=api_key, base_url=config.base_url(role.provider),
        timeout=config.timeout_seconds, retries=config.retries,
        transport=transport, sleep=sleep,
    )
