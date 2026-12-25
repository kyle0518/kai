"""Small stdlib HTTP adapters for OpenAI, Mistral and Gemini chat completions."""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import random
import re
import time
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import HTTPRedirectHandler, Request, build_opener

from .config import DEFAULT_BASE_URLS, RoleConfig, validate_base_url
from .secrets import redact

MISTRAL_FIXED_SAMPLING_MODELS = {
    'mistral-5-flash', 'mistral-5-0-flash',
    'mistral-5-nano', 'mistral-5-0-nano',
}
MAX_RESPONSE_BYTES = 20_000_000
TRANSPORT_METADATA_KEY = '_sft_studio_transport_metadata'
_MAX_METADATA_ITEMS = 32
_MAX_METADATA_LIST_ITEMS = 16
_MAX_METADATA_STRING = 256
_MAX_SAFETY_RATINGS = 16
_REQUEST_ID_HEADERS = (
    'x-request-id', 'x-goog-request-id', 'request-id',
    'x-amzn-requestid', 'x-amz-request-id',
)


def _bounded_text(value, limit=_MAX_METADATA_STRING):
    if not isinstance(value, str):
        return None
    value = value.strip()
    if not value or len(value) > limit or any(ord(char) < 32 or ord(char) == 127 for char in value):
        return None
    return value


def _bounded_request_id(value):
    value = _bounded_text(value, 512)
    if value is None or any(char.isspace() for char in value):
        return None
    return value


def _safe_enum(value, limit=128):
    value = _bounded_text(value, limit)
    if value is None or re.fullmatch(r'[A-Za-z0-9_.:/-]+', value) is None:
        return None
    return value


def _bounded_metadata_value(value, depth=0):
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value if -(2 ** 63) <= value < 2 ** 63 else None
    if isinstance(value, str):
        return _bounded_text(value)
    if depth >= 3:
        return None
    if isinstance(value, list):
        return [_bounded_metadata_value(item, depth + 1) for item in value[:_MAX_METADATA_LIST_ITEMS]]
    if isinstance(value, dict):
        result = {}
        for key, item in value.items():
            if len(result) >= _MAX_METADATA_LIST_ITEMS:
                break
            safe_key = _safe_enum(key, 64)
            if safe_key is not None:
                result[safe_key] = _bounded_metadata_value(item, depth + 1)
        return result
    return None


def _bounded_response_metadata(metadata):
    if not isinstance(metadata, dict):
        return {}
    result = {}
    for key, value in metadata.items():
        if len(result) >= _MAX_METADATA_ITEMS:
            break
        safe_key = _safe_enum(key, 64)
        if safe_key is not None:
            bounded = _bounded_metadata_value(value)
            if bounded is not None:
                result[safe_key] = bounded
    return result


def _request_id_from_headers(headers):
    if headers is None or not hasattr(headers, 'items'):
        return None
    values = {}
    for key, value in headers.items():
        if isinstance(key, str):
            values.setdefault(key.casefold(), value)
    for name in _REQUEST_ID_HEADERS:
        request_id = _bounded_request_id(values.get(name))
        if request_id is not None:
            return request_id
    return None


def _consume_transport_metadata(raw):
    if not isinstance(raw, dict):
        return {}
    transport = raw.pop(TRANSPORT_METADATA_KEY, None)
    if not isinstance(transport, dict):
        return {}
    request_id = _bounded_request_id(transport.get('request_id'))
    if request_id is None:
        request_id = _request_id_from_headers(transport.get('headers'))
    return {'request_id': request_id} if request_id is not None else {}


def _audit_metadata(*, finish_reason=None, response_model=None, request_id=None, **extra):
    metadata = {}
    if finish_reason is not None:
        metadata['finish_reason'] = _safe_enum(finish_reason) or '<invalid>'
    if response_model is not None:
        model = _safe_enum(response_model, _MAX_METADATA_STRING)
        if model is not None:
            metadata['response_model'] = model
    if request_id is not None:
        metadata['request_id'] = request_id
    metadata.update(extra)
    return _bounded_response_metadata(metadata)


def _validate_request_url(url):
    validate_base_url(url, 'provider URL')
    # validate_base_url rejects non-empty query/fragment components. Also reject
    # empty delimiters so credentials can never be hidden in an ambiguous URL.
    if '?' in url or '#' in url:
        raise ValueError('provider URL must not contain a query or fragment')
    return url


def _token_count(value, name):
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f'{name} must be a non-negative integer')
    return value


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, request, fp, code, message, headers, new_url):
        return None


class ProviderError(RuntimeError):
    def __init__(self, provider, message, *, status=None, retryable=False, retry_after=None, sent=None,
                 response_metadata=None, finish_reason=None, response_model=None, request_id=None):
        self.provider = provider
        self.message = str(message)
        self.status = status
        self.retryable = retryable
        self.retry_after = retry_after
        # True: request reached a server; False: proven unsent; None: ambiguous.
        self.sent = sent
        self.response_metadata = _bounded_response_metadata(response_metadata)
        self.finish_reason = _safe_enum(finish_reason)
        self.response_model = _safe_enum(response_model, _MAX_METADATA_STRING)
        self.request_id = _bounded_request_id(request_id)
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
    reasoning_text: str = ''
    reasoning_tokens: int | None = None
    cached: bool = False
    cache_key: str = ''
    finish_reason: str | None = None
    response_model: str | None = None
    request_id: str | None = None
    response_metadata: dict = field(default_factory=dict)


def _retry_after(value):
    try:
        return max(0.0, float(value)) if value is not None else None
    except (TypeError, ValueError):
        return None


def post_json(url, headers, payload, timeout):
    """One HTTP request; authentication headers are never included in logs or cache keys."""
    _validate_request_url(url)
    request = Request(
        url, data=json.dumps(payload, ensure_ascii=False).encode(),
        headers={'Content-Type': 'application/json', **headers}, method='POST',
    )
    request_id = None
    try:
        # Never follow redirects with a credentialed Request. A 3xx is surfaced as
        # an HTTP error instead of forwarding Authorization/x-goog-api-key.
        with build_opener(_NoRedirect()).open(request, timeout=timeout) as response:
            request_id = _request_id_from_headers(getattr(response, 'headers', None))
            raw = response.read(MAX_RESPONSE_BYTES + 1)
            if len(raw) > MAX_RESPONSE_BYTES:
                raise ProviderError(
                    'http', 'Provider response exceeds the size limit', sent=True,
                    request_id=request_id,
                    response_metadata={'request_id': request_id} if request_id else None,
                )
    except HTTPError as error:
        body = error.read(65536).decode('utf-8', errors='replace')
        try:
            parsed = json.loads(body)
            message = parsed.get('error', {}).get('message') or parsed.get('message') or body[:500]
        except (json.JSONDecodeError, AttributeError):
            message = body[:500]
        status = error.code
        error_headers = error.headers or {}
        request_id = _request_id_from_headers(error_headers)
        raise ProviderError(
            'http', message or f'HTTP {status}', status=status,
            retryable=status == 429 or status >= 500,
            retry_after=_retry_after(error_headers.get('Retry-After')),
            sent=True, request_id=request_id,
            response_metadata={'request_id': request_id} if request_id else None,
        ) from error
    except (URLError, TimeoutError, OSError) as error:
        raise ProviderError('http', f'Network error: {error}', retryable=True) from error
    try:
        result = json.loads(raw)
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        raise ProviderError(
            'http', 'Provider returned invalid JSON', retryable=True, sent=True,
            request_id=request_id,
            response_metadata={'request_id': request_id} if request_id else None,
        ) from error
    if not isinstance(result, dict):
        raise ProviderError(
            'http', 'Provider returned a non-object JSON response', sent=True,
            request_id=request_id,
            response_metadata={'request_id': request_id} if request_id else None,
        )
    # Always overwrite any provider-supplied value at the reserved key. Parsers
    # consume this transport-only metadata before the raw response is cached.
    result[TRANSPORT_METADATA_KEY] = {'request_id': request_id}
    return result


def _usage(prompt, completion, total=None):
    prompt = _token_count(prompt, 'prompt_tokens')
    completion = _token_count(completion, 'completion_tokens')
    total = prompt + completion if total is None else _token_count(total, 'total_tokens')
    return {
        'prompt_tokens': prompt,
        'completion_tokens': completion,
        'total_tokens': total,
    }


def _text_fragments(value, separator='\n'):
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return separator.join(filter(None, (_text_fragments(item, separator) for item in value)))
    if isinstance(value, dict):
        for key in ('text', 'thinking', 'reasoning', 'reasoning_content', 'content', 'summary'):
            text = _text_fragments(value.get(key), separator)
            if text:
                return text
    return ''


def _part_text(part, separator='\n'):
    return _text_fragments(part, separator)


def _split_content(content):
    """Return visible text and provider-exposed reasoning as separate strings."""
    if isinstance(content, str):
        return content.strip(), ''
    if not isinstance(content, list):
        return '', ''
    visible, reasoning = [], []
    for part in content:
        if not isinstance(part, dict):
            continue
        part_type = str(part.get('type', '')).casefold()
        is_reasoning = bool(part.get('thought')) or part_type in {
            'thinking', 'reasoning', 'reasoning_text', 'thought',
        }
        target = reasoning if is_reasoning else visible
        text = _part_text(part, separator='\n' if is_reasoning else '')
        if text:
            target.append(text)
    return ''.join(visible).strip(), '\n'.join(reasoning).strip()


def _message_reasoning(message):
    for key in ('reasoning_content', 'reasoning', 'reasoning_text', 'thinking', 'reasoning_details'):
        text = _text_fragments(message.get(key)).strip()
        if text:
            return text
    return ''


def _reasoning_tokens(usage, *, gemini=False):
    value = None
    for key in ('completion_tokens_details', 'output_tokens_details'):
        details = usage.get(key)
        if isinstance(details, dict) and details.get('reasoning_tokens') is not None:
            value = details['reasoning_tokens']
            break
    if value is None:
        value = usage.get('reasoning_tokens')
    if value is None and gemini:
        value = usage.get('thoughtsTokenCount')
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def _gemini_safety_ratings(raw, candidate, prompt_feedback):
    ratings = []
    for container in (candidate, prompt_feedback, raw):
        if not isinstance(container, dict):
            continue
        for key in ('safetyRatings', 'safetyRating'):
            value = container.get(key)
            if isinstance(value, dict):
                ratings.append(value)
            elif isinstance(value, list):
                ratings.extend(item for item in value if isinstance(item, dict))
    return ratings


def _unsafe_safety_rating(rating):
    if rating.get('blocked') is True:
        return True
    for key in ('probability', 'severity'):
        value = rating.get(key)
        if isinstance(value, str) and value.strip().casefold() == 'high':
            return True
    return False


def _safety_rating_metadata(rating):
    metadata = {}
    for key in ('category', 'probability', 'severity'):
        value = _safe_enum(rating.get(key))
        if value is not None:
            metadata[key] = value
    if rating.get('blocked') is not None:
        metadata['blocked'] = rating.get('blocked') is True
    return metadata


class Provider:
    NAME = ''
    ENV_KEY = ''
    DEFAULT_BASE_URL = ''

    def __init__(self, *, model, api_key, base_url=None, timeout=60, retries=2,
                 transport=None, sleep=None):
        self.model = model
        self.api_key = api_key or ''
        self.base_url = validate_base_url(
            (base_url or self.DEFAULT_BASE_URL).rstrip('/'), 'provider base_url').rstrip('/')
        self.timeout = timeout
        self.retries = retries
        self.transport = transport or post_json
        self.sleep = sleep or time.sleep

    def _prepare(self, messages, temperature, max_tokens, reasoning_effort=None):
        raise NotImplementedError

    def prepare(self, messages, temperature, max_tokens, reasoning_effort=None):
        url, payload, headers = self._prepare(messages, temperature, max_tokens, reasoning_effort)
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
                    response_metadata=error.response_metadata,
                    finish_reason=error.finish_reason,
                    response_model=error.response_model,
                    request_id=error.request_id,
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

    def _prepare(self, messages, temperature, max_tokens, reasoning_effort=None):
        payload = {
            'model': self.model, 'messages': messages,
            'max_completion_tokens': max_tokens,
        }
        if reasoning_effort is not None:
            payload['reasoning_effort'] = reasoning_effort
        if reasoning_effort in (None, 'none'):
            payload['temperature'] = temperature
        return (f'{self.base_url}/chat/completions', payload,
                {'Authorization': f'Bearer {self.api_key}'})

    def parse(self, raw):
        transport = _consume_transport_metadata(raw)
        try:
            choice = raw['choices'][0]
            message = choice['message']
        except (KeyError, IndexError, TypeError, AttributeError) as error:
            raise ProviderError(self.NAME, 'Response has no choices[0].message.content') from error
        if not isinstance(choice, dict) or not isinstance(message, dict):
            raise ProviderError(self.NAME, 'Response has no choices[0].message.content')

        finish_reason = choice.get('finish_reason')
        refusal = message.get('refusal')
        content_filter = message.get('content_filter')
        if content_filter is None:
            content_filter = choice.get('content_filter')
        response_model = _safe_enum(raw.get('model'), _MAX_METADATA_STRING)
        request_id = transport.get('request_id')
        metadata = _audit_metadata(
            finish_reason=finish_reason, response_model=response_model, request_id=request_id,
        )
        if refusal:
            metadata['refusal'] = True
        if content_filter:
            metadata['content_filter'] = True
        metadata = _bounded_response_metadata(metadata)
        audit = {
            'response_metadata': metadata,
            'finish_reason': finish_reason,
            'response_model': response_model,
            'request_id': request_id,
        }

        if finish_reason is not None and finish_reason != 'stop':
            raise ProviderError(self.NAME, 'Provider returned a non-success finish_reason', **audit)
        if refusal or content_filter:
            raise ProviderError(self.NAME, 'Provider returned a refusal or content-filter outcome', **audit)

        try:
            text, reasoning = _split_content(message.get('content'))
            reasoning = (reasoning or _message_reasoning(message) or _message_reasoning(choice)).strip()
            usage = raw.get('usage', {})
            if not isinstance(usage, dict):
                raise ValueError('usage must be an object')
            normalized = _usage(usage.get('prompt_tokens'), usage.get('completion_tokens'),
                                usage.get('total_tokens'))
        except (KeyError, IndexError, TypeError, AttributeError) as error:
            raise ProviderError(self.NAME, 'Response has no choices[0].message.content') from error
        except ValueError as error:
            raise ProviderError(self.NAME, f'Invalid provider token usage: {error}', **audit) from error
        if not text:
            raise ProviderError(self.NAME, 'Provider returned an empty message', **audit)
        return ChatResult(
            text, normalized, raw, reasoning, _reasoning_tokens(usage),
            finish_reason=_safe_enum(finish_reason),
            response_model=response_model,
            request_id=request_id,
            response_metadata=metadata,
        )


class MistralProvider(OpenAIProvider):
    NAME = 'mistral'
    ENV_KEY = 'MISTRAL_API_KEY'
    DEFAULT_BASE_URL = DEFAULT_BASE_URLS['mistral']

    def _prepare(self, messages, temperature, max_tokens, reasoning_effort=None):
        payload = {
            'model': self.model, 'messages': messages,
            'max_tokens': max_tokens,
        }
        if self.model not in MISTRAL_FIXED_SAMPLING_MODELS:
            payload['temperature'] = temperature
        if reasoning_effort is not None:
            payload['reasoning_effort'] = reasoning_effort
        return (f'{self.base_url}/chat/completions', payload,
                {'Authorization': f'Bearer {self.api_key}'})


class GeminiProvider(Provider):
    NAME = 'gemini'
    ENV_KEY = 'GEMINI_API_KEY'
    DEFAULT_BASE_URL = DEFAULT_BASE_URLS['gemini']

    def _prepare(self, messages, temperature, max_tokens, reasoning_effort=None):
        if reasoning_effort is not None:
            raise ValueError('reasoning_effort is currently supported only for openai and mistral')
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
        transport = _consume_transport_metadata(raw)
        try:
            candidate = raw['candidates'][0]
        except (KeyError, IndexError, TypeError, AttributeError) as error:
            raise ProviderError(self.NAME, 'Response has no candidates[0].content.parts') from error
        if not isinstance(candidate, dict):
            raise ProviderError(self.NAME, 'Response has no candidates[0].content.parts')

        prompt_feedback = raw.get('promptFeedback')
        if not isinstance(prompt_feedback, dict):
            prompt_feedback = {}
        block_reason = prompt_feedback.get('blockReason')
        finish_present = 'finishReason' in candidate
        finish_reason = candidate.get('finishReason')
        response_model = _safe_enum(raw.get('modelVersion'), _MAX_METADATA_STRING)
        request_id = transport.get('request_id')
        metadata = _audit_metadata(
            finish_reason=finish_reason, response_model=response_model, request_id=request_id,
        )
        if finish_present and finish_reason is None:
            metadata['finish_reason'] = '<invalid>'
        if block_reason is not None:
            metadata['prompt_block_reason'] = _safe_enum(block_reason) or '<invalid>'
        safety_ratings = _gemini_safety_ratings(raw, candidate, prompt_feedback)
        if safety_ratings:
            metadata['safety_ratings'] = [
                _safety_rating_metadata(rating) for rating in safety_ratings[:_MAX_SAFETY_RATINGS]
            ]
        unsafe_safety = any(_unsafe_safety_rating(rating) for rating in safety_ratings)
        if unsafe_safety:
            metadata['safety_outcome'] = 'blocked_or_high'
        metadata = _bounded_response_metadata(metadata)
        audit = {
            'response_metadata': metadata,
            'finish_reason': finish_reason,
            'response_model': response_model,
            'request_id': request_id,
        }

        if block_reason is not None:
            raise ProviderError(self.NAME, 'Provider prompt was blocked', **audit)
        if finish_present and finish_reason != 'STOP':
            raise ProviderError(self.NAME, 'Provider returned a non-success finishReason', **audit)
        if unsafe_safety:
            raise ProviderError(self.NAME, 'Provider returned a blocked or high-risk safety rating', **audit)

        try:
            text, reasoning = _split_content(candidate['content']['parts'])
            usage = raw.get('usageMetadata', {})
            if not isinstance(usage, dict):
                raise ValueError('usageMetadata must be an object')
            normalized = _usage(usage.get('promptTokenCount'), usage.get('candidatesTokenCount'),
                                usage.get('totalTokenCount'))
        except (KeyError, IndexError, TypeError, AttributeError) as error:
            raise ProviderError(self.NAME, 'Response has no candidates[0].content.parts') from error
        except ValueError as error:
            raise ProviderError(self.NAME, f'Invalid provider token usage: {error}', **audit) from error
        if not text:
            raise ProviderError(self.NAME, 'Provider returned an empty candidate', **audit)
        return ChatResult(
            text, normalized, raw, reasoning, _reasoning_tokens(usage, gemini=True),
            finish_reason=_safe_enum(finish_reason),
            response_model=response_model,
            request_id=request_id,
            response_metadata=metadata,
        )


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
