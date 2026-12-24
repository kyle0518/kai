"""External workspace templates and strict, credential-free configuration loading."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re

from . import PIPELINE_VERSION
from .secrets import ROOT, create_env_file, default_env_file, external_path

PROVIDER_IDS = ('openai', 'mistral', 'gemini')
DEFAULT_BASE_URLS = {
    'openai': 'https://api.openai.com/v1',
    'mistral': 'https://api.mistral.ai/v1',
    'gemini': 'https://generativelanguage.googleapis.com/v1beta',
}
DEFAULT_CONFIG = {
    'version': 1,
    'generator': {
        'provider': 'openai', 'model': 'gpt-4.1-mini',
        'temperature': 0.7, 'max_tokens': 700,
    },
    'user_simulator': {
        'provider': 'mistral', 'model': 'mistral-small-latest',
        'temperature': 0.9, 'max_tokens': 250,
    },
    'providers': {name: {'base_url': url} for name, url in DEFAULT_BASE_URLS.items()},
    'generation': {
        'min_turns': 4, 'max_turns': 8,
        'concurrency': 2, 'timeout_seconds': 60, 'retries': 2,
    },
    'budget': {
        'max_tokens_per_run': None,
        'estimate_safety_factor': 2.0,
    },
    'policy': {
        'extra_rules': [
            '使用繁體中文，語氣自然且不過度諂媚。',
            '每一輪都要推進情節，避免重複提問或重複台詞。',
        ],
    },
}
DEFAULT_CHARACTER = {
    'id': 'kai',
    'core_prompt': '你是 KAI，一位重視真誠互動的繁體中文對話夥伴。你會先理解使用者，再以自然、具體的回應推進對話。',
    'style': '溫暖、清楚、不過度諂媚；需要資訊時提出具體問題。',
}
DEFAULT_SCENARIOS = [
    {
        'id': 'sky-library-01', 'family_id': 'sky-library',
        'character_card': {
            'name': '星野', 'persona': '浮空圖書館的年輕管理員，記得每位訪客借過的書，但不擅長表達關心。',
            'style': '語句簡短，偶爾用書籍比喻；不主動替使用者決定行動。',
        },
        'setting': '雨天傍晚，浮空圖書館即將休館，走廊的燈一盞盞亮起。',
        'user_goal': '使用者想找一本關於故鄉的書，並慢慢透露自己離家的原因。',
        'opening': '請問還來得及借書嗎？我想找一本寫著故鄉的故事。',
    },
    {
        'id': 'night-market-01', 'family_id': 'night-market',
        'character_card': {
            'name': '阿嵐', 'persona': '老街夜市的修錶師傅，話不多，對機械與人情都很細心。',
            'style': '務實、幽默，說話帶一點店鋪裡的背景細節。',
        },
        'setting': '夜市收攤前十分鐘，一只舊懷錶被拿到維修攤前。',
        'user_goal': '使用者希望修好懷錶，但不願立即說明它為何重要。',
        'opening': '這只錶還修得好了嗎？我趕在收攤前過來。',
    },
]
SENSITIVE_KEYS = {
    'api_key', 'apikey', 'secret', 'token', 'access_token', 'auth_token',
    'authorization', 'credential', 'credentials', 'password',
}
ID_RE = re.compile(r'^[A-Za-z0-9][A-Za-z0-9._-]{0,80}$')


@dataclass(frozen=True)
class RoleConfig:
    provider: str
    model: str
    temperature: float
    max_tokens: int


@dataclass(frozen=True)
class Config:
    generator: RoleConfig
    user_simulator: RoleConfig
    providers: dict
    min_turns: int
    max_turns: int
    concurrency: int
    timeout_seconds: float
    retries: int
    budget_tokens: int | None
    estimate_safety_factor: float
    extra_rules: tuple
    raw: dict

    def base_url(self, provider):
        settings = self.providers.get(provider, {})
        return settings.get('base_url') or DEFAULT_BASE_URLS[provider]


def default_workspace():
    home = Path(os.environ.get('XDG_DATA_HOME') or (Path.home() / '.local' / 'share'))
    return home / 'kai' / 'sft-studio'


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'))


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def _reject_credentials(value, path='config'):
    if isinstance(value, dict):
        for key, item in value.items():
            normalized = str(key).casefold().replace('-', '_')
            if normalized in SENSITIVE_KEYS or normalized.endswith('_api_key'):
                raise ValueError(f'{path}.{key} is not allowed; keep credentials in the external secrets file')
            _reject_credentials(item, f'{path}.{key}')
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _reject_credentials(item, f'{path}[{index}]')


def _text(value, label, *, allow_empty=False):
    if not isinstance(value, str) or (not allow_empty and not value.strip()):
        raise ValueError(f'{label} must be a non-empty string')
    if '\x00' in value:
        raise ValueError(f'{label} contains a null byte')
    return value.strip()


def _role(raw, label):
    if not isinstance(raw, dict):
        raise ValueError(f'{label} must be an object')
    provider = raw.get('provider')
    if provider not in PROVIDER_IDS:
        raise ValueError(f'{label}.provider must be one of {", ".join(PROVIDER_IDS)}')
    model = _text(raw.get('model'), f'{label}.model')
    temperature = raw.get('temperature', 0.7)
    if isinstance(temperature, bool) or not isinstance(temperature, (int, float)) or not 0 <= temperature <= 2:
        raise ValueError(f'{label}.temperature must be between 0 and 2')
    max_tokens = raw.get('max_tokens', 500)
    if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or not 1 <= max_tokens <= 32768:
        raise ValueError(f'{label}.max_tokens must be an integer between 1 and 32768')
    return RoleConfig(provider, model, float(temperature), max_tokens)


def _integer(raw, name, minimum, maximum):
    value = raw.get(name)
    if isinstance(value, bool) or not isinstance(value, int) or not minimum <= value <= maximum:
        raise ValueError(f'generation.{name} must be an integer between {minimum} and {maximum}')
    return value


def parse_config(raw):
    _reject_credentials(raw)
    if not isinstance(raw, dict) or raw.get('version') != 1:
        raise ValueError('config.version must be 1')
    generator = _role(raw.get('generator'), 'generator')
    user_simulator = _role(raw.get('user_simulator'), 'user_simulator')
    providers = raw.get('providers', {})
    if not isinstance(providers, dict):
        raise ValueError('providers must be an object')
    for name, settings in providers.items():
        if name not in PROVIDER_IDS or not isinstance(settings, dict):
            raise ValueError(f'Unsupported provider settings: {name}')
        _reject_credentials(settings, f'providers.{name}')
        url = settings.get('base_url')
        if url is not None and (not isinstance(url, str) or not url.startswith(('https://', 'http://'))):
            raise ValueError(f'providers.{name}.base_url must be an HTTP(S) URL')
    generation = raw.get('generation', {})
    if not isinstance(generation, dict):
        raise ValueError('generation must be an object')
    minimum = _integer(generation, 'min_turns', 1, 50)
    maximum = _integer(generation, 'max_turns', 1, 50)
    if maximum < minimum:
        raise ValueError('generation.max_turns must be at least generation.min_turns')
    concurrency = _integer(generation, 'concurrency', 1, 16)
    retries = _integer(generation, 'retries', 0, 5)
    timeout = generation.get('timeout_seconds', 60)
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not 1 <= timeout <= 600:
        raise ValueError('generation.timeout_seconds must be between 1 and 600')
    budget = raw.get('budget', {})
    if not isinstance(budget, dict) or set(budget) - {'max_tokens_per_run', 'estimate_safety_factor'}:
        raise ValueError('budget only accepts max_tokens_per_run and estimate_safety_factor')
    budget_tokens = budget.get('max_tokens_per_run')
    if budget_tokens is not None and (isinstance(budget_tokens, bool)
                                      or not isinstance(budget_tokens, int) or budget_tokens < 1):
        raise ValueError('budget.max_tokens_per_run must be a positive integer or null')
    safety_factor = budget.get('estimate_safety_factor', 2.0)
    if isinstance(safety_factor, bool) or not isinstance(safety_factor, (int, float)) \
            or not 1.0 <= safety_factor <= 5.0:
        raise ValueError('budget.estimate_safety_factor must be between 1.0 and 5.0')
    policy = raw.get('policy', {})
    if not isinstance(policy, dict) or set(policy) - {'extra_rules'}:
        raise ValueError('policy only accepts extra_rules; core safety rules cannot be disabled')
    rules = policy.get('extra_rules', [])
    if not isinstance(rules, list) or any(not isinstance(rule, str) or not rule.strip() for rule in rules):
        raise ValueError('policy.extra_rules must be an array of non-empty strings')
    return Config(generator, user_simulator, providers, minimum, maximum, concurrency,
                  float(timeout), retries, budget_tokens, float(safety_factor),
                  tuple(rule.strip() for rule in rules), raw)


def _scenario(raw, index):
    label = f'scenarios[{index}]'
    if not isinstance(raw, dict):
        raise ValueError(f'{label} must be an object')
    _reject_credentials(raw, label)
    scenario_id = _text(raw.get('id'), f'{label}.id')
    if not ID_RE.fullmatch(scenario_id):
        raise ValueError(f'{label}.id contains unsupported characters')
    result = dict(raw)
    result['id'] = scenario_id
    result['family_id'] = _text(raw.get('family_id'), f'{label}.family_id')
    for name in ('setting', 'user_goal', 'opening'):
        result[name] = _text(raw.get(name), f'{label}.{name}')
    card = raw.get('character_card')
    if isinstance(card, str):
        result['character_card'] = _text(card, f'{label}.character_card')
    elif isinstance(card, dict) and card:
        _reject_credentials(card, f'{label}.character_card')
        result['character_card'] = card
    else:
        raise ValueError(f'{label}.character_card must be a non-empty object or string')
    return result


def load_workspace(workspace):
    root = external_path(workspace, 'Workspace')
    try:
        raw_config = json.loads((root / 'config.json').read_text(encoding='utf-8'))
        character = json.loads((root / 'character.json').read_text(encoding='utf-8'))
        scenarios = [json.loads(line) for line in (root / 'scenarios.jsonl').read_text(encoding='utf-8').splitlines()
                     if line.strip()]
    except FileNotFoundError as error:
        raise ValueError(f'Missing workspace file: {error.filename}; run ./kai sft-data init first') from error
    except json.JSONDecodeError as error:
        raise ValueError(f'Invalid JSON in workspace: {error}') from error
    config = parse_config(raw_config)
    _reject_credentials(character, 'character')
    if not isinstance(character, dict):
        raise ValueError('character.json must contain an object')
    character['core_prompt'] = _text(character.get('core_prompt'), 'character.core_prompt')
    if 'style' in character:
        character['style'] = _text(character['style'], 'character.style')
    checked = [_scenario(row, index) for index, row in enumerate(scenarios)]
    if not checked:
        raise ValueError('scenarios.jsonl must contain at least one scenario')
    ids = [row['id'] for row in checked]
    if len(ids) != len(set(ids)):
        raise ValueError('Scenario IDs must be unique')
    return config, character, checked


def fingerprint(config, character):
    # Spending limits must not change prompt identity or force duplicate generation.
    raw = {key: value for key, value in config.raw.items() if key != 'budget'}
    return digest({'pipeline': PIPELINE_VERSION, 'config': raw, 'character': character})


def _write_new(path, content):
    with path.open('x', encoding='utf-8') as stream:
        stream.write(content)
    path.chmod(0o600)


def init_workspace(workspace=None, env_file=None, *, repo_root=ROOT):
    root = external_path(workspace or default_workspace(), 'Workspace', repo_root=repo_root)
    if root.exists() and (not root.is_dir() or any(root.iterdir())):
        raise ValueError(f'Workspace already exists and is not empty: {root}')
    created = not root.exists()
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    if created:
        root.chmod(0o700)
    _write_new(root / 'config.json', json.dumps(DEFAULT_CONFIG, ensure_ascii=False, indent=2) + '\n')
    _write_new(root / 'character.json', json.dumps(DEFAULT_CHARACTER, ensure_ascii=False, indent=2) + '\n')
    _write_new(root / 'scenarios.jsonl', ''.join(
        json.dumps(row, ensure_ascii=False) + '\n' for row in DEFAULT_SCENARIOS))
    secrets_path, secrets_created = create_env_file(
        env_file or default_env_file(), repo_root=repo_root)
    return {
        'workspace': root, 'env_file': secrets_path,
        'workspace_created': created, 'secrets_created': secrets_created,
    }
