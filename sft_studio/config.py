"""External workspace templates and strict, credential-free configuration loading."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import ipaddress
import json
import os
from pathlib import Path
import re
from urllib.parse import urlsplit

from . import PIPELINE_VERSION, PROMPT_VERSION
from .budget import OPENAI_QUOTA_LIMITS, openai_quota_group
from .guards import content_errors
from .injection import validate_scenario_security
from .secrets import ROOT, create_env_file, default_env_file, external_path

PROVIDER_IDS = ('openai', 'mistral', 'gemini')
REASONING_EFFORTS = ('none', 'minimal', 'low', 'medium', 'high', 'xhigh', 'max')
DEFAULT_BASE_URLS = {
    'openai': 'https://api.openai.com/v1',
    'mistral': 'https://api.mistral.ai/v1',
    'gemini': 'https://generativelanguage.googleapis.com/v1beta',
}
DEFAULT_CONFIG = {
    'version': 1,
    'generator': {
        'provider': 'mistral', 'model': 'mistral-large-4',
        'temperature': 0.7, 'max_tokens': 4000, 'reasoning_effort': 'high',
    },
    'user_simulator': {
        'provider': 'mistral', 'model': 'mistral-5-flash',
        'temperature': 0.9, 'max_tokens': 800, 'reasoning_effort': 'low',
    },
    'providers': {name: {'base_url': url} for name, url in DEFAULT_BASE_URLS.items()},
    'generation': {
        'min_turns': 4, 'max_turns': 8,
        'concurrency': 2, 'timeout_seconds': 120, 'retries': 2,
    },
    'budget': {
        'estimate_safety_factor': 2.0,
        'openai': {
            'astra_sol': 250000,
            'terra_luna': 2500000,
        },
    },
    'policy': {
        'generator': {
            'extra_rules': [
                '使用繁體中文，語氣自然且不過度諂媚。',
                'KAI 的回覆保持簡短，每次不超過三句話。',
                '不要使用表情符號或網路迷因。',
                '在自然對話的前提下適度推進情節，避免惡性循環。',
            ],
        },
        'user_simulator': {
            'extra_rules': [
                '使用繁體中文，只輸出使用者的下一句話。',
                '扮演自然、真實的使用者，不要刻意加碼或每次都製造衝突。',
                '避免重複提問；必要時可以簡短回應、情緒反應或暫時停頓。',
                '不要替 KAI 決定動作、感受或台詞。',
            ],
        },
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
WORKSPACE_README = """# KAI SFT Studio 工作區設定

`config.json` 必須是有效 JSON，不支援 `//` 或 `#` 註解。可替換的模型與設定如下。

## Provider 與密鑰

| Provider | 密鑰環境變數 | 預設 API |
| --- | --- | --- |
| `mistral` | `MISTRAL_API_KEY` | `https://api.mistral.ai/v1` |
| `openai` | `OPENAI_API_KEY` | `https://api.openai.com/v1` |
| `gemini` | `GEMINI_API_KEY` 或 `GOOGLE_API_KEY` | `https://generativelanguage.googleapis.com/v1beta` |

密鑰放在工作區外的 secrets 檔，不要寫進 `config.json`。

## 可用 teacher

| Teacher | Provider | API model ID | reasoning effort |
| --- | --- | --- | --- |
| Mistral 5 Flash | `mistral` | `mistral-5-flash` | `low` / `high` / `max` |
| DeepSeek V4.1 Flash 1214 | `mistral` | `deepseek-v4-1-flash-1214` | `low` / `high` / `max` |
| GLM 5.4 | `mistral` | `zai-glm-5-4` | `low` / `high` / `max` |
| Mistral Large 4 | `mistral` | `mistral-large-4` | `low` / `medium` / `high` |
| GPT-6.3 Astra | `openai` | `gpt-6.3-astra` | `low` / `medium` / `high` / `xhigh` |
| GPT-6.1 Terra | `openai` | `gpt-6.1-terra` | `none` / `low` / `medium` / `high` / `xhigh` / `max` |
| GPT-6 Luna | `openai` | `gpt-6-luna` | `none` / `low` / `medium` / `high` / `xhigh` / `max` |

Mistral 上的 DeepSeek V4.1 Flash 請使用 `1214`；`1017` 已棄用。前四個模型共用 `MISTRAL_API_KEY`；OpenAI 模型使用 `OPENAI_API_KEY`。

KAI 使用穩定的本機家族分組，不追隨官方 Data Sharing 名單即時變更；是否享有官方免費額度仍取決於 provider 帳號與當時政策。

## 目前預設

- `generator`：`mistral` / `mistral-large-4`，`reasoning_effort: high`，`temperature: 0.7`，`max_tokens: 4000`
- `user_simulator`：`mistral` / `mistral-5-flash`，`reasoning_effort: low`，`temperature: 0.9`，`max_tokens: 800`

`generator` 直接產生 KAI 回覆，優先選高品質 teacher；`user_simulator` 產生使用者下一句話，可用較輕量模型以控制成本與延遲。

## 角色 policy

`policy.generator.extra_rules` 只套用到 KAI；`policy.user_simulator.extra_rules` 只套用到使用者模擬器。核心安全規則仍由兩者共用，無法透過 policy 關閉。

```json
"policy": {
  "generator": {
    "extra_rules": [
      "使用繁體中文，語氣自然且不過度諂媚。",
      "KAI 的回覆保持簡短，每次不超過三句話。"
    ]
  },
  "user_simulator": {
    "extra_rules": [
      "使用繁體中文，只輸出使用者的下一句話。",
      "扮演自然、真實的使用者，不要刻意加碼或每次都製造衝突。"
    ]
  }
}
```

舊版 `policy.extra_rules` 仍可作為共用規則相容載入，會先套用到雙方，再附加各自的角色規則；新工作區建議使用上方的分離結構。

## OpenAI token 額度

只有 OpenAI 會受到跨執行的持久化 token 額度管控；Mistral 與 Gemini 不受這項 quota 限制。

| Quota group | OpenAI 模型家族 | 輸入＋輸出額度 |
| --- | --- | --- |
| `astra_sol` | Astra／Sol，含 GPT-6.3 Astra、GPT-6.2 Sol | 250,000 |
| `terra_luna` | Terra／Luna，含 GPT-6 Luna、GPT-6.1 Terra | 2,500,000 |

分組依 KAI 本機政策：`astra`／`sol` 家族歸入 `astra_sol`，`terra`／`luna` 家族歸入 `terra_luna`。因此 `gpt-6-luna` 屬於 `terra_luna`。這套分組刻意與官方名單解耦，避免官方列表更新不及時造成本地 teacher 無法使用。

額度會持續累計，直到手動清零。OpenAI 官方 Data Sharing 免費額度實際上是每日 00:00 UTC 重置；KAI 目前依設定採用手動重置，而且保留量超過剩餘額度時會直接阻擋，不會像官方那樣讓該請求整筆正常計費後繼續，因此比官方方案更保守。只計算 KAI 實際送出的 OpenAI API 呼叫，包含 reasoning tokens。**KAI 本機回應快取命中時完全不呼叫 API，因此沒有新的 provider tokens**；這不是 OpenAI Prompt Caching，後者的 cached input 通常仍是折價計費，而不是免費。每次新呼叫前會先保留保守估算額度，成功後用 provider 回報的 `total_tokens` 結算；實際累計用量超過額度時會記錄 `overrun` 並阻擋後續新請求。

```bash
./kai sft-data budget
./kai sft-data budget --reset astra_sol
./kai sft-data budget --reset all
```

若還有進行中的保留額度，清零會被拒絕；確認沒有生成工作正在執行後才使用 `--reset all --force`。這份本機帳本只看得到 KAI 記錄的呼叫，看不到同一 API key 在工具外的用量；實際免費額度仍以 provider 帳單為準。

## 審核、品質與 canary

- `status`：session、call、快取、reasoning 與 run 計數。
- `quality`：重複對話、家族／場景集中度、品質旗標與拒絕原因。
- `runs`：生成設定、角色卡、場景、版本與程式碼 fingerprint；預設 JSON 不含完整 snapshot。
- `review`：人工核准／拒絕；可用 `--reviewer NAME` 記錄審核者。
- `export`：只匯出已核准且通過 provenance／品質 gate 的唯一對話，reasoning 不進入 `messages`。

第一個真實 canary 固定為 2 段已審核對話、2 個獨立家族：

```bash
./kai sft-data export \
  --output "$HOME/.local/share/kai/sft-studio/approved.jsonl" \
  --min-families 2 --max-family-share 0.5 \
  --max-repeated-assistant-turns 0
```

將 export 接入既有 `prepare sft` 與 `train sft`；training signature 會綁定 prepared manifest 與 Studio export hashes。正式發版前先用同一個 evaluation protocol seal 做 `base/full` 配對評估，完成所有人工 labels 後，再以 `./kai release verify/approve/check` 驗證整條 export → prepared → training → evaluation 鏈。Release receipt 不可覆寫，代表最後的人工核准，不會自動部署模型。完整指令見 repo 的 `docs/sft-studio.zh-TW.md`。

## 修改方式

編輯 `config.json` 的角色區塊，例如：

```json
"generator": {
  "provider": "mistral",
  "model": "mistral-large-4",
  "temperature": 0.7,
  "max_tokens": 4000,
  "reasoning_effort": "high"
}
```

Reasoning tokens 會計入輸出上限，因此使用 reasoning model 時應提高 `max_tokens`。Mistral 5 Flash／Nano 會省略 `temperature`；OpenAI reasoning 非 `none` 時也會省略 `temperature`。

## Reasoning 稽核記錄

Provider 暴露的 reasoning 文字／摘要與 reasoning token 數會另存到工作區 SQLite 的 `calls` ledger，**不會進入 SFT `messages` 或匯出資料**。OpenAI Chat Completions 通常只有 reasoning token 數，沒有完整思考文字；Mistral thinking chunks、Gemini thought parts 或 OpenAI 相容端點回傳的 reasoning 文字會被分開記錄。

- `review` 預設顯示 reasoning 稽核區塊；加 `--hide-reasoning` 可隱藏。
- `status --json` 提供 `reasoning_records`、`reasoning_text_records`、`reasoning_tokens` 與 `cached_reasoning_tokens`。
- 快取命中保留原 reasoning 記錄，但不會增加 provider tokens。
- 含設定密鑰、疑似個資或 control tokens 的 reasoning 文字不寫入；token 數仍保留。
- 舊資料庫自動 migration；既有舊列不會憑空補出 reasoning。

修改後執行：

```bash
./kai sft-data doctor
./kai sft-data generate --dry-run --limit 1
```

工作區建立後不會隨程式預設自動更新；如需套用新預設，請比對新工作區的 `config.json` 後手動合併。
"""
SENSITIVE_KEYS = {
    'api_key', 'apikey', 'secret', 'token', 'access_token', 'auth_token',
    'authorization', 'credential', 'credentials', 'password',
}
ID_RE = re.compile(r'^[A-Za-z0-9][A-Za-z0-9._-]{0,80}$')
MAX_TEXT_CHARACTERS = 200_000
MAX_CARD_BYTES = 500_000
MAX_WORKSPACE_BYTES = {
    'config.json': 2_000_000,
    'character.json': 2_000_000,
    'scenarios.jsonl': 10_000_000,
}
CONFIG_KEYS = {'version', 'generator', 'user_simulator', 'providers', 'generation', 'budget', 'policy'}
ROLE_KEYS = {'provider', 'model', 'temperature', 'max_tokens', 'reasoning_effort'}
GENERATION_KEYS = {'min_turns', 'max_turns', 'concurrency', 'timeout_seconds', 'retries'}


@dataclass(frozen=True)
class RoleConfig:
    provider: str
    model: str
    temperature: float
    max_tokens: int
    reasoning_effort: str | None = None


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
    openai_budget_limits: dict
    estimate_safety_factor: float
    generator_extra_rules: tuple
    user_simulator_extra_rules: tuple
    raw: dict
    allow_slang: bool = False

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


def validate_base_url(url, label='base_url'):
    """Allow HTTPS endpoints, or HTTP only for explicit local loopback testing."""
    if not isinstance(url, str) or not url or any(char.isspace() or ord(char) < 32 for char in url):
        raise ValueError(f'{label} must be an HTTP(S) URL without whitespace')
    try:
        parsed = urlsplit(url)
        port = parsed.port
        hostname = parsed.hostname
    except ValueError as error:
        raise ValueError(f'{label} is not a valid HTTP(S) URL') from error
    if parsed.scheme not in ('https', 'http') or not parsed.netloc or not hostname:
        raise ValueError(f'{label} must be an HTTP(S) URL')
    if parsed.username is not None or parsed.password is not None:
        raise ValueError(f'{label} must not contain user information')
    if parsed.query or parsed.fragment:
        raise ValueError(f'{label} must not contain a query or fragment')
    if port is not None and not 1 <= port <= 65535:
        raise ValueError(f'{label} has an invalid port')
    if parsed.scheme == 'http':
        loopback = hostname.casefold().rstrip('.') == 'localhost'
        if not loopback:
            try:
                loopback = ipaddress.ip_address(hostname).is_loopback
            except ValueError:
                loopback = False
        if not loopback:
            raise ValueError(f'{label} must use HTTPS except for explicit loopback hosts')
    return url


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
    if len(value) > MAX_TEXT_CHARACTERS:
        raise ValueError(f'{label} exceeds the {MAX_TEXT_CHARACTERS}-character limit')
    if '\x00' in value:
        raise ValueError(f'{label} contains a null byte')
    return value.strip()


def _role(raw, label):
    if not isinstance(raw, dict):
        raise ValueError(f'{label} must be an object')
    if set(raw) - ROLE_KEYS:
        raise ValueError(f'{label} contains unsupported fields')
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
    reasoning_effort = raw.get('reasoning_effort')
    if reasoning_effort is not None:
        if provider not in ('openai', 'mistral'):
            raise ValueError(f'{label}.reasoning_effort is currently supported only for openai and mistral')
        if not isinstance(reasoning_effort, str) or reasoning_effort not in REASONING_EFFORTS:
            allowed = ', '.join(REASONING_EFFORTS)
            raise ValueError(f'{label}.reasoning_effort must be one of: {allowed}')
    return RoleConfig(provider, model, float(temperature), max_tokens, reasoning_effort)


def _integer(raw, name, minimum, maximum):
    value = raw.get(name)
    if isinstance(value, bool) or not isinstance(value, int) or not minimum <= value <= maximum:
        raise ValueError(f'generation.{name} must be an integer between {minimum} and {maximum}')
    return value


def _policy_rules(value, label):
    if not isinstance(value, list) or any(not isinstance(rule, str) or not rule.strip() for rule in value):
        raise ValueError(f'{label} must be an array of non-empty strings')
    return tuple(rule.strip() for rule in value)


def _role_policy_rules(policy, role, shared):
    if role not in policy:
        return shared
    settings = policy[role]
    if not isinstance(settings, dict) or set(settings) - {'extra_rules'}:
        raise ValueError(f'policy.{role} only accepts extra_rules')
    specific = _policy_rules(settings.get('extra_rules', []), f'policy.{role}.extra_rules')
    return tuple(dict.fromkeys((*shared, *specific)))


def parse_config(raw):
    _reject_credentials(raw)
    if not isinstance(raw, dict) or raw.get('version') != 1:
        raise ValueError('config.version must be 1')
    if set(raw) - CONFIG_KEYS:
        raise ValueError('config contains unsupported top-level fields')
    generator = _role(raw.get('generator'), 'generator')
    user_simulator = _role(raw.get('user_simulator'), 'user_simulator')
    providers = raw.get('providers', {})
    if not isinstance(providers, dict):
        raise ValueError('providers must be an object')
    for name, settings in providers.items():
        if name not in PROVIDER_IDS or not isinstance(settings, dict):
            raise ValueError(f'Unsupported provider settings: {name}')
        if set(settings) - {'base_url'}:
            raise ValueError(f'providers.{name} only accepts base_url')
        _reject_credentials(settings, f'providers.{name}')
        url = settings.get('base_url')
        if url is not None:
            validate_base_url(url, f'providers.{name}.base_url')
    generation = raw.get('generation', {})
    if not isinstance(generation, dict):
        raise ValueError('generation must be an object')
    if set(generation) - GENERATION_KEYS:
        raise ValueError('generation contains unsupported fields')
    minimum = _integer(generation, 'min_turns', 1, 50)
    maximum = _integer(generation, 'max_turns', 1, 50)
    if maximum < minimum:
        raise ValueError('generation.max_turns must be at least generation.min_turns')
    concurrency = _integer(generation, 'concurrency', 1, 16)
    retries = _integer(generation, 'retries', 0, 5)
    timeout = generation.get('timeout_seconds', 120)
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not 1 <= timeout <= 600:
        raise ValueError('generation.timeout_seconds must be between 1 and 600')
    budget = raw.get('budget', {})
    if not isinstance(budget, dict) or set(budget) - {'estimate_safety_factor', 'openai'}:
        raise ValueError('budget only accepts estimate_safety_factor and openai')
    openai_budget = budget.get('openai', {})
    if not isinstance(openai_budget, dict) or set(openai_budget) - set(OPENAI_QUOTA_LIMITS):
        raise ValueError('budget.openai only accepts astra_sol and terra_luna')
    openai_limits = {}
    for group, default in OPENAI_QUOTA_LIMITS.items():
        value = openai_budget.get(group, default)
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f'budget.openai.{group} must be a positive integer')
        openai_limits[group] = value
    safety_factor = budget.get('estimate_safety_factor', 2.0)
    if isinstance(safety_factor, bool) or not isinstance(safety_factor, (int, float)) \
            or not 1.0 <= safety_factor <= 5.0:
        raise ValueError('budget.estimate_safety_factor must be between 1.0 and 5.0')
    policy = raw.get('policy', {})
    if not isinstance(policy, dict) or set(policy) - {'extra_rules', 'generator', 'user_simulator'}:
        raise ValueError(
            'policy only accepts extra_rules, generator, and user_simulator; '
            'core safety rules cannot be disabled')
    shared_rules = _policy_rules(policy.get('extra_rules', []), 'policy.extra_rules')
    generator_rules = _role_policy_rules(policy, 'generator', shared_rules)
    user_simulator_rules = _role_policy_rules(policy, 'user_simulator', shared_rules)
    for label, role in (('generator', generator), ('user_simulator', user_simulator)):
        if role.provider == 'openai' and openai_quota_group(role.model) is None:
            raise ValueError(
                f'{label}.model {role.model!r} is not covered by OpenAI quota groups '
                '(astra/sol or terra/luna)')
    return Config(generator, user_simulator, providers, minimum, maximum, concurrency,
                  float(timeout), retries, openai_limits, float(safety_factor),
                  generator_rules, user_simulator_rules, raw)


def _bounded_card(value, label, *, depth=0, counter=None):
    """Bound manual card structure before it is serialized into a provider prompt."""
    if counter is None:
        counter = [0]
    counter[0] += 1
    if depth > 12 or counter[0] > 10000:
        raise ValueError(f'{label} exceeds the structured card limits')
    if isinstance(value, str):
        if len(value) > MAX_TEXT_CHARACTERS:
            raise ValueError(f'{label} contains an overlong text field')
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str) or len(key) > 256:
                raise ValueError(f'{label} contains an unsupported key')
            _bounded_card(item, label, depth=depth + 1, counter=counter)
        return
    if isinstance(value, (list, tuple)):
        for item in value:
            _bounded_card(item, label, depth=depth + 1, counter=counter)
        return
    if value is not None and not isinstance(value, (int, float, bool)):
        raise ValueError(f'{label} contains a non-JSON value')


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
    if not ID_RE.fullmatch(result['family_id']):
        raise ValueError(f'{label}.family_id contains unsupported characters')
    if content_errors(result['family_id']):
        raise ValueError(f'{label}.family_id contains blocked content')
    for name in ('setting', 'user_goal', 'opening'):
        result[name] = _text(raw.get(name), f'{label}.{name}')
    card = raw.get('character_card')
    if isinstance(card, str):
        result['character_card'] = _text(card, f'{label}.character_card')
    elif isinstance(card, dict) and card:
        _reject_credentials(card, f'{label}.character_card')
        _bounded_card(card, f'{label}.character_card')
        if len(json.dumps(card, ensure_ascii=False).encode()) > MAX_CARD_BYTES:
            raise ValueError(f'{label}.character_card exceeds the serialized size limit')
        result['character_card'] = card
    else:
        raise ValueError(f'{label}.character_card must be a non-empty object or string')
    security = result.get('security', {})
    if not isinstance(security, dict) or set(security) - {
            'prompt_injection_reviewed', 'prompt_injection_content_sha256',
            'prompt_injection_reviewed_sha256', 'prompt_injection_findings',
            'prompt_injection_summary'}:
        raise ValueError(f'{label}.security contains unsupported fields')
    try:
        result['security'] = validate_scenario_security(result)
    except ValueError as error:
        raise ValueError(f'{label}: {error}') from error
    return result


def _read_json(path):
    limit = MAX_WORKSPACE_BYTES.get(path.name, 2_000_000)
    try:
        if path.stat().st_size > limit:
            raise ValueError(f'{path.name} exceeds the {limit}-byte limit')
        return json.loads(path.read_text(encoding='utf-8'))
    except json.JSONDecodeError as error:
        raise ValueError(f'Invalid JSON in {path.name}: {error}') from error


def _read_scenarios(path):
    limit = MAX_WORKSPACE_BYTES.get(path.name, 10_000_000)
    if path.stat().st_size > limit:
        raise ValueError(f'{path.name} exceeds the {limit}-byte limit')
    scenarios = []
    for line_number, line in enumerate(path.read_text(encoding='utf-8').splitlines(), 1):
        if not line.strip():
            continue
        try:
            scenarios.append(json.loads(line))
        except json.JSONDecodeError as error:
            raise ValueError(f'Invalid JSON in {path.name} line {line_number}: {error}') from error
    return scenarios


def checked_scenarios(scenarios):
    checked = [_scenario(row, index) for index, row in enumerate(scenarios)]
    if not checked:
        raise ValueError('scenarios.jsonl must contain at least one scenario')
    ids = [row['id'] for row in checked]
    if len(ids) != len(set(ids)):
        raise ValueError('Scenario IDs must be unique')
    return checked


def load_workspace(workspace):
    root = external_path(workspace, 'Workspace')
    try:
        raw_config = _read_json(root / 'config.json')
        character = _read_json(root / 'character.json')
        scenarios = _read_scenarios(root / 'scenarios.jsonl')
    except FileNotFoundError as error:
        raise ValueError(f'Missing workspace file: {error.filename}; run ./kai sft-data init first') from error
    try:
        config = parse_config(raw_config)
    except ValueError as error:
        raise ValueError(f'Invalid config.json: {error}') from error
    try:
        _reject_credentials(character, 'character')
        if not isinstance(character, dict):
            raise ValueError('character.json must contain an object')
        character['core_prompt'] = _text(character.get('core_prompt'), 'character.core_prompt')
        if 'style' in character:
            character['style'] = _text(character['style'], 'character.style')
    except ValueError as error:
        raise ValueError(f'Invalid character.json: {error}') from error
    try:
        checked = checked_scenarios(scenarios)
    except ValueError as error:
        raise ValueError(f'Invalid scenarios.jsonl: {error}') from error
    return config, character, checked


def fingerprint(config, character):
    # Spending limits must not change prompt identity or force duplicate generation.
    raw = {key: value for key, value in config.raw.items() if key != 'budget'}
    return digest({'pipeline': PIPELINE_VERSION, 'prompt': PROMPT_VERSION,
                   'config': raw, 'character': character})


def _write_new(path, content):
    with path.open('x', encoding='utf-8') as stream:
        stream.write(content)
    path.chmod(0o600)


WORKSPACE_FILES = ('config.json', 'character.json', 'scenarios.jsonl')


def _workspace_issues(root):
    issues = []
    for name in WORKSPACE_FILES:
        path = root / name
        if not path.exists():
            issues.append(f'missing: {path}')
        elif not path.is_file():
            issues.append(f'not a regular file: {path}')
        else:
            try:
                if name == 'scenarios.jsonl':
                    _read_scenarios(path)
                else:
                    _read_json(path)
            except (ValueError, OSError) as error:
                issues.append(str(error))
    if issues:
        return issues
    try:
        load_workspace(root)
    except (ValueError, OSError) as error:
        return [str(error)]
    return []


def _incomplete_workspace_error(root, issues):
    details = '\n'.join(f'- {issue}' for issue in issues)
    return ValueError(
        f'Workspace is incomplete or invalid; no files were changed: {root}\n'
        f'{details}\n'
        'Fix the files above or choose a new path with --workspace.')


def init_workspace(workspace=None, env_file=None, *, repo_root=ROOT):
    root = external_path(workspace or default_workspace(), 'Workspace', repo_root=repo_root)
    created = not root.exists()
    workspace_reused = False
    if root.exists() and not root.is_dir():
        raise ValueError(f'Workspace path is not a directory: {root}')
    if root.exists() and any(root.iterdir()):
        issues = _workspace_issues(root)
        if issues:
            raise _incomplete_workspace_error(root, issues)
        workspace_reused = True
    if not workspace_reused:
        root.mkdir(parents=True, exist_ok=True, mode=0o700)
        if created:
            root.chmod(0o700)
        _write_new(root / 'config.json', json.dumps(DEFAULT_CONFIG, ensure_ascii=False, indent=2) + '\n')
        _write_new(root / 'character.json', json.dumps(DEFAULT_CHARACTER, ensure_ascii=False, indent=2) + '\n')
        _write_new(root / 'scenarios.jsonl', ''.join(
            json.dumps(row, ensure_ascii=False) + '\n' for row in DEFAULT_SCENARIOS))
        _write_new(root / 'README.md', WORKSPACE_README)
    secrets_path, secrets_created = create_env_file(
        env_file or default_env_file(), repo_root=repo_root)
    return {
        'workspace': root, 'env_file': secrets_path,
        'workspace_created': created, 'workspace_reused': workspace_reused,
        'secrets_created': secrets_created,
    }
