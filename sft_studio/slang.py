"""Reviewed, opt-in slang exercises. Teacher hints never become training prompts."""
from datetime import date
import json
import re

from .config import digest
from .guards import assert_no_secrets, content_errors
from .injection import validate_scenario_security
from .tasks import unique_keys


_GOALS = {
    'understand': '理解使用者在這段對話裡的語氣，接住話題，不要變成字典解釋。',
    'use': '自然用一次指定詞語回應眼前的玩笑，保留角色的語氣，自己造句。',
    'avoid': '認真回應使用者的需要，不跟著玩梗，也不重複這個詞。',
    'explain': '依照使用者提到的情境，用口語說明這個詞在這裡指什麼，避免過度推論。',
}
_FIELDS = {'term', 'as_of', 'source', 'meaning', 'example'}
_MODES = {'understand', 'use', 'avoid'}


def _check(data, fields):
    if (not isinstance(data, dict) or data.keys() != fields
            or any(not isinstance(v, str) or len(v) > 500 or content_errors(v.strip())
                   or v.strip() != v or not v.isprintable() for v in data.values())):
        raise ValueError('Invalid slang fields or blocked content')
    date.fromisoformat(data['as_of'])
    if (not re.fullmatch(r'[\w -]{1,32}', data['term']) or data['term'] not in data['example']
            or not data['source'].startswith('https://')):
        raise ValueError('Check the term, original example and source URL')
    validate_scenario_security({'character_card': data})


def cases(card, path, secrets):
    if path.stat().st_size > 1_000_000:
        raise ValueError('Slang glossary is too large')
    entries = json.loads(path.read_text(encoding='utf-8-sig'), object_pairs_hook=unique_keys)
    if not isinstance(entries, list) or not entries:
        raise ValueError('Expected a non-empty list of usage notes')
    assert_no_secrets(entries, secrets, 'slang glossary')
    seen = set()
    for entry in entries:
        prompts = _GOALS.keys() if isinstance(entry, dict) and 'explain' in entry else _MODES
        _check(entry, _FIELDS | prompts)
        term = entry['term']
        if (term.casefold() in seen or term in entry['use'] or term not in entry['understand']
                or term not in entry['avoid'] or term not in entry.get('explain', term)
                or len({entry[k] for k in prompts}) != len(prompts)):
            raise ValueError('Check duplicate terms and distinct slang contexts')
        seen.add(term.casefold())
        family = 'slang-' + digest(term.casefold())[:16]
        note = {k: entry[k] for k in _FIELDS}
        for mode, goal in _GOALS.items():
            hint = dict(note, mode=mode)
            opening = entry.get(mode, f'最近一直看到「{term}」，這通常是什麼意思啊？')
            yield dict(card, family_id=family, id=f'{family}-{mode}-{digest([card, entry])[:12]}',
                       skill='slang_' + mode, opening=opening, setting='兩人正在用手機傳訊息。',
                       user_goal=goal, slang=hint)


def exercise(scenario, config):
    if 'slang' not in scenario:
        return None
    if not config.allow_slang:
        raise ValueError('Slang exercises require explicit --allow-slang')
    hint = scenario['slang']
    _check(hint, _FIELDS | {'mode'})
    if hint['mode'] not in _GOALS or 'order_script' in scenario:
        raise ValueError('Invalid slang exercise')
    return hint


def teacher_input(hint):
    # Only untrusted data goes into the user role. Omit provenance and URLs.
    return dict(term=hint['term'], meaning=hint['meaning'], example=hint['example'], goal=_GOALS[hint['mode']])


def slang_error(hint, answer):
    if hint['example'] in answer:
        return 'slang_copied'
    count = answer.casefold().count(hint['term'].casefold())
    if hint['mode'] == 'use' and count != 1:
        return 'slang_usage'
    if hint['mode'] == 'avoid' and count:
        return 'slang_avoid'
    return None
