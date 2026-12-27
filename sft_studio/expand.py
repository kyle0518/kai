"""Expand one character into independent families without modifying the workspace."""
from collections import Counter
import json
import random
import re

from .cards import normalize_card, read_card
from .config import (MAX_WORKSPACE_BYTES, _read_scenarios, _scenario, default_workspace, digest)
from .events import EVENTS, PARTNER
from .guards import assert_no_secrets, content_errors
from .reports import write_report
from .secrets import external_path, load_secrets
from .tasks import PROFILES, persona_prompt

_NATIVE = {'name', 'persona', 'style', 'boundaries', 'description', 'personality', 'scenario', 'first_mes'}


def load_character(path, secrets):
    """Keep only a single card, never inherit scenario goals, IDs or security decisions."""
    if path.suffix.lower() == '.jsonl':
        rows = _read_scenarios(path)
        if not rows or any(not isinstance(r, dict) or 'character_card' not in r for r in rows):
            raise ValueError('Expected scenarios with a character_card')
        data = rows[0]['character_card']
        if any(r['character_card'] != data for r in rows):
            raise ValueError('Supply a single character, not a mix of cards')
        source = digest(data)
    else:
        card = read_card(path)
        assert_no_secrets(card['raw'], secrets, 'input card')
        data = card['data']
        source = card['source_sha256']
        if ('spec' in card['raw'] or 'data' in card['raw'] or path.suffix.lower() == '.png'
                or not {'persona', 'style', 'boundaries'}.intersection(data)):
            normalized, _ = normalize_card(card, secrets=secrets)
            # The import report includes a timestamp. No workspace import took place.
            return {key: normalized[key] for key in ('character_card', 'source_format', 'source_sha256',
                                                       'card_schema', 'normalization_version', 'card_fingerprint')}
    assert_no_secrets(data, secrets, 'input card')
    if (not isinstance(data, dict) or set(data) - _NATIVE or not data.get('name')
            or not any(data.get(k) for k in ('persona', 'description', 'personality', 'style'))
            or any(not isinstance(v, str) or content_errors(v.strip()) for v in data.values())):
        raise ValueError('Expected a named KAI card with safe, non-empty text fields')
    return dict(character_card=data, source_format='KAI', source_sha256=source, card_fingerprint=digest(data),
                card_schema='kai_character_v1', normalization_version=1)


def _variant(e, v):
    a, b = e.first, e.second
    return (
        (e.opening, f'等對方回應再說「{e.detail}」，慢慢說出你想{a}，問對方的感受。'),
        (e.detail, f'補充「{e.opening}」，一開始想{a}，隔一輪後明確改成想{b}，確認新的安排。'),
        (e.opening + e.detail, f'提議{b}，插入一件今天的小事，再撤回自己的提議。問對方還有哪些可能。'),
        (e.opening + f'我想{a}。', f'說出「{e.detail}」。想聽對方的想法，保留原來的偏好，討論彼此都能接受的做法。'),
        (e.detail + f'我想{b}。', f'補充「{e.opening}」，提到朋友建議{a}，自己沒有改主意。最後問對方你想怎麼做。'),
    )[v]


def _select_theme(data, theme):
    if theme == 'auto':
        bio = ' '.join(str(data.get(k, '')) for k in ('persona', 'description', 'personality', 'scenario'))
        theme = 'partner' if re.search(r'交往|女友|男友|伴侶|情侶|戀人|girlfriend|boyfriend', bio, re.I) else 'daily'
    return theme


def _expand(args, card, theme, secrets):
    n, p, v = args.situations or 5, args.personas or 2, args.variants or 1
    if not (1 <= n <= len(EVENTS) and 1 <= p <= len(PROFILES) and 1 <= v <= 5):
        raise ValueError('Use 1–50 situations, 1–8 personas and 1–5 variants')
    rng = random.Random(args.seed)
    events, profiles = list(EVENTS), list(PROFILES)
    rng.shuffle(events)
    rng.shuffle(profiles)
    profiles = profiles[:p]
    name = card['character_card']['name']
    relationship = f'和{name}是交往中的成年伴侶。' if theme == 'partner' else f'正在和{name}聊天。'
    if args.model:
        from .local import Engine, design_fields, model_id, _DESIGN
        model = model_id(args.model)
        engine = Engine(args.model, args.device)
    seen = set()
    for variant in range(v):
        bases = []
        for event in events[:n]:
            if theme == 'partner':
                event = PARTNER.get(event.key, event)
            opening, goal = _variant(event, variant)
            base = dict(card, family_id='event-' + event.key, skill=event.skill,
                        setting='使用者' + relationship + event.context,
                        opening=opening, user_goal=goal, variant=variant + 1, theme=theme)
            if args.model:
                fields = design_fields(engine, base, digest([args.seed, base]), secrets, detailed=True)
                base.update(fields, designer=model, design_prompt=digest(_DESIGN))
            marker = (base['setting'], base['opening'])
            if marker in seen:
                raise ValueError('Duplicate designed opening in the same setting. Try another seed')
            seen.add(marker)
            bases.append(base)
        # Interleave events so a small --limit still samples independent families.
        for offset in range(p):
            for j, base in enumerate(bases):
                profile = profiles[(j + offset) % p]
                goal = ('你' + relationship + persona_prompt(profile, occupation=False) + base['user_goal']
                        + '依對方反應自然推進，別說出這段設定。')
                row = dict(base, profile=profile, ocean=PROFILES[profile][1], user_goal=goal)
                row['id'] = f"{base['family_id']}-{profile}-v{variant + 1}-{digest(row)[:12]}"
                yield row


def expand(args):
    secrets, _ = load_secrets(args.env_file)
    card = load_character(args.card.expanduser(), secrets)
    # Screen the character before sending any text to a local designer.
    _scenario(dict(card, id='check', family_id='check', opening='你好', setting='日常', user_goal='聊天'), 0)
    theme = _select_theme(card['character_card'], args.theme)
    if args.slang_file:
        from .slang import cases
        if any((args.situations, args.personas, args.variants, args.model, args.theme != 'auto')):
            raise ValueError('Slang cases use their own situations. Omit matrix and model options')
        theme = 'slang'
        rows = cases(card, args.slang_file, secrets)
    else:
        rows = _expand(args, card, theme, secrets)
    skills, profiles, families, ids = Counter(), Counter(), set(), set()
    preview = []

    def checked():
        for i, row in enumerate(rows):
            if row['id'] in ids:
                raise ValueError('Duplicate scenario ID')
            assert_no_secrets(row, secrets, 'expanded scenario')
            item = _scenario(row, i)
            ids.add(row['id'])
            families.add(row['family_id'])
            skills[row['skill']] += 1
            if 'profile' in row:
                profiles[row['profile']] += 1
            if args.preview and len(preview) < args.preview:
                preview.append(item)
            yield item
        if not ids:
            raise ValueError('No scenarios to expand')

    if args.preview:
        for _ in checked():
            pass
        result = dict(preview=preview)
    else:
        path = args.output or default_workspace() / 'expanded' / (
            f"{card['card_fingerprint'][:12]}-{theme}-{args.seed}.jsonl")
        path = external_path(path, 'Scenario file')
        if path.exists():
            raise ValueError(f'Output already exists: {path}')
        write_report(path, checked(), max_bytes=MAX_WORKSPACE_BYTES.get(path.name, 10_000_000))
        result = dict(output=str(path))
    result.update(count=len(ids), families=len(families), skills=skills, profiles=profiles,
                  theme=theme, api_calls=0)
    print(json.dumps(result, ensure_ascii=False))
