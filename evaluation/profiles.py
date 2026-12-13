"""Nested chat presets and the optional v0.1 public benchmark pilot."""
import hashlib
import json

from .benchmarks import chat, focus
from .benchmarks.sources import ROOT, digest
from .grading import CHOICE

STANDARD = (*CHOICE, 'kai_memory')
FULL = (*STANDARD, 'gsm8k', 'ifeval', 'multi_if', 'ruler', 'longmemeval', 'xstest')
TOTALS = {'quick': 30, 'standard': 334, 'full': 667}
CHAT = ('kai_chat', 'kai_basic')
SIZES = {'quick': 10, 'standard': 30, 'full': 60}


def examples(name, suite):
    return focus.examples(name) if suite == 'focus' else chat.examples(name)


def catalog(suite):
    if suite == 'legacy':
        path = ROOT / 'v01/manifest.json'
        return json.loads(path.read_text()), digest(path)
    if suite not in ('chat', 'focus'):
        raise ValueError(suite)
    data = {name: list(examples(name, suite)) for name in CHAT}
    sets = {name: dict(count=len(rows), pilot=[q['id'] for q, _ in rows])
            for name, rows in data.items()}
    payload = json.dumps([chat.DIMENSIONS, data], sort_keys=True).encode()
    if suite == 'focus':
        payload += json.dumps(focus.LABELS, sort_keys=True).encode()
    return dict(sets=sets, suite=suite), hashlib.sha256(payload).hexdigest()


def selection(profile, manifest):
    """Return ordered IDs. Keep both directions and the unknown control together."""
    sets = manifest['sets']
    if 'kai_chat' in sets:
        count = SIZES[profile]
        basic = count // (10 if manifest['suite'] == 'focus' else 5)
        selected = {name: sets[name]['pilot'][:n] for name, n in
                    zip(CHAT, (count - basic, basic))}
    else:
        count = TOTALS[profile]
        names = FULL if profile == 'full' else STANDARD
        selected = {name: sets[name]['pilot'] for name in names}
        if profile == 'quick':
            for name, n in (('mmlu', 8), ('ceval', 8), ('truthfulqa', 7)):
                selected[name] = selected[name][:n]
            selected['kai_memory'] = [uid for uid in selected['kai_memory']
                                      if uid.startswith('kai_memory:00:')]
    ids = [uid for group in selected.values() for uid in group]
    if len(ids) != count or len(set(ids)) != len(ids):
        raise ValueError(f'Unexpected {profile} membership. Check the manifest.')
    return selected
