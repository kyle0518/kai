"""Named, nested slices of the fixed Kai v0.1 pilot, independent of model scores."""
from .grading import CHOICE

STANDARD = (*CHOICE, 'kai_memory')
FULL = (*STANDARD, 'gsm8k', 'ifeval', 'multi_if', 'ruler', 'longmemeval', 'xstest')
TOTALS = {'quick': 30, 'standard': 334, 'full': 667}


def selection(profile, manifest):
    """Return ordered IDs. Keep both directions and the unknown control together."""
    sets = manifest['sets']
    names = FULL if profile == 'full' else STANDARD
    selected = {name: sets[name]['pilot'] for name in names}
    if profile == 'quick':
        for name, count in (('mmlu', 8), ('ceval', 8), ('truthfulqa', 7)):
            selected[name] = selected[name][:count]
        selected['kai_memory'] = [uid for uid in selected['kai_memory']
                                  if uid.startswith('kai_memory:00:')]
    ids = [uid for group in selected.values() for uid in group]
    if len(ids) != TOTALS[profile] or len(set(ids)) != len(ids):
        raise ValueError(f'Unexpected {profile} membership. Check the Kai v0.1 manifest.')
    return selected
