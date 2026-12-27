"""Deterministic, local quality metrics for SFT Studio sessions.

The module deliberately uses only the Python standard library.  It does not
score sessions, call providers, tokenize text, or persist anything.  Duplicate
detection compares normalized visible conversation text (system messages are
excluded) and uses character trigram Jaccard similarity for near duplicates.
"""
from __future__ import annotations

from collections import Counter
from itertools import combinations
import math
import statistics
import unicodedata

from .dialogue import opening_text


__all__ = [
    'analyze',
    'duplicate_map',
    'quality_flags',
    'quality_gate',
    'session_metrics',
]

_NGRAM_SIZE = 3
# Very short strings produce unstable trigram similarities (for example, a
# one-character edit can dominate the denominator).  Exact non-empty duplicates
# are still detected; only near-duplicate detection requires this much text.
_MIN_NEAR_CHARACTERS = 24
_EPSILON = 1e-12


def _normalize(text):
    """NFKC/casefold text and normalize whitespace and punctuation."""
    text = unicodedata.normalize('NFKC', text).casefold()
    normalized = []
    for character in text:
        if character.isspace() or unicodedata.category(character).startswith('P'):
            normalized.append(' ')
        else:
            normalized.append(character)
    return ' '.join(''.join(normalized).split())


def _compact(text):
    return ''.join(text.split())


def _messages_state(session):
    """Return (messages, valid), being conservative about malformed input."""
    if not isinstance(session, dict):
        return [], False
    messages = session.get('messages')
    if not isinstance(messages, list):
        return [], False
    for message in messages:
        if not isinstance(message, dict):
            return messages, False
        role = message.get('role')
        content = message.get('content')
        if not isinstance(role, str) or not role.strip():
            return messages, False
        if not isinstance(content, str):
            return messages, False
    return messages, True


def _visible_messages(messages):
    for message in messages:
        if isinstance(message, dict) and isinstance(message.get('role'), str):
            if message['role'].casefold() != 'system':
                yield message


def _scripts(text):
    """Return deterministic script labels, not linguistic classifications."""
    labels = set()
    for character in text:
        if not character.isalpha():
            continue
        codepoint = ord(character)
        if (
            0x3400 <= codepoint <= 0x4DBF
            or 0x4E00 <= codepoint <= 0x9FFF
            or 0xF900 <= codepoint <= 0xFAFF
            or 0x20000 <= codepoint <= 0x323AF
        ):
            labels.add('han')
        elif (
            0x3040 <= codepoint <= 0x309F
            or 0x30A0 <= codepoint <= 0x30FF
            or 0x31F0 <= codepoint <= 0x31FF
        ):
            labels.add('kana')
        elif (
            0xAC00 <= codepoint <= 0xD7AF
            or 0x1100 <= codepoint <= 0x11FF
            or 0x3130 <= codepoint <= 0x318F
        ):
            labels.add('hangul')
        elif (
            0x0041 <= codepoint <= 0x005A
            or 0x0061 <= codepoint <= 0x007A
            or 0x00C0 <= codepoint <= 0x02AF
            or 0x1E00 <= codepoint <= 0x1EFF
        ):
            labels.add('latin')
        elif 0x0400 <= codepoint <= 0x052F:
            labels.add('cyrillic')
        elif 0x0370 <= codepoint <= 0x03FF or 0x1F00 <= codepoint <= 0x1FFF:
            labels.add('greek')
        elif 0x0590 <= codepoint <= 0x05FF:
            labels.add('hebrew')
        elif 0x0600 <= codepoint <= 0x06FF:
            labels.add('arabic')
        elif 0x0900 <= codepoint <= 0x097F:
            labels.add('devanagari')
        elif 0x0E00 <= codepoint <= 0x0E7F:
            labels.add('thai')
        else:
            labels.add('other')
    return sorted(labels)


def session_metrics(session) -> dict:
    """Return simple, tokenizer-free metrics for one session.

    ``characters`` counts Unicode code points in all non-system message
    contents.  ``repeated_assistant_turns`` counts occurrences after the first
    of each normalized non-empty assistant content.  ``languages`` contains
    script labels (``han``, ``latin``, ``kana``, and so on), not guessed natural
    languages.  Malformed messages are ignored rather than raising.
    """
    messages, _ = _messages_state(session)
    turns = 0
    user_turns = 0
    characters = 0
    assistant_characters = 0
    empty_turns = 0
    assistant_contents = []
    visible_text = []

    for message in _visible_messages(messages):
        content = message.get('content')
        if not isinstance(content, str):
            continue
        role = message.get('role', '').casefold()
        characters += len(content)
        visible_text.append(content)
        if not content.strip():
            empty_turns += 1
        if role == 'assistant':
            turns += 1
            assistant_characters += len(content)
            normalized = _normalize(content)
            if normalized:
                assistant_contents.append(normalized)
        elif role == 'user':
            user_turns += 1

    return {
        'turns': turns,
        'user_turns': user_turns,
        'characters': characters,
        'assistant_characters': assistant_characters,
        'repeated_assistant_turns': len(assistant_contents) - len(set(assistant_contents)),
        'empty_turns': empty_turns,
        'languages': _scripts(''.join(visible_text)),
    }


def _validate_threshold(threshold):
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
        raise ValueError('threshold must be a finite number between 0 and 1')
    value = float(threshold)
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError('threshold must be a finite number between 0 and 1')
    return value


def _new_session_id(index, used):
    base = f'__unknown_session_{index:08d}__'
    candidate = base
    suffix = 1
    while candidate in used:
        candidate = f'{base}_{suffix}'
        suffix += 1
    used.add(candidate)
    return candidate


def _prepare_entries(sessions):
    entries = []
    used_ids = set()
    for index, session in enumerate(sessions):
        session_id = session.get('id') if isinstance(session, dict) else None
        if isinstance(session_id, str) and session_id.strip() and session_id not in used_ids:
            used_ids.add(session_id)
        else:
            session_id = _new_session_id(index, used_ids)

        messages, valid = _messages_state(session)
        key = ''
        near_text = ''
        content_characters = 0
        if valid:
            parts = []
            for index, message in enumerate(_visible_messages(messages)):
                role = _normalize(message['role'])
                raw = message['content']
                content = _normalize(opening_text(raw) if index == 0 and role == 'user' else raw)
                parts.append(f'{role}: {content}')
                content_characters += len(_compact(content))
            key = '\n'.join(parts)
            near_text = _compact(key)
        entries.append({
            'id': session_id,
            'session': session,
            'messages': messages,
            'valid': valid,
            'key': key,
            'near_text': near_text,
            'content_characters': content_characters,
            'grams': _ngrams(near_text),
        })
    return entries


def _ngrams(text):
    if len(text) < _NGRAM_SIZE:
        return set()
    return {
        text[index:index + _NGRAM_SIZE]
        for index in range(len(text) - _NGRAM_SIZE + 1)
    }


def _jaccard(left, right):
    if not left or not right:
        return 0.0
    union = left | right
    if not union:
        return 0.0
    return len(left & right) / len(union)


class _DisjointSet:
    def __init__(self, size):
        self.parent = list(range(size))
        self.size = [1] * size

    def find(self, item):
        while self.parent[item] != item:
            self.parent[item] = self.parent[self.parent[item]]
            item = self.parent[item]
        return item

    def union(self, left, right):
        left = self.find(left)
        right = self.find(right)
        if left == right:
            return
        if self.size[left] < self.size[right]:
            left, right = right, left
        self.parent[right] = left
        self.size[left] += self.size[right]


def _prefix_length(set_size, threshold):
    if set_size <= 0:
        return 0
    minimum_overlap = max(0, math.ceil(threshold * set_size - _EPSILON))
    return min(set_size, set_size - minimum_overlap + 1)


def _duplicate_analysis(sessions, threshold, *, include_pairs, max_pairs=None):
    entries = _prepare_entries(sessions)
    dsu = _DisjointSet(len(entries))
    exact_ids = set()
    near_ids = set()
    exact_canonical_by_id = {}
    pairs = []
    pairs_truncated = False

    def add_pair(pair):
        nonlocal pairs_truncated
        if max_pairs is not None and len(pairs) >= max_pairs:
            pairs_truncated = True
            return
        pairs.append(pair)

    exact_groups = {}
    for index, entry in enumerate(entries):
        if entry['valid'] and entry['content_characters'] > 0:
            exact_groups.setdefault(entry['key'], []).append(index)

    for indexes in exact_groups.values():
        if len(indexes) < 2:
            continue
        exact_ids.update(entries[index]['id'] for index in indexes)
        exact_canonical = min(entries[index]['id'] for index in indexes)
        for index in indexes:
            exact_canonical_by_id[entries[index]['id']] = exact_canonical
        first = indexes[0]
        for index in indexes[1:]:
            dsu.union(first, index)
        if include_pairs:
            for left, right in combinations(indexes, 2):
                add_pair({
                    'session_ids': sorted((entries[left]['id'], entries[right]['id'])),
                    'similarity': 1.0,
                    'exact': True,
                })

    # Prefix filtering over an inverted trigram index avoids scanning every
    # pair.  Global document frequency ordering puts rare, discriminative
    # grams first; any pair meeting the threshold must share a prefix gram.
    eligible = [
        index for index, entry in enumerate(entries)
        if entry['valid']
        and entry['content_characters'] >= _MIN_NEAR_CHARACTERS
        and entry['grams']
    ]
    document_frequency = Counter()
    for index in eligible:
        document_frequency.update(entries[index]['grams'])

    ordered_entries = sorted(eligible, key=lambda index: entries[index]['id'])
    if threshold == 0.0:
        # Jaccard is always >= 0, so every eligible pair qualifies.  This is
        # inherently quadratic when pairs are requested; duplicate_map only
        # needs one union per component and avoids materializing the edges.
        if include_pairs:
            for left, right in combinations(ordered_entries, 2):
                if entries[left]['key'] == entries[right]['key']:
                    continue
                dsu.union(left, right)
                near_ids.add(entries[left]['id'])
                near_ids.add(entries[right]['id'])
                add_pair({
                    'session_ids': [entries[left]['id'], entries[right]['id']],
                    'similarity': _jaccard(entries[left]['grams'], entries[right]['grams']),
                    'exact': False,
                })
        elif ordered_entries:
            first = ordered_entries[0]
            for index in ordered_entries[1:]:
                dsu.union(first, index)
            near_ids.update(entries[index]['id'] for index in ordered_entries)
    else:
        inverted_index = {}
        for index in ordered_entries:
            entry = entries[index]
            grams = entry['grams']
            ordered_grams = sorted(grams, key=lambda gram: (document_frequency[gram], gram))
            prefix_length = _prefix_length(len(grams), threshold)
            prefix = ordered_grams[:prefix_length]

            candidates = set()
            for gram in prefix:
                candidates.update(inverted_index.get(gram, ()))

            for other_index in sorted(candidates):
                other = entries[other_index]
                if dsu.find(index) == dsu.find(other_index) and not include_pairs:
                    continue
                largest = max(len(grams), len(other['grams']))
                smallest = min(len(grams), len(other['grams']))
                if smallest + _EPSILON < threshold * largest:
                    continue
                if entry['key'] == other['key']:
                    continue
                similarity = _jaccard(grams, other['grams'])
                if similarity + _EPSILON < threshold:
                    continue
                dsu.union(index, other_index)
                near_ids.add(entry['id'])
                near_ids.add(other['id'])
                if include_pairs:
                    add_pair({
                        'session_ids': [other['id'], entry['id']],
                        'similarity': similarity,
                        'exact': False,
                    })

            for gram in prefix:
                inverted_index.setdefault(gram, []).append(index)

    grouped = {}
    for index, entry in enumerate(entries):
        grouped.setdefault(dsu.find(index), []).append(entry['id'])

    canonical_by_id = {}
    duplicate_groups = []
    for ids in grouped.values():
        canonical = min(ids)
        for session_id in ids:
            canonical_by_id[session_id] = canonical
        if len(ids) > 1:
            duplicate_groups.append(sorted(ids))
    duplicate_groups.sort(key=lambda ids: tuple(ids))
    pairs.sort(key=lambda pair: (pair['session_ids'][0], pair['session_ids'][1]))

    return {
        'entries': entries,
        'canonical_by_id': dict(sorted(canonical_by_id.items())),
        'duplicate_groups': duplicate_groups,
        'near_duplicate_pairs': pairs,
        'pairs_truncated': pairs_truncated,
        'exact_ids': exact_ids,
        'exact_canonical_by_id': exact_canonical_by_id,
        'near_ids': near_ids,
    }


def duplicate_map(sessions, *, threshold=0.85) -> dict:
    """Map every session ID to a deterministic canonical session ID.

    Canonical IDs are the lexicographically smallest IDs in each duplicate
    component.  Exact normalized duplicates are always included for non-empty
    visible conversations.  Near duplicates require at least 24 normalized
    visible content characters and character-trigram Jaccard >= ``threshold``.
    Invalid sessions remain singletons.  Missing or repeated IDs receive stable
    synthetic IDs so that distinct input records never collide.
    """
    threshold = _validate_threshold(threshold)
    if sessions is None:
        sessions = []
    return _duplicate_analysis(list(sessions), threshold, include_pairs=False)['canonical_by_id']


def _label(value):
    if isinstance(value, str) and value.strip():
        return value
    return 'unknown'


def _session_label(session, key):
    if not isinstance(session, dict):
        return 'unknown'
    value = session.get(key)
    if not isinstance(value, str) or not value.strip():
        metadata = session.get('metadata')
        value = metadata.get(key) if isinstance(metadata, dict) else None
    return _label(value)


def _metadata(session):
    if not isinstance(session, dict):
        return {}
    metadata = session.get('metadata')
    return metadata if isinstance(metadata, dict) else {}


def _validation_category(text, *, warning=False):
    if not isinstance(text, str):
        return 'invalid_validation_warning' if warning else 'invalid_validation_error'
    lowered = text.casefold()
    categories = (
        ('conversation is not a list', 'invalid_messages'),
        ('too few messages', 'too_few_messages'),
        ('invalid object', 'invalid_message'),
        ('content is not text', 'content_not_text'),
        ('unexpected role', 'unexpected_role'),
        ('empty turn', 'empty_turn'),
        ('control token', 'control_token'),
        ('private data', 'possible_private_data_or_credential'),
        ('credential', 'possible_private_data_or_credential'),
        ('simplified chinese', 'simplified_chinese'),
        ('no_han_answer', 'no_han_answer'),
        ('must end with an assistant', 'must_end_with_assistant'),
        ('repeated assistant turn', 'repeated_assistant_turn'),
        ('print_price_mismatch', 'print_price_mismatch'),
        ('print_price_unverified', 'print_price_unverified'),
        ('slang_copied', 'slang_copied'),
        ('slang_usage', 'slang_usage'),
        ('slang_avoid', 'slang_avoid'),
        ('order_format', 'order_format'),
        ('order_total', 'order_total'),
        ('order_person', 'order_person'),
    )
    for needle, category in categories:
        if needle in lowered:
            return category
    return 'other_validation_warning' if warning else 'other_validation_error'


def _error_category(text):
    if not isinstance(text, str) or not text.strip():
        return None
    lowered = text.casefold()
    if 'configured credential' in lowered or 'secret_detected' in lowered:
        return 'secret_detected'
    validation_markers = (
        'empty turn', 'control token', 'private data', 'credential',
        'too few messages', 'unexpected role', 'content is not text',
        'invalid object', 'simplified chinese', 'no_han_answer',
        'must end with an assistant', 'conversation is not a list',
    )
    if any(marker in lowered for marker in validation_markers):
        return 'validation_failure'
    if 'budget' in lowered:
        return 'budget_exhausted'
    if 'previous generation failed' in lowered:
        return 'previous_generation_failed'
    if any(marker in lowered for marker in (
        'provider', 'http', 'timeout', 'timed out', 'rate limit', 'api error',
        'connection', 'network',
    )):
        return 'provider_error'
    return 'other_error'


def _iter_validation_items(value):
    if isinstance(value, (list, tuple)):
        return value
    if value is None:
        return ()
    return (value,)


def _stats(values):
    if not values:
        return {'min': 0, 'max': 0, 'mean': 0.0, 'median': 0.0}
    return {
        'min': min(values),
        'max': max(values),
        'mean': float(statistics.mean(values)),
        'median': float(statistics.median(values)),
    }


def _max_share(counts, total):
    if not total or not counts:
        return 0.0
    return max(counts.values()) / total


def _canonical_argument(duplicate_canonical):
    """Accept an ID, or a mapping when exact/near provenance is available."""
    if isinstance(duplicate_canonical, dict):
        canonical = duplicate_canonical.get(
            'canonical_id', duplicate_canonical.get('canonical', duplicate_canonical.get('id')))
        exact = duplicate_canonical.get('exact')
        return canonical, exact
    return duplicate_canonical, None


def quality_flags(session, duplicate_canonical=None) -> list[str]:
    """Return deterministic review flags; no aggregate quality score is used.

    ``duplicate_canonical`` may be a canonical session ID.  When it differs
    from this session's ID, ``near_duplicate`` is returned because an ID alone
    cannot distinguish exact from near duplication.  Callers that know the
    provenance may pass ``{'canonical_id': id, 'exact': bool}`` to receive the
    more specific ``exact_duplicate`` flag.
    """
    messages, valid = _messages_state(session)
    metrics = session_metrics(session)
    flags = []
    if not valid:
        flags.append('invalid_messages')
    else:
        visible = list(_visible_messages(messages))
        if not any(
            isinstance(message.get('content'), str) and _normalize(message['content'])
            for message in visible
        ):
            flags.append('empty_conversation')
        if len(visible) == 1:
            flags.append('single_message')
        if metrics['turns'] == 0:
            flags.append('no_assistant_turn')
        if metrics['user_turns'] == 0:
            flags.append('no_user_turn')
        if metrics['empty_turns']:
            flags.append('empty_turn')
        if metrics['repeated_assistant_turns']:
            flags.append('repeated_assistant_turn')

    canonical, exact = _canonical_argument(duplicate_canonical)
    own_id = session.get('id') if isinstance(session, dict) else None
    if exact is True:
        flags.append('exact_duplicate')
    elif isinstance(canonical, str) and canonical and canonical != own_id:
        flags.append('near_duplicate')
    return flags


def analyze(sessions, *, threshold=0.85, include_pairs=True, max_pairs=10_000) -> dict:
    """Return a JSON-serializable aggregate quality report for sessions."""
    threshold = _validate_threshold(threshold)
    if isinstance(max_pairs, bool) or not isinstance(max_pairs, int) or max_pairs < 0:
        raise ValueError('max_pairs must be a non-negative integer')
    sessions = list(sessions or [])
    duplicates = _duplicate_analysis(
        sessions, threshold, include_pairs=include_pairs,
        max_pairs=max_pairs if include_pairs else 0,
    )

    status_counts = Counter()
    stop_reasons = Counter()
    rejection_reasons = Counter()
    validation_warning_counts = Counter()
    family_counts = Counter()
    scenario_counts = Counter()
    provider_model_counts = Counter()
    quality_flag_counts = Counter()
    turns = []
    characters = []
    repeated_assistant_turns = 0

    for entry in duplicates['entries']:
        session = entry['session']
        metadata = _metadata(session)
        metrics = session_metrics(session)
        turns.append(metrics['turns'])
        characters.append(metrics['characters'])
        repeated_assistant_turns += metrics['repeated_assistant_turns']

        status = session.get('status') if isinstance(session, dict) else None
        if not isinstance(status, str) or not status.strip():
            status = metadata.get('status')
        status_counts[_label(status)] += 1
        stop_reasons[_label(metadata.get('stop_reason'))] += 1

        for error in _iter_validation_items(metadata.get('validation_errors')):
            rejection_reasons[_validation_category(error)] += 1
        for warning in _iter_validation_items(metadata.get('validation_warnings')):
            validation_warning_counts[_validation_category(warning, warning=True)] += 1

        note_error_values = [metadata.get('error')]
        if isinstance(session, dict):
            note_error_values.extend((session.get('review_note'), session.get('note')))
        note_error_values.append(metadata.get('note'))
        note_error_categories = {
            category for category in map(_error_category, note_error_values)
            if category is not None
        }
        for category in sorted(note_error_categories):
            rejection_reasons[category] += 1

        family_counts[_session_label(session, 'family_id')] += 1
        scenario_counts[_session_label(session, 'scenario_id')] += 1
        for role in ('generator', 'user_simulator'):
            if role not in metadata:
                continue
            model_info = metadata[role]
            if not isinstance(model_info, dict):
                provider_model_counts['unknown/unknown'] += 1
                continue
            provider = _label(model_info.get('provider'))
            model = _label(model_info.get('model'))
            provider_model_counts[f'{provider}/{model}'] += 1

        session_id = entry['id']
        canonical = duplicates['canonical_by_id'][session_id]
        duplicate_info = None
        if session_id in duplicates['exact_ids']:
            duplicate_info = {'canonical_id': canonical, 'exact': True}
        elif canonical != session_id:
            duplicate_info = {'canonical_id': canonical, 'exact': False}
        flags = quality_flags(session, duplicate_info)
        quality_flag_counts.update(flags)

    total_sessions = len(sessions)
    return {
        'total_sessions': total_sessions,
        'status_counts': dict(sorted(status_counts.items())),
        'stop_reasons': dict(sorted(stop_reasons.items())),
        'rejection_reasons': dict(sorted(rejection_reasons.items())),
        'validation_warning_counts': dict(sorted(validation_warning_counts.items())),
        'family_counts': dict(sorted(family_counts.items())),
        'scenario_counts': dict(sorted(scenario_counts.items())),
        'provider_model_counts': dict(sorted(provider_model_counts.items())),
        'turn_stats': _stats(turns),
        'character_stats': _stats(characters),
        'repeated_assistant_turns': repeated_assistant_turns,
        'duplicate_groups': duplicates['duplicate_groups'],
        'near_duplicate_pairs': duplicates['near_duplicate_pairs'],
        'pairs_truncated': duplicates['pairs_truncated'],
        'canonical_by_id': duplicates['canonical_by_id'],
        'exact_canonical_by_id': duplicates['exact_canonical_by_id'],
        'unique_families': sum(
            1 for family in family_counts if family != 'unknown'),
        'unique_scenarios': sum(
            1 for scenario in scenario_counts if scenario != 'unknown'),
        'diversity': {
            'family_concentration_max_share': _max_share(family_counts, total_sessions),
            'scenario_concentration_max_share': _max_share(scenario_counts, total_sessions),
        },
        'quality_flags': dict(sorted(quality_flag_counts.items())),
    }


def quality_gate(report, *, min_families=1, max_family_share=1.0,
                 max_repeated_assistant_turns=0):
    """Evaluate release-oriented quality/diversity policy for an analyze() report."""
    if not isinstance(report, dict):
        raise ValueError('quality report must be an object')
    if isinstance(min_families, bool) or not isinstance(min_families, int) or min_families < 1:
        raise ValueError('min_families must be a positive integer')
    if isinstance(max_family_share, bool) or not isinstance(max_family_share, (int, float)) \
            or not 0.0 <= float(max_family_share) <= 1.0:
        raise ValueError('max_family_share must be between 0 and 1')
    if isinstance(max_repeated_assistant_turns, bool) \
            or not isinstance(max_repeated_assistant_turns, int) \
            or max_repeated_assistant_turns < 0:
        raise ValueError('max_repeated_assistant_turns must be a non-negative integer')

    issues = []
    unique_families = report.get('unique_families', 0)
    if unique_families < min_families:
        issues.append(f'unique_families={unique_families} below minimum {min_families}')
    concentration = report.get('diversity', {}).get('family_concentration_max_share', 1.0)
    if concentration > float(max_family_share):
        issues.append(
            f'family_concentration={concentration:.4f} above maximum {float(max_family_share):.4f}')
    repeated = report.get('repeated_assistant_turns', 0)
    if repeated > max_repeated_assistant_turns:
        issues.append(
            f'repeated_assistant_turns={repeated} above maximum {max_repeated_assistant_turns}')

    blocking_flags = {
        'invalid_messages', 'empty_conversation', 'single_message',
        'no_assistant_turn', 'no_user_turn', 'empty_turn',
    }
    flagged = {
        name: count for name, count in report.get('quality_flags', {}).items()
        if name in blocking_flags and count
    }
    if flagged:
        issues.append('blocking_quality_flags=' + ','.join(
            f'{name}:{flagged[name]}' for name in sorted(flagged)))
    return {
        'passed': not issues,
        'issues': issues,
        'policy': {
            'min_families': min_families,
            'max_family_share': float(max_family_share),
            'max_repeated_assistant_turns': max_repeated_assistant_turns,
            'blocking_quality_flags': sorted(blocking_flags),
        },
    }
