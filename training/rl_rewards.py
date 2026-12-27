"""Offline RLVR verifiers and aggregate rollout diagnostics. Never evaluate model code."""
from collections import Counter
from decimal import Decimal, InvalidOperation
import json
from typing import NamedTuple


class Verdict(NamedTuple):
    reward: int
    ended: bool
    reason: str


def _unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError('duplicate key')
    return obj


def _invalid_constant(_):
    raise ValueError('invalid number')


def parse_object(text):
    # Keep integer and decimal tokens distinct. Decimal avoids rounding two
    # different long JSON numbers to the same binary float.
    try:
        value = json.loads(text, object_pairs_hook=_unique, parse_constant=_invalid_constant,
                           parse_float=Decimal)
        if not isinstance(value, dict):
            raise ValueError('expected an object')
        pending = [value]
        while pending:
            item = pending.pop()
            if isinstance(item, dict):
                pending.extend(item.keys())
                pending.extend(item.values())
            elif isinstance(item, list):
                pending.extend(item)
            elif isinstance(item, str):
                item.encode('utf-8')  # reject unpaired escaped surrogates
        return value
    except (TypeError, ValueError, InvalidOperation, RecursionError) as exc:
        raise ValueError('Expected one strict JSON object with unique keys') from exc


def _compare(actual, expected):
    pending = [(actual, expected)]
    wrong_value = False
    while pending:
        left, right = pending.pop()
        if type(left) is not type(right):  # Python considers True == 1 == 1.0
            return 'type'
        if isinstance(left, dict):
            if left.keys() != right.keys():
                return 'fields'
            pending.extend((left[k], right[k]) for k in right)
        elif isinstance(left, list):
            if len(left) != len(right):
                return 'length'
            pending.extend(zip(left, right, strict=True))
        elif left != right:
            wrong_value = True
    return 'wrong' if wrong_value else 'correct'


def check_reference(expected, verifier):
    if verifier == 'json':
        parse_object(expected)
    elif verifier != 'exact':
        raise ValueError('Unknown RL verifier')


def judge(text, expected, verifier='exact'):
    """Report a machine-readable reason. A broken reference is always fatal."""
    if verifier == 'exact':
        return 'correct' if text.strip() == expected else 'wrong'
    if verifier != 'json':
        raise ValueError('Unknown RL verifier')
    reference = parse_object(expected)
    try:
        answer = parse_object(text)
    except ValueError:
        return 'format'
    return _compare(answer, reference)


def grade(tok, tokens, expected, verifier='exact'):
    if not tokens or tokens[-1] not in (tok.eos_token_id, tok.pad_token_id):
        return Verdict(0, False, 'truncated')
    forbidden = set(tok.all_special_ids)
    size = len(tok)
    if any(t in forbidden or not 0 <= t < size for t in tokens[:-1]):
        return Verdict(0, True, 'invalid_token')
    text = tok.decode(tokens[:-1], skip_special_tokens=False, clean_up_tokenization_spaces=False)
    if '\ufffd' in text:
        return Verdict(0, True, 'invalid_token')
    reason = judge(text, expected, verifier)
    return Verdict(int(reason == 'correct'), True, reason)


def group_metrics(samples, verdicts):
    counts = Counter(v.reason for v in verdicts)
    good = counts['correct']
    n = len(samples)
    outcome = 'all_correct' if good == n else 'all_wrong' if not good else 'mixed'
    return dict(outcome=outcome, exact=good / n, ended=1 - counts['truncated'] / n,
                sampled_tokens=sum(map(len, samples)), outcomes=dict(counts),
                unique_samples=len({tuple(tokens) for tokens in samples}))


class RolloutStats:
    """Only aggregate counts go into the report, never prompts or generated text."""
    def __init__(self):
        self.groups = Counter()
        self.outcomes = Counter()
        self.tokens = self.skipped_tokens = self.unique = 0

    def add(self, metrics):
        outcome = metrics['outcome']
        self.groups[outcome] += 1
        self.outcomes.update(metrics['outcomes'])
        self.tokens += metrics['sampled_tokens']
        self.unique += metrics['unique_samples']
        if outcome != 'mixed':
            self.skipped_tokens += metrics['sampled_tokens']

    def report(self):
        groups = sum(self.groups.values())
        samples = sum(self.outcomes.values())
        return dict(groups=groups, all_correct=self.groups['all_correct'],
                    all_wrong=self.groups['all_wrong'], mixed=self.groups['mixed'],
                    all_correct_fraction=self.groups['all_correct'] / groups if groups else None,
                    all_wrong_fraction=self.groups['all_wrong'] / groups if groups else None,
                    mixed_fraction=self.groups['mixed'] / groups if groups else None,
                    samples=samples, outcomes=dict(self.outcomes),
                    correct_fraction=self.outcomes['correct'] / samples if samples else None,
                    truncated_fraction=self.outcomes['truncated'] / samples if samples else None,
                    unique_fraction=self.unique / samples if samples else None,
                    mean_answer_tokens=self.tokens / samples if samples else None,
                    sampled_tokens=self.tokens, equal_reward_tokens=self.skipped_tokens,
                    equal_reward_token_fraction=self.skipped_tokens / self.tokens if self.tokens else None)
