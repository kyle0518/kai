"""Score raw model outputs locally. Never infer a correct answer from an empty response."""
import re
from decimal import Decimal
from string import ascii_uppercase

CHOICE = ('mmlu', 'ceval', 'truthfulqa')


class OverBudget(Exception):
    """The rendered prompt and the requested answer would exceed the window."""


def candidates(req):
    name = req['id'].split(':')[0]
    if name == 'kai_memory':
        return ['ALPHA', 'BRAVO', 'UNKNOWN']
    if name not in (*CHOICE, 'kai_basic'):
        return []
    # Some MMLU question stems have list markers of their own.
    matches = re.findall(r'^([A-Z])\. ', req['turns'][0], re.M)
    labels = matches if name == 'truthfulqa' else matches[-4:]
    if not 2 <= len(labels) <= 26 or ''.join(labels) != ascii_uppercase[:len(labels)]:
        raise ValueError('Invalid options in ' + req['id'])
    return labels


def number(text):
    # GSM8K: require a final number after ####, or a bare numerical answer.
    final = text.rsplit('####', 1)[-1].strip()
    if re.fullmatch(r'[+-]?(?:\d+|\d{1,3}(?:,\d{3})+)(?:\.\d+)?', final):
        return str(Decimal(final.replace(',', '')).normalize())
    return None


def grade_output(req, grade, result):
    target = grade['target']
    method = grade['method']
    record = dict(id=req['id'], group=grade['group'], **result)
    ll = result['likelihood']
    if ll:
        if target not in ll['logp']:
            raise ValueError(f"Invalid reference for {req['id']}")
        ll['correct'] = ll['prediction'] == target
        ll['target_logp'] = ll['logp'][target]
    if not result['answers']:
        return record
    answer = result['answers'][-1].strip()
    if method in ('letter', 'exact'):
        valid = answer in candidates(req)
        record.update(generated_correct=answer == target, format_valid=valid)
    elif method == 'number':
        predicted = number(answer)
        if number(target) is None:
            raise ValueError('Invalid GSM8K answer key')
        record.update(generated_correct=predicted == number(target), format_valid=predicted is not None)
    elif method == 'ruler':
        words = set(re.findall(r'\w+', answer.casefold()))
        hits = sum(t.casefold() in words for t in target)
        record.update(generated_correct=hits == len(target), recall=hits / len(target))
    else:
        # Open responses and instruction compliance require separate evaluators.
        record['review'] = method
    return record
