"""Conservative check for the print-run task using only visible user facts."""
import re
import unicodedata

from .dialogue import opening_text


# Only accept explicit, unambiguous integer quantities. Other wording is
# left to the human reviewer, including new charges and conditional offers.
_NUM = r'([0-9]{1,7}|[零〇一二兩三四五六七八九十百千]{1,9})'
_DIGITS = {c: i for i, c in enumerate('零一二三四五六七八九')}
_DIGITS.update({'兩': 2, '〇': 0})
_UNITS = {'千': 1000, '百': 100, '十': 10}


def _integer(value):
    if value.isascii():
        return int(value)
    total, digit, last = 0, None, 10000
    for char in value:
        if char in _DIGITS:
            if digit not in (None, 0):
                return None
            digit = _DIGITS[char]
        else:
            unit = _UNITS[char]
            implicit_one = char == '十' and not total and digit is None
            if unit >= last or (not digit and not implicit_one):
                return None
            total += (digit or 1) * unit
            last, digit = unit, None
    if digit and 10 < last < 10000 and '零' not in value and '〇' not in value:
        return None  # 一百二 could mean 102 or 120
    return total + (digit or 0)


def _compact(text):
    return ''.join(unicodedata.normalize('NFKC', text).split())


def _minimum(clauses):
    copies = unit = fee = gifts = None
    for clause in clauses:
        if re.fullmatch(r'(?:先)?幫我算(?:一下)?總額(?:好嗎)?|等一下|(?:贈送數|送的數量)不變', clause):
            continue
        if match := re.fullmatch(r'(?:要印|印|改印|改成印|印量(?:改成|改為|增加到))' + _NUM + '本', clause):
            copies = _integer(match[1])
        elif match := re.fullmatch(r'每本(?:成本)?' + _NUM + '元', clause):
            if unit is not None:
                return None
            unit = _integer(match[1])
        elif match := re.fullmatch(r'(?:另外)?(?:有一筆|加上)?' + _NUM + '元的?製版費', clause):
            if fee is not None:
                return None
            fee = _integer(match[1])
        elif match := re.fullmatch(r'製版費(?:是|為)?' + _NUM + '元', clause):
            if fee is not None:
                return None
            fee = _integer(match[1])
        elif match := re.fullmatch(r'(?:其中)?(?:有)?' + _NUM + '本(?:要)?(?:送人|贈送|送出去)', clause):
            gifts = _integer(match[1])
        elif match := re.fullmatch(r'(?:還是|其中|一樣|改成)?(?:要)?(?:贈送|送)' + _NUM + '本', clause):
            gifts = _integer(match[1])
        else:
            return None
    if None in (copies, unit, fee, gifts) or copies <= gifts:
        return None
    count = copies - gifts
    return (copies * unit + fee + count - 1) // count


def check_print_price(turns):
    """Return (error, warning) for a final minimum-price question."""
    users = [m['content'] for m in turns if m['role'] == 'user']
    opening = opening_text(users[0])
    if '製版費' not in opening or '每本' not in opening:
        return None, None
    users[0] = opening
    clauses = [c for text in users for c in re.split(r'[,。!?、;]+', _compact(text)) if c]
    if not clauses or not re.search(r'打平|不(?:會)?虧|回本', clauses[-1]):
        return None, None
    question = clauses.pop()
    warning = 'print_price_unverified: 請人工核對印量、贈送數、費用及最低售價'
    if not re.fullmatch(r'(?:那|請問)?(?:其餘|剩下的)?每本(?:至少|最低)(?:要)?(?:收|賣)多少'
                        r'(?:整數)?(?:元|錢)?才(?:能|可以)?(?:打平|不(?:會)?虧(?:錢)?|回本)', question):
        return None, warning
    expected = _minimum(clauses)
    if expected is None:
        return None, warning
    answer = _compact(turns[-1]['content']).replace('**', '').rstrip('。!！')
    # Do not treat intermediate calculations or a negated price as the conclusion.
    answer = re.split(r'[,。;](?=所以每本|因此每本|每本至少|答案是)', answer)[-1]
    match = re.fullmatch(r'(?:所以|因此|答案是)?(?:每本)?(?:至少|最低)?(?:要)?(?:收|賣|售價為)?'
                         + _NUM + r'元(?:就能打平|才能打平|才不會虧|才能回本)?', answer)
    actual = _integer(match[1]) if match else None
    if actual is None:
        return None, f'{warning}（依使用者條件應為 {expected} 元）'
    if actual != expected:
        return f'print_price_mismatch: 最低售價應為 {expected} 元，回答為 {actual} 元', None
    return None, None
