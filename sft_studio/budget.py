"""Conservative token estimates and persistent OpenAI quota reservations.

Estimates are deliberately not presented as exact tokenizer output. The reserve is used
before uncached requests; provider-reported usage is reconciled after each response.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import ceil
import re
import threading

MESSAGE_OVERHEAD = 4
REQUEST_OVERHEAD = 12
OPENAI_QUOTA_LIMITS = {
    'astra_sol': 250000,
    'terra_luna': 2500000,
}


def openai_quota_group(model):
    """Map OpenAI model families to KAI's stable local quota policy."""
    name = str(model).strip().casefold()
    if re.search(r'(?<![a-z0-9])(astra|sol)(?![a-z0-9])', name):
        return 'astra_sol'
    if re.search(r'(?<![a-z0-9])(terra|luna)(?![a-z0-9])', name):
        return 'terra_luna'
    return None


def estimate_text_tokens(text):
    """Cheap language-independent estimate; CJK is weighted more than Latin text."""
    if not text:
        return 0
    cjk = sum(
        '\u3400' <= char <= '\u4dbf' or '\u4e00' <= char <= '\u9fff'
        or '\uf900' <= char <= '\ufaff' or '\u3040' <= char <= '\u30ff'
        for char in text
    )
    other = len(text) - cjk
    return max(1, ceil(cjk * 1.25 + other / 3.5))


def estimate_messages_tokens(messages):
    """Estimate a chat request; tests/preflight may supply _token_estimate placeholders."""
    total = 0
    for message in messages:
        override = message.get('_token_estimate')
        base = override if override is not None else estimate_text_tokens(message.get('content', ''))
        total += int(base) + MESSAGE_OVERHEAD
    return total


def request_reserve(input_estimate, max_output, safety_factor):
    """Tokens to hold before an uncached call, including its maximum output."""
    return ceil(input_estimate * safety_factor) + REQUEST_OVERHEAD + int(max_output)


def validate_usage(usage):
    """Return nonnegative, internally consistent provider usage or raise ValueError."""
    if not isinstance(usage, dict):
        raise ValueError('invalid provider token usage')
    result = {}
    for key in ('prompt_tokens', 'completion_tokens', 'total_tokens'):
        value = usage.get(key, 0)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError('provider token usage must be non-negative integers')
        result[key] = value
    if result['total_tokens'] < result['prompt_tokens'] + result['completion_tokens']:
        raise ValueError('provider total_tokens is smaller than prompt+completion')
    return result


class BudgetExceeded(ValueError):
    def __init__(self, snapshot, requested=0):
        self.snapshot = snapshot
        self.requested = requested
        super().__init__(
            f"token budget exhausted: group={snapshot.get('group', 'default')}, "
            f"used={snapshot['used']}, reserved={snapshot['reserved']}, "
            f"limit={snapshot['limit']}, requested={requested}"
        )


class TokenBudget:
    """Reserve in-flight work atomically so concurrent workers cannot overspend the plan."""

    def __init__(self, limit=None, *, safety_factor=2.0):
        if limit is not None and (isinstance(limit, bool) or not isinstance(limit, int) or limit < 1):
            raise ValueError('budget token limit must be a positive integer or null')
        if isinstance(safety_factor, bool) or not isinstance(safety_factor, (int, float)) \
                or not 1.0 <= safety_factor <= 5.0:
            raise ValueError('budget estimate_safety_factor must be between 1.0 and 5.0')
        self.limit = limit
        self.safety_factor = float(safety_factor)
        self.used = 0
        self.reserved = 0
        self.overrun = 0
        self.reserve_overrun = 0
        self.invalid_usage = 0
        self.exhausted = False
        self.condition = threading.Condition()

    def reserve(self, amount, provider=None, model=None):
        amount = int(amount)
        if amount < 0:
            raise ValueError('budget reservation cannot be negative')
        with self.condition:
            while True:
                if self.exhausted:
                    raise BudgetExceeded(self.snapshot(), amount)
                if self.limit is None:
                    self.reserved += amount
                    return amount
                # This request can never fit after in-flight reservations are released.
                if self.used + amount > self.limit:
                    self.exhausted = True
                    self.condition.notify_all()
                    raise BudgetExceeded(self.snapshot(), amount)
                if self.used + self.reserved + amount <= self.limit:
                    self.reserved += amount
                    return amount
                # Another request may release unused reserve; wait rather than fail early.
                self.condition.wait()

    def complete(self, reservation, usage):
        # Missing, negative, or inconsistent usage is never allowed to reduce spend.
        invalid = False
        try:
            actual = validate_usage(usage)['total_tokens']
            if actual == 0 and reservation:
                raise ValueError('provider returned zero usage for a paid request')
        except ValueError:
            actual = int(reservation)
            invalid = True
        with self.condition:
            if invalid:
                self.invalid_usage += 1
            self.reserved = max(0, self.reserved - int(reservation))
            self.used += actual
            if actual > reservation:
                self.reserve_overrun += actual - int(reservation)
                if self.limit is not None:
                    self.exhausted = True
            if self.limit is not None and self.used > self.limit:
                self.overrun = self.used - self.limit
                self.exhausted = True
            self.condition.notify_all()

    def release(self, reservation):
        """Release a reservation when no HTTP response was received."""
        with self.condition:
            self.reserved = max(0, self.reserved - int(reservation))
            self.condition.notify_all()

    def snapshot(self):
        with self.condition:
            remaining = None if self.limit is None else max(0, self.limit - self.used - self.reserved)
            return {
                'limit': self.limit, 'used': self.used, 'reserved': self.reserved,
                'remaining': remaining, 'overrun': self.overrun, 'exhausted': self.exhausted,
                'reserve_overrun': self.reserve_overrun, 'invalid_usage': self.invalid_usage,
                'estimate_safety_factor': self.safety_factor,
            }


@dataclass(frozen=True)
class QuotaReservation:
    amount: int
    group: str | None
    reservation_id: str | None = None


class OpenAIQuotaBudget:
    """Persistent, cross-run OpenAI quotas backed by the workspace SQLite ledger."""

    def __init__(self, limits, store, *, safety_factor=2.0):
        if set(limits) != set(OPENAI_QUOTA_LIMITS):
            raise ValueError('OpenAI quota limits must define astra_sol and terra_luna')
        for group, limit in limits.items():
            if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
                raise ValueError(f'OpenAI quota {group} must be a positive integer')
        if isinstance(safety_factor, bool) or not isinstance(safety_factor, (int, float)) \
                or not 1.0 <= safety_factor <= 5.0:
            raise ValueError('budget estimate_safety_factor must be between 1.0 and 5.0')
        self.limits = dict(limits)
        self.store = store
        self.safety_factor = float(safety_factor)

    def reserve(self, amount, provider=None, model=None):
        amount = int(amount)
        if amount < 0:
            raise ValueError('budget reservation cannot be negative')
        if provider != 'openai':
            return QuotaReservation(amount, None)
        group = openai_quota_group(model)
        if group is None:
            raise ValueError(f'OpenAI model is not covered by a quota group: {model}')
        reservation_id = self.store.reserve_quota(group, amount, self.limits[group])
        return QuotaReservation(amount, group, reservation_id)

    def complete(self, reservation, usage):
        if reservation.group is not None:
            self.store.settle_quota(reservation.reservation_id)

    def release(self, reservation):
        if reservation.group is not None:
            self.store.settle_quota(reservation.reservation_id)

    def snapshot(self):
        return {
            'provider': 'openai',
            'groups': self.store.quota_status(self.limits),
            'estimate_safety_factor': self.safety_factor,
        }
