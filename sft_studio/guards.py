"""Exact configured-secret and private/control content guards."""
from __future__ import annotations

import re


CONTROL = re.compile(r'<\||\|>|</?think>|\ufffd|[\x00-\x08\x0b-\x1f\ud800-\udfff]', re.I)
PRIVATE = re.compile(
    r'[\w.+-]+@[\w.-]+\.[a-zA-Z]{2,}'
    r'|(?<!\d)(?:09|\+886[- ]?9)\d{2}[- ]?\d{3}[- ]?\d{3}(?!\d)'
    r'|\b(?:sk-|gh[pousr]_|github_pat_|hf_|AIza)[a-zA-Z0-9_-]{12,}'
    r'|BEGIN [^\n]*PRIVATE KEY'
)


def content_errors(text):
    """Return non-sensitive categories for text that must not enter SFT data."""
    errors = []
    if not isinstance(text, str) or not text:
        errors.append('empty turn')
        return errors
    if CONTROL.search(text):
        errors.append('control token')
    if PRIVATE.search(text):
        errors.append('possible private data or credential')
    return errors


class SecretDetected(ValueError):
    def __init__(self, label, variable):
        self.label = label
        self.variable = variable
        super().__init__(f'configured credential {variable} detected in {label}; content withheld')


def _strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, bytes):
        yield value.decode('latin-1', errors='ignore')
    elif isinstance(value, dict):
        for key, item in value.items():
            yield from _strings(key)
            yield from _strings(item)
    elif isinstance(value, (list, tuple, set, frozenset)):
        for item in value:
            yield from _strings(item)


def find_configured_secret(value, secrets):
    """Return the environment variable name, never the configured key itself."""
    needles = [(name, configured) for name, configured in (secrets or {}).items() if configured]
    if not needles:
        return None
    for text in _strings(value):
        for name, configured in needles:
            if configured in text:
                return name
    return None


def assert_no_secrets(value, secrets, label):
    variable = find_configured_secret(value, secrets)
    if variable is not None:
        raise SecretDetected(label, variable)
