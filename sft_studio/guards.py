"""Exact configured-secret detection without including secret values in errors."""
from __future__ import annotations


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
