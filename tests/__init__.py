"""Offline tests for the KAI CLI, model, training, and evaluation."""
import unittest


# Tests use the standard unittest helper introduced in CPython 3.11. Keep
# identical cleanup semantics on the supported CPython 3.10 test profile.
# Production code never imports this package.
if not hasattr(unittest.TestCase, 'enterContext'):
    def _enter_context(self, context):
        cls = type(context)
        result = cls.__enter__(context)
        self.addCleanup(cls.__exit__, context, None, None, None)
        return result

    unittest.TestCase.enterContext = _enter_context


if not hasattr(unittest.TestCase, 'enterClassContext'):
    def _enter_class_context(cls, context):
        manager_type = type(context)
        result = manager_type.__enter__(context)
        cls.addClassCleanup(manager_type.__exit__, context, None, None, None)
        return result

    unittest.TestCase.enterClassContext = classmethod(_enter_class_context)


# contextlib.chdir was also introduced in 3.11. Mirror its re-entrant
# context-manager behavior for tests importing it on 3.10.
import contextlib
import os

if not hasattr(contextlib, 'chdir'):
    class _Chdir(contextlib.AbstractContextManager):
        def __init__(self, path):
            self.path = path
            self._old_cwd = []

        def __enter__(self):
            previous = os.getcwd()
            os.chdir(self.path)
            self._old_cwd.append(previous)

        def __exit__(self, *exc_info):
            os.chdir(self._old_cwd.pop())

    contextlib.chdir = _Chdir
