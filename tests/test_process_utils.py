"""Regression tests for process-tree cleanup in subprocess-based tests."""
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
import unittest

from .process_utils import run_command


@unittest.skipUnless(os.name == 'posix', 'requires POSIX process groups')
class ProcessUtilsTests(unittest.TestCase):
    def test_timeout_kills_grandchildren_not_only_the_direct_child(self):
        with TemporaryDirectory() as td:
            root = Path(td)
            marker = root / 'orphan-survived'
            detached_marker = root / 'detached-orphan-survived'
            ready = root / 'child-spawned'
            child = (
                'import sys, time; from pathlib import Path; '
                f'time.sleep(4); Path({str(marker)!r}).write_text("survived")'
            )
            detached_child = (
                'import sys, time; from pathlib import Path; '
                f'time.sleep(4); Path({str(detached_marker)!r}).write_text("survived")'
            )
            parent = (
                'import subprocess, sys, time; from pathlib import Path; '
                f'subprocess.Popen([sys.executable, "-c", {child!r}]); '
                f'subprocess.Popen([sys.executable, "-c", {detached_child!r}], start_new_session=True); '
                f'Path({str(ready)!r}).write_text("spawned"); time.sleep(30)'
            )
            with self.assertRaises(subprocess.TimeoutExpired):
                run_command([sys.executable, '-c', parent], text=True,
                            capture_output=True, timeout=2)
            self.assertTrue(ready.exists(), 'test child did not spawn before timeout')
            time.sleep(4.2)
            self.assertFalse(marker.exists(), 'timed-out command left a descendant running')
            self.assertFalse(detached_marker.exists(),
                             'timed-out command left a detached descendant running')


if __name__ == '__main__':
    unittest.main()
