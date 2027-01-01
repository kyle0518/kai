"""Real binary digests and version guards on Python 3.10 and newer."""
import argparse
import hashlib
import io
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from types import SimpleNamespace

from training import fetch_web, stdlib_compat, container_runtime


class StdlibCompatibilityTests(unittest.TestCase):
    def test_fallback_matches_sha256_for_full_and_partial_streams(self):
        data = bytes(range(256)) * 8193
        expected = hashlib.sha256(data).hexdigest()
        stream = io.BytesIO(data)
        # Exercise the fallback even on Python versions with file_digest.
        native = getattr(hashlib, 'file_digest', None)
        if native is not None:
            with patch.object(hashlib, 'file_digest', native):
                self.assertEqual(stdlib_compat.file_digest(stream, 'sha256').hexdigest(), expected)
            # Temporarily remove the native API to exercise the exact 3.10 path.
            with patch.dict(hashlib.__dict__):
                del hashlib.file_digest
                self.assertEqual(stdlib_compat.file_digest(io.BytesIO(data), 'sha256').hexdigest(), expected)
                stream = io.BytesIO(data)
                stream.seek(17)
                self.assertEqual(stdlib_compat.file_digest(stream, 'sha256').hexdigest(),
                                 hashlib.sha256(data[17:]).hexdigest())
        else:
            self.assertEqual(stdlib_compat.file_digest(stream, 'sha256').hexdigest(), expected)
            stream = io.BytesIO(data)
            stream.seek(17)
            self.assertEqual(stdlib_compat.file_digest(stream, 'sha256').hexdigest(),
                             hashlib.sha256(data[17:]).hexdigest())

    def test_fetch_checks_large_file_exactly(self):
        with TemporaryDirectory() as directory:
            file = Path(directory) / 'raw.txt'
            data = b'raw corpus' * 200000
            file.write_bytes(data)
            self.assertEqual(fetch_web.digest(file), hashlib.sha256(data).hexdigest())

    def test_fetch_rejects_corrupt_local_payload_before_publication(self):
        data = b'expected local corpus'
        expected = hashlib.sha256(data).hexdigest()
        with TemporaryDirectory() as directory:
            raw = Path(directory)
            name = '0001.jsonl.zst'
            final = raw / name
            part = raw / (name + '.part')
            with (patch.object(fetch_web, 'RAW', raw),
                  patch.object(fetch_web.shutil, 'disk_usage', return_value=SimpleNamespace(free=6 * 2**30)),
                  patch.object(fetch_web, 'fetch', side_effect=lambda _, dest: dest.write_bytes(b'corrupt'))):
                with self.assertRaisesRegex(ValueError, name):
                    fetch_web.download((name, expected))
                self.assertFalse(final.exists())
                self.assertTrue(part.exists())
            with (patch.object(fetch_web, 'RAW', raw),
                  patch.object(fetch_web.shutil, 'disk_usage', return_value=SimpleNamespace(free=6 * 2**30)),
                  patch.object(fetch_web, 'fetch', side_effect=lambda _, dest: dest.write_bytes(data))):
                fetch_web.download((name, expected))
                self.assertEqual(final.read_bytes(), data)
                self.assertFalse(part.exists())

    def test_python_minimum_without_dependency_changes(self):
        parser = argparse.ArgumentParser()
        with patch.object(sys, 'version_info', (3, 10, 12)):
            container_runtime.check_python(parser)
        with patch.object(sys, 'version_info', (3, 9, 19)), self.assertRaises(SystemExit):
            container_runtime.check_python(parser)
