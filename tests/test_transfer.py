"""CPT window coverage."""
import unittest

from training import cpt


class CorpusTests(unittest.TestCase):
    def test_supervises_every_token_exactly_once(self):
        for limit in (2, 3, 5, 16):
            tokens = [0, 1, 2, 3, 4, 5, 0]
            chunks = list(cpt.windows(tokens, limit))
            self.assertTrue(all(2 <= len(c) <= limit for c in chunks))
            self.assertEqual([t for chunk in chunks for t in chunk[1:]], tokens[1:])
            for a, b in zip(chunks[:-1], chunks[1:]):
                self.assertEqual(a[-1], b[0])
