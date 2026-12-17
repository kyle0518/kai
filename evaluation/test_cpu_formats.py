"""Regression checks for CPU measurements and visible-answer failures."""
import io
from unittest import TestCase
from unittest.mock import patch

from .cpu_formats import Server, cases


class CPUFormatTests(TestCase):
    def test_no_text_is_recorded_as_incorrect(self):
        server = Server(None, 1234, 'q4', 123)
        with patch.object(server, 'chat', return_value=('', {'predicted_n': 3}, None, .012)), \
                patch.object(server, 'record') as record:
            server.quality()
        self.assertEqual(record.call_count, len(list(cases())))
        for call in record.call_args_list:
            self.assertTrue(call.kwargs['empty'])
            self.assertFalse(call.kwargs['exact'])
            self.assertIsNone(call.kwargs['first'])

    def test_timing_is_mandatory_even_for_an_empty_answer(self):
        server = Server(None, 1234, 'q4', 123)
        stream = b'data: {"choices":[{"delta":{"content":null}}]}\n'
        with patch.object(server, 'request', return_value=io.BytesIO(stream)):
            with self.assertRaisesRegex(RuntimeError, 'missing llama.cpp timing'):
                server.chat([], 4, False)
        stream += b'data: {"choices":[],"timings":{"predicted_n":4}}\ndata: [DONE]\n'
        with patch.object(server, 'request', return_value=io.BytesIO(stream)):
            answer, timing, first, _ = server.chat([], 4, False)
        self.assertEqual((answer, timing, first), ('', {'predicted_n': 4}, None))
