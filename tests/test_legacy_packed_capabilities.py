"""Fail closed on the legacy HF packed-GDN adapter without accessing a GPU."""
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from kai_model import varlen_gdn, varlen_attention


class LegacyPackedCapabilities(unittest.TestCase):
    def test_missing_hf_wrapper_is_unavailable_even_if_local_kernel_apis_are_present(self):
        ops = SimpleNamespace(
            causal_conv1d_fn=lambda *args, **kwargs: None,
            torch_chunk_gated_delta_rule=lambda *args, **kwargs: None,
        )
        packages = {
            'causal_conv1d': SimpleNamespace(causal_conv1d_fn=lambda seq_idx: None),
            'fla.ops.gated_delta_rule': SimpleNamespace(
                chunk_gated_delta_rule=lambda cu_seqlens, cu_seqlens_cpu, initial_state: None),
        }
        with (patch.dict(sys.modules, packages),
              patch.object(torch.cuda, 'is_available', return_value=True),
              patch.object(varlen_gdn, '_validate_module'),
              patch.object(varlen_gdn, '_ops', return_value=ops),
              patch.object(varlen_gdn, '_probe_conv', side_effect=AssertionError('GPU probe must not start'))):
            for execute in (False, True):
                with self.subTest(execute=execute):
                    report = varlen_gdn.probe(object(), 'cuda:0', torch.bfloat16,
                                              training=True, _execute=execute)
                    self.assertFalse(report['available'])
                    self.assertFalse(report['validated'])
                    self.assertIn('lacks causal_conv1d_forward', report['reason'])
                    self.assertIn('segmented', report['reason'])

            # The primary wrapper remains eligible for preflight; this is
            # deliberately unvalidated rather than a claim of GPU execution.
            ops.causal_conv1d_forward = lambda *args, **kwargs: None
            report = varlen_gdn.probe(object(), 'cuda:0', torch.bfloat16,
                                      training=True, _execute=False)
            self.assertTrue(report['available'])
            self.assertEqual(report['support'], 'unvalidated')

    def test_legacy_packed_attention_auto_and_native_respect_adapter_pin(self):
        module = SimpleNamespace(
            config=SimpleNamespace(_attn_implementation='flash_attention_2',
                                   num_attention_heads=2, num_key_value_heads=1),
            head_dim=16)
        with patch.object(varlen_attention, 'version', return_value='5.20.2'):
            module.kai_varlen_attention_backend = 'auto'
            automatic = varlen_attention._inspect(module, 'cuda:0', torch.bfloat16, training=True)
            self.assertFalse(automatic.native_available)
            self.assertEqual(automatic.backend, varlen_attention.SEGMENTED_BACKEND)
            module.kai_varlen_attention_backend = 'native'
            explicit = varlen_attention._inspect(module, 'cuda:0', torch.bfloat16, training=True)
            self.assertFalse(explicit.native_available)
            self.assertIsNone(explicit.backend)
            self.assertIn('5.27.1', explicit.reason)
