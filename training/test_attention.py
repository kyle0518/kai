"""SDPA dispatch and parity through real tiny Qwen3.5 CPU training, without Hub access."""
import json
import os
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from . import cli, train


class BackendOptions(unittest.TestCase):
    def test_automatic_and_explicit_backends(self):
        from .arguments import resolve_attention_backend
        for device, expected in [('cuda', 'sdpa'), ('cpu', 'eager'), ('tpu', 'eager')]:
            with self.subTest(device=device):
                self.assertEqual(resolve_attention_backend(device), expected)
                self.assertEqual(resolve_attention_backend(device, 'eager'), 'eager')
        self.assertEqual(resolve_attention_backend('cpu', 'sdpa'), 'sdpa')

    def test_train_flag_reaches_trainer(self):
        args = ['train','sft','--data','split','--output','runs/check','--device','cpu',
                '--model','Qwen/Qwen3.5-2B']
        with patch.object(train, 'run', side_effect=lambda params: params):
            effective = cli.main([*args,'--attention-backend','sdpa'])
        self.assertEqual(effective.attention_backend, 'sdpa')


@unittest.skipUnless(all(find_spec(p) for p in ('torch', 'transformers', 'peft')),
                     'requires training dependencies')
class AttentionTests(unittest.TestCase):
    def setUp(self):
        import torch
        from .test_sft import tiny_model

        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.snapshot = self.root/'tiny'
        self.enterContext(patch.dict(os.environ, HF_HUB_OFFLINE='1'))
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        tiny_model(self.snapshot)

    def test_padded_causal_sdpa_dispatch_loss_logits_and_gradients(self):
        import torch
        from torch.nn import functional as F
        from safetensors.torch import load_file, save_file
        from . import mtp, qwen
        from .architecture import apply_architecture

        config_file = self.snapshot/'config.json'
        config = json.loads(config_file.read_text())
        config['text_config'].update(mtp_num_hidden_layers=1, mtp_use_dedicated_embeddings=False)
        config_file.write_text(json.dumps(config), encoding='utf-8')
        stock = qwen.load_model(str(self.snapshot), dtype=torch.float32, attention_backend='eager')
        torch.manual_seed(1337)
        weights = {'mtp.'+key: val.contiguous()
                   for key,val in mtp.Predictor(stock.config).state_dict().items()}
        shard = next(self.snapshot.glob('*.safetensors'))
        save_file({**load_file(shard), **weights}, shard, metadata={'format':'pt'})

        device = torch.device('cpu')
        examples = [train.Example([1,7,8,9],[10,11,12,13,2]),
                    train.Example([1,7],[15,16,2])]
        inputs, labels = train.collate(examples, 0, device)
        self.assertTrue((inputs['attention_mask']==0).any())
        sdpa = F.scaled_dot_product_attention
        for variant in ('dense', 'loop', 'mtp'):
            measured = {}
            for backend in ('eager', 'sdpa'):
                with self.subTest(variant=variant, backend=backend):
                    net = qwen.load_model(str(self.snapshot), dtype=torch.float32, attention_backend=backend)
                    if variant == 'loop':
                        apply_architecture(net,'loop',[0,1])
                    elif variant == 'mtp':
                        mtp.enable(net, str(self.snapshot), None, .3)
                    net.train()
                    with patch.object(F, 'scaled_dot_product_attention', wraps=sdpa) as dispatcher:
                        with torch.no_grad():
                            logits = net(**inputs).logits[labels != -100]
                            changed = {**inputs, 'input_ids': inputs['input_ids'].clone()}
                            # With no future attention, changing the third supervised
                            # token's input cannot affect the first prediction.
                            changed['input_ids'][0, -1] = 21
                            causal_first = net(**changed).logits[0,0]
                            torch.testing.assert_close(logits[0], causal_first,
                                                       atol=2e-6, rtol=1e-4)
                        loss = train.loss_sum(net, examples, 0, device)
                        loss.backward()
                    if backend == 'eager':
                        dispatcher.assert_not_called()
                    else:
                        self.assertGreaterEqual(dispatcher.call_count, {'dense':3,'loop':6,'mtp':4}[variant])
                        self.assertTrue(any(call.kwargs.get('attn_mask') is not None
                                            for call in dispatcher.call_args_list))
                    names = ['model.layers.0.linear_attn.in_proj_qkv.weight',
                             'model.layers.1.self_attn.q_proj.weight','model.embed_tokens.weight']
                    if variant == 'mtp':
                        names.append('mtp.layers.0.self_attn.q_proj.weight')
                    grads = {key: dict(net.named_parameters())[key].grad for key in names}
                    self.assertTrue(all(g is not None and g.abs().sum().item() > 0 for g in grads.values()))
                    measured[backend] = (logits, loss.detach(), grads)
            torch.testing.assert_close(measured['sdpa'], measured['eager'], atol=2e-6, rtol=1e-4)

    def test_gdn_probe_requires_importable_kernel_packages(self):
        import sys
        import torch
        from . import qwen

        with patch.dict(sys.modules, {'causal_conv1d': None}):
            with self.assertRaisesRegex(RuntimeError, 'flash-linear-attention.*causal-conv1d'):
                qwen.probe_gdn_kernels(torch.device('cuda', 0), torch.bfloat16)

    def test_cpu_sdpa_training_records_backend(self):
        import io
        from contextlib import redirect_stdout
        with redirect_stdout(io.StringIO()):
            cli.main(['prepare','sft','--output',str(self.root/'split')])
            common = ['train','sft','--data',str(self.root/'split'),'--model',str(self.snapshot),
                      '--device','cpu','--attention-backend','sdpa','--gradient-accumulation','1']
            cli.main([*common,'--output',str(self.root/'one'),'--max-steps','1'])
            cli.main([*common,'--output',str(self.root/'two'),'--max-steps','2',
                      '--resume',str(self.root/'one/checkpoint.pt')])
            with self.assertRaisesRegex(ValueError, 'Resume mismatch'):
                cli.main([*common, '--attention-backend','eager','--output',str(self.root/'mismatch'),
                          '--max-steps','2','--resume',str(self.root/'one/checkpoint.pt')])
            cli.main(['train','qat','--data',str(self.root/'split'),'--model',str(self.snapshot),
                      '--device','cpu','--attention-backend','sdpa','--gradient-accumulation','1',
                      '--init-full',str(self.root/'two'),'--output',str(self.root/'qat'),'--max-steps','1'])
        qat_run = json.loads((self.root/'qat/run.json').read_text())
        self.assertEqual(qat_run['signature']['attention_backend'], 'sdpa')
        self.assertIn('quantization', qat_run['signature'])
        run = json.loads((self.root/'two/run.json').read_text())
        self.assertEqual(run['signature']['attention_backend'], 'sdpa')
        summary = json.loads((self.root/'two/summary.json').read_text())
        self.assertEqual((summary['start_step'],summary['step']),(1,2))


if __name__ == '__main__':
    unittest.main()
