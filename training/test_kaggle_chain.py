"""Integration: unpack the real private notebooks and replay their CLI commands on CPU.

The backend preflight and GPU selector are substituted. No Kaggle account, API
calls, external checkpoints or paid resources are used.
"""
from contextlib import redirect_stdout
from importlib.util import find_spec
import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from . import kaggle_cli as cli, kaggle_job as job
from .test_sft import tiny_model


def two_answer_snapshot(folder):
    """Fit a tiny synthetic policy with two likely numbers, not a language benchmark."""
    import torch
    from . import qwen
    tiny_model(folder)
    model = qwen.load_model(str(folder), dtype=torch.float32)
    tok = qwen.load_tokenizer(str(folder))
    # Tiny random policies almost never sample both a correct answer and EOS.
    # Give this one a noisy binary prior on a separate prompt, not a test answer key.
    prompt = qwen.render_prompt(tok, [{'role': 'user', 'content': '請猜一個數字。'}])
    prefix = tok.encode(prompt, add_special_tokens=False)
    examples = torch.tensor([prefix + tok.encode(x, add_special_tokens=False) + [tok.eos_token_id]
                             for x in ('7', '8')])
    labels = examples.clone()
    labels[:, :len(prefix)] = -100
    opt = torch.optim.AdamW(model.parameters(), lr=.02)
    for _ in range(30):
        opt.zero_grad(set_to_none=True)
        loss = model(input_ids=examples, labels=labels, use_cache=False).loss
        loss.backward()
        opt.step()
    model.save_pretrained(folder)


@unittest.skipUnless(all(find_spec(p) for p in ('torch', 'transformers', 'peft')),
                     'install training/requirements-sft.txt plus PyTorch')
class StageChainTests(unittest.TestCase):
    def test_cpt_sft_rl_qat_offline(self):
        self.replay('rslora')

    def test_full_loop_cpt_sft_rl_qat_offline(self):
        self.replay('full')

    def replay(self, method):
        whole = method == 'full'
        key = 'checkpoint_sha256' if whole else 'adapter_sha256'
        root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(redirect_stdout(io.StringIO()))
        self.enterContext(patch.dict(os.environ, {'HF_HUB_OFFLINE': '1', 'OMP_NUM_THREADS': '1'}))
        for folder in ('input', 'temp', 'working'):
            (root / folder).mkdir()
        two_answer_snapshot(root / 'input/tiny')
        previous = None
        last_hash = None
        real_subprocess = job.subprocess.run

        for stage in ('cpt', 'sft', 'rl', 'qat'):
            slug, folder = f'kai-{stage}', root / f'upload-{stage}'
            argv = ['build', '--kernel', 'owner/' + slug, '--stage', stage, '--output', str(folder),
                    '--offline', '--no-install', '--model', '/kaggle/input/tiny',
                    '--dataset-source', 'owner/tiny-model', '--max-length', '512']
            if not whole:
                argv.extend(['--method', method])
            elif stage == 'cpt':
                argv.extend(['--architecture', 'loop', '--architecture-layers', '0,1'])
            elif stage == 'sft':
                argv.append('--evaluate')
            if stage == 'rl':
                argv.extend(['--group-size', '12', '--max-new-tokens', '6'])
            if previous:
                argv.extend(['--from-kernel', 'owner/' + previous])
            cli.main(argv)
            contents = json.loads((folder / cli.CODE_FILE).read_text(encoding='utf-8'))
            code = ''.join(contents['cells'][1]['source'])

            def run_extracted(command, cwd, env, check):
                cfg = job.read_settings(Path(command[-1]))
                for key in ('model', 'output'):
                    cfg[key] = cfg[key].replace('/kaggle/', str(root) + '/')
                cfg = job.normalize_settings(cfg, root)

                def cpu_execute(command, env):
                    args = list(map(str, command))
                    if '--device' in args:
                        args[args.index('--device') + 1] = 'cpu'
                    if 'evaluation.sft' in args:
                        args.extend(['--max-new-tokens', '1'])
                    real_subprocess(args, cwd=cwd, env=env, check=True)

                with patch.object(job, 'preflight'), patch.object(job, 'execute', side_effect=cpu_execute):
                    record = job.run(cfg, root)
                self.assertEqual(record['status'], 'complete')

            with patch('subprocess.run', side_effect=run_extracted):
                exec(compile(code, 'generated.ipynb', 'exec'), {})
            result = root / 'working' / slug
            signature = job.read_settings(result / 'train/run.json')['signature']
            self.assertEqual(signature['stage'], stage)
            if last_hash is not None:
                self.assertEqual(signature['parent'][key], last_hash)
            summary = job.read_settings(result / 'train/summary.json')
            self.assertNotEqual(summary[key], last_hash)
            last_hash = summary[key]
            self.assertEqual(signature['method'], method)
            if whole:
                self.assertEqual(signature['architecture']['architecture'], 'loop')
                self.assertEqual(signature['loop_init'], 'damped')
                self.assertFalse((result / 'train/adapter').exists())
                self.assertTrue((result / 'train/checkpoint.pt').is_file())
                if stage == 'sft':
                    report = job.read_settings(result / 'eval/summary.json')
                    self.assertEqual(set(report['metrics']), {'base', 'full'})
            if stage == 'rl':
                metrics = (result / 'train/metrics.jsonl').read_text().splitlines()
                updated = [json.loads(line) for line in metrics if 'policy_loss' in line]
                self.assertEqual(len(updated), 1)
                self.assertTrue(0 < updated[0]['exact'] < 1)
                self.assertGreater(updated[0]['grad_norm'], 0)
            (root / 'input' / slug).mkdir()
            result.rename(root / 'input' / slug / slug)
            previous = slug
