"""Real torchrun with two Gloo ranks, no CUDA, network, or downloaded fixtures."""
from importlib.util import find_spec
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from .test_sft import tiny_model

ENTRY = Path(__file__).resolve().parents[1] / 'kai'


@unittest.skipUnless(all(find_spec(p) for p in ('torch','transformers','peft')), 'requires training dependencies')
class DDPTests(unittest.TestCase):
    def test_two_ranks_match_global_batch_and_resume_through_empty_tail(self):
        import torch
        root = Path(self.enterContext(TemporaryDirectory()))
        tiny_model(root / 'tiny')
        def command(*args):
            result = subprocess.run([sys.executable, str(ENTRY), *args], cwd=root, text=True,
                env={**os.environ, 'HF_HUB_OFFLINE':'1', 'OMP_NUM_THREADS':'1', 'MKL_NUM_THREADS':'1'},
                capture_output=True, timeout=180)
            self.assertEqual(result.returncode, 0, (result.stdout + result.stderr)[-5000:])
        rows = [dict(instruction=q, output=a) for q,a in [
            ('你好', '你好！'), ('早安', '早安，祝你有美好的一天！'), ('明天見', '再見。'),
            ('今天？', '今天！'), ('晚安！', '晚安，明天見。'), ('我想問你', '你好。')]]
        (root/'dialogs.json').write_text(json.dumps(rows), encoding='utf-8')
        command('prepare','sft','--input','dialogs.json','--reviewed','--output','split','--license','test')
        base = ['train','sft','--model','tiny','--data','split','--device','cpu','--batch-size','1']
        ddp = ['--nproc','2','--gradient-accumulation','2']
        command(*base, *ddp, '--max-steps','1','--output','one')
        command(*base, *ddp, '--max-steps','2','--output','both')
        command(*base, *ddp, '--max-steps','2','--resume','one/checkpoint.pt','--output','resumed')
        command(*base, '--max-steps','2','--gradient-accumulation','4','--output','single')
        def log(name):
            return [json.loads(s) for s in (root/name/'metrics.jsonl').read_text().splitlines()]
        a,b=log('both'),log('single')
        self.assertEqual(len(a),2)
        self.assertTrue(all(x > 0 for x in a[0]['supervised_tokens_per_rank']))
        self.assertGreater(a[1]['supervised_tokens_per_rank'][0],0)
        self.assertEqual(a[1]['supervised_tokens_per_rank'][1],0)
        for sharded, serial in zip(a,b,strict=True):
            self.assertEqual(sum(sharded['supervised_tokens_per_rank']),serial['supervised_tokens'])
            self.assertAlmostEqual(sharded['loss'],serial['loss'],places=4)
        def weights(name):
            return torch.load(root/name/'checkpoint.pt',weights_only=True,map_location='cpu')['full']
        reference,resumed,single=weights('both'),weights('resumed'),weights('single')
        for key in reference:
            torch.testing.assert_close(reference[key],resumed[key],atol=0,rtol=0)
            torch.testing.assert_close(reference[key],single[key],atol=2e-5,rtol=1e-4)
        self.assertEqual(log('resumed')[0]['step'],2)
        info=json.loads((root/'both/run.json').read_text())
        self.assertEqual((info['hardware']['backend'],info['signature']['world_size']),('gloo',2))


if __name__ == '__main__':
    unittest.main()
