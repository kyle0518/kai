"""Optional real ipykernel witness for the public %kai CLI relay (CPU fixtures)."""
import importlib.util
import os
from pathlib import Path
import shlex
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

KERNEL_AVAILABLE = all(importlib.util.find_spec(name) is not None
                       for name in ('ipykernel', 'jupyter_client'))

# Loaded only in the CLI subprocess, leaving the Notebook magic, CLI dispatch,
# rank-zero formatter, subprocess transport and kernel publishing unchanged.
# No model, weights, GPU, distributed communication or network is needed.
FIXTURE = '''
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

if os.environ.get('KAI_NOTEBOOK_PROGRESS') == 'events':
    from training import cli
    from training.data_progress import DataProgress
    from training.progress import option
    original = cli.import_module
    os.environ.update(LOCAL_RANK='0', RANK='0')

    def train(flags, *, stage, prog):
        output = Path(option(flags, '--output'))
        output.mkdir()
        (output / 'run.json').write_text(json.dumps(dict(stop_step=3)))
        print('rank 0 initialization', flush=True)
        print('rank 1 warning before updates', file=sys.stderr, flush=True)
        with DataProgress('Prepare fixture', 1, enabled=True) as preparation:
            preparation.advance()
        print(json.dumps(dict(step=1, loss=2., seconds=1.)), flush=True)
        print('rank 1 validation diagnostic', file=sys.stderr, flush=True)
        print('checkpoint diagnostic', flush=True)
        if '--fixture-fail' in flags:
            raise RuntimeError('fixture failed after step one')
        print(json.dumps(dict(step=2, loss=1.8, seconds=1.)), flush=True)
        print(json.dumps(dict(step=3, loss=1.5, seconds=1.)), flush=True)
        print(json.dumps(dict(step=3, validation_loss_before=2., validation_loss_after=1.5)), flush=True)

    cli.import_module = lambda name: (SimpleNamespace(main=train) if name == 'training.train' else original(name))
'''


@unittest.skipUnless(KERNEL_AVAILABLE, 'optional ipykernel and jupyter_client not installed')
class RealNotebookKernelTests(unittest.TestCase):
    def test_magic_training_keeps_live_footer_and_failure_diagnostics(self):
        from ipykernel.inprocess.manager import InProcessKernelManager

        repo = Path(__file__).resolve().parents[1]
        with TemporaryDirectory(prefix='kai kernel fixture ') as temp:
            fixture = Path(temp)
            (fixture / 'sitecustomize.py').write_text(FIXTURE, encoding='utf-8')
            env = dict(os.environ, PYTHONPATH=os.pathsep.join(
                [str(fixture), str(repo), os.environ.get('PYTHONPATH', '')]))
            for key in ('KAI_NOTEBOOK_PROGRESS', 'KAI_NOTEBOOK_SUMMARY', 'LOCAL_RANK', 'RANK'):
                env.pop(key, None)
            # The real kernel's in-process transport publishes the same IOPub
            # messages without binding TCP/Unix sockets on sandboxed CPU CI.
            self.enterContext(patch.dict(os.environ, env, clear=True))
            manager = InProcessKernelManager()
            manager.start_kernel()
            shell = manager.kernel.shell
            client = manager.client()
            client.start_channels()
            try:
                for fail in (False, True):
                    with self.subTest(fail=fail):
                        output = shlex.quote(str(fixture / ('failed' if fail else 'success')))
                        code = ('%load_ext training.notebook\n' if not fail else '')
                        code += f'%kai train cpt --parallelism fsdp2 --output {output}'
                        if fail:
                            code += ' --fixture-fail'
                        msg_id = client.execute(code)
                        slots, ids, snapshots, errors = [], {}, [], []
                        clears = 0
                        while True:
                            msg = client.get_iopub_msg(timeout=30)
                            kind, content = msg['msg_type'], msg['content']
                            parent = msg['parent_header'].get('msg_id')
                            # InProcessKernel's OutStream can omit the parent.
                            # Cells execute sequentially in this test.
                            if parent != msg_id and not (kind == 'stream' and parent is None):
                                continue
                            if kind == 'status' and content['execution_state'] == 'idle':
                                break
                            if kind == 'clear_output':
                                clears += 1
                                slots.clear()
                                ids.clear()
                            elif kind == 'stream':
                                slots.append(content['text'])
                            elif kind in ('display_data', 'update_display_data'):
                                value = content['data']['text/plain']
                                display_id = content['transient']['display_id']
                                if kind == 'display_data':
                                    ids[display_id] = len(slots)
                                    slots.append(value)
                                else:
                                    slots[ids[display_id]] = value
                                snapshots.append(tuple(slots))
                            elif kind == 'error':
                                errors.append(content['ename'])
                        self.assertEqual(clears, 0)
                        text = '\n'.join(slots)
                        self.assertNotIn('KAI_NOTEBOOK_PROGRESS_V1', text)
                        self.assertIn('rank 0 initialization', text)
                        self.assertIn('rank 1 warning before updates', text)
                        self.assertIn('Prepare fixture', text)
                        self.assertIn('rank 1 validation diagnostic', text)
                        self.assertEqual(text.count('checkpoint diagnostic'), 1)
                        # The progress row is already back below the warning
                        # BEFORE a new optimizer update arrives from the child.
                        witness = [s for s in snapshots if 'checkpoint diagnostic' in s
                                   and '1/3' in s[-1]]
                        self.assertTrue(witness, snapshots)
                        for snapshot in witness:
                            self.assertEqual(sum('CPT | Training' in line for line in snapshot), 1)
                        if fail:
                            self.assertIn('fixture failed after step one', text)
                            self.assertIn('diagnostic logs retained', text)
                            self.assertEqual(errors, ['CalledProcessError'])
                        else:
                            self.assertFalse(errors)
                            self.assertIn('Complete', text)
                            self.assertIn('3/3', slots[-1])
                            self.assertIn('complete', slots[-1])
                            self.assertEqual(sum('CPT | Training' in line for line in slots), 1)
            finally:
                client.stop_channels()
                manager.shutdown_kernel()
                type(shell).clear_instance()
