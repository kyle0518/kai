"""Offline coverage for private Hugging Face publication of a finished Kai run."""
import json
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import patch

from . import publish
from .architecture_config import ARCHITECTURE_FILE
from .prepare_sft import file_hash


class FakeApi:
    """Records Hub calls so publication can be checked without a network or a token."""

    def __init__(self, private=True):
        self.private = private
        self.calls = []

    def create_repo(self, **kwargs):
        self.calls.append(('create_repo', kwargs))

    def repo_info(self, **kwargs):
        self.calls.append(('repo_info', kwargs))
        return types.SimpleNamespace(private=self.private)

    def upload_file(self, **kwargs):
        self.calls.append(('upload_file', kwargs))

    def create_tag(self, **kwargs):
        self.calls.append(('create_tag', kwargs))

    def uploads(self):
        return [c[1]['path_in_repo'] for c in self.calls if c[0] == 'upload_file']


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False), encoding='utf-8')


def fixture(root, *, step=40, start=0, experimental=False):
    folder = root / 'train'
    adapter = folder / 'adapter'
    adapter.mkdir(parents=True)
    (adapter / 'adapter_model.safetensors').write_bytes(b'kai-adapter-weights')
    write(adapter / 'adapter_config.json', dict(peft_type='LORA', bias='none', r=16, lora_alpha=8,
                                                use_rslora=True, target_modules=['q_proj', 'v_proj']))
    for name in ('tokenizer.json', 'tokenizer_config.json', 'chat_template.jinja'):
        (adapter / name).write_text('{}', encoding='utf-8')
    if experimental:
        write(adapter / ARCHITECTURE_FILE, dict(architecture='loop', layers=[8], repeats=2))
    signature = dict(stage='cpt', model='Qwen/Qwen3.5-2B', revision='15852e8c', rank=16, alpha=8,
                     method='rslora', targets=['q_proj', 'v_proj'], lr=5e-05, batch_size=1,
                     gradient_accumulation=8, seed=42, dtype='torch.bfloat16')
    write(folder / 'run.json', dict(signature=signature, hardware=dict(device='cuda'), start_step=start,
                                    stop_step=step, epochs=1, max_length=1024,
                                    manifest=dict(license='CC BY-SA 3.0', files=dict(
                                        train=dict(rows=120, sha256='a' * 64),
                                        validation=dict(rows=12, sha256='b' * 64))),
                                    versions=dict(torch='2.12.0', transformers='5.27.1')))
    write(folder / 'summary.json', dict(start_step=start, step=step, supervised_tokens_this_run=1048576,
                                        adapter_sha256=file_hash(adapter / 'adapter_model.safetensors'),
                                        validation_loss_before=3.5, validation_loss_after=3.1))
    (folder / 'metrics.jsonl').write_text('{"step": 1}\n', encoding='utf-8')
    return folder


class PublishTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(tempfile.TemporaryDirectory())
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.folder = fixture(self.root)

    def test_dry_run_plans_a_private_upload_without_contacting_the_hub(self):
        result = publish.publish(self.folder, 'kylefri/kai-cpt-v1', dry_run=True)
        self.assertTrue(result['private'])
        self.assertIn('Qwen/Qwen3.5-2B', result['card'])
        self.assertIn('3.5000 → 3.1000', result['card'])
        self.assertIn('adapter, not a', result['card'])
        self.assertIn('CC BY-SA 3.0', result['card'])
        self.assertEqual([dest for _, dest in result['uploads']][:2],
                         ['adapter_config.json', 'adapter_model.safetensors'])
        self.assertIn('kai/run.json', [dest for _, dest in result['uploads']])

    def test_upload_is_private_committed_with_message_and_tagged(self):
        api = FakeApi()
        result = publish.publish(self.folder, 'kylefri/kai-cpt-v1', tag='cpt-v1', api=api)
        self.assertEqual([c[0] for c in api.calls][:2], ['create_repo', 'repo_info'])
        self.assertTrue(api.calls[0][1]['private'])
        self.assertIn('README.md', api.uploads())
        self.assertEqual(api.uploads()[-1], 'README.md', 'card must land after the weights')
        self.assertEqual(result['message'], 'kai cpt step 40 (loss 3.5000 -> 3.1000)')
        self.assertEqual(api.calls[-1][0], 'create_tag')
        self.assertEqual(api.calls[-1][1]['tag'], 'cpt-v1')

    def test_refuses_a_public_repository(self):
        with self.assertRaisesRegex(ValueError, 'private repos only'):
            publish.publish(self.folder, 'kylefri/kai-cpt-v1', api=FakeApi(private=False))

    def test_refuses_an_adapter_that_changed_after_training(self):
        (self.folder / 'adapter/adapter_model.safetensors').write_bytes(b'edited')
        with self.assertRaisesRegex(ValueError, 'changed after training'):
            publish.publish(self.folder, 'kylefri/kai-cpt-v1', dry_run=True)

    def test_refuses_a_run_that_trained_nothing(self):
        write(self.folder / 'summary.json', dict(start_step=10, step=10, supervised_tokens_this_run=0,
                                                 adapter_sha256=file_hash(
                                                     self.folder / 'adapter/adapter_model.safetensors'),
                                                 validation_loss_before=3.5, validation_loss_after=3.5))
        with self.assertRaisesRegex(ValueError, 'no training steps'):
            publish.publish(self.folder, 'kylefri/kai-cpt-v1', dry_run=True)

    def test_refuses_a_non_finite_loss(self):
        write(self.folder / 'summary.json', dict(start_step=0, step=40, supervised_tokens_this_run=1024,
                                                 adapter_sha256=file_hash(
                                                     self.folder / 'adapter/adapter_model.safetensors'),
                                                 validation_loss_before=3.5, validation_loss_after='NaN'))
        with self.assertRaisesRegex(ValueError, 'non-finite'):
            publish.publish(self.folder, 'kylefri/kai-cpt-v1', dry_run=True)

    def test_experimental_architecture_needs_an_explicit_flag(self):
        folder = fixture(self.root / 'exp', experimental=True)
        with self.assertRaisesRegex(ValueError, 'allow-experimental'):
            publish.publish(folder, 'kylefri/kai-loop', dry_run=True)
        result = publish.publish(folder, 'kylefri/kai-loop', dry_run=True, allow_experimental=True)
        self.assertIn('experimental', result['card'])

    def test_refuses_an_incomplete_download(self):
        (self.folder / 'adapter/chat_template.jinja').unlink()
        with self.assertRaisesRegex(ValueError, 'missing'):
            publish.publish(self.folder, 'kylefri/kai-cpt-v1', dry_run=True)

    def test_rejects_a_repo_id_that_is_not_owner_slash_name(self):
        for bad in ('kai-cpt', 'https://huggingface.co/kylefri/kai', 'a/b/c', ''):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, 'repo id'):
                publish.publish(self.folder, bad, dry_run=True)

    def test_token_is_read_from_the_environment_only(self):
        with patch.dict('os.environ', {}, clear=True):
            self.assertIsNone(publish.token_from_env())
        with patch.dict('os.environ', {'HF_TOKEN': '  hf_example  '}):
            self.assertEqual(publish.token_from_env(), 'hf_example')

    def test_gguf_is_published_under_its_own_folder(self):
        gguf = self.root / 'kai-q4_0.gguf'
        gguf.write_bytes(b'GGUF')
        result = publish.publish(self.folder, 'kylefri/kai-cpt-v1', gguf=gguf, dry_run=True)
        self.assertEqual([dest for _, dest in result['uploads']][-1], 'gguf/kai-q4_0.gguf')


if __name__ == '__main__':
    unittest.main()
