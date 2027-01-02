"""CPU-only persistent FlashAttention wheel contracts, not native GPU verification."""
from pathlib import Path
import json
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from training import flash_setup as flash, flash_wheel as native


def fake_torch(cuda='12.8'):
    return NS(version=NS(cuda=cuda, git_version='fixture'), _C=NS(_GLIBCXX_USE_CXX11_ABI=True))


def fixture_wheel(root, info):
    package = info['name'].replace('-', '_')
    ver = native.expected_release(info)
    interp = f'cp{sys.version_info.major}{sys.version_info.minor}'
    tag = f'{interp}-{interp}-linux_x86_64' if info['backend']==2 else 'cp39-abi3-linux_x86_64'
    wheel = root/f'{package}-{ver}-{tag}.whl'
    folder = f'{package}-{ver}.dist-info'
    extension = 'flash_attn_2_cuda.so' if info['backend']==2 else 'flash_attn_3/_C.abi3.so'
    with ZipFile(wheel, 'w') as archive:
        archive.writestr(extension, b'fixture native extension')
        deps = ['torch','einops'] + (['packaging','ninja'] if info['backend']==3 else [])
        archive.writestr(folder+'/METADATA', f'Name: {info["name"]}\nVersion: {ver}\n'
                         + ''.join(f'Requires-Dist: {dep}\n' for dep in deps))
        archive.writestr(folder+'/WHEEL', f'Root-Is-Purelib: false\nTag: {tag}\n')
    return wheel


class FlashWheelTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.torch = fake_torch()
        self.info = flash.source_identity(2, self.torch, '2.11.0+cu128', [(8, 0)])

    def info3(self):
        return flash.source_identity(3, self.torch, '2.11.0+cu128', [(9, 0)])

    def note(self, wheel, info, codes):
        manifest = dict(schema=native.SCHEMA, wheel=wheel.name, identity=info,
                        sha256=native._sha(wheel), cuda_cubins=codes)
        sidecar = wheel.with_name(wheel.name+'.json')
        sidecar.write_text(json.dumps(manifest))
        return sidecar

    def test_identity_sha_and_architecture_are_required(self):
        for info, code in ((self.info,'80'),(self.info3(),'90a')):
            with self.subTest(info=info):
                wheel = fixture_wheel(self.root, info)
                sidecar = self.note(wheel, info, [code])
                with patch.object(native, 'arch_evidence', return_value=[code]):
                    self.assertEqual(native.matching(self.root, info), wheel)
                    if info['backend']==3:
                        self.note(wheel, info, ['90'])
                        self.assertIsNone(native.matching(self.root, info))
                        self.note(wheel, info, [code])
                    corrupt = json.loads(sidecar.read_text())
                    corrupt['sha256']='0'*64
                    sidecar.write_text(json.dumps(corrupt))
                    self.assertIsNone(native.matching(self.root, info))
                    self.note(wheel, info,[code])
                    different = {**info, 'torch':'2.12.0+cu130'}
                    self.assertIsNone(native.matching(self.root, different))
                    sidecar.unlink()
                    self.assertIsNone(native.matching(self.root, info))

    def test_explicit_backend_stages_exact_bytes_and_rejects_mismatch(self):
        for info, code in ((self.info,'80'),(self.info3(),'90a')):
            with self.subTest(info=info):
                wheel = fixture_wheel(self.root, info)
                note = self.note(wheel, info, [code])
                renamed = self.root/f'renamed-{info["backend"]}.whl'
                shutil.copyfile(wheel, renamed)
                renamed_note = renamed.with_name(renamed.name+'.json')
                shutil.copyfile(note, renamed_note)
                self.assertEqual(native.explicit_backend(renamed), info['backend'])
                with patch.object(native, 'arch_evidence', return_value=[code]):
                    staged = native.explicit_artifact(renamed, info, self.root/f'stage-{info["backend"]}')
                    self.assertEqual(staged.name,wheel.name)
                    self.assertEqual(staged.read_bytes(),wheel.read_bytes())
                    deps = native.runtime_requirements(staged, info)
                    self.assertEqual(set(deps), {'einops'} if info['backend']==2 else {'einops','packaging','ninja'})
                    with self.assertRaisesRegex(ValueError,'exact target ABI'):
                        native.explicit_artifact(renamed,{**info,'cuda':'13.0'},self.root/'wrong')
                    bad=json.loads(renamed_note.read_text())
                    bad['sha256']='0'*64
                    renamed_note.write_text(json.dumps(bad))
                    with self.assertRaisesRegex(ValueError,'SHA-256 mismatch'):
                        native.explicit_artifact(renamed,info,self.root/f'bad-{info["backend"]}')
                    renamed_note.unlink()
                    with self.assertRaisesRegex(ValueError,'matching .whl.json'):
                        native.explicit_artifact(renamed,info,self.root/'missing')

    def test_export_builds_once_preserves_wheel_and_reuses(self):
        builds = []
        def run(command, **opts):
            if 'wheel' in command and '--wheel-dir' in command:
                self.assertIn('--no-deps', command)
                self.assertIn('--no-build-isolation', command)
                self.assertIn('--no-binary=flash-attn', command)
                self.assertEqual(opts['env']['FLASH_ATTN_LOCAL_VERSION'], native.local_version(self.info))
                constraint = Path(command[command.index('-c')+1])
                self.assertIn('torch===2.11.0+cu128', constraint.read_text())
                builds.append(fixture_wheel(Path(command[command.index('--wheel-dir')+1]), self.info))
            return NS(returncode=0)
        with (patch.object(native, 'arch_evidence', return_value=['80']),
              patch.object(native.cuda_toolchain, 'ninja_build_env', side_effect=lambda env, **_:env),
              patch.object(native.subprocess, 'run', side_effect=run) as invoke):
            wheel = native.export(self.root, self.info, self.torch, ['uv','pip','install'],
                                  ['setuptools'], {'MAX_JOBS':'2','NVCC_THREADS':'1'}, '12.8')
            calls = invoke.call_count
            self.assertEqual(native.export(self.root, self.info, self.torch, ['uv','pip','install'],
                                           ['setuptools'], {'MAX_JOBS':'2','NVCC_THREADS':'1'}, '12.8'), wheel)
            self.assertEqual(invoke.call_count, calls)
        self.assertEqual(len(builds),1)
        manifest = json.loads(wheel.with_name(wheel.name+'.json').read_text())
        self.assertEqual(manifest['identity'], self.info)
        self.assertEqual(manifest['sha256'], native._sha(wheel))
        self.assertEqual(manifest['nvcc'], '12.8')

    def test_compiler_error_does_not_retry_or_claim_oom(self):
        with (patch.object(native.cuda_toolchain, 'ninja_build_env', side_effect=lambda env, **_:env),
              patch.object(native.subprocess, 'run',
                           side_effect=[None,NS(returncode=0),subprocess.CalledProcessError(1,'wheel')]) as invoke):
            with self.assertRaisesRegex(RuntimeError, 'memory limit hit by itself does not prove an OOM kill') as failure:
                native.export(self.root,self.info,self.torch,['pip','install'],['setuptools'],
                              {'MAX_JOBS':'8','NVCC_THREADS':'1'},'12.8')
        self.assertIn('MAX_JOBS=2 NVCC_THREADS=1',str(failure.exception))
        self.assertEqual(invoke.call_count,3)
        self.assertFalse(list(self.root.glob('*.whl')))

    def test_smoke_math_and_gradients_on_cpu_simulation(self):
        import torch
        def reference(q,k,v,causal):
            return torch.nn.functional.scaled_dot_product_attention(q.transpose(1,2),k.transpose(1,2),
                       v.transpose(1,2),is_causal=causal).transpose(1,2)
        native.attention_smoke(torch, reference, 'cpu')
        with self.assertRaises(AssertionError):
            native.attention_smoke(torch, lambda q,k,v,causal: q*0, 'cpu')
