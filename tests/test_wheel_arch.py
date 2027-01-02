"""Wheel GPU architecture is a separate compatibility gate from ABI metadata."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
from zipfile import ZipFile

import pytest

from training import gpu_kernels, wheel_arch


def test_cubin_parse_ignores_arch_specific_and_ptx(tmp_path):
    wheel = tmp_path/'test.whl'
    with ZipFile(wheel, 'w') as archive:
        archive.writestr('causal_conv1d_cuda.cpython-312-x86_64-linux-gnu.so', b'opaque test fixture')
    with (patch.object(wheel_arch, 'cuda_objdump', return_value='/toolkit/bin/cuobjdump'),
          patch.object(wheel_arch.subprocess, 'check_output',
                       return_value='ELF file 1: f.sm_75.cubin\nELF file 2: f.sm_80.cubin\n'
                                    'ELF file 3: f.sm_90a.cubin\n') as call):
        assert wheel_arch.cubin_arches(wheel) == [75, 80]
        assert call.call_args.args[0][1] == '--list-elf'
    with patch.object(wheel_arch, 'cuda_objdump', return_value=None):
        assert wheel_arch.cubin_arches(wheel) is None


def test_cubin_compatibility_keeps_minor_forward_but_not_arbitrary_gpu():
    assert wheel_arch.supports([75, 80, 87, 90], (7, 5))
    assert wheel_arch.supports([75, 80, 87, 90], (8, 6))
    assert wheel_arch.supports([75, 80, 87, 90], (8, 9))
    assert not wheel_arch.supports([75, 80, 87, 90], (7, 0))
    assert not wheel_arch.supports([75, 80, 87, 90], (10, 0))
    assert wheel_arch.supports([75, 80, 87, 90, 100, 120], (10, 0))
    assert not wheel_arch.supports([87], (8, 0))


def test_prebuilt_target_arch_rejects_abi_matching_wheel_without_target_code(tmp_path):
    from hashlib import sha256
    from packaging.tags import sys_tags
    target = next(t for t in sys_tags() if t.interpreter == t.abi and t.platform.startswith('manylinux'))
    torch = SimpleNamespace(version=SimpleNamespace(cuda='12.6'),
        _C=SimpleNamespace(_GLIBCXX_USE_CXX11_ABI=True),
        cuda=SimpleNamespace(is_available=lambda: True, device_count=lambda: 2,
                             get_device_capability=lambda i: [(7,5),(10,0)][i]))
    release = '2.12.0+cu126'
    ver = f'{gpu_kernels.CAUSAL}+{gpu_kernels.causal_build_tag(torch, release)}'
    wheel = tmp_path/f'causal_conv1d-{ver}-{target}.whl'
    with ZipFile(wheel, 'w') as archive:
        archive.writestr('causal_conv1d_cuda.cpython-312-x86_64-linux-gnu.so', b'opaque fixture')
        archive.writestr(f'causal_conv1d-{ver}.dist-info/METADATA', f'Name: causal-conv1d\nVersion: {ver}\n')
        archive.writestr(f'causal_conv1d-{ver}.dist-info/WHEEL', f'Wheel-Version: 1.0\nRoot-Is-Purelib: false\nTag: {target}\n')
    sidecar = wheel.with_name(wheel.name+'.json')
    def manifest(arches):
        sidecar.write_text(json.dumps(dict(sha256=sha256(wheel.read_bytes()).hexdigest(), cuda_cubins=arches)))
    staging = tmp_path/'staged'
    staging.mkdir()
    with patch.object(wheel_arch, 'cubin_arches', return_value=None):
        manifest([75, 80, 90])
        with pytest.raises(ValueError, match='cuda:1 SM100'):
            gpu_kernels.prebuilt_wheel(wheel, torch, release, staging)
        manifest([75, 80, 90, 100])
        assert gpu_kernels.prebuilt_wheel(wheel, torch, release, staging).is_file()
    with patch.object(wheel_arch, 'cubin_arches', return_value=[75, 80, 90]):
        with pytest.raises(ValueError, match='sidecar does not match'):
            gpu_kernels.prebuilt_wheel(wheel, torch, release, staging)


def test_target_runtime_reports_unsupported_gpu_even_when_import_succeeds(monkeypatch):
    def failure():
        raise RuntimeError('no kernel image is available for execution on the device')
    def ones(*args, **kwargs):
        failure()
    fake = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True, device_count=lambda: 1,
                                                get_device_capability=lambda i: (10,0)),
                           ones=ones)
    module = SimpleNamespace(causal_conv1d_fn=lambda *a: None, causal_conv1d_update=lambda *a: None)
    monkeypatch.setitem(sys.modules, 'torch', fake)
    monkeypatch.setitem(sys.modules, 'causal_conv1d', module)
    with pytest.raises(RuntimeError, match='cuda:0 SM100.*target-compatible'):
        gpu_kernels.check_causal_runtime()


def test_target_runtime_reference_contract_for_each_simulated_device(capsys, monkeypatch):
    import torch
    import torch.nn.functional as F
    # Real CPU convolution and autograd stand in for hardware; this checks
    # the runtime probe's shapes, reference values and per-device routing.
    def conv(x,w):
        return F.conv1d(F.pad(x,(2,0)),w[:,None],groups=8)
    def update(x,state,w):
        state.copy_(torch.cat([state[...,1:],x.unsqueeze(-1)],dim=-1))
        return (state*w).sum(-1)
    module = SimpleNamespace(causal_conv1d_fn=conv, causal_conv1d_update=update)
    def to_cpu(fn):
        def call(*args,**kwargs):
            kwargs['device']='cpu'
            return fn(*args,**kwargs)
        return call
    # Restore only the fake module, not sys.modules wholesale: real
    # autograd may lazily import Torch submodules and register operators.
    monkeypatch.setitem(sys.modules, 'causal_conv1d', module)
    with (patch.object(torch.cuda, 'is_available', return_value=True),
          patch.object(torch.cuda, 'device_count', return_value=2),
          patch.object(torch.cuda, 'synchronize'),
          patch.object(torch, 'ones', side_effect=to_cpu(torch.ones)),
          patch.object(torch, 'zeros', side_effect=to_cpu(torch.zeros)),
          patch.object(torch, 'tensor', side_effect=to_cpu(torch.tensor))):
        gpu_kernels.check_causal_runtime()
    out=capsys.readouterr().out
    assert 'verified on cuda:0' in out and 'verified on cuda:1' in out


def test_already_installed_or_published_wheel_that_fails_gpu_is_rebuilt(tmp_path):
    commands = []
    def invoke(argv, **kwargs):
        commands.append(argv)
        return SimpleNamespace(returncode=0)
    target = SimpleNamespace(version=SimpleNamespace(cuda='12.6'))
    with (patch.object(gpu_kernels, 'installed_release', return_value=gpu_kernels.CAUSAL),
          patch.object(gpu_kernels, 'causal_runtime_ready', side_effect=[False, False]),
          patch.object(gpu_kernels, 'upstream_wheel', return_value='https://example.invalid/pinned.whl'),
          patch.object(gpu_kernels, 'wheel_published', return_value=True),
          patch.object(gpu_kernels, 'check_compiler') as compiler,
          patch.object(gpu_kernels, 'causal_build_env', return_value={}),
          patch.object(gpu_kernels.cuda_toolchain, 'ninja_build_env', side_effect=lambda env, **_:env),
          patch.object(gpu_kernels.subprocess, 'run', side_effect=invoke)):
        gpu_kernels._install_causal(target,'2.12.0+cu126',['pip','install'],
                                    tmp=tmp_path,wheelhouse=None,causal_wheel=None,
                                    binary=[],reinstall=[],no_cache=[])
    compiler.assert_called_once_with('12.6')
    assert any('https://example.invalid/pinned.whl' in argv for argv in commands)
    assert any('--no-build-isolation' in argv and 'causal-conv1d==1.7.0' in argv for argv in commands)
    with (patch.object(gpu_kernels, 'installed_release', return_value=gpu_kernels.CAUSAL),
          patch.object(gpu_kernels, 'causal_runtime_ready', return_value=True),
          patch.object(gpu_kernels.subprocess, 'run') as install):
        gpu_kernels._install_causal(target,'2.12.0+cu126',['pip','install'],
                                    tmp=tmp_path,wheelhouse=None,causal_wheel=None,
                                    binary=[],reinstall=[],no_cache=[])
        install.assert_not_called()
