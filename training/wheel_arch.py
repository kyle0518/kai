"""Portable causal-conv1d wheel architecture evidence, distinct from Torch ABI."""
import os
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZipFile


def cuda_objdump():
    for root in (os.environ.get('CUDA_HOME'), os.environ.get('CUDA_PATH')):
        if root:
            candidate = Path(root)/'bin/cuobjdump'
            return str(candidate) if candidate.is_file() else None
    path = shutil.which('cuobjdump')
    if path:
        return path
    nvcc = shutil.which('nvcc')
    if nvcc:
        sibling = Path(nvcc).resolve().with_name('cuobjdump')
        if sibling.is_file():
            return str(sibling)
    candidate = Path('/usr/local/cuda/bin/cuobjdump')
    return str(candidate) if candidate.is_file() else None


def cubin_arches(wheel):
    """Inspect the compiled fatbin; no guesses from the build machine's GPU.

    Only generic cubins are considered here. Architecture-specific suffixes
    and PTX have different compatibility rules and are not inferred.
    """
    tool = cuda_objdump()
    if not tool:
        return None
    with TemporaryDirectory(prefix='kai-wheel-arch-') as folder, ZipFile(wheel) as archive:
        entries = [name for name in archive.namelist()
                   if re.fullmatch(r'causal_conv1d_cuda(?:\.[^/]+)?\.so', name)]
        if len(entries) != 1:
            raise ValueError('Expected one compiled causal-conv1d extension in the wheel.')
        native = Path(folder)/'kernel.so'
        with archive.open(entries[0]) as inp, native.open('wb') as out:
            shutil.copyfileobj(inp, out)
        output = subprocess.check_output([tool, '--list-elf', str(native)], text=True, stderr=subprocess.STDOUT)
    arches = sorted({int(code) for code in re.findall(r'\bsm_(\d+)(?![a-zA-Z0-9])', output)})
    if not arches:
        raise ValueError('cuobjdump did not identify any generic SM cubins in the compiled wheel.')
    return arches


def supports(arches, capability):
    """Generic CUDA cubin compatibility goes forward within the same major."""
    major, minor = capability
    return any(code // 10 == major and code % 10 <= minor for code in arches)


def check_visible(torch, arches):
    if (not isinstance(arches, list) or not arches
            or any(type(code) is not int or not 10 <= code <= 999 for code in arches)):
        raise ValueError('Invalid CUDA cubin architecture list in the wheel sidecar.')
    cuda = getattr(torch, 'cuda', None)
    if cuda is None or not cuda.is_available():
        print('CUDA wheel architecture list recorded, but no target GPU is visible; validate on the target.', flush=True)
        return
    bad = [f'cuda:{i} SM{major}{minor}' for i in range(cuda.device_count())
           for major, minor in [cuda.get_device_capability(i)] if not supports(arches, (major, minor))]
    if bad:
        raise ValueError(f'Causal-conv1d wheel has cubins for SM {arches}, not {", ".join(bad)}. '
                         'Build/export a wheel with a toolkit that supports the target GPUs.')
    print(f'CUDA wheel architecture evidence: SM {arches}; compatible generic cubin on every visible GPU.', flush=True)
