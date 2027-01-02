"""Precompile FA2/FA3 to reusable wheels for the active CUDA Torch and eligible GPUs."""
import argparse
from importlib.metadata import version
from pathlib import Path
import shutil
import subprocess
import sys

from . import flash_setup, flash_wheel, gpu_kernels
from .dependency_profiles import profile_for_runtime


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', required=True, choices=('fa2','fa3'), help='native FlashAttention 2 or 3 (FA4 is wheel-only)')
    parser.add_argument('--output', type=Path, default=flash_wheel.DEFAULT_WHEELHOUSE, help='export directory (default: checkout wheelhouse)')
    args = parser.parse_args(argv)
    if not sys.platform.startswith('linux'):
        parser.error('native FlashAttention export requires Linux')
    try:
        import torch
        torch_release = version('torch')
        profile_for_runtime(torch_version=torch_release)
        image, _ = flash_wheel._overlay_identity(torch, torch_release)
        if not torch.version.cuda:
            raise ValueError('Activate a CUDA-enabled target Torch environment first')
        number = int(args.backend[-1])
        devices = flash_setup.visible_devices(torch)
        cuda = tuple(map(int, torch.version.cuda.split('.')[:2]))
        driver = flash_setup.driver_cuda() if any(cap[0] >= 9 for cap in devices.values()) else None
        caps = [cap for cap in devices.values() if flash_setup.compatible(number, cap, cuda, driver)]
        if not caps:
            raise ValueError(f'No visible GPU eligible for {args.backend}; select a matching target GPU')
        uv = shutil.which('uv') if image is None else None
        command = ([uv, 'pip', 'install', '--python', sys.executable] if uv else
                   [sys.executable, '-m', 'pip', 'install', '--disable-pip-version-check'])
        wheel = flash_setup.prebuild_native(number, torch, torch_release, caps, command,
                                             output=args.output, check_compiler=gpu_kernels.check_compiler)
        print(f'Wheel ready: {wheel}\nBuild info: {wheel}.json\n'
              'Install through setup to verify target GPU forward/backward; no training was launched.')
    except (ImportError, RuntimeError, ValueError, OSError, subprocess.SubprocessError) as error:
        parser.exit(1, f'Could not export FlashAttention wheel: {error}\n')


if __name__ == '__main__':
    main()
