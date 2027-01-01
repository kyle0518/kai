"""Exact compatible installation profiles; importing this module does not import Torch."""
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class DependencyProfile:
    name: str
    requirements: Path
    root_requirements: Path
    torch: str
    transformers: str
    accelerate: str
    tokenizers: str
    safetensors: str
    python_versions: tuple
    venv_python: str
    cuda_backends: tuple
    huggingface_hub: str | None = None

    def package_pins(self):
        pins = dict(transformers=self.transformers, tokenizers=self.tokenizers,
                    accelerate=self.accelerate, safetensors=self.safetensors)
        if self.huggingface_hub is not None:
            pins['huggingface-hub'] = self.huggingface_hub
        return pins


PROFILES = {
    'primary': DependencyProfile(
        'primary', ROOT/'training/requirements-sft.txt', ROOT/'requirements.txt',
        '2.12.0', '5.27.1', '1.16.0', '0.23.3', '0.8.0',
        ((3, 11), (3, 12)), '3.12', ('cu126', 'cu130')),
    'legacy': DependencyProfile(
        'legacy', ROOT/'training/requirements-sft-legacy.txt', ROOT/'requirements-legacy.txt',
        '2.11.0', '5.20.2', '1.15.0', '0.23.3', '0.8.0',
        ((3, 10),), '3.10', ('cu128',), '2.9.0'),
}


def profile_for_stack(python_version, torch_version):
    """Match an exact supported Python ABI and Torch release/build."""
    if not isinstance(torch_version, str) or not isinstance(python_version, (tuple, list)):
        return None
    for profile in PROFILES.values():
        allowed = (profile.torch, *(profile.torch + '+' + name
                                   for name in ('cpu', *profile.cuda_backends)))
        if tuple(python_version[:2]) in profile.python_versions and torch_version in allowed:
            return profile
    return None


def profile_for_runtime(*, torch_version=None, python_version=None):
    """Select dependencies from Python/Torch, even before Transformers is installed.

    Callers such as Doctor separately check the required dependency versions.
    """
    if python_version is None and sys.implementation.name != 'cpython':
        raise ValueError('KAI dependency profiles require CPython.')
    python_version = sys.version_info[:2] if python_version is None else python_version
    if torch_version is None:
        try:
            torch_version = metadata.version('torch')
        except metadata.PackageNotFoundError as error:
            raise ValueError('PyTorch is not installed. Run bash training/setup-uv.sh.') from error
    profile = profile_for_stack(python_version, torch_version)
    if profile is None:
        py = '.'.join(str(n) for n in python_version[:2])
        raise ValueError(f'Unsupported KAI dependency stack: Python {py}, PyTorch {torch_version}. '
                         'Use --profile primary (Python 3.11/3.12, Torch 2.12.0) or '
                         '--profile legacy (Python 3.10, Torch 2.11.0).')
    return profile
