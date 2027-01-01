"""Local installed-distribution fixture; does not emulate actual GPU training."""
import sys
from pathlib import Path


def install(prefix, version):
    folder = Path(prefix)/'lib'/f'python{sys.version_info[0]}.{sys.version_info[1]}'/'site-packages'
    backend = version.split('+')[-1]
    cuda = {'cu126': '12.6', 'cu128': '12.8', 'cu130': '13.0', 'cpu': None}.get(backend)
    def package(name, ver, code=''):
        path = folder/name.replace('-', '_')
        path.mkdir(parents=True, exist_ok=True)
        (path/'__init__.py').write_text(code)
        info = folder/f'{name.replace("-", "_")}-{ver}.dist-info'
        info.mkdir(exist_ok=True)
        (info/'METADATA').write_text(f'Name: {name}\nVersion: {ver}\n')
    package('torch', version, f"""from types import SimpleNamespace
__version__ = {version!r}
version = SimpleNamespace(cuda={cuda!r}, hip=None, git_version='fixture')
_C = SimpleNamespace(_GLIBCXX_USE_CXX11_ABI=True)
cuda = SimpleNamespace(is_available=lambda: {cuda is not None!r}, device_count=lambda: 1, synchronize=lambda i: None)
class Scalar:
    def __add__(self, n): return self
    def item(self): return 2
def ones(*args, **kwargs): return Scalar()
""")
    (folder/'torch/optim.py').write_text('class Adafactor: pass\nclass Muon: pass\n')
    legacy = version.startswith('2.11.0')
    package('transformers', '5.20.2' if legacy else '5.27.1', 'class Qwen3_5ForCausalLM: pass\n')
    package('tokenizers', '0.23.3')
    package('accelerate', '1.15.0' if legacy else '1.16.0')
    package('safetensors', '0.8.0')
    if legacy:
        package('huggingface-hub', '2.9.0')


if __name__ == '__main__':
    install(sys.argv[1], sys.argv[2])
