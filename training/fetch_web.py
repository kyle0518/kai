"""Fetch the immutable raw partition only, checking each HF LFS object."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import shutil
import subprocess

if __package__:
    from .stdlib_compat import file_digest
else:
    from stdlib_compat import file_digest

ROOT = Path(__file__).resolve().parents[1] / 'data/zh-tw'
RAW = ROOT / 'raw/agentlans'
REPO = 'agentlans/traditional-chinese'
REV = 'a21dc3bc082307161fde0a8e3c0432baf7d2e9be'


def digest(path):
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def fetch(url, dest):
    subprocess.run(['curl', '-fsSL', '--proto', '=https', '--retry', '4',
                    '--connect-timeout', '30', '--max-time', '600', url, '-o', str(dest)], check=True)


def inventory():
    info = json.loads((RAW/'info.json').read_text())
    if info['sha'] != REV:
        raise ValueError('Wrong snapshot')
    items = {x['rfilename']: x['lfs']['sha256'] for x in info['siblings']
             if x['rfilename'].startswith('raw/')}
    return {f'{n:04}.jsonl.zst': items[f'raw/{n:04}.jsonl.zst'] for n in range(1, 40)}


def download(item):
    name, expected = item
    final = RAW/name
    part = RAW/(name+'.part')
    if not final.exists():
        if shutil.disk_usage(RAW).free < 5*2**30:
            raise OSError('Less than 5 GiB free')
        fetch(f'https://huggingface.co/datasets/{REPO}/resolve/{REV}/raw/{name}', part)
        if digest(part) != expected:
            raise ValueError(name)
        part.rename(final)
    elif digest(final) != expected:
        raise ValueError(name)
    print('Verified', name, flush=True)


if __name__ == '__main__':
    RAW.mkdir(parents=True, exist_ok=True)
    if not (RAW/'info.json').exists():
        fetch(f'https://huggingface.co/api/datasets/{REPO}/revision/{REV}?blobs=true', RAW/'info.json')
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(download, inventory().items()))
