"""Fetch locked artifacts from public sources and verify before use."""
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
from tempfile import NamedTemporaryFile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1] / 'data' / 'benchmarks'
RAW = ROOT / 'raw'
LOCK = json.loads((HERE / 'sources.json').read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fetch(name, offline=False):
    entry = LOCK[name]
    dest = RAW / name
    if dest.is_file() and digest(dest) == entry['sha256']:
        return dest
    if offline:
        raise ValueError(f'Missing or invalid artifact: {name}')
    dest.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=dest.parent, delete=False) as handle:
        tmp = Path(handle.name)
    try:
        subprocess.run(['curl', '--proto', '=https', '--retry', '2', '--max-time', '180',
                        '-fsSL', entry['url'], '-o', tmp], check=True)
        if digest(tmp) != entry['sha256']:
            raise ValueError(f'Wrong SHA-256 for {name}')
        tmp.replace(dest)
    finally:
        tmp.unlink(missing_ok=True)
    return dest


def verify_sources(offline):
    with ThreadPoolExecutor(5) as pool:
        list(pool.map(lambda key: fetch(key, offline), LOCK))
