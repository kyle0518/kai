"""Run pinned NVIDIA RULER generators with Qwen's local tokenizer, without model weights."""
import ast
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

import yaml

from .sources import ROOT, RAW, fetch, digest

TASKS = ('niah_single_1', 'niah_multikey_2', 'vt', 'fwe')
LENGTHS = (1024, 2048, 4096, 8192)
SAMPLES = 10
OUTPUT = ROOT / 'synthetic'
# Only the two local I/O hooks used by the upstream scripts are needed.
TOKENIZER = """
from tokenizers import Tokenizer
def select_tokenizer(kind, path):
    tok = Tokenizer.from_file(path)
    class Adapter:
        def text_to_tokens(self, text):
            return tok.encode(text, add_special_tokens=False).ids
    return Adapter()
"""
WRITER = """
import json
def write_manifest(path, records):
    with path.open('w') as f:
        for r in records:
            print(json.dumps(r, ensure_ascii=False), file=f)
"""


def generate(force=False):
    # Use a private, disposable import directory and verified script contents only.
    config = yaml.safe_load(fetch('ruler/synthetic.yaml', True).read_text())
    constants = fetch('ruler/constants.py', True)
    defs = ast.literal_eval(ast.parse(constants.read_text()).body[-1].value)
    with TemporaryDirectory() as temp:
        work = Path(temp)
        shutil.copyfile(constants, work / 'constants.py')
        (work / 'tokenizer.py').write_text(TOKENIZER)
        (work / 'manifest_utils.py').write_text(WRITER)
        OUTPUT.mkdir(parents=True, exist_ok=True)
        for task in TASKS:
            spec = config[task]
            name = spec['task']
            script = fetch(f'ruler/{name}.py', True)
            shutil.copyfile(script, work / script.name)
            rule = defs[name]
            for length in LENGTHS:
                tag = f'{task}-{length}'
                target = OUTPUT / f'{tag}.jsonl'
                receipt = OUTPUT / f'{tag}.sha256'
                if (not force and target.is_file() and receipt.is_file()
                        and digest(target) == receipt.read_text()):
                    continue
                print('Generating', tag, flush=True)
                cmd = [sys.executable, '-B', script.name, '--save_dir', str(work),
                       '--save_name', tag, '--tokenizer_type', 'hf',
                       '--tokenizer_path', str(RAW / 'tokenizer.json'),
                       '--max_seq_length', str(length), '--model_template_token', '48',
                       '--num_samples', str(SAMPLES), '--random_seed', str(42 + length),
                       '--tokens_to_generate', str(rule['tokens_to_generate']),
                       '--template', rule['template'] + rule['answer_prefix']]
                for key, value in spec['args'].items():
                    cmd.extend(['--' + key, str(value)])
                proc = subprocess.run(cmd, cwd=work, capture_output=True, text=True, timeout=240)
                if proc.returncode:
                    raise RuntimeError(proc.stderr[-1500:])
                tmp = work / tag / 'validation.jsonl'
                rows = [json.loads(line) for line in tmp.read_text().splitlines()]
                if len(rows) != SAMPLES or any(r['length_w_model_temp'] > length or
                        not r['outputs'] or not r['answer_prefix'].strip() for r in rows):
                    raise ValueError(tag)
                shutil.copyfile(tmp, target)
                receipt.write_text(digest(target))
