"""Build a private, self-contained Kaggle CLI notebook or stage only reviewed data."""
from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shlex
import shutil
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from . import prepare_sft, prepare_stage

ROOT = Path(__file__).resolve().parents[1]
CODE_FILE = 'kai-training.ipynb'
ACCELERATORS = {'cuda': ('NvidiaTeslaT4', 'NvidiaL4', 'NvidiaL4X1', 'NvidiaTeslaA100', 'NvidiaH100'),
                'tpu': ('TpuV5E8', 'TpuV6E8')}
# Do not package .git, auth files, fixtures, notebooks, arbitrary input data, or user outputs.
RUNTIME = (
    'training/full.py', 'training/prepare_stage.py', 'training/cpt.py', 'training/rl.py', 'training/qat.py',
    'training/kaggle_job.py', 'training/architecture.py', 'training/architecture_config.py',
    'training/prepare_sft.py', 'training/qwen.py', 'training/lineage.py',
    'training/requirements-sft.txt', 'training/train.py', 'training/sft_seed.json', 'training/zh_tw.py',
    'evaluation/engine.py', 'evaluation/grading.py', 'evaluation/profiles.py',
    'evaluation/report.py', 'evaluation/runner.py', 'evaluation/sft.py', 'evaluation/smoke.py',
    'evaluation/benchmarks/__init__.py', 'evaluation/benchmarks/chat.py',
    'evaluation/benchmarks/focus.py', 'evaluation/benchmarks/memory.py',
    'evaluation/benchmarks/sft.py', 'evaluation/benchmarks/sources.json',
    'evaluation/benchmarks/sources.py',
)
DATA_FILES = ('manifest.json', 'train.jsonl', 'validation.jsonl')
STAGED_FILES = (*DATA_FILES, 'dataset-metadata.json')
OWNER = re.compile(r'[a-z0-9][a-z0-9_-]{0,49}')
SLUG = re.compile(r'[a-z0-9]+(?:-[a-z0-9]+)*')

BOOTSTRAP = """
import base64
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

payload = base64.b64decode(ENCODED_ARCHIVE, validate=True)
if hashlib.sha256(payload).hexdigest() != ARCHIVE_SHA256:
    raise ValueError('Kai notebook code checksum mismatch')
# The expected names come from the builder's fixed allowlist, not from user inputs.
with TemporaryDirectory(prefix='kai-kaggle-') as temp:
    root = Path(temp)
    repo = root / 'repo'
    repo.mkdir()
    with ZipFile(io.BytesIO(payload)) as archive:
        if tuple(archive.namelist()) != SOURCE_FILES:
            raise ValueError('Unexpected file in embedded Kai code')
        for name in SOURCE_FILES:
            out = repo / name
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(archive.read(name))
    settings = root / 'settings.json'
    settings.write_text(json.dumps(JOB, ensure_ascii=False) + '\\n', encoding='utf-8')
    env = dict(os.environ, PYTHONUNBUFFERED='1')
    if not ALLOW_INTERNET:
        env.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    module = [sys.executable, '-u', '-m', 'training.kaggle_job', '--settings', str(settings)]
    print('Kai bundle SHA-256:', ARCHIVE_SHA256, flush=True)
    subprocess.run(module, cwd=repo, env=env, check=True)
""".strip()


def slug(value, minimum=3):
    if not (minimum <= len(value) <= 50 and SLUG.fullmatch(value)):
        raise ValueError(f'Invalid Kaggle slug: {value!r}')
    return value


def resource(value, minimum=3):
    items = value.split('/')
    if len(items) != 2 or not OWNER.fullmatch(items[0]):
        raise ValueError(f'Expected Kaggle owner/slug: {value!r}')
    return items[0], slug(items[1], minimum)


def staged_directory(out, populate):
    """Rewrite this tool's own staging directory; refuse any other existing path."""
    out = Path(out)
    if out.exists() or out.is_symlink():
        if out.is_symlink() or not out.is_dir():
            raise FileExistsError(f'Not a staging directory: {out}')
        stray = sorted({p.name for p in out.iterdir()} - set(STAGED_FILES))
        if stray:
            raise FileExistsError(f'{out} holds files this tool did not write: {stray}')
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as td:
        stage = Path(td) / 'build'
        stage.mkdir()
        populate(stage)
        out.mkdir(exist_ok=True)
        for path in stage.iterdir():
            os.replace(path, out / path.name)


def new_directory(out, populate):
    if out.exists() or out.is_symlink():
        raise FileExistsError(f'Choose a new directory: {out}')
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as td:
        stage = Path(td) / 'build'
        stage.mkdir()
        populate(stage)
        stage.rename(out)


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def package_code(root=ROOT):
    stream = io.BytesIO()
    with ZipFile(stream, 'w', compression=ZIP_DEFLATED) as archive:
        for name in RUNTIME:
            file = root / name
            if not file.is_file() or file.is_symlink() or not file.resolve().is_relative_to(root.resolve()):
                raise ValueError(f'Expected a regular repo file: {name}')
            # A fixed ZIP timestamp keeps the bytes stable across rebuilds and machines.
            info = ZipInfo(name)
            info.compress_type = ZIP_DEFLATED
            archive.writestr(info, file.read_bytes())
    return stream.getvalue()


def notebook(job, internet, archive):
    checksum = hashlib.sha256(archive).hexdigest()
    lines = ['# Kai private training job. Generated by training.kaggle_cli.',
             f'JOB = {job!r}', f'ALLOW_INTERNET = {internet!r}',
             f'ARCHIVE_SHA256 = {checksum!r}', f'SOURCE_FILES = {RUNTIME!r}',
             'ENCODED_ARCHIVE = (']
    packed = base64.b64encode(archive).decode('ascii')
    lines.extend('    ' + repr(packed[i:i+112]) for i in range(0, len(packed), 112))
    lines.extend([')', '', BOOTSTRAP])
    source = '\n'.join(lines) + '\n'
    return dict(nbformat=4, nbformat_minor=5,
                metadata={'kernelspec': {'name': 'python3', 'language': 'python', 'display_name': 'Python 3'},
                          'language_info': {'name': 'python'}},
                cells=[
                    dict(cell_type='markdown', id='kai-plan', metadata={}, source=[
                        '# Kai · Qwen3.5-2B\n',
                        'Private job. Device and run configuration are generated by Kai.\n',
                        'Run files will be written to the configured Kaggle working directory.\n']),
                    dict(cell_type='code', id='kai-run', metadata={}, source=source.splitlines(keepends=True),
                         execution_count=None, outputs=[]) ])


def build(args):
    from .kaggle_job import normalize_settings

    _, name = resource(args.kernel, minimum=5)
    available = ACCELERATORS[args.device]
    accelerator = args.accelerator or available[0]
    if accelerator not in available:
        raise ValueError(f'{accelerator} cannot be used with {args.device}; select from {", ".join(available)}')
    if args.from_dataset:
        args.dataset_source.append(args.from_dataset)
    if args.from_kernel:
        args.kernel_source.append(args.from_kernel)
    for ref in args.dataset_source + args.kernel_source:
        resource(ref)
    dataset_sources = list(dict.fromkeys(args.dataset_source))
    kernel_sources = list(dict.fromkeys(args.kernel_source))
    if any((args.data, args.model, args.resume, args.wheelhouse, args.init_adapter, args.init_full)) and not (dataset_sources or kernel_sources):
        raise ValueError('Mounted paths need a --dataset-source or --kernel-source')
    if args.offline and not args.model:
        raise ValueError('--offline requires --model pointing to an attached pinned snapshot')
    if args.offline and not (args.no_install or args.wheelhouse):
        raise ValueError('--offline requires --no-install or an attached --wheelhouse')
    if args.no_install and args.wheelhouse:
        raise ValueError('--wheelhouse is used for package installation; omit --no-install')
    settings = dict(version=1, stage=args.stage, init_adapter=args.init_adapter, init_full=args.init_full,
                    from_kernel=args.from_kernel, from_dataset=args.from_dataset,
                    group_size=args.group_size, max_new_tokens=args.max_new_tokens,
                    device=args.device, mode=args.mode, data=args.data, model=args.model,
                    resume=args.resume, output=args.working_output or f'/kaggle/working/{name}',
                    max_steps=args.max_steps, max_length=args.max_length, epochs=args.epochs,
                    gradient_accumulation=args.gradient_accumulation, batch_size=args.batch_size,
                    method=args.method, rank=args.rank, alpha=args.alpha, learning_rate=args.learning_rate,
                    save_every=args.save_every, seed=args.seed, evaluate=args.evaluate,
                    install_dependencies=not args.no_install, wheelhouse=args.wheelhouse,
                    architecture=args.architecture, architecture_layers=args.architecture_layers,
                    loop_repeats=args.loop_repeats, loop_init=args.loop_init, moe_experts=args.moe_experts)
    # Normalize once locally to catch bad options without registering a Kaggle job.
    job = normalize_settings(settings)
    archive = package_code()
    config = dict(id=args.kernel, title=name.replace('-', ' '), code_file=CODE_FILE, language='python',
                  kernel_type='notebook', is_private='true', enable_gpu=('true' if args.device == 'cuda' else 'false'),
                  enable_tpu=('true' if args.device == 'tpu' else 'false'),
                  enable_internet=('false' if args.offline else 'true'), machine_shape=accelerator,
                  dataset_sources=dataset_sources, competition_sources=[], kernel_sources=kernel_sources,
                  model_sources=[])

    def populate(folder):
        write_json(folder / 'kernel-metadata.json', config)
        write_json(folder / CODE_FILE, notebook(job, not args.offline, archive))
        write_json(folder / 'kai-plan.json', {
            'code_sha256': hashlib.sha256(archive).hexdigest(),
            'code_files': list(RUNTIME), 'job': job, 'accelerator': accelerator,
        })

    new_directory(args.output, populate)
    cmd = shlex.join(['kaggle', 'kernels', 'push', '-p', str(args.output), '--accelerator', accelerator])
    print(f'Built locally: {args.output} (private; not uploaded)')
    print(f'Save without running: {cmd} --no-run')
    print(f'Submit a run: {cmd}')
    print(f'Check status: kaggle kernels status {args.kernel}')
    return config


def stage_data(args):
    _, name = resource(args.dataset)
    if not args.license.strip() or not args.license_description.strip():
        raise ValueError('Supply the actual license and usage rights; private upload does not grant rights')
    if any((args.prepared / f).is_symlink() for f in DATA_FILES):
        raise ValueError('Dataset files must be regular files, not symlinks')
    def verify(folder):
        if args.stage in ('cpt', 'rl'):
            return prepare_stage.verify(folder, args.stage)
        return prepare_sft.verify(folder)

    manifest = verify(args.prepared)
    if manifest['review_required']:
        raise ValueError('Do not upload the unreviewed candidate pool as training data')

    def populate(folder):
        for name in DATA_FILES:
            shutil.copyfile(args.prepared / name, folder / name)
        # Check the copied data, not only the source, before creating the upload metadata.
        verify(folder)
        write_json(folder / 'dataset-metadata.json', dict(
            id=args.dataset, title=args.dataset.split('/')[1].replace('-', ' '),
            licenses=[dict(name=args.license)], description=args.license_description))

    # Re-running must land in the same folder, because `kaggle datasets version` takes it.
    staged_directory(args.output, populate)
    cmd = shlex.join(['kaggle', 'datasets', 'create', '-p', str(args.output), '-t'])
    print(f'Staged locally: {args.output} (contains reviewed {args.stage} data; not uploaded)')
    print(f'Upload as private after confirming data rights: {cmd}')
    print(f'Check readiness: kaggle datasets status {args.dataset}')
    return name


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    nb = sub.add_parser('build', help='write kernel-metadata.json and a self-contained notebook')
    nb.add_argument('--kernel', required=True, help='Kaggle owner/notebook-slug')
    nb.add_argument('--output', required=True, type=Path, help='new local upload directory')
    nb.add_argument('--working-output', help='new output directory below /kaggle/working')
    nb.add_argument('--device', choices=ACCELERATORS, default='cuda')
    nb.add_argument('--accelerator', help='Kaggle machine shape matching --device')
    nb.add_argument('--stage', choices=('cpt', 'sft', 'rl', 'qat'), default='sft')
    nb.add_argument('--init-full', help='mounted previous full run (train directory)')
    nb.add_argument('--init-adapter', help='mounted previous run adapter path, with sibling run and summary')
    nb.add_argument('--from-kernel', help='attach and locate the previous Kai training output')
    nb.add_argument('--from-dataset', help='attach an owner/slug and find its prepared split')
    nb.add_argument('--group-size', type=int, help='RL only: samples per prompt (default: 4)')
    nb.add_argument('--max-new-tokens', type=int, help='RL only: generated tokens including EOS')
    nb.add_argument('--mode', choices=('smoke', 'train'), default='smoke')
    nb.add_argument('--data', help='mounted folder containing the reviewed split and manifest')
    nb.add_argument('--model', help='mounted official-format local model snapshot; default pinned Qwen3.5-2B')
    nb.add_argument('--resume', help='trusted mounted checkpoint.pt from the same stage and settings')
    nb.add_argument('--dataset-source', action='append', default=[], help='attach an owner/slug dataset')
    nb.add_argument('--kernel-source', action='append', default=[], help='attach outputs of an owner/slug notebook')
    nb.add_argument('--offline', action='store_true', help='disable internet; provide a snapshot and deps')
    nb.add_argument('--no-install', action='store_true', help='trust preinstalled runtime dependencies')
    nb.add_argument('--wheelhouse', help='mounted folder of compatible dependencies for offline install')
    nb.add_argument('--evaluate', action='store_true', help='include paired Qwen evaluation on CUDA only')
    nb.add_argument('--architecture', choices=('dense', 'loop', 'moe'),
                    help='fresh full jobs default to dense, later stages inherit their parent architecture')
    nb.add_argument('--architecture-layers', help='comma-separated zero-based text layer indices')
    nb.add_argument('--loop-repeats', type=int, help='number of visits to the shared Loop block')
    nb.add_argument('--loop-init', choices=('damped', 'repeat'), help='full loop: damped residuals or plain repeats')
    nb.add_argument('--moe-experts', type=int, help='number of top-1 MoE experts per converted layer')
    nb.add_argument('--method', default='full', choices=('full', 'rslora', 'lora'))
    nb.add_argument('--learning-rate', type=float)
    for key, default in (('max-steps', None), ('max-length', None), ('gradient-accumulation', None),
                         ('epochs', 1), ('batch-size', 1), ('rank', None), ('alpha', None), ('save-every', 50), ('seed', 42)):
        nb.add_argument('--' + key, type=int, default=default)
    nb.set_defaults(function=build)
    data = sub.add_parser('stage-data', help='stage only verified split files and private upload metadata')
    data.add_argument('--stage', choices=('cpt', 'sft', 'rl', 'qat'), default='sft')
    data.add_argument('--prepared', required=True, type=Path)
    data.add_argument('--dataset', required=True, help='Kaggle owner/dataset-slug')
    data.add_argument('--output', required=True, type=Path, help='new local upload directory')
    data.add_argument('--license', required=True, help='actual Kaggle-compatible license name')
    data.add_argument('--license-description', required=True, help='actual redistribution/use rights; never add secrets')
    data.set_defaults(function=stage_data)
    args = p.parse_args(argv)
    try:
        return args.function(args)
    except (ValueError, FileExistsError) as exc:
        p.error(str(exc))


if __name__ == '__main__':
    main()
