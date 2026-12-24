"""Build a private, self-contained Kaggle CLI notebook or stage only reviewed data."""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import pprint
import re
import shlex
import shutil
from tempfile import TemporaryDirectory

from .progress_style import NOTEBOOK_PREFIX
from . import optimizer_mix, prepare_sft, prepare_stage
from kai_model.architecture_config import add_gated_residual_option
from .model_flags import add_loop_option, add_loop_layers_option, check_loop_layers

ROOT = Path(__file__).resolve().parents[1]
CODE_FILE = 'kai-training.ipynb'
ACCELERATORS = {'cuda': ('NvidiaTeslaT4', 'NvidiaL4', 'NvidiaL4X1', 'NvidiaTeslaA100', 'NvidiaH100'),
                'tpu': ('TpuV5E8', 'TpuV6E8')}
# Do not package .git, auth files, fixtures, notebooks, arbitrary input data, or user outputs.
RUNTIME = (
    'training/optimizer_mix.py', 'training/optimizer_mix.json', 'training/mixed_optimizer.py', 'training/muon_precision.py',
    'training/timebox.py', 'training/lr_schedule.py', 'training/wsd.py', 'training/lion.py', 'training/arguments.py', 'training/precision.py', 'training/progress.py', 'training/progress_style.py', 'training/data_progress.py', 'training/data_preview.py', 'training/acceleration.py', 'training/gpu_kernels.py', 'training/wandb_monitor.py', 'training/distributed.py', 'training/fsdp2.py', 'training/mp_pipeline.py', 'training/mp_dual.py', 'training/plan_memory.py', 'training/fsdp_optimizers.py', 'kai_model/mtp.py', 'kai_model/mtp_config.py', 'training/optimizers.py', 'training/tpu_full.py', 'training/tpu_probe.py', 'training/full.py', 'training/prepare_stage.py', 'training/cpt.py', 'training/cpt_tokens.py', 'training/rl.py', 'training/qat.py',
    'training/kaggle_job.py', 'training/model_flags.py', 'kai_model/architecture.py', 'kai_model/architecture_config.py', 'kai_model/loop_cache.py', 'kai_model/dual_loop.py', 'kai_model/gated_residual.py',
    'kai_model/__init__.py', 'kai_model/forward.py', 'kai_model/ple_config.py', 'kai_model/ple.py',
    'training/prep_workers.py', 'training/prepared_output.py', 'training/data_cache.py', 'training/data_cache_compat.py', 'training/prepare_sft.py', 'training/qwen.py', 'training/lineage.py',
    'training/requirements-sft.txt', 'training/sft.py', 'training/train.py', 'training/sft_seed.json', 'training/zh_tw.py',
    'evaluation/grading.py', 'evaluation/profiles.py',
    'evaluation/report.py', 'evaluation/suite.py', 'evaluation/sft.py',
    'evaluation/benchmark_utils.py', 'evaluation/training_speed.py',
    'evaluation/benchmarks/__init__.py', 'evaluation/benchmarks/chat.py',
    'evaluation/benchmarks/focus.py', 'evaluation/benchmarks/memory.py',
    'evaluation/benchmarks/sft.py', 'evaluation/benchmarks/sources.json',
    'evaluation/benchmarks/sources.py',
)
DATA_FILES = ('manifest.json', 'train.jsonl', 'validation.jsonl')
STAGED_FILES = (*DATA_FILES, 'dataset-metadata.json')
BUILD_FILES = (CODE_FILE, 'kernel-metadata.json', 'kai-plan.json')
OWNER = re.compile(r'[a-z0-9][a-z0-9_-]{0,49}')
SLUG = re.compile(r'[a-z0-9]+(?:-[a-z0-9]+)*')

FORMAT = 'kai-utf8-cells-v1'
MAGIC = '%%writefile {KAI_REPO}/'

SETUP = """
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

KAI_TEMP = TemporaryDirectory(prefix='kai-kaggle-')
KAI_REPO = Path(KAI_TEMP.name) / 'repo'
for name in KAI_HASHES:
    (KAI_REPO / name).parent.mkdir(parents=True, exist_ok=True)
""".strip()

LAUNCH = ('KAI_PROGRESS_PREFIX = ' + repr(NOTEBOOK_PREFIX) + '\n' + """
def kai_notebook_display():
    try:
        from IPython import get_ipython
        from IPython.display import Pretty, display
    except ImportError:
        return None
    if getattr(get_ipython(), 'kernel', None) is None:
        return None
    return Pretty, display


def kai_show_line(raw, renderer, handles):
    if raw.startswith(KAI_PROGRESS_PREFIX):
        try:
            item = json.loads(raw[len(KAI_PROGRESS_PREFIX):])
            channel, line = item['channel'], item['line']
            if channel not in ('prepare', 'training', 'plan', 'doctor') or not isinstance(line, str) or len(line) > 4096:
                raise ValueError('Unknown progress record')
        except (ValueError, KeyError, TypeError):
            pass
        else:
            if renderer is not None:
                pretty, display = renderer
                try:
                    if channel in handles:
                        handles[channel].update(pretty(line))
                    else:
                        handle = display(pretty(line), display_id=True)
                        if handle is None:
                            raise RuntimeError('Notebook does not support updating this display')
                        handles[channel] = handle
                    return True
                except Exception:
                    # Display transport must never stop a real training run.
                    renderer = None
            print(line, flush=True)
            return renderer is not None
    print(raw, end='' if raw.endswith('\\n') else '\\n', flush=True)
    return renderer is not None


try:
    for name, expected in KAI_HASHES.items():
        path = KAI_REPO / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f'KAI source missing or checksum mismatch: {name}. Rebuild the notebook.')
    settings = Path(KAI_TEMP.name) / 'settings.json'
    settings.write_text(json.dumps(JOB, ensure_ascii=False), encoding='utf-8')
    env = dict(os.environ, PYTHONUNBUFFERED='1', KAI_NOTEBOOK_PROGRESS='events')
    if not ALLOW_INTERNET:
        env.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    # A kernel worker is not a TTY. Relay complete lines to the kernel so IPython can update a display.
    print('KAI code sha256:', KAI_CODE_SHA256, flush=True)
    argv = [sys.executable, '-u', '-m', 'training.kaggle_job', '--settings', str(settings)]
    renderer, handles = kai_notebook_display(), {}
    with subprocess.Popen(argv, cwd=KAI_REPO, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          encoding='utf-8', errors='replace', bufsize=1) as child:
        try:
            for line in child.stdout:
                if not kai_show_line(line, renderer, handles):
                    renderer = None
        except BaseException:
            if child.poll() is None:
                child.terminate()
            raise
        returncode = child.wait()
        if returncode:
            raise subprocess.CalledProcessError(returncode, argv)
finally:
    KAI_TEMP.cleanup()
""".strip())


def slug(value, minimum=3):
    if not (minimum <= len(value) <= 50 and SLUG.fullmatch(value)):
        raise ValueError(f'Invalid Kaggle slug: {value!r}')
    return value


def resource(value, minimum=3):
    items = value.split('/')
    if len(items) != 2 or not OWNER.fullmatch(items[0]):
        raise ValueError(f'Expected Kaggle owner/slug: {value!r}')
    return items[0], slug(items[1], minimum)


def rebuilt_directory(out, populate, allowed):
    """Rewrite a directory this tool wrote; refuse anything holding foreign files."""
    out = Path(out)
    if out.exists() or out.is_symlink():
        if out.is_symlink() or not out.is_dir():
            raise FileExistsError(f'Not a directory this tool wrote: {out}')
        stray = sorted({p.name for p in out.iterdir()} - set(allowed))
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


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def sources(root=ROOT):
    """Return only allowlisted, newline-terminated UTF-8 text, without transforming its bytes."""
    files = {}
    for name in RUNTIME:
        path = root / name
        if not path.is_file() or path.is_symlink() or not path.resolve().is_relative_to(root.resolve()):
            raise ValueError(f'Expected a regular repo file: {name}')
        body = path.read_bytes().decode('utf-8')
        if not body.endswith('\n') or '\r' in body or '\x00' in body:
            raise ValueError(f'{name}: expected LF-terminated UTF-8 text for a notebook source cell')
        files[name] = body
    return files


def file_hashes(files):
    return {name: hashlib.sha256(body.encode('utf-8')).hexdigest() for name, body in files.items()}


def manifest_digest(hashes):
    return hashlib.sha256(json.dumps(hashes, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def summary(job, checksum, config=None, folder=None):
    """Readable header: what this job is, and where to read the code it embeds."""
    config = config or {}
    datasets = ', '.join(f'`{name}`' for name in (config.get('dataset_sources') or [])) or '（未掛資料集）'
    parts = [f"device {job['device']}" if job.get('device') else '',
             f"max_steps {job['max_steps']}" if job.get('max_steps') is not None else '',
             f"max_length {job['max_length']}" if job.get('max_length') is not None else '']
    run = ' · '.join(part for part in parts if part) or '（預設值）'
    return [
        f"# KAI · {job.get('stage', 'training')} / {job.get('mode', 'smoke')}",
        '',
        f"- kernel: `{config.get('id', 'local test build')}`",
        f"- datasets: {datasets}",
        f"- run: {run}",
        f"- code: {len(RUNTIME)} files, sha256 `{checksum[:16]}…`",
        '',
        '每份執行檔都是一格可讀的 UTF-8 原文（`%%writefile`）；最後一格逐檔核對 SHA-256 才開始訓練。',
        '不必下載 GitHub 或上傳另一份程式 Dataset。要在本機逐檔比對，執行：',
        '',
        '```bash',
        f'python3 -m training.kaggle_cli unpack --job {folder or "<build 的 --output>"} --output /tmp/job-code',
        '```',
    ]


def notebook(job, internet, files, config=None, folder=None):
    hashes = file_hashes(files)

    def code(ident, source):
        return dict(cell_type='code', id=ident, metadata={}, source=source.splitlines(keepends=True),
                    execution_count=None, outputs=[])

    header = dict(cell_type='markdown', id='kai-plan', metadata={},
                  source=[line + '\n' for line in summary(job, manifest_digest(hashes), config, folder)])
    # One setting per line; a single 5 KB line is unreadable in the Kaggle editor.
    settings = (f'JOB = {pprint.pformat(job, width=100, sort_dicts=False)}\n'
                f'KAI_CODE_SHA256 = {manifest_digest(hashes)!r}\n'
                f'ALLOW_INTERNET = {internet!r}\n'
                f'KAI_HASHES = {pprint.pformat(hashes, width=100, sort_dicts=False)}\n\n{SETUP}\n')
    cells = [header, code('kai-setup', settings)]
    for i, (name, body) in enumerate(files.items()):
        cells.append(code(f'kai-file-{i:02}', f'{MAGIC}{name}\n{body}'))
    cells.append(code('kai-run', LAUNCH + '\n'))
    return dict(nbformat=4, nbformat_minor=5,
                metadata={'kernelspec': {'name': 'python3', 'language': 'python', 'display_name': 'Python 3'},
                          'language_info': {'name': 'python'}}, cells=cells)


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
    mounted_model = args.model is not None and Path(args.model).is_absolute()
    if any((args.data, mounted_model, args.resume, args.wheelhouse, args.init_full)) and not (dataset_sources or kernel_sources):
        raise ValueError('Mounted paths need a --dataset-source or --kernel-source')
    if args.offline and not mounted_model and args.mode != 'probe':
        raise ValueError('--offline requires --model pointing to an attached pinned snapshot')
    if args.offline and not (args.no_install or args.wheelhouse):
        raise ValueError('--offline requires --no-install or an attached --wheelhouse')
    if args.no_install and args.wheelhouse:
        raise ValueError('--wheelhouse is used for package installation; omit --no-install')
    settings = dict(version=1, stage=args.stage, init_full=args.init_full,
                    from_kernel=args.from_kernel, from_dataset=args.from_dataset,
                    group_size=args.group_size, max_new_tokens=args.max_new_tokens,
                    device=args.device, mode=args.mode, data=args.data, model=args.model, revision=args.revision,
                    resume=args.resume, output=args.working_output or f'/kaggle/working/{name}',
                    max_steps=args.max_steps, max_length=args.max_length, epochs=args.epochs,
                    gradient_accumulation=args.gradient_accumulation, batch_size=args.batch_size,
                    learning_rate=args.learning_rate, optimizer=args.optimizer, warmup=args.warmup,
                    optimizer_mix=getattr(args, 'optimizer_mix', None),
                    warmup_steps=args.warmup_steps, wsd=args.wsd,
                    save_every=args.save_every, seed=args.seed, evaluate=args.evaluate,
                    finalize_only=getattr(args, 'finalize_only', False), split_model=args.split_model,
                    parallelism=args.parallelism,
                    mixed_precision=args.mixed_precision, tf32=args.tf32,
                    mtp=args.mtp, mtp_depth=args.mtp_depth, mtp_min_depth=args.mtp_min_depth,
                    mtp_max_depth=args.mtp_max_depth, mtp_weight=args.mtp_weight,
                    ple=args.ple, ple_groups=args.ple_groups,
                    install_dependencies=not args.no_install, wheelhouse=args.wheelhouse,
                    architecture=args.architecture, loop_layers=args.loop_layers,
                    gated_residual=args.gated_residual)
    # Normalize once locally to catch bad options without registering a Kaggle job.
    job = normalize_settings(settings)
    files = sources()
    hashes = file_hashes(files)
    config = dict(id=args.kernel, title=name.replace('-', ' '), code_file=CODE_FILE, language='python',
                  kernel_type='notebook', is_private='true', enable_gpu=('true' if args.device == 'cuda' else 'false'),
                  enable_tpu=('true' if args.device == 'tpu' else 'false'),
                  enable_internet=('false' if args.offline else 'true'), machine_shape=accelerator,
                  dataset_sources=dataset_sources, competition_sources=[], kernel_sources=kernel_sources,
                  model_sources=[])

    def populate(folder):
        write_json(folder / 'kernel-metadata.json', config)
        write_json(folder / CODE_FILE, notebook(job, not args.offline, files, config, str(args.output)))
        write_json(folder / 'kai-plan.json', {
            'source_format': FORMAT, 'code_sha256': manifest_digest(hashes), 'file_sha256': hashes,
            'code_files': list(RUNTIME), 'job': job, 'accelerator': accelerator,
        })

    # Rebuilding the same folder is the normal loop: adjust flags, rebuild, push again.
    rebuilt_directory(args.output, populate, BUILD_FILES)
    cmd = shlex.join(['kaggle', 'kernels', 'push', '-p', str(args.output), '--accelerator', accelerator])
    print(f'Built locally: {args.output} (private; not uploaded)')
    print(f'Save without running: {cmd} --no-run')
    print(f'Submit a run: {cmd}')
    print(f'Check status: kaggle kernels status {args.kernel}')
    return config


def literals(source):
    """Read the constants a runner cell assigns, without executing it."""
    values = {}
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            try:
                values[node.targets[0].id] = ast.literal_eval(node.value)
            except ValueError:
                continue
    return values


def unpack(args):
    job = Path(args.job)
    plan_file, notebook_file = job / 'kai-plan.json', job / CODE_FILE
    if not (plan_file.is_file() and notebook_file.is_file()):
        raise ValueError(f'{job} is not a folder this tool built; expected kai-plan.json and {CODE_FILE}')
    plan = json.loads(plan_file.read_text(encoding='utf-8'))
    cells = json.loads(notebook_file.read_text(encoding='utf-8'))['cells']
    names = plan['code_files']
    if len(names) != len(set(names)) or any(name not in RUNTIME for name in names):
        raise ValueError('Unrecognized or duplicate notebook source path')
    if plan.get('source_format') == FORMAT:
        if len(cells) != len(names) + 3:
            raise ValueError('Unexpected number of notebook cells')
        declared = literals(''.join(cells[1]['source'])).get('KAI_HASHES', {})
        files = {}
        for name, cell in zip(names, cells[2:-1], strict=True):
            line, _, body = ''.join(cell['source']).partition('\n')
            if cell['cell_type'] != 'code' or line != MAGIC + name:
                raise ValueError(f'Expected a source cell for {name}')
            files[name] = body
        hashes = file_hashes(files)
        if (list(hashes) != names or hashes != declared or hashes != plan.get('file_sha256')
                or manifest_digest(hashes) != plan['code_sha256']):
            raise ValueError('Notebook code checksum mismatch; rebuild the job')
        files = {name: body.encode('utf-8') for name, body in files.items()}
    elif 'source_format' not in plan:
        # Read already-built ZIP notebooks only. New notebooks never use this format.
        import base64
        import io
        from zipfile import ZipFile

        values = literals(''.join(cells[1]['source']))
        if 'ENCODED_ARCHIVE' not in values or list(values.get('SOURCE_FILES') or []) != names:
            raise ValueError('Legacy notebook checksum or allowlist mismatch')
        payload = base64.b64decode(values['ENCODED_ARCHIVE'], validate=True)
        if hashlib.sha256(payload).hexdigest() != plan['code_sha256']:
            raise ValueError('Legacy notebook checksum or allowlist mismatch')
        with ZipFile(io.BytesIO(payload)) as archive:
            if archive.namelist() != names or sum(x.file_size for x in archive.infolist()) > 8_000_000:
                raise ValueError('Unexpected legacy archive contents')
            files = {name: archive.read(name) for name in names}
    else:
        raise ValueError('Unknown notebook source format')
    out = Path(args.output)
    if out.exists() and (out.is_symlink() or not out.is_dir() or any(out.iterdir())):
        raise FileExistsError(f'{out} already exists; choose a new folder')

    def populate(folder):
        for name, body in files.items():
            target = folder / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(body)

    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as temp:
        stage = Path(temp) / 'code'
        stage.mkdir()
        populate(stage)
        if out.exists():
            out.rmdir()
        shutil.move(str(stage), str(out))
    print(f'Extracted {len(plan["code_files"])} files to {out} (sha256 {plan["code_sha256"][:16]}…)')
    return plan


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

    cache_files = []
    if args.include_token_cache:
        from . import data_cache

        kind = 'sft' if args.stage == 'qat' else args.stage
        if kind == 'cpt':
            from . import cpt_tokens

            cache_files = cpt_tokens.portable_files(args.prepared)
        if not cache_files:
            cache_files = data_cache.portable_files(args.prepared, kind)
        if not cache_files:
            raise ValueError('No matching token files; prepare CPT with --tokenizer or build a portable token cache')
        if args.output.exists() or args.output.is_symlink():
            raise FileExistsError('Stage the portable token cache into a fresh output directory')

    def populate(folder):
        for name in DATA_FILES:
            shutil.copyfile(args.prepared / name, folder / name)
        for source, filename in cache_files:
            shutil.copyfile(source, folder / filename)
        # Check the copied data, not only the source, before creating the upload metadata.
        verify(folder)
        if cache_files and args.stage == 'cpt':
            cpt_tokens.inspect(folder)
        write_json(folder / 'dataset-metadata.json', dict(
            id=args.dataset, title=args.dataset.split('/')[1].replace('-', ' '),
            licenses=[dict(name=args.license)], description=args.license_description))

    # Re-running must land in the same folder, because `kaggle datasets version` takes it.
    rebuilt_directory(args.output, populate, STAGED_FILES)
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
    from .precision import add_options as add_precision_options

    add_precision_options(nb)
    from kai_model import mtp_config, ple_config

    mtp_config.add_options(nb)
    ple_config.add_options(nb)
    nb.add_argument('--split-model', action='store_true', help='explicitly split full training across two CUDA GPUs')
    nb.add_argument('--parallelism', choices=('mp', 'mp-pipeline'), help='explicit serial or pipelined two-GPU MP')
    nb.add_argument('--accelerator', help='Kaggle machine shape matching --device')
    nb.add_argument('--stage', choices=('cpt', 'sft', 'rl', 'qat'), default='sft')
    nb.add_argument('--init-full', help='mounted previous full run (train directory)')
    nb.add_argument('--from-kernel', help='attach and locate the previous KAI training output')
    nb.add_argument('--from-dataset', help='attach an owner/slug and find its prepared split')
    nb.add_argument('--group-size', type=int, help='RL only: samples per prompt (default: 4)')
    nb.add_argument('--max-new-tokens', type=int, help='RL only: generated tokens including EOS')
    nb.add_argument('--mode', choices=('smoke', 'train', 'probe'), default='smoke', help='probe: download-free native TPU hardware check')
    nb.add_argument('--data', help='mounted folder containing the reviewed split and manifest')
    nb.add_argument('--model', help='Hub model ID or mounted snapshot; required for fresh train/optional for smoke')
    nb.add_argument('--revision', help='Hub revision to pin; inherited with the model when continuing a run')
    nb.add_argument('--resume', help='trusted mounted checkpoint.pt from the same stage and settings')
    nb.add_argument('--dataset-source', action='append', default=[], help='attach an owner/slug dataset')
    nb.add_argument('--kernel-source', action='append', default=[], help='attach outputs of an owner/slug notebook')
    nb.add_argument('--offline', action='store_true', help='disable internet; provide a snapshot and deps')
    nb.add_argument('--no-install', action='store_true', help='trust preinstalled runtime dependencies')
    nb.add_argument('--wheelhouse', help='mounted folder of compatible dependencies for offline install')
    nb.add_argument('--evaluate', action='store_true', help='include paired Qwen evaluation on CUDA only')
    nb.add_argument('--finalize-only', action='store_true',
                    help='with --resume at the epoch/step limit: finish validation and summary without new updates')
    add_loop_option(nb)
    add_loop_layers_option(nb)
    add_gated_residual_option(nb)
    nb.add_argument('--optimizer', choices=('adafactor', 'lion', 'mix'))
    optimizer_mix.add_option(nb)
    nb.add_argument('--learning-rate', type=float)
    from . import wsd

    wsd.add_options(nb)
    for key, default in (('max-steps', None), ('max-length', None), ('gradient-accumulation', None),
                         ('epochs', 1), ('batch-size', 1), ('save-every', 50), ('seed', 42)):
        nb.add_argument('--' + key, type=int, default=default)
    nb.set_defaults(function=build)
    un = sub.add_parser('unpack', help='extract the code a built notebook would run')
    un.add_argument('--job', required=True, type=Path, help='folder produced by build')
    un.add_argument('--output', required=True, type=Path, help='new folder for the extracted code')
    un.set_defaults(function=unpack)
    data = sub.add_parser('stage-data', help='stage only verified split files and private upload metadata')
    data.add_argument('--stage', choices=('cpt', 'sft', 'rl', 'qat'), default='sft')
    data.add_argument('--prepared', required=True, type=Path)
    data.add_argument('--dataset', required=True, help='Kaggle owner/dataset-slug')
    data.add_argument('--output', required=True, type=Path, help='new local upload directory')
    data.add_argument('--include-token-cache', action='store_true',
                      help='also stage matching prepared/token-cache files; use a new output directory')
    data.add_argument('--license', required=True, help='actual Kaggle-compatible license name')
    data.add_argument('--license-description', required=True, help='actual redistribution/use rights; never add secrets')
    data.set_defaults(function=stage_data)
    args = p.parse_args(argv)
    if args.function is build:
        check_loop_layers(p, args)
        optimizer_mix.check_args(p, args)
    try:
        return args.function(args)
    except (ValueError, FileExistsError) as exc:
        p.error(str(exc))


if __name__ == '__main__':
    main()
