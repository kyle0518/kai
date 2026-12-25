"""Run a single KAI Kaggle job from settings JSON. Performs no Kaggle API calls."""
import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory

from . import full, optimizer_mix, prepare_sft
from kai_model import mtp_config, ple_config
from kai_model.architecture_config import RECURRENT, architecture_settings, public_architecture, validate_loop_layers
from .qwen import MODEL_ID, MODEL_REVISION, REVISIONS, SHAPES, size_key
from .model_flags import loop_flags

ROOT = Path(__file__).resolve().parents[1]
KAGGLE_ROOT = Path('/kaggle')
REQ = ROOT / 'training/requirements-sft.txt'
TPU_TORCH = 'torch==2.12.0+cpu'
TPU_DEPS = ['torch_tpu==0.3.0', 'libtpu==0.0.54']
POSITIVE = {'batch_size': 1, 'epochs': 1, 'save_every': 50}
OPTIONAL_POSITIVE = ('max_steps', 'max_length', 'gradient_accumulation')
PATHS = ('data', 'model', 'resume', 'wheelhouse', 'init_full')
STAGE_LR = full.LR
DEFAULTS = dict(version=1, mode='smoke', device='cuda', output=None,
                learning_rate=None, optimizer=None, optimizer_mix=None, warmup=False, warmup_steps=None, wsd=False, stage='sft', group_size=None, max_new_tokens=None, revision=None,
                from_kernel=None, from_dataset=None, seed=42, evaluate=False, finalize_only=False,
                install_dependencies=True, split_model=False, parallelism=None,
                architecture='dense', architecture_layers=None, loop_layers=None,
                gated_residual=False, mixed_precision=None, tf32=None,
                mtp=False, mtp_depth=None, mtp_min_depth=None, mtp_max_depth=None, mtp_weight=mtp_config.DEFAULT_WEIGHT,
                ple=False, ple_groups=None,
                **POSITIVE, **dict.fromkeys((*PATHS, *OPTIONAL_POSITIVE)))


def child_of(path, root):
    return path != root and path.is_relative_to(root)


def normalize_settings(raw, root=KAGGLE_ROOT):
    """Validate config and apply defaults without touching files or devices."""
    if not isinstance(raw, dict):
        raise ValueError('Settings must be a JSON object')
    if unknown := raw.keys() - DEFAULTS.keys():
        raise ValueError(f'Unknown job settings: {", ".join(sorted(unknown))}')
    cfg = {**DEFAULTS, **raw}
    cfg['architecture'] = public_architecture(cfg['architecture'])
    if cfg['loop_layers'] is not None:
        try:
            validate_loop_layers(cfg['loop_layers'])
        except ValueError as error:
            raise ValueError(str(error)) from error
        if public_architecture(cfg['architecture'] or 'dense') != 'loop':
            raise ValueError('loop_layers requires Loop')
    if type(cfg['version']) is not int or cfg['version'] != 1:
        raise ValueError('Expected settings version 1')
    if cfg['device'] not in ('cuda', 'tpu') or cfg['mode'] not in ('smoke', 'train', 'probe'):
        raise ValueError('Set device to cuda or tpu, and mode to smoke, train or probe')
    stage = cfg['stage']
    if not isinstance(stage, str) or stage not in STAGE_LR:
        raise ValueError('Expected cpt, sft, rl or qat')
    from .precision import MIXED, TF32, require_options

    if (cfg['mixed_precision'] not in (None, *MIXED) or cfg['tf32'] not in (None, *TF32)):
        raise ValueError('Invalid mixed_precision or tf32 setting.')
    require_options(cfg['mixed_precision'], cfg['tf32'], device=cfg['device'])
    if type(cfg['mtp']) is not bool:
        raise ValueError('mtp must be a boolean')
    depths = (cfg['mtp_depth'], cfg['mtp_min_depth'], cfg['mtp_max_depth'])
    if cfg['mtp']:
        if cfg['device'] != 'cuda' or stage not in ('cpt', 'sft', 'qat'):
            raise ValueError('MTP requires full CPT/SFT or Dense QAT on CUDA')
        if not cfg['resume'] or any(value is not None for value in depths):
            low, high = mtp_config.bounds(*depths)
            if cfg['mtp_depth'] is None:
                cfg['mtp_min_depth'], cfg['mtp_max_depth'] = low, high
    elif any(value is not None for value in depths):
        raise ValueError('MTP depth options require mtp')
    if type(cfg['mtp_weight']) not in (int, float) or not math.isfinite(cfg['mtp_weight']) or cfg['mtp_weight'] <= 0:
        raise ValueError('mtp_weight must be finite and positive')
    if type(cfg['split_model']) is not bool:
        raise ValueError('split_model must be a boolean')
    if cfg['parallelism'] not in (None, 'mp', 'mp-pipeline') or (cfg['parallelism'] and cfg['split_model']):
        raise ValueError('Choose mp or mp-pipeline without the older --split-model flag')
    if (cfg['split_model'] or cfg['parallelism']) and cfg['device'] != 'cuda':
        raise ValueError('Layer-split training requires CUDA full-parameter training')
    if cfg['parallelism'] == 'mp-pipeline' and (stage not in ('cpt', 'sft') or cfg['mtp'] or cfg['ple']):
        raise ValueError('MP pipeline in Kaggle requires full CUDA CPT/SFT without MTP or PLE')
    if type(cfg['gated_residual']) is not bool:
        raise ValueError('gated_residual must be a boolean')
    if cfg['gated_residual'] and (cfg['device'] != 'cuda' or stage not in ('cpt', 'sft')):
        raise ValueError('Gated Residual requires CPT/SFT on CUDA')
    if cfg['ple'] is None:  # Older archived notebook job settings omitted this feature.
        cfg['ple'] = False
    if type(cfg['ple']) is not bool:
        raise ValueError('ple must be a boolean')
    if cfg['ple']:
        if (cfg['device'] != 'cuda' or stage not in ('cpt', 'sft')
                or cfg['architecture'] not in (None, 'dense', 'loop')):
            raise ValueError('PLE requires full Dense/Loop CPT or SFT on CUDA')
        depth = job_depth(cfg)
        if cfg['ple_groups'] is not None or depth:
            width = cfg['loop_layers'] or (len(cfg['architecture_layers'])
                                           if cfg['architecture_layers'] is not None else 8)
            default = ple_config.default_for_model(
                depth, job_model_type(cfg), width,
                cfg['architecture_layers'] if public_architecture(cfg['architecture'] or 'dense') == 'loop'
                else None)
            cfg['ple_groups'] = list(ple_config.groups(cfg['ple_groups'] or default))
    elif cfg['ple_groups'] is not None:
        raise ValueError('ple_groups requires ple')
    if cfg['optimizer'] not in (None, 'adafactor', 'lion', 'mix'):
        raise ValueError('Choose optimizer adafactor, lion or mix')
    if cfg['device'] == 'tpu' and cfg['optimizer'] in ('lion', 'mix'):
        raise ValueError('Full TPU training requires optimizer adafactor')
    if cfg['optimizer'] == 'mix' and stage == 'rl':
        raise ValueError('Mixed optimizer does not support RL')
    if cfg['optimizer_mix'] is not None:
        if cfg['optimizer'] != 'mix':
            raise ValueError('optimizer_mix requires optimizer mix')
        cfg['optimizer_mix'] = optimizer_mix.validate(cfg['optimizer_mix'])
    if cfg['learning_rate'] is None and not cfg['resume']:
        cfg['learning_rate'] = full.default_lr(stage, cfg['optimizer'] or 'adafactor')
    for source, path in [('from_dataset', 'data'), ('from_kernel', 'init_full')]:
        if cfg[source] is not None:
            if not isinstance(cfg[source], str) or not re.fullmatch(
                    r'[a-z0-9][a-z0-9_-]{0,49}/[a-z0-9]+(?:-[a-z0-9]+)*', cfg[source]):
                raise ValueError(f'Expected owner/slug for {source}')
            if cfg[path] is not None:
                raise ValueError(f'Use {source} OR an explicit {path} path')
    parent = cfg['init_full'] or cfg['from_kernel']
    if stage in ('rl', 'qat') and not parent:
        raise ValueError('RL and QAT require --from-kernel or a previous stage directory')
    if stage == 'cpt' and parent:
        raise ValueError('CPT starts from a stock model')
    if stage == 'rl':
        for key, default in [('group_size', 4), ('max_new_tokens', 32)]:
            if cfg[key] is None:
                cfg[key] = default
            if type(cfg[key]) is not int or cfg[key] < 2:
                raise ValueError(f'RL {key} must be at least 2')
        if cfg['batch_size'] != 1 or cfg['gradient_accumulation'] not in (None, 1):
            raise ValueError('RL uses a serial group of samples per update')
        cfg['gradient_accumulation'] = 1
    elif cfg['group_size'] is not None or cfg['max_new_tokens'] is not None:
        raise ValueError('Use group_size and max_new_tokens only for RL')
    if cfg['architecture'] is None and not parent:
        cfg['architecture'] = 'dense'
    if type(cfg['warmup']) is not bool or type(cfg['wsd']) is not bool:
        raise ValueError('warmup and wsd must be booleans')
    if (cfg['warmup'] or cfg['wsd']) and cfg['warmup_steps'] is not None:
        raise ValueError('warmup and wsd cannot be combined with warmup_steps')
    if cfg['warmup_steps'] is not None and (type(cfg['warmup_steps']) is not int or cfg['warmup_steps'] < 0):
        raise ValueError('warmup_steps must be a nonnegative integer')
    if cfg['mode'] == 'probe':
        if cfg['wsd'] or cfg['warmup'] or cfg['warmup_steps']:
            raise ValueError('probe does not support LR warmup or WSD; use smoke to customize training')
        if cfg['mixed_precision'] is not None or cfg['tf32'] is not None:
            raise ValueError('TPU probe has a fixed precision policy.')
        if cfg['device'] != 'tpu' or stage != 'sft' or cfg['evaluate']:
            raise ValueError('probe requires --device tpu, full, and no train stage or evaluation override')
        if any(cfg[k] for k in ('data', 'model', 'resume', 'init_full', 'from_dataset', 'from_kernel')):
            raise ValueError('probe constructs its own synthetic Qwen; do not supply model, data or prior runs')
        fixed = {'max_steps': 1, 'gradient_accumulation': 1, 'batch_size': 1, 'epochs': 1,
                 'max_length': 6, 'seed': 42, 'save_every': 50, 'learning_rate': STAGE_LR['sft']}
        if any(cfg[k] is not None and cfg[k] != val for k, val in fixed.items()):
            raise ValueError('probe has fixed synthetic inputs and one update; use smoke to customize training')
        cfg.update(fixed)
    had_architecture_layers = cfg.get('architecture_layers') is not None
    arch = job_architecture(cfg)
    if cfg['mode'] == 'probe' and arch['architecture'] != 'dense':
        raise ValueError('TPU probe requires Dense')
    if arch['architecture'] in RECURRENT and (stage not in ('cpt', 'sft')
                                              or cfg['device'] != 'cuda'):
        raise ValueError(f"{arch['architecture']} Kaggle jobs require full CPT/SFT on CUDA")
    # Do not turn a provisional pre-config layout into a saved interval for
    # local/resumed jobs. Known built-ins retain the historical normalized
    # architecture_layers list; explicit lists remain authoritative.
    cfg.update(architecture_layers=(arch['layers']
                                    if arch['architecture'] != 'dense'
                                    and (had_architecture_layers or job_depth(cfg) is not None) else None))
    for key in ('evaluate', 'install_dependencies', 'finalize_only'):
        if type(cfg[key]) is not bool:
            raise ValueError(f'{key} must be a boolean')
    if cfg['finalize_only'] and not cfg['resume']:
        raise ValueError('finalize_only requires resume')
    if cfg['evaluate'] and cfg['device'] == 'tpu':
        raise ValueError('Run paired evaluation separately on CUDA/CPU for TPU outputs')
    if cfg['wheelhouse'] is not None and not cfg['install_dependencies']:
        raise ValueError('wheelhouse requires install_dependencies=true')
    for key in (*POSITIVE, *OPTIONAL_POSITIVE):
        value = cfg[key]
        if value is None and key in OPTIONAL_POSITIVE:
            continue
        if type(value) is not int or value < 1:
            raise ValueError(f'{key} must be a positive integer')
    if type(cfg['seed']) is not int or not 0 <= cfg['seed'] < 2**32:
        raise ValueError('seed must be a nonnegative 32-bit integer')
    lr = cfg['learning_rate']
    if lr is not None and (type(lr) not in (int, float) or not 0 < lr < math.inf):
        raise ValueError('learning_rate must be positive and finite')
    working, inputs = root / 'working', root / 'input'
    mode = cfg['mode']
    if mode == 'train' and not (cfg['data'] or cfg['from_dataset']):
        raise ValueError('mode=train requires a prepared data directory, not the built-in smoke seed')
    if mode == 'train' and not (cfg['model'] or cfg['resume'] or parent):
        raise ValueError('Fresh training requires --model HUB_ID_OR_MOUNTED_SNAPSHOT')
    if cfg['revision'] is not None and (not isinstance(cfg['revision'], str) or not cfg['revision'].strip()):
        raise ValueError('Expected a non-empty Hub --revision')
    if cfg['model'] and isinstance(cfg['model'], str) and cfg['model'].startswith('/') and cfg['revision']:
        raise ValueError('Do not set --revision with a mounted local model snapshot')
    if cfg['output'] is None:
        cfg['output'] = str(working / ('kai-' + cfg['device'] + '-' + mode))
    for key in (*PATHS, 'output'):
        value = cfg[key]
        if key != 'output' and value is None:
            continue
        allowed = (working,) if key == 'output' else (working, inputs)
        if not isinstance(value, str) or not value or any(c in value for c in '\r\n\x00'):
            raise ValueError(f'{key} must be an absolute mounted path')
        path = Path(value)
        if key == 'model' and not path.is_absolute():
            if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*', value):
                raise ValueError('Expected a Hub model ID (OWNER/MODEL) or a mounted snapshot')
            continue
        if '..' in path.parts or not any(child_of(path, prefix) for prefix in allowed):
            raise ValueError(f'{key} must be inside {" or ".join(map(str, allowed))}')
        cfg[key] = str(path)
    if cfg['max_length'] is None:
        cfg['max_length'] = 256 if mode == 'smoke' else 512
    if cfg['gradient_accumulation'] is None:
        cfg['gradient_accumulation'] = (2 if cfg['parallelism'] == 'mp-pipeline' else 1) if mode == 'smoke' else 16
    if cfg['parallelism'] == 'mp-pipeline' and cfg['gradient_accumulation'] < 2:
        raise ValueError('MP pipeline needs two or more microbatches per update')
    if cfg['max_steps'] is None and mode == 'smoke':
        cfg['max_steps'] = 1
    if cfg['max_length'] < 2 or (stage == 'rl' and cfg['max_new_tokens'] >= cfg['max_length']):
        raise ValueError('Invalid context or RL generation budget')
    if cfg['max_steps'] is None and stage == 'rl':
        cfg['max_steps'] = 100
    return cfg


def resolve_mounts(cfg, root):
    """Support both flattened and namespaced Kaggle input mount layouts."""
    cfg = cfg.copy()
    for key, kind, field in [('from_dataset', 'datasets', 'data'),
                             ('from_kernel', 'notebooks', 'init_full')]:
        if cfg[key] is None:
            continue
        owner, slug = cfg[key].split('/')
        candidates = set()
        for mount in (root / 'input' / slug, root / 'input' / kind / owner / slug):
            if field == 'data':
                paths = [mount] if (mount / 'manifest.json').is_file() else []
            else:
                paths = [p for p in (mount / 'train', mount / slug / 'train') if (p / 'checkpoint.pt').is_file()]
            for path in paths:
                if path.is_dir() and child_of(path.resolve(), (root / 'input').resolve()):
                    candidates.add(path.resolve())
        if len(candidates) != 1:
            raise ValueError(f'Expected one mount for {cfg[key]}; use an explicit --{field.replace("_", "-")} path')
        cfg[field] = str(candidates.pop())
        cfg[key] = None
    return cfg


def job_model_type(cfg):
    """Return a built-in's text type without reading the Hub during validation."""
    model = cfg.get('model') or MODEL_ID
    if model in REVISIONS and cfg.get('revision') in (None, REVISIONS[model]):
        return 'qwen3_5_moe_text' if SHAPES[size_key(model)][6] else 'qwen3_5_text'
    return None


def job_depth(cfg):
    if cfg.get('resume') or cfg.get('init_full'):
        return None  # Resolve inherited models and trained PLE indices in the worker.
    model = cfg.get('model') or MODEL_ID
    if model in REVISIONS and cfg.get('revision') in (None, REVISIONS[model]):
        return SHAPES[size_key(model)][0]
    return None


def job_architecture(cfg):
    return architecture_settings(cfg['architecture'] or 'dense', cfg.get('architecture_layers'),
                                 depth=job_depth(cfg), loop_layers=cfg.get('loop_layers'),
                                 gated_residual=cfg.get('gated_residual', False))


def architecture_args(cfg):
    # Forward only supported, mode-specific options into the ordinary trainer CLI.
    arch = job_architecture(cfg)
    return [*loop_flags(arch['architecture'], cfg.get('loop_layers')),
            *(['--gated-residual'] if arch.get('gated_residual') else [])]


def read_settings(path):
    def no_duplicates(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f'Duplicate settings key: {key}')
            result[key] = value
        return result
    return json.loads(path.read_text(encoding='utf-8'), object_pairs_hook=no_duplicates)


def check_paths(cfg, kaggle_root):
    working = kaggle_root / 'working'
    out = Path(cfg['output'])
    if not working.is_dir() or not child_of(out.resolve(), working.resolve()):
        raise ValueError(f'Output must resolve inside writable {working}')
    if out.exists() or out.is_symlink():
        raise FileExistsError(f'Use a new output directory: {out}')
    for key in PATHS:
        if cfg[key] is None or key == 'model' and not Path(cfg[key]).is_absolute():
            continue
        p = Path(cfg[key])
        if not (p.is_file() if key == 'resume' else p.is_dir()):
            raise FileNotFoundError(f'{key} is not mounted: {p}')


def execute(argv, env):
    subprocess.run(list(map(str, argv)), cwd=ROOT, env=env, check=True)


def python_runtime(cfg, temp, env):
    """Retain CUDA-enabled torch for GPU; use an independent TorchTPU venv.

    Kaggle's /usr/bin/python3 has no working ensurepip, so a plain `python -m venv`
    dies before the image has a pip. Create the environment without pip and let the
    venv python import the image's pip through --system-site-packages instead.
    """
    if not cfg['install_dependencies']:
        return sys.executable
    cuda = cfg['device'] == 'cuda'
    venv = temp / 'venv'
    execute([sys.executable, '-m', 'venv', '--without-pip', '--system-site-packages', venv], env)
    python = venv / 'bin/python'
    pip = [python, '-m', 'pip', '--disable-pip-version-check', 'install', '--no-cache-dir']
    wheelhouse = cfg['wheelhouse']
    source = ['--no-index', '--find-links', wheelhouse] if wheelhouse else []
    if not cuda:
        execute([*pip, *(source or ['--index-url', 'https://download.pytorch.org/whl/cpu']),
                 TPU_TORCH], env)
    execute([*pip, *source, '-r', REQ, *([] if cuda else TPU_DEPS)], env)
    if cuda:
        offline = ['--wheelhouse', wheelhouse] if wheelhouse else []
        execute([python, '-m', 'training.gpu_kernels', *offline], env)
    return python


def preflight(python, cfg, env):
    # The child Python sees the installed versions; the Notebook needs no imports.
    check = """
from importlib.metadata import version
from pathlib import Path
import sys

for line in Path(sys.argv[2]).read_text().splitlines():
    line = line.strip()
    if not line or line.startswith('#'):
        continue
    name, expected = line.split('==')
    if version(name) != expected:
        raise RuntimeError(f'{name} must be {expected}; found {version(name)}')
import torch
if sys.argv[1] == 'cuda':
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable: choose a GPU accelerator in kernels push')
    print(f'CUDA {torch.version.cuda} / {torch.cuda.get_device_name()} / Torch {torch.__version__}')
    from training.gpu_kernels import check_installed
    check_installed()
    print(torch.ones(1, device='cuda').cpu())
else:
    import torch_tpu
    print(f'Torch {torch.__version__} / torch_tpu {version("torch-tpu")} / libtpu {version("libtpu")}')
    print(torch.tpu.get_device_properties())
    if not torch.accelerator.is_available() or torch.accelerator.current_accelerator().type != 'tpu':
        raise RuntimeError('No native TPU visible. Select a TPU accelerator; no CPU fallback.')
    x = torch.ones((32, 32), device='tpu', dtype=torch.bfloat16, requires_grad=True)
    (x @ x).float().mean().backward()
    grad = x.grad.detach().float().cpu()
    assert torch.isfinite(grad).all() and grad.abs().sum() > 0, 'TPU backward failed'
from transformers import Qwen3_5ForCausalLM
"""
    execute([python, '-c', check, cfg['device'], REQ], env)


def verifiable_summary(summary, *, rl, out):
    """Accept normal updates or a verified, fully validated recovery artifact."""
    recovery = summary.get('finalize_only') is True
    progress = summary['step'] - summary['start_step']
    finalized = (recovery and summary.get('training_complete') is True
                 and progress == 0 and summary['step'] > 0)

    def finite(value):
        return type(value) in (int, float) and math.isfinite(value)

    def valid_rate(row):
        return isinstance(row, dict) and finite(row.get('exact')) and 0 <= row['exact'] <= 1

    if rl:
        before, after = summary['validation_before'], summary['validation_after']
        metrics_ok = valid_rate(after) and (valid_rate(before) or (finalized and before is None))
        tokens = summary['policy_tokens_this_run']
    else:
        before = summary['validation_loss_before']
        after = summary['validation_loss_after']
        metrics_ok = finite(after) and (finite(before) or (finalized and before is None))
        tokens = summary['supervised_tokens_this_run']
    if ((recovery and not finalized) or not (progress > 0 or finalized)
            or not metrics_ok or not (tokens > 0 or finalized)):
        return False
    checkpoint = out / 'checkpoint.pt'
    if summary.get('checkpoint_sha256') != prepare_sft.file_hash(checkpoint):
        return False
    if not finalized:
        return True

    import torch
    state = torch.load(checkpoint, map_location='cpu', weights_only=True, mmap=True)
    extra = state.get('extra') or {}
    attempt_key = 'attempts' if rl else 'attempt'
    return (type(summary.get(attempt_key)) is int and state.get('step') == summary['step']
            and extra.get('phase') == 'publish' and extra.get(attempt_key) == summary[attempt_key])


def train_job(python, cfg, data, out, env):
    rl = cfg['stage'] == 'rl'
    if cfg['init_full']:
        previous = read_settings(Path(cfg['init_full']) / 'run.json')['signature']
        if previous['method'] != 'full':
            raise ValueError('Expected a full parent run, not an adapter')
        if cfg['stage'] != 'sft':
            requested = job_architecture(cfg)
            prior = previous['architecture']
            same_recurrent = (requested['architecture'] == prior['architecture']
                              and requested['architecture'] in RECURRENT)
            if same_recurrent:
                width = cfg.get('loop_layers')
                if width is not None and width != len(prior['layers']):
                    raise ValueError('Cannot change Loop width during stage transfer')
            elif requested != prior:
                raise ValueError('Architecture mismatch with the parent full run')
    command = [python, '-m', 'training.progress', cfg['stage']]
    if rl:
        args = ['--data', data, '--group-size', cfg['group_size'], '--max-new-tokens', cfg['max_new_tokens']]
    else:
        args = ['--train', data / 'train.jsonl', '--validation', data / 'validation.jsonl',
                '--stage', cfg['stage'], *architecture_args(cfg)]
        for key in ('gradient_accumulation', 'batch_size'):
            if cfg[key] is not None:
                args.extend(('--' + key.replace('_', '-'), cfg[key]))
    args.extend(('--max-length', cfg['max_length']))
    for key in ('model', 'revision', 'resume', 'init_full'):
        if cfg[key]:
            args.extend(('--' + key.replace('_', '-'), cfg[key]))
    if cfg['mode'] == 'smoke' and not (cfg['model'] or cfg['resume'] or cfg['init_full']):
        args.extend(('--model', MODEL_ID))
    if cfg['split_model']:
        args.append('--split-model')
    if cfg['parallelism']:
        args.extend(('--parallelism', cfg['parallelism']))
    if cfg['mtp']:
        args.extend(('--mtp', '--mtp-weight', cfg['mtp_weight']))
        for key in ('mtp_depth', 'mtp_min_depth', 'mtp_max_depth'):
            if cfg[key] is not None:
                args.extend(('--' + key.replace('_', '-'), cfg[key]))
    if cfg['ple']:
        args.append('--ple')
        if cfg['ple_groups'] is not None:
            args.extend(('--ple-groups', ','.join(map(str, cfg['ple_groups']))))
    if cfg['wsd']:
        args.append('--wsd')
    elif cfg['warmup']:
        args.append('--warmup')
    if cfg.get('finalize_only'):
        args.append('--finalize-only')
    for key in ('device', 'max_steps', 'epochs', 'optimizer', 'learning_rate', 'warmup_steps', 'save_every', 'seed', 'mixed_precision', 'tf32'):
        if cfg[key] is not None:
            args.extend(('--' + key.replace('_', '-'), cfg[key]))
    if cfg.get('optimizer_mix') is not None:
        optimizer_config = out / 'optimizer-mix.json'
        optimizer_config.write_text(json.dumps(cfg['optimizer_mix'], indent=2) + '\n', encoding='utf-8')
        args.extend(('--optimizer-config', optimizer_config))
    execute([*command, *args, '--output', out / 'train'], env)
    required = ('run.json', 'summary.json', 'metrics.jsonl', 'checkpoint.pt')
    if missing := [f for f in required if not (out / 'train' / f).is_file()]:
        raise RuntimeError(f'Trainer did not write expected outputs: {missing}')
    arch = job_architecture(cfg)
    summary = read_settings(out / 'train/summary.json')
    run = read_settings(out / 'train/run.json')
    hw = run['hardware']
    actual = run['signature'].get('architecture')
    architecture_ok = isinstance(actual, dict) and actual == arch
    if arch['architecture'] in RECURRENT:
        depth = hw['physical_layers']
        fresh = not cfg.get('resume') and not cfg.get('init_full')
        if fresh:
            # Local models learn their depth in the worker. Re-resolve the
            # expected fresh layout there instead of comparing with depth 24.
            expected = architecture_settings(
                arch['architecture'], layers=cfg.get('architecture_layers'),
                repeats=arch.get('repeats'), experts=arch.get('experts'), depth=depth,
                loop_layers=cfg.get('loop_layers') if cfg.get('architecture_layers') is None else None,
                gated_residual=arch.get('gated_residual', False))
            architecture_ok = actual == expected
        else:
            # Resume/transfer inherits the exact saved interval. Validate the
            # actual artifact, and check only explicitly requested constraints.
            try:
                restored = architecture_settings(
                    actual['architecture'], layers=actual['layers'], repeats=actual['repeats'],
                    experts=actual['experts'], depth=depth,
                    gated_residual=actual.get('gated_residual', False))
                architecture_ok = restored == actual
            except (KeyError, TypeError, ValueError):
                architecture_ok = False
            if cfg.get('architecture_layers') is not None and isinstance(actual, dict):
                architecture_ok = architecture_ok and actual.get('layers') == cfg['architecture_layers']
            if cfg.get('loop_layers') is not None and isinstance(actual, dict):
                architecture_ok = architecture_ok and len(actual.get('layers', ())) == cfg['loop_layers']
    if (run['signature']['method'] != 'full' or not architecture_ok
            or summary.get('format') != full.FORMAT or not summary.get('checkpoint_sha256')
            or not hw['total_parameters'] or hw['trainable_parameters'] != hw['total_parameters']):
        raise RuntimeError('Full training did not produce the expected model and architecture')
    if cfg['ple'] and (not run['signature'].get('ple') or (cfg['ple_groups'] is not None
            and run['signature']['ple']['groups'] != cfg['ple_groups'])):
        raise RuntimeError('Full training did not produce the expected PLE groups')
    if not verifiable_summary(summary, rl=rl, out=out / 'train'):
        raise RuntimeError('Training completed without a verifiable update')
    return summary


def run(cfg, kaggle_root=KAGGLE_ROOT):
    cfg = resolve_mounts(cfg, kaggle_root)
    check_paths(cfg, kaggle_root)
    out = Path(cfg['output'])
    out.mkdir(parents=True)
    smoke_default = cfg['mode'] == 'smoke' and not (cfg['model'] or cfg['resume']
                                                        or cfg['init_full'])
    record = dict(settings=cfg, model=MODEL_ID if smoke_default else cfg['model'],
                  revision=MODEL_REVISION if smoke_default else cfg['revision'])

    if cfg['mode'] == 'probe':
        record.update(model='synthetic-qwen3.5-2-layer', revision=None)

    def mark(phase, status='running', **info):
        record.update(phase=phase, status=status, updated=datetime.now(timezone.utc).isoformat(), **info)
        tmp = out / '.job.json.tmp'
        tmp.write_text(json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False) + '\n',
                       encoding='utf-8')
        tmp.replace(out / 'job.json')
        print(f'KAI Kaggle job: {phase} / {status}', flush=True)

    mark('prepare')
    env = os.environ.copy()
    if cfg['model'] and Path(cfg['model']).is_absolute():
        env['HF_HUB_OFFLINE'] = '1'
    scratch = kaggle_root / 'temp'
    try:
        with TemporaryDirectory(prefix='kai-job-', dir=scratch if scratch.is_dir() else None) as tmp:
            temp = Path(tmp)
            # Do not include the snapshot/cache, environment or seed in notebook outputs.
            env.setdefault('HF_HOME', str(temp / 'hf'))
            # Trainer may also reuse a matching portable token-cache next to mounted data.
            env.setdefault('KAI_DATA_CACHE_DIR', str(temp / 'data-cache'))
            if cfg['mode'] == 'probe':
                env['HF_HUB_OFFLINE'] = '1'
                mark('environment')
                python = python_runtime(cfg, temp, env)
                preflight(python, cfg, env)
                mark('tpu_probe')
                execute([python, '-m', 'training.tpu_probe',
                         '--output', out / 'probe.json'], env)
                evidence = read_settings(out / 'probe.json')
                if not (evidence.get('synthetic') is True and evidence.get('update_steps') == 1
                        and evidence.get('device', '').split(':')[0] == 'tpu'
                        and evidence.get('architecture') == cfg['architecture']
                        and evidence.get('grad_norm', 0) > 0 and evidence.get('checkpoint_bytes', 0) > 0):
                    raise RuntimeError('Incomplete evidence for a native TPU update')
                mark('done', 'complete', probe=evidence)
                return record
            data = Path(cfg['data']) if cfg['data'] else temp / 'seed-data'
            custom = cfg['stage'] in ('cpt', 'rl')
            prep = ['training.prepare_stage', cfg['stage']] if custom else ['training.prepare_sft']
            if cfg['data'] is None:
                execute([sys.executable, '-m', *prep, *(['--smoke'] if custom else []), '--output', data], env)
            # The actual trainer audits this split before loading model weights; don't scan or tokenize it twice.
            if not all((data / f).is_file() for f in ('train.jsonl', 'validation.jsonl')):
                raise ValueError('Use reviewed train/validation splits, not unreviewed candidates')
            mark('environment')
            python = python_runtime(cfg, temp, env)
            preflight(python, cfg, env)
            mark('train')
            summary = train_job(python, cfg, data, out, env)
            identity = read_settings(out / 'train/run.json')['signature']
            record.update(model=identity['model'], revision=identity['revision'])
            if cfg['evaluate']:
                mark('evaluate', training=summary)
                model = ['--model', identity['model']]
                if identity['revision']:
                    model += ['--revision', identity['revision']]
                execute([python, '-m', 'evaluation.sft', *model, '--device', 'cuda',
                         '--full-run', out / 'train', '--output', out / 'eval'], env)
                if not (out / 'eval/summary.json').is_file():
                    raise RuntimeError('Evaluation did not write a summary')
            mark('done', 'complete', training=summary)
    except (Exception, KeyboardInterrupt) as exc:
        # Leave completed artifacts and the last stage in the Notebook's output/logs.
        mark(record['phase'], 'failed', error=type(exc).__name__)
        raise
    return record


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--settings', type=Path, required=True, help='job JSON from the launcher')
    parser.add_argument('--validate-only', action='store_true',
                        help='print resolved defaults without installing or downloading anything')
    args = parser.parse_args(argv)
    try:
        cfg = normalize_settings(read_settings(args.settings))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    if args.validate_only:
        print(json.dumps(cfg, ensure_ascii=False, indent=2, allow_nan=False))
        return cfg
    return run(cfg)


if __name__ == '__main__':
    main()
