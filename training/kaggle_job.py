"""Run a single Lai Kaggle job from settings JSON. Performs no Kaggle API calls."""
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

from . import full, mtp_config
from .architecture_config import RECURRENT, architecture_settings, read_architecture
from .qwen import MODEL_ID, MODEL_REVISION

ROOT = Path(__file__).resolve().parents[1]
KAGGLE_ROOT = Path('/kaggle')
REQ = ROOT / 'training/requirements-sft.txt'
TPU_TORCH = 'torch==2.12.0+cpu'
TPU_DEPS = ['torch_tpu==0.3.0', 'libtpu==0.0.54']
POSITIVE = {'batch_size': 1, 'epochs': 1, 'save_every': 50}
OPTIONAL_POSITIVE = ('max_steps', 'max_length', 'gradient_accumulation')
PATHS = ('data', 'model', 'resume', 'wheelhouse', 'init_adapter', 'init_full')
STAGE_LR = full.LR
ADAPTER_LR = {'cpt': 5e-5, 'sft': 1e-4, 'rl': 1e-6, 'qat': 5e-6}
DEFAULTS = dict(version=1, mode='smoke', device='cuda', output=None, method='full', rank=None, alpha=None,
                learning_rate=None, stage='sft', group_size=None, max_new_tokens=None, revision=None,
                from_kernel=None, from_dataset=None, seed=42, evaluate=False, install_dependencies=True, split_model=False, parallelism=None,
                architecture=None, architecture_layers=None, moe_experts=None, mixed_precision=None, tf32=None,
                mtp=False, mtp_depth=None, mtp_weight=mtp_config.DEFAULT_WEIGHT,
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
    if type(cfg['version']) is not int or cfg['version'] != 1:
        raise ValueError('Expected settings version 1')
    if cfg['device'] not in ('cuda', 'tpu') or cfg['mode'] not in ('smoke', 'train', 'probe'):
        raise ValueError('Set device to cuda or tpu, and mode to smoke, train or probe')
    stage = cfg['stage']
    if not isinstance(stage, str) or stage not in STAGE_LR:
        raise ValueError('Expected cpt, sft, rl or qat')
    if cfg['method'] not in ('full', 'rslora', 'lora'):
        raise ValueError('method must be full, rslora or lora')
    whole = cfg['method'] == 'full'
    from .precision import MIXED, TF32, require_options

    if (cfg['mixed_precision'] not in (None, *MIXED) or cfg['tf32'] not in (None, *TF32)):
        raise ValueError('Invalid mixed_precision or tf32 setting.')
    require_options(cfg['mixed_precision'], cfg['tf32'], device=cfg['device'])
    if type(cfg['mtp']) is not bool:
        raise ValueError('mtp must be a boolean')
    if cfg['mtp']:
        if cfg['device'] != 'cuda' or not whole or stage not in ('cpt', 'sft', 'qat'):
            raise ValueError('MTP requires full CPT/SFT or Dense QAT on CUDA')
        if cfg['mtp_depth'] is None:
            cfg['mtp_depth'] = mtp_config.DEFAULT_DEPTH
        if type(cfg['mtp_depth']) is not int or not 1 <= cfg['mtp_depth'] <= mtp_config.MAX_DEPTH:
            raise ValueError('Invalid MTP depth')
    elif cfg['mtp_depth'] is not None:
        raise ValueError('mtp_depth requires mtp')
    if type(cfg['mtp_weight']) not in (int, float) or not math.isfinite(cfg['mtp_weight']) or cfg['mtp_weight'] <= 0:
        raise ValueError('mtp_weight must be finite and positive')
    if type(cfg['split_model']) is not bool:
        raise ValueError('split_model must be a boolean')
    if cfg['parallelism'] not in (None, 'mp', 'mp-pipeline') or (cfg['parallelism'] and cfg['split_model']):
        raise ValueError('Choose mp or mp-pipeline without the older --split-model flag')
    if (cfg['split_model'] or cfg['parallelism']) and (not whole or cfg['device'] != 'cuda'):
        raise ValueError('Layer-split training requires CUDA full-parameter training')
    if cfg['parallelism'] == 'mp-pipeline' and (stage not in ('cpt', 'sft') or cfg['mtp']):
        raise ValueError('MP pipeline in Kaggle requires full CUDA CPT/SFT without MTP')
    if whole and cfg['architecture'] == 'moe':
        raise ValueError('Full training supports Dense/DualLoop/LoopRes; MoE requires --method rslora on CUDA')
    if (whole and cfg['init_adapter']) or (not whole and cfg['init_full']):
        raise ValueError('Do not mix full checkpoints with adapters')
    for key, default in [('rank', 16), ('alpha', 8)]:
        if whole:
            if cfg[key] is not None:
                raise ValueError('rank/alpha do not apply to full training')
        elif cfg[key] is None:
            cfg[key] = default
        elif type(cfg[key]) is not int or cfg[key] < 1:
            raise ValueError(f'{key} must be a positive integer')
    if cfg['learning_rate'] is None:
        cfg['learning_rate'] = (STAGE_LR if whole else ADAPTER_LR)[stage]
    source_key = 'init_full' if whole else 'init_adapter'
    for source, path in [('from_dataset', 'data'), ('from_kernel', source_key)]:
        if cfg[source] is not None:
            if not isinstance(cfg[source], str) or not re.fullmatch(
                    r'[a-z0-9][a-z0-9_-]{0,49}/[a-z0-9]+(?:-[a-z0-9]+)*', cfg[source]):
                raise ValueError(f'Expected owner/slug for {source}')
            if cfg[path] is not None:
                raise ValueError(f'Use {source} OR an explicit {path} path')
    parent = cfg[source_key] or cfg['from_kernel']
    if not whole and stage != 'sft' and cfg['device'] == 'tpu':
        raise ValueError('TPU adapter jobs support dense SFT only; use --method full for other stages')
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
    if cfg['architecture'] is None and not (whole and parent):
        cfg['architecture'] = 'dense'
    if cfg['mode'] == 'probe':
        if cfg['mixed_precision'] is not None or cfg['tf32'] is not None:
            raise ValueError('TPU probe has a fixed precision policy.')
        if cfg['device'] != 'tpu' or stage != 'sft' or not whole or cfg['evaluate']:
            raise ValueError('probe requires --device tpu, full, and no train stage or evaluation override')
        if any(cfg[k] for k in ('data', 'model', 'resume', 'init_full', 'init_adapter', 'from_dataset', 'from_kernel')):
            raise ValueError('probe constructs its own synthetic Qwen; do not supply model, data or prior runs')
        fixed = {'max_steps': 1, 'gradient_accumulation': 1, 'batch_size': 1, 'epochs': 1,
                 'max_length': 6, 'seed': 42, 'save_every': 50, 'learning_rate': STAGE_LR['sft']}
        if any(cfg[k] is not None and cfg[k] != val for k, val in fixed.items()):
            raise ValueError('probe has fixed synthetic inputs and one update; use smoke to customize training')
        cfg.update(fixed)
    arch = job_architecture(cfg)
    if cfg['mode'] == 'probe' and arch['architecture'] != 'dense':
        raise ValueError('TPU probe requires Dense')
    if arch['architecture'] in RECURRENT and (not whole or stage not in ('cpt', 'sft')
                                              or cfg['device'] != 'cuda'):
        raise ValueError(f"{arch['architecture']} Kaggle jobs require full CPT/SFT on CUDA")
    if not whole and arch['architecture'] != 'dense' and (stage != 'sft' or parent):
        raise ValueError('MoE requires a stock SFT start')
    if not whole and arch['architecture'] != 'dense' and cfg['device'] == 'tpu':
        raise ValueError('Experimental MoE jobs require CUDA, not TPU')
    cfg.update(architecture_layers=arch['layers'] if arch['architecture'] != 'dense' else None,
               moe_experts=arch['experts'] if arch['architecture'] == 'moe' else None)
    for key in ('evaluate', 'install_dependencies'):
        if type(cfg[key]) is not bool:
            raise ValueError(f'{key} must be a boolean')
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
    if type(lr) not in (int, float) or not 0 < lr < math.inf:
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
        cfg['output'] = str(working / ('lai-' + cfg['device'] + '-' + mode))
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
                             ('from_kernel', 'notebooks', 'init_full' if cfg['method'] == 'full' else 'init_adapter')]:
        if cfg[key] is None:
            continue
        owner, slug = cfg[key].split('/')
        candidates = set()
        for mount in (root / 'input' / slug, root / 'input' / kind / owner / slug):
            if field == 'data':
                paths = [mount] if (mount / 'manifest.json').is_file() else []
            elif field == 'init_full':
                paths = [p for p in (mount / 'train', mount / slug / 'train') if (p / 'checkpoint.pt').is_file()]
            else:
                paths = [mount / 'train/adapter', mount / slug / 'train/adapter']
            for path in paths:
                if path.is_dir() and child_of(path.resolve(), (root / 'input').resolve()):
                    candidates.add(path.resolve())
        if len(candidates) != 1:
            raise ValueError(f'Expected one mount for {cfg[key]}; use an explicit --{field.replace("_", "-")} path')
        cfg[field] = str(candidates.pop())
        cfg[key] = None
    return cfg


def job_architecture(cfg):
    return architecture_settings('dense' if cfg['architecture'] is None else cfg['architecture'],
                                 cfg['architecture_layers'],
                                 experts=cfg['moe_experts'])


def architecture_args(cfg):
    # Forward only supported, mode-specific options into the ordinary trainer CLI.
    arch = job_architecture(cfg)
    kind = arch['architecture']
    if kind == 'dense':
        return []
    args = ['--architecture', kind, '--architecture-layers', ','.join(map(str, arch['layers']))]
    if kind == 'moe':
        args.extend(('--moe-experts', arch['experts']))
    return args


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
from peft import PeftModel
"""
    execute([python, '-c', check, cfg['device'], REQ], env)


def train_job(python, cfg, data, out, env):
    rl = cfg['stage'] == 'rl'
    whole = cfg['method'] == 'full'
    if whole and cfg['init_full']:
        previous = read_settings(Path(cfg['init_full']) / 'run.json')['signature']
        if previous['method'] != 'full':
            raise ValueError('Expected a full parent run, not an adapter')
        if cfg['architecture'] is not None and job_architecture(cfg) != previous['architecture']:
            if not (cfg['stage'] == 'sft' and previous['architecture']['architecture'] == 'dense'
                    and cfg['architecture'] == 'dualloop'):
                raise ValueError('Architecture mismatch with the parent full run')
    command = [python, '-m', 'training.progress', cfg['stage']]
    if rl:
        args = ['--data', data, '--group-size', cfg['group_size'], '--max-new-tokens', cfg['max_new_tokens']]
    else:
        args = ['--train', data / 'train.jsonl', '--validation', data / 'validation.jsonl',
                '--stage', cfg['stage'], *architecture_args(cfg)]
        for key in ('gradient_accumulation', 'batch_size', 'method', 'rank', 'alpha'):
            if cfg[key] is not None:
                args.extend(('--' + key.replace('_', '-'), cfg[key]))
    args.extend(('--max-length', cfg['max_length']))
    for key in ('model', 'revision', 'resume', 'init_adapter', 'init_full'):
        if cfg[key]:
            args.extend(('--' + key.replace('_', '-'), cfg[key]))
    if cfg['mode'] == 'smoke' and not (cfg['model'] or cfg['resume'] or cfg['init_full'] or cfg['init_adapter']):
        args.extend(('--model', MODEL_ID))
    if cfg['split_model']:
        args.append('--split-model')
    if cfg['parallelism']:
        args.extend(('--parallelism', cfg['parallelism']))
    if cfg['mtp']:
        args.extend(('--mtp', '--mtp-depth', cfg['mtp_depth'], '--mtp-weight', cfg['mtp_weight']))
    for key in ('device', 'max_steps', 'epochs', 'learning_rate', 'save_every', 'seed', 'mixed_precision', 'tf32'):
        if cfg[key] is not None:
            args.extend(('--' + key.replace('_', '-'), cfg[key]))
    execute([*command, *args, '--output', out / 'train'], env)
    required = ('run.json', 'summary.json', 'metrics.jsonl', 'checkpoint.pt')
    if not whole:
        required += ('adapter/adapter_config.json', 'adapter/adapter_model.safetensors',
                     'adapter/chat_template.jinja', 'adapter/tokenizer.json')
    if missing := [f for f in required if not (out / 'train' / f).is_file()]:
        raise RuntimeError(f'Trainer did not write expected outputs: {missing}')
    arch = job_architecture(cfg)
    summary = read_settings(out / 'train/summary.json')
    if whole:
        run = read_settings(out / 'train/run.json')
        hw = run['hardware']
        expected = previous['architecture'] if cfg['init_full'] and cfg['architecture'] is None else arch
        if (run['signature']['method'] != 'full' or run['signature']['architecture'] != expected
                or summary.get('format') != full.FORMAT or not summary.get('checkpoint_sha256')
                or not hw['total_parameters'] or hw['trainable_parameters'] != hw['total_parameters']):
            raise RuntimeError('Full training did not produce the expected model and architecture')
    elif arch['architecture'] != 'dense' and read_architecture(out / 'train/adapter') != arch:
        raise RuntimeError('Adapter is missing its matching, validated architecture description')
    if rl:
        verified = summary['policy_tokens_this_run'] > 0 and all(
            0 <= summary[k]['exact'] <= 1 for k in ('validation_before', 'validation_after'))
    else:
        verified = summary['supervised_tokens_this_run'] > 0 and all(
            math.isfinite(summary[k]) for k in ('validation_loss_before', 'validation_loss_after'))
    if not (summary['step'] > summary['start_step'] and verified):
        raise RuntimeError('Training completed without a verifiable update')
    return summary


def run(cfg, kaggle_root=KAGGLE_ROOT):
    cfg = resolve_mounts(cfg, kaggle_root)
    check_paths(cfg, kaggle_root)
    out = Path(cfg['output'])
    out.mkdir(parents=True)
    smoke_default = cfg['mode'] == 'smoke' and not (cfg['model'] or cfg['resume']
                                                        or cfg['init_full'] or cfg['init_adapter'])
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
        print(f'Lai Kaggle job: {phase} / {status}', flush=True)

    mark('prepare')
    env = os.environ.copy()
    if cfg['model'] and Path(cfg['model']).is_absolute():
        env['HF_HUB_OFFLINE'] = '1'
    scratch = kaggle_root / 'temp'
    try:
        with TemporaryDirectory(prefix='lai-job-', dir=scratch if scratch.is_dir() else None) as tmp:
            temp = Path(tmp)
            # Do not include the snapshot/cache, environment or seed in notebook outputs.
            env.setdefault('HF_HOME', str(temp / 'hf'))
            # Trainer may also reuse a matching portable token-cache next to mounted data.
            env.setdefault('LAI_DATA_CACHE_DIR', str(temp / 'data-cache'))
            if cfg['mode'] == 'probe':
                env['HF_HUB_OFFLINE'] = '1'
                mark('environment')
                python = python_runtime(cfg, temp, env)
                preflight(python, cfg, env)
                mark('tpu_probe')
                execute([python, '-m', 'training.tpu_probe', '--architecture', cfg['architecture'],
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
                target = (['--full-run', out / 'train'] if cfg['method'] == 'full'
                          else ['--adapter', out / 'train/adapter'])
                execute([python, '-m', 'evaluation.sft', *model, '--device', 'cuda',
                         *target, '--output', out / 'eval'], env)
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
