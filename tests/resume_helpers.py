"""Shared fixtures and process-isolated runners for the checkpoint resume matrix.

Only tests import this module. Instrumentation lives beside the real trainer and
never changes checkpoint payloads or compatibility checks.
"""
from contextlib import redirect_stderr, redirect_stdout
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import random
import sys

import torch

from training import qwen, train
from training.variable import VariableLengthBatch
from .process_utils import run_command
from .fixtures.qwen import tiny_model

ROOT = Path(__file__).resolve().parents[1]
WORKER = Path(__file__).with_name('resume_matrix_worker.py')
TIMING_FIELDS = {
    'seconds', 'checkpoint_seconds', 'wall_seconds', 'validation_seconds',
    'validation_overhead_seconds', 'validation_overhead_fraction',
    'validation_seconds_estimate', 'supervised_tokens_per_second',
    'valid_tokens_per_second', 'validation_tokens_per_second',
    'peak_allocated_bytes', 'peak_allocated_per_gpu',
}
VOLATILE_FIELDS = {
    'start_step', 'start_attempt', 'skipped_batches_this_run',
    'supervised_tokens_this_run', 'valid_tokens_this_run',
    'training_seconds_total', 'validation_seconds_total',
    'checkpoint_seconds_total', 'calibration', 'training_complete',
    'stop_reason', 'finalize_only', 'start_consecutive_bad_batches',
}


def tensor_digest(value):
    # FSDP2 parameters/optimizer buffers are DTensors; compare the local shard
    # without introducing a collective inside the per-update instrumentation.
    if type(value).__module__.startswith('torch.distributed') and hasattr(value, 'to_local'):
        value = value.to_local()
    value = value.detach().cpu().contiguous()
    # Byte views also support BF16, whose NumPy conversion is unsupported.
    raw = value.reshape(-1).view(torch.uint8)
    return sha256(raw.numpy().tobytes()).hexdigest()


def state_digest(value):
    if torch.is_tensor(value):
        return [str(value.dtype).removeprefix('torch.'), list(value.shape), tensor_digest(value)]
    if isinstance(value, dict):
        return {str(k): state_digest(v) for k, v in sorted(value.items(), key=lambda item: str(item[0]))}
    if isinstance(value, (list, tuple)):
        return [state_digest(v) for v in value]
    if type(value).__module__ == 'numpy':
        return state_digest(value.tolist())
    if isinstance(value, float) and value == 0:
        return 0.0  # Normalize signed zero, not finite non-zero values.
    return value


def rng_digest():
    import numpy as np

    cuda = torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else []
    return state_digest(dict(python=random.getstate(), numpy=np.random.get_state(),
                             torch=torch.get_rng_state(), cuda=cuda))


def batch_identity(examples):
    """Record both plan identity and supervised target tokens, not just lengths."""
    result = []
    for batch in examples:
        if batch is None:  # Distributed empty-tail padding; never duplicate fallback data.
            result.append(None)
            continue
        if isinstance(batch, VariableLengthBatch):
            result.append(dict(kind='packed', samples=list(batch.sample_ids),
                               sample_tokens=[sum(batch.loss_mask[s.start:s.stop])
                                              for s in batch.sample_slices],
                               inputs=list(batch.input_ids), labels=list(batch.labels),
                               loss_mask=list(batch.loss_mask)))
        elif isinstance(batch, train.Example):
            result.append([dict(prompt=list(batch.prompt), target=list(batch.target))])
        else:
            result.append([dict(prompt=list(e.prompt), target=list(e.target)) for e in batch])
    return result


def normalized_row(row):
    return {k: v for k, v in row.items() if k not in TIMING_FIELDS | VOLATILE_FIELDS}


def clean_metrics(row):
    if isinstance(row, dict):
        return {k: clean_metrics(v) for k, v in row.items()}
    if isinstance(row, list):
        return [clean_metrics(v) for v in row]
    if isinstance(row, float) and not torch.isfinite(torch.tensor(row)):
        return str(row)
    return row


def environment():
    return dict(HF_HUB_OFFLINE='1', TOKENIZERS_PARALLELISM='false',
                OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
                KAI_RESUME_TEST_ROOT=str(ROOT))


def run_worker(request_path, trace_path, *, timeout=180):
    env = {**os.environ, **environment(), 'PYTHONPATH': str(ROOT)}
    result = run_command(
        [sys.executable, str(WORKER), str(request_path), str(trace_path)],
        cwd=ROOT, env=env, text=True, capture_output=True, timeout=timeout,
    )
    if result.returncode:
        raise AssertionError(f'resume worker failed ({result.returncode}):\n'
                             f'{result.stdout[-6000:]}\n{result.stderr[-6000:]}')
    return json.loads(Path(trace_path).read_text(encoding='utf-8'))


def run_distributed_worker(request_path, trace_path, *, timeout=300):
    """Two-rank torchrun with tree-wide timeout cleanup and one trace per rank."""
    env = {**os.environ, **environment(), 'KAI_RESUME_DISTRIBUTED': '1',
           'PYTHONPATH': str(Path(request_path).parent) + os.pathsep + str(ROOT)}
    result = run_command(
        [sys.executable, '-m', 'torch.distributed.run', '--standalone', '--nnodes=1',
         '--local-addr=127.0.0.1', '--nproc-per-node=2', str(WORKER),
         str(request_path), str(trace_path)],
        cwd=ROOT, env=env, text=True, capture_output=True, timeout=timeout,
    )
    if result.returncode:
        raise AssertionError(f'distributed resume worker failed ({result.returncode}):\n'
                             f'{result.stdout[-8000:]}\n{result.stderr[-8000:]}')
    traces = []
    for rank in range(2):
        path = Path(trace_path).with_name(
            f'{Path(trace_path).stem}.rank{rank}{Path(trace_path).suffix}')
        traces.append(json.loads(path.read_text(encoding='utf-8')))
    return traces


def prepare_fixture(folder, *, cpt=True, layer_types=None):
    from training import prepare_sft, prepare_stage

    folder.mkdir(parents=True, exist_ok=True)
    if layer_types is None:
        tiny_model(folder / 'tiny')
    else:
        tiny_model(folder / 'tiny', layer_types)
    # Keep the safety-screened SFT fixture while providing a one-token Han answer:
    # its target is then exactly one content token plus EOS, so MTP depth 2 has
    # no auxiliary positions for that sample.
    tokenizer = qwen.load_tokenizer(str(folder / 'tiny'))
    tokenizer.add_tokens(['漢'])
    tokenizer.save_pretrained(folder / 'tiny')
    # MTP fixtures use the same supported one-layer/shared-embedding snapshot
    # contract as tests/test_mtp.py; ordinary cases simply do not enable it.
    from kai_model import mtp
    from safetensors.torch import load_file, save_file
    config_file = folder / 'tiny/config.json'
    config = json.loads(config_file.read_text(encoding='utf-8'))
    config['text_config'].update(mtp_num_hidden_layers=1, mtp_use_dedicated_embeddings=False)
    config_file.write_text(json.dumps(config), encoding='utf-8')
    torch.manual_seed(6)
    initial = qwen.load_model(str(folder / 'tiny'), dtype=torch.float32)
    params = {'mtp.' + k: v.contiguous() for k, v in mtp.Predictor(initial.config).state_dict().items()}
    shard = next((folder / 'tiny').glob('*.safetensors'))
    save_file({**load_file(shard), **params}, shard, metadata={'format': 'pt'})
    if cpt:
        prepare_stage.prepare('cpt', folder / 'cpt')
    dialogs = [dict(instruction=q, output=a) for q, a in (
        ('你好', '你好！'), ('早安', '早安！'), ('明天見', '再見。'),
        ('今天？', '今天！'), ('晚安！', '晚安。'), ('我想問你', '你好。'),
        ('很長的问题需要分成许多token來測試不同長度', '這是一個比較長的回答，用來覆蓋padding與packing。'),
        ('短', '漢'))]
    source = folder / 'dialogs.json'
    source.write_text(json.dumps(dialogs), encoding='utf-8')
    with redirect_stdout(io.StringIO()):
        prepare_sft.main(['--input', str(source), '--reviewed', '--output', str(folder / 'sft')])


def sft_argv(root, output, *extra, stage='sft', device='cpu'):
    data = root / ('cpt' if stage == 'cpt' else 'sft')
    argv = ['--model', str(root / 'tiny'), '--device', device, '--stage', stage,
            '--train', str(data / 'train.jsonl'), '--validation', str(data / 'validation.jsonl'),
            '--max-length', '256', '--batch-size', '2', '--gradient-accumulation', '1',
            '--optimizer', 'adamw', '--eval-every', '1', '--save-every', '1',
            '--no-data-cache', '--no-hf-upload', '--no-wandb', '--output', str(output)]
    return argv + list(extra)

def assert_checkpoint_equal(expected, actual, *, device='cpu'):
    """Exact discrete state; per-dtype GPU tolerances with max diagnostics."""
    maxima = {}

    def compare(a, b, path):
        if torch.is_tensor(a) or torch.is_tensor(b):
            assert torch.is_tensor(a) and torch.is_tensor(b), path
            assert a.shape == b.shape and a.dtype == b.dtype, path
            if a.is_floating_point() and device != 'cpu':
                atol, rtol = tolerance(a.dtype)
                torch.testing.assert_close(a, b, atol=atol, rtol=rtol,
                                           msg=lambda m: f'{path}: {m}')
                if a.numel():
                    delta = (a.float() - b.float()).abs()
                    section = path.split('.')[0]
                    maxima[section] = max(maxima.get(section, 0.), delta.max().item())
            else:
                assert tensor_digest(a) == tensor_digest(b), (
                    f'{path}: tensors differ (CPU requires bit equality)')
        elif isinstance(a, dict):
            assert a.keys() == b.keys(), f'{path}: keys differ: {a.keys() ^ b.keys()}'
            for key in a:
                compare(a[key], b[key], f'{path}.{key}')
        elif isinstance(a, (list, tuple)):
            assert len(a) == len(b), path
            for index, (x, y) in enumerate(zip(a, b)):
                compare(x, y, f'{path}[{index}]')
        else:
            assert a == b, f'{path}: {a!r} != {b!r}'

    for key in ('full', 'optimizer', 'scaler'):
        if key not in expected and key not in actual:
            continue
        assert key in expected and key in actual, f'{key}: section missing'
        compare(expected[key], actual[key], key)
    return maxima


def tolerance(dtype):
    """Absolute/relative floating tolerances selected by the actual tensor dtype."""
    return {
        torch.float64: (1e-12, 1e-12),
        torch.float32: (1e-5, 1e-5),
        torch.float16: (2e-3, 2e-3),
        torch.bfloat16: (2e-2, 2e-2),
    }.get(dtype, (1e-5, 1e-5))


def assert_trace_continues(reference, resumed, split, *, device='cpu'):
    left = reference['updates'][split:]
    right = resumed['updates']
    assert len(left) == len(right), f'update count after checkpoint: {len(left)} != {len(right)}'
    dtype = torch.float32
    if device != 'cpu':
        name = str(reference['checkpoints'][-1]['signature'].get('dtype', 'float32'))
        dtype = {'float16': torch.float16, 'bfloat16': torch.bfloat16}.get(name, torch.float32)
    atol, rtol = (0., 0.) if device == 'cpu' else tolerance(dtype)
    maxima = {}

    def note(path, a, b):
        maxima[path] = max(maxima.get(path, 0.), abs(float(a) - float(b)))

    def same_number(a, b, field):
        if a is None or b is None:
            assert a is b, f'first divergence: {field}: {a!r} != {b!r}'
        elif isinstance(a, float) or isinstance(b, float):
            note(field, a, b)
            torch.testing.assert_close(torch.tensor(a, dtype=torch.float64),
                                       torch.tensor(b, dtype=torch.float64),
                                       atol=atol, rtol=rtol,
                                       msg=lambda m: f'first divergence: {field}: {m}')
        else:
            assert a == b, f'first divergence: {field}: {a!r} != {b!r}'

    def same_tree(a, b, path='metrics'):
        if isinstance(a, dict):
            assert a.keys() == b.keys(), f'first divergence: {path}: keys differ'
            for key in a:
                same_tree(a[key], b[key], f'{path}.{key}')
        elif isinstance(a, list):
            assert len(a) == len(b), f'first divergence: {path}: length differs'
            for index, (x, y) in enumerate(zip(a, b)):
                same_tree(x, y, f'{path}[{index}]')
        elif isinstance(a, float) or isinstance(b, float):
            same_number(a, b, path)
        else:
            assert a == b, f'first divergence: {path}: {a!r} != {b!r}'

    for offset, (a, b) in enumerate(zip(left, right), split + 1):
        # Instrumentation captures the optimizer/scaler after the successful update.
        assert a['step'] == b['step'], f'first divergence at step {offset}: step'
        assert a['attempt'] == b['attempt'], f'first divergence at step {offset}: attempt'
        assert a['data'] == b['data'], f'first divergence at step {offset}: data identity/cursor'
        same_number(a['lr'], b['lr'], f'step {offset}: learning rate')
        for field in ('loss', 'grad_norm', 'supervised_tokens', 'mtp_depth',
                      'ntp_loss', 'mtp_loss', 'epoch'):
            if field in a or field in b:
                same_number(a.get(field), b.get(field), f'step {offset}: {field}')
        if 'collectives' in a or 'collectives' in b:
            assert a.get('collectives') == b.get('collectives'), (
                f'first divergence at step {offset}: collective sync counts')
        if device == 'cpu':
            for section in ('full', 'optimizer', 'scaler'):
                assert a['state'][section] == b['state'][section], (
                    f'first divergence at step {offset}: {section} state')
        # The checkpoint format does not persist RNG state. On this deterministic
        # path model construction reseeds Torch and data/MTP shuffling uses local
        # seeded generators, so all module-level generators must still continue
        # identically; this is not a claim about arbitrary stochastic operators.
        for section in ('python', 'numpy', 'torch', 'cuda'):
            assert a['state']['rng'][section] == b['state']['rng'][section], (
                f'first divergence at step {offset}: {section} RNG state')
    a_metrics = [r for r in reference['metrics'] if r.get('step', 0) > split]
    b_metrics = [r for r in resumed['metrics'] if r.get('step', 0) > split]
    same_tree(a_metrics, b_metrics)
    return maxima


def validation_at_buckets(signature):
    """Build the last source manifest before reverting length buckets for resume tests."""
    from training import data_cache_compat as compat

    # Walk each current exact source bridge before constructing the older
    # validation-prefix fixture; never mix source pins from different releases.
    for bridge in (lambda s: compat.before_context_default(s, {}),
                   compat.before_checkpoint_timer, compat.before_cpt_wandb_continuous,
                   compat.before_lr_telemetry,
                   lambda s: compat._before_source_change(s, compat.CPT_CONTINUATION_SOURCES),
                   compat.before_model_runtime_fixes,
                   lambda s: compat._before_source_change(s, compat.CHECKPOINT_STORAGE),
                   compat.before_packed_projection_batch):
        signature = bridge(signature)
        if signature is None:
            raise AssertionError(f'Validation fixture no longer matches {bridge.__name__}')
    if signature['source_sha256'].get('execution.py') == compat.PLAN_PREFETCH_DEFAULTS['execution.py'][1]:
        signature = compat._before_source_change(signature, compat.PLAN_PREFETCH_DEFAULTS, anchor='execution.py')
    for bridge in (compat.before_hybrid_ce, compat.before_packing_runtime, compat.before_shared_ce, compat.before_independent_offload,
                   compat.before_liger_workspace, compat.before_physical_padded_bfd,
                   compat.before_checkpoint_consistency, compat.before_cpt_execution, compat.before_lastkv, compat.before_fsdp_policies,
                   compat.before_nway_mp):
        signature = bridge(signature)
        if signature is None:
            raise AssertionError(f'Validation fixture no longer matches {bridge.__name__}')
    return signature


def validation_before_engine(signature):
    from training import data_cache_compat as compat

    prior = compat._before_source_change(signature, compat.LENGTH_BUCKETS, anchor='engine/policy.py')
    if prior is None:
        raise AssertionError('Validation fixture no longer matches the length-bucket release')
    return prior
