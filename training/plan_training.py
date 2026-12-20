"""Recommend one CUDA layout for a fresh full CPT/SFT run, without training."""
import argparse
from dataclasses import asdict, dataclass
from itertools import permutations
import json
from math import prod
import os
from pathlib import Path
import shlex

from . import qwen

GIB = 2**30
MODES = {
    'single': 'Single GPU',
    'ddp': 'DDP (full replica per GPU)',
    'split': 'Two-GPU layer split',
    'fsdp2': 'FSDP2 (sharded weights, gradients and optimizer)',
}


@dataclass(frozen=True)
class GPU:
    index: int
    name: str
    free: int
    total: int
    bf16: bool


@dataclass(frozen=True)
class Layout:
    mode: str
    cards: tuple
    floor: tuple
    reserve: int

    @property
    def spare(self):
        return min(g.free - need for g, need in zip(self.cards, self.floor, strict=True))

    @property
    def roomy(self):
        return self.spare >= self.reserve


def detect(torch):
    cards, errors = [], []
    count = torch.cuda.device_count() if torch.cuda.is_available() else 0
    for index in range(count):
        try:
            with torch.cuda.device(index):
                free, total = torch.cuda.mem_get_info()
                cards.append(GPU(index, torch.cuda.get_device_name(index), free, total,
                                 torch.cuda.is_bf16_supported(including_emulation=False)))
        except (RuntimeError, OSError) as error:
            errors.append(f'cuda:{index}: unable to measure memory: {error}')
    nccl = bool(count and torch.distributed.is_available() and torch.distributed.is_nccl_available())
    return cards, count, nccl, errors


def pinned_text_config():
    # Language-backbone dimensions and RoPE from the exact Qwen3.5-2B-Base
    # config at qwen.BASE_REVISION. Ignore vision/MTP: Lai does not train them here.
    from transformers import Qwen3_5TextConfig

    return Qwen3_5TextConfig(
        vocab_size=248320, hidden_size=2048, intermediate_size=6144,
        num_hidden_layers=24, num_attention_heads=8, num_key_value_heads=2, head_dim=256,
        layer_types=(['linear_attention'] * 3 + ['full_attention']) * 6,
        linear_conv_kernel_dim=4, linear_key_head_dim=128, linear_value_head_dim=128,
        linear_num_key_heads=16, linear_num_value_heads=16, tie_word_embeddings=True,
        max_position_embeddings=262144, attn_output_gate=True, rms_norm_eps=1e-6,
        rope_parameters={'rope_type': 'default', 'rope_theta': 1e7, 'partial_rotary_factor': .25,
                         'mrope_interleaved': True, 'mrope_section': [11, 11, 10]},
    )


def model_budget(args, torch):
    from transformers import AutoConfig, Qwen3_5ForCausalLM, Qwen3_5TextConfig
    from . import full
    from .architecture import apply_architecture
    from .architecture_config import architecture_settings

    revision = qwen.training_revision(args.model, args.revision)
    if (args.model, revision) == (qwen.BASE_ID, qwen.BASE_REVISION):
        config = pinned_text_config()
    else:
        config = AutoConfig.from_pretrained(args.model, revision=revision, trust_remote_code=False)
        config = config.get_text_config()
    if not isinstance(config, Qwen3_5TextConfig):
        raise ValueError('The planner supports the Qwen3.5 text backbone only')
    if args.max_length > config.max_position_embeddings:
        raise ValueError(f'--max-length exceeds the model context ({config.max_position_embeddings:,})')
    settings = architecture_settings(args.architecture)
    # Meta tensors provide shapes only. Never read safetensors or allocate model weights.
    with torch.device('meta'):
        model = Qwen3_5ForCausalLM(config)
        model.tie_weights()
        if args.architecture == 'loopres':
            apply_architecture(model, 'loopres', settings['layers'], settings['repeats'])
    if not all(p.is_meta for p in model.parameters()):
        raise RuntimeError('The model did not support allocation-free shape inspection')
    if config.tie_word_embeddings and model.lm_head.weight is not model.model.embed_tokens.weight:
        raise RuntimeError('Could not verify the input/output weight tie in the memory estimate')
    _, single = full.plan(model, 1, settings, args.optimizer)
    cut, split = full.plan(model, 2, settings, args.optimizer) if len(model.model.layers) > 1 else (None, ())
    shapes = tuple(tuple(p.shape) for p in model.parameters())
    return revision, dict(single=sum(single[0]), split=tuple(map(sum, split)), cut=cut,
                          shapes=shapes, vocab=config.vocab_size,
                          parameters=sum(prod(shape) for shape in shapes))


def fsdp_floor(shapes, count):
    # FSDP2 shards along dimension 0. Use the largest local partition per
    # parameter, FP32 weight/grad/two AdamW moments and one local optimizer update.
    # This deliberately does not count all-gathers, activations or the CUDA allocator.
    sizes = [((s[0] + count - 1) // count) * prod(s[1:]) if s else 1 for s in shapes]
    return 16 * sum(sizes) + 8 * max(sizes)


def recommend(cards, budget, *, goal, optimizer, batch_size, max_length, nccl):
    """One conservative heuristic; never turn an estimate into a fit guarantee."""
    candidates = []
    reserve = max(2 * GIB, 4 * batch_size * max_length * budget['vocab'])
    cards = sorted((g for g in cards if optimizer != 'muon' or g.bf16),
                   key=lambda g: (-g.free, g.index))
    for gpu in cards:
        candidates.append(Layout('single', (gpu,), (budget['single'],), reserve))
    if nccl and goal == 'throughput':
        for bf16 in (True, False):
            replicas = tuple(g for g in cards if g.bf16 == bf16
                             and g.free >= budget['single'] + reserve)
            if len(replicas) > 1:
                candidates.append(Layout('ddp', replicas, (budget['single'],) * len(replicas), reserve))
    if len(budget['split']) == 2 and len(cards) > 1:
        for pair in permutations(cards, 2):
            candidates.append(Layout('split', pair, budget['split'], reserve))
    if nccl and optimizer == 'adamw':
        # Prefer the fewest cards that make a sharded layout viable; no CPU offload
        # or optimizer change is inferred from a limited memory snapshot.
        gather_reserve = max(reserve, 4 * max(map(prod, budget['shapes'])))
        for count in range(2, len(cards) + 1):
            floor = fsdp_floor(budget['shapes'], count)
            candidates.append(Layout('fsdp2', tuple(cards[:count]), (floor,) * count, gather_reserve))

    order = ('ddp', 'single', 'split', 'fsdp2') if goal == 'throughput' else ('single','split','fsdp2')
    roomy = [layout for layout in candidates if layout.roomy]
    if roomy:
        return min(roomy, key=lambda x: (order.index(x.mode),
                                         -len(x.cards) if x.mode == 'ddp' else len(x.cards), -x.spare))
    feasible = [layout for layout in candidates if layout.spare > 0]
    return max(feasible, key=lambda x: (x.spare, -len(x.cards)), default=None)


def selected_visibility(indices, count, original):
    if original is None and tuple(indices) == tuple(range(count)):
        return None
    mapping = original.split(',') if original is not None else list(map(str, range(count)))
    if len(mapping) < count:
        raise ValueError('Cannot preserve the original CUDA_VISIBLE_DEVICES mapping safely')
    return ','.join(mapping[i].strip() for i in indices)


def unused_output(requested, stage):
    base = Path(requested or f'runs/{stage}-01')
    for i in range(10000):
        path = base if not i else Path(f'{base}-{i}')
        if not path.exists() and not path.is_symlink():
            return str(path)
    raise ValueError(f'No unused training output name near {base}')


def command(args, revision, layout, count, original_visibility):
    indices = tuple(g.index for g in layout.cards)
    visible = selected_visibility(indices, count, original_visibility)
    flags = ['./lai', 'train', args.stage, '--device', 'cuda', '--architecture', args.architecture,
             '--model', args.model, '--optimizer', args.optimizer, '--max-length', str(args.max_length),
             '--batch-size', str(args.batch_size), '--data', args.data or f'data/{args.stage}',
             '--output', unused_output(args.output, args.stage)]
    if revision:
        flags.extend(('--revision', revision))
    if layout.mode == 'split':
        flags.append('--split-model')
    if layout.mode in ('ddp', 'fsdp2'):
        flags.extend(('--nproc', str(len(indices))))
    if layout.mode == 'fsdp2':
        flags.append('--fsdp2')
    return ('CUDA_VISIBLE_DEVICES=' + shlex.quote(visible) + ' ' if visible is not None else '') + shlex.join(flags)


def report(args, torch):
    cards, count, nccl, errors = detect(torch)
    torch_version = getattr(torch, '__version__', None)
    cuda_build = getattr(getattr(torch, 'version', None), 'cuda', None)
    result = dict(torch_version=str(torch_version) if torch_version else None, cuda_build=cuda_build, stage=args.stage, model=args.model, architecture=args.architecture, optimizer=args.optimizer,
                  max_length=args.max_length, batch_size=args.batch_size, goal=args.goal, gpus=[asdict(g) for g in cards],
                  notes=errors, recommendation=None)
    if not cards:
        result['reason'] = ('Could not read free memory on any CUDA GPU. Check that CUDA GPUs are visible, '
                            'then run ./lai doctor to diagnose the environment.')
        if torch_version and cuda_build is None:
            result['notes'].append('This PyTorch build has no CUDA support. Use the README GPU environment setup.')
        return result
    if args.optimizer == 'muon' and not hasattr(torch.optim, 'Muon'):
        result['reason'] = 'Muon is unavailable in this PyTorch build; run the documented environment setup.'
        return result
    revision, budget = model_budget(args, torch)
    result.update(revision=revision, parameters=budget['parameters'], single_floor_bytes=budget['single'])
    layout = recommend(cards, budget, goal=args.goal, optimizer=args.optimizer, batch_size=args.batch_size,
                       max_length=args.max_length, nccl=nccl)
    if layout is None:
        result['reason'] = 'No supported CUDA layout fits the selected settings and available GPU memory.'
        result['notes'].append('Free GPU memory, use a GPU with more VRAM, or choose a smaller model, '
                               'then rerun ./lai plan.')
        if len(cards) > 1 and nccl and args.optimizer != 'adamw':
            result['notes'].append('FSDP2 requires AdamW. Only rerun with --optimizer adamw if you want to change it.')
        if args.optimizer == 'muon' and not any(g.bf16 for g in cards):
            result['notes'].append('Muon needs native BF16 GPUs.')
        return result

    reasons = {
        'single': 'One GPU clears the estimated memory floor; no multi-GPU communication is needed.',
        'ddp': 'Throughput requested, and every selected GPU has room for a complete replica.',
        'split': 'Split one full model across two GPUs instead of storing a replica on each.',
        'fsdp2': 'Shard AdamW state, weights and gradients across the selected ranks, without changing optimizer.',
    }
    result.update(recommendation=layout.mode, reason=reasons[layout.mode],
                  selected_gpus=[g.index for g in layout.cards], floor_bytes=layout.floor,
                  reserve_bytes=layout.reserve, roomy=layout.roomy,
                  recommended_usage=command(args, revision, layout, count, os.environ.get('CUDA_VISIBLE_DEVICES')))
    result['notes'].append('Memory is a lower-bound estimate, not measured training VRAM. Activations, allocator '
                           'overhead and any FSDP2 all-gathers can make actual peaks higher.')
    if not layout.roomy:
        result['notes'].append('Tight memory: free VRAM or lower the context length or batch size before starting.')
    if not args.data:
        result['notes'].append(f'Replace data/{args.stage} with your prepared data directory if it differs.')
    return result


def print_report(result):
    gib = lambda v: f'{v / GIB:.2f} GiB'
    for gpu in result['gpus']:
        print(f'cuda:{gpu["index"]}: {gpu["name"]}: {gib(gpu["free"])}/{gib(gpu["total"])} free')
    mode = result['recommendation']
    if 'single_floor_bytes' in result:
        print(f'Estimated minimum for a full replica: {gib(result["single_floor_bytes"])}')
    if mode:
        print(f'Recommended: {MODES[mode]}')
        layout = ', '.join(f'cuda:{i} {gib(v)}' for i, v in zip(result['selected_gpus'], result['floor_bytes']))
        print(f'Estimated minimum per GPU: {layout}')
    else:
        print('No training command available for this setup.')
    print(result['reason'])
    for note in result['notes']:
        print(f'- {note}')
    if mode:
        print(f'\nRecommended usage:\n{result["recommended_usage"]}')


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog='lai plan', description='Detect visible CUDA GPUs and recommend a command for fresh full CPT/SFT.')
    parser.add_argument('stage', nargs='?', choices=('cpt', 'sft'), default='cpt',
                        help='fresh full-weight training stage (default: cpt)')
    parser.add_argument('--model', default=qwen.BASE_ID, help='default: pinned Qwen3.5-2B-Base')
    parser.add_argument('--revision', metavar='REF',
                        help='Hub commit, tag or branch; omit for local folders or the pinned default model')
    parser.add_argument('--architecture', choices=('loopres', 'dense'), default='loopres',
                        help='architecture to estimate (default: loopres)')
    parser.add_argument('--optimizer', choices=('adafactor', 'adamw', 'muon'), default='adafactor',
                        help='optimizer for the estimate and command; FSDP2 needs AdamW (default: adafactor)')
    parser.add_argument('--goal', choices=('fit', 'throughput'), default='fit',
                        help='fit: prefer fewer cards; throughput: consider DDP if every replica fits (default: fit)')
    parser.add_argument('--max-length', type=int, default=2048, metavar='N',
                        help='context length in tokens (default: 2048)')
    parser.add_argument('--batch-size', type=int, default=1, metavar='N',
                        help='examples per batch per device (default: 1)')
    parser.add_argument('--data', metavar='DIR',
                        help='prepared directory; not opened (default in command: data/<stage>)')
    parser.add_argument('--output', metavar='DIR',
                        help='training output path, not created (default in command: runs/<stage>-01)')
    parser.add_argument('--json', action='store_true', help='print a machine-readable plan')
    args = parser.parse_args(argv)
    if args.max_length < 2 or args.batch_size < 1:
        parser.error('--max-length must be at least 2 and --batch-size must be positive')
    if args.model == qwen.BASE_ID and not args.revision:
        args.revision = qwen.BASE_REVISION
    try:
        import torch
    except (ImportError, OSError):
        parser.exit(1, 'PyTorch could not be imported. Activate .venv or follow the README environment setup.\n')
    try:
        result = report(args, torch)
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f'Could not estimate training memory: {error}\n')
    if args.json:
        print(json.dumps(result, ensure_ascii=False))
    else:
        print_report(result)
    return result
