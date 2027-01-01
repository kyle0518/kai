"""Report the target environment and rule out unsupported Plan requests before model loading."""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict

from kai_model import ce, loss_config
from kai_model.architecture_config import public_architecture
from .. import float8_training, kernels, plan_search, precision
from ..arguments import CONTEXT_MODES, PROCESS_MODES
from . import choices as plan_choices
from .commands import unused_output


_output_checker = ContextVar('plan_output_checker', default=None)


@contextmanager
def output_checker_scope(checker):
    """Supply the facade's patchable output checker without changing hook arguments."""
    token = _output_checker.set(checker)
    try:
        yield
    finally:
        _output_checker.reset(token)


def inventory(args, torch, cards, errors):
    torch_version = getattr(torch, '__version__', None)
    cuda_build = getattr(getattr(torch, 'version', None), 'cuda', None)
    result = dict(torch_version=str(torch_version) if torch_version else None, cuda_build=cuda_build,
                  stage=args.stage, model=args.model, architecture=public_architecture(args.architecture), optimizer=args.optimizer,
                  requested_optimizer=args.optimizer, requested_max_length=args.max_length,
                  requested_parallelism=args.parallelism, requested_nproc=args.nproc,
                  max_length=args.max_length, batch_size=args.batch_size, goal=args.goal, gpus=[dict(asdict(g), peers=list(g.peers)) for g in cards],
                  notes=list(errors), recommendation=None)
    return result


def eligible_optimizers(args, torch, cards, nccl, result):
    """Annotate a private copy of the search options. A rejection populates result.reason."""
    output_checker = _output_checker.get()
    if output_checker is None:
        output_checker = unused_output
    if plan_search.compare_fused(args) or getattr(args, 'compare_hybrid', False):
        if args.mixed_precision in ('auto', 'bf16') and any(g.bf16 for g in cards):
            args._cut_ce = result['cut_ce'] = ce.cut_availability()
        availability = ce.fused_availability()
        args._fused_ce = result['fused_ce'] = availability
        if getattr(args, 'compare_hybrid', False) and (not availability['installed']
                or not loss_config.supports_liger_deferred(availability['version'])):
            result['notes'].append('Hybrid CE was not benchmarked: requires Liger >=0.8.7 and Triton.')
        if not availability['installed']:
            action = 'is unavailable' if args.loss_backend == 'fused' else 'was not benchmarked'
            result['notes'].append(f'Liger fused CE {action}: {availability["reason"]}.')
    if args.output is not None:
        try:
            planned_output = output_checker(args.output, args.stage)
        except ValueError as error:
            result['reason'] = str(error)
            return
        if str(planned_output) != str(args.output):
            result['notes'].append(f'{args.output} already exists; this run will train into '
                                   f'{planned_output}, the same child kai train would claim.')
    if not cards:
        result['reason'] = ('Could not read free memory on any CUDA GPU. Check that CUDA GPUs are visible, '
                            'then run ./kai doctor to diagnose the environment.')
        if result['torch_version'] and result['cuda_build'] is None:
            result['notes'].append('This PyTorch build has no CUDA support. Use the README GPU environment setup.')
        return
    if getattr(args, 'float8', None) not in (None, 'off'):
        if not any(g.float8 for g in cards):
            result['reason'] = 'Float8 requires an NVIDIA SM90+ GPU with BF16 support.'
            return
        result['float8'] = float8_training.resolve(args)
    if getattr(args, 'attention_backend', 'auto') in kernels.FLASH:
        if not any(args.attention_backend in kernels.choices(
                'bf16' if g.bf16 else 'fp16', [g.index]) for g in cards):
            result['reason'] = f'{args.attention_backend} requires a compatible local CUDA package and BF16 or FP16.'
            return
    if getattr(args, 'fused_ops', None) == 'liger' and not kernels.installed('liger-kernel'):
        result['reason'] = 'Install compatible liger-kernel to use --fused-ops liger.'
        return
    args._global_units = plan_search.global_units(args, cards)
    args._kai_batching_lengths_cache = {}
    args._kai_cpt_offsets = {}
    args._kai_bin_counts = {}
    if args.parallelism is not None:
        required = args.nproc or args.mp_size or 2
        if len(cards) < required:
            result['reason'] = f'--parallelism {args.parallelism} needs {required} readable CUDA GPUs; found {len(cards)}.'
            return
        if args.parallelism in PROCESS_MODES and not nccl:
            result['reason'] = f'--parallelism {args.parallelism} requires NCCL for CUDA.'
            return
        if (args.parallelism in ('ddp', 'fsdp2') and args._global_units
                and not any(args._global_units % n == 0 for n in range(2, len(cards) + 1))):
            result['reason'] = 'No available replica count divides --global-batch-size / --batch-size evenly.'
            return
        if args.parallelism in ('fsdp2', 'cp-fsdp2') and args.mixed_precision == 'fp16':
            result['reason'] = precision.FSDP_FP16
            return
    from ..optimizer_mix import requires_muon

    muon_available = hasattr(getattr(torch, 'optim', None), 'Muon')
    needs_muon = requires_muon(args.optimizer, getattr(args, 'optimizer_mix', None))
    if args.optimizer == 'mix':
        result['optimizer_mix'] = args.optimizer_mix
    if needs_muon and not muon_available:
        result['reason'] = 'Muon is unavailable in this PyTorch build; run the documented environment setup.'
        return
    if args.mixed_precision == 'bf16' and not any(g.bf16 for g in cards):
        result['reason'] = (precision.BF16_WARNING +
                            ' Re-run plan with --mixed-precision auto or off; FP16 may overflow.')
        return
    if args.mixed_precision == 'fp16' and not any(g.fp16 for g in cards):
        result['reason'] = 'No visible GPU supports FP16. Re-run plan with --mixed-precision off.'
        return
    if args.tf32 == 'on' or (args.tf32 == 'off' and any(g.tf32 for g in cards)):
        try:
            precision.resolve_tf32(precision.Capabilities(False, False, any(g.tf32 for g in cards)), args.tf32)
        except ValueError as error:
            result['reason'] = str(error)
            return
    allowed = plan_choices.optimizer_order(args.stage, args.optimizer, muon_available=muon_available,
                                           native_bf16=any(g.bf16 for g in cards))
    return allowed


def compatible_model(args, metadata, cards, result):
    if result.get('float8') and metadata.get('float8'):
        result['float8'].update(metadata['float8'])
    if args.parallelism in ('fsdp2', 'cp-fsdp2') and metadata.get('host_available_bytes') is not None:
        from .. import host_memory, checkpoint_storage
        world = args.nproc or 2
        budgets = metadata.get('by_optimizer') or {args.optimizer: metadata}
        checkpoint_bytes = min(checkpoint_storage.estimated_bytes(
            budget.get('shapes', ()), kind, methods=budget.get('optimizer_methods'),
            muon_masks=budget.get('muon_masks'), parameters=budget['parameters'])
            for kind, budget in budgets.items())
        info = host_memory.report(metadata['parameters'], world, available=metadata['host_available_bytes'],
                                  checkpoint_bytes=checkpoint_bytes,
                                  cpu_offload=getattr(args, 'fsdp_cpu_offload', False))
        result['fsdp_host_memory'] = info
        if info['status'] == 'insufficient':
            result['reason'] = host_memory.describe(info) + '. Use fewer ranks/a smaller model or a host with more RAM.'
            return False
    if args.parallelism in CONTEXT_MODES:
        from kai_model.context_parallel import validate_config
        # A smaller world can be valid even if the largest one is not.
        # An explicitly fixed world must pass with its actual head counts.
        counts = (args.nproc,) if args.nproc else range(2, len(cards) + 1)
        for count in counts:
            try:
                validate_config(metadata.get('config', {}), count)
                break
            except ValueError as error:
                reason = str(error)
        else:
            result['reason'] = reason
            return False
    return True
