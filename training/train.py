"""Qwen3.5 CPT, answer-only SFT and QAT for full text weights or (rs)LoRA."""
import argparse
from dataclasses import dataclass
from contextlib import ExitStack
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import random
from time import perf_counter

from . import data_cache, full, lineage, prepare_sft, qwen, wandb_monitor
from .architecture_config import ARCHITECTURE_FILE, ARCHITECTURES, RECURRENT, architecture_settings

# Qwen3.5 has both full-attention and Gated DeltaNet blocks.
TARGETS = ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'in_proj_qkv', 'out_proj']
LOCAL_MAX_LENGTH = 2048
TPU_MAX_LENGTH = 512


@dataclass
class Example:
    prompt: list[int]
    target: list[int]

    @property
    def length(self):
        return len(self.prompt) + len(self.target)


def chat_parts(tokenizer, turns):
    """Render the identical historical prompt and final answer used by the reference reader."""
    prefix = qwen.render_prompt(tokenizer, turns[:-1])
    answer = turns[-1]['content']
    rendered = tokenizer.apply_chat_template(
        turns, tokenize=False, add_generation_prompt=False, enable_thinking=False)
    if rendered.rstrip('\n') != prefix + answer + tokenizer.eos_token:
        raise ValueError('Chat template training/generation mismatch')
    return prefix, answer


def encode(tokenizer, turns):
    """Supervise the final answer and its terminator, not historical replies."""
    prefix, answer = chat_parts(tokenizer, turns)
    prompt = tokenizer.encode(prefix, add_special_tokens=False)
    target = tokenizer.encode(answer, add_special_tokens=False)
    if not prompt or not target:
        raise ValueError('Empty prompt or answer tokens')
    return Example(prompt, target + [tokenizer.eos_token_id])


def verify_inputs(train, validation):
    folder = train.parent
    if train.name != 'train.jsonl' or validation != folder / 'validation.jsonl':
        raise ValueError('Use train.jsonl and validation.jsonl from one training.prepare_sft run')
    manifest = prepare_sft.verify(folder)
    if manifest['review_required']:
        raise ValueError('Use reviewed splits, not unreviewed candidates')
    return manifest


def read_split(path, tokenizer, limit):
    examples = []
    with path.open(encoding='utf-8') as f:
        for line_no, line in enumerate(f, 1):
            example = encode(tokenizer, prepare_sft.messages(json.loads(line)))
            if example.length > limit:
                raise ValueError(f'{path.name}:{line_no} has {example.length} tokens; '
                                 'increase --max-length or re-prepare shorter conversations')
            examples.append(example)
    return examples


def collate(examples, pad, device):
    """Gather only the logits predicting target tokens, not prompt × 248k-vocab logits."""
    import torch

    def width(n):
        return math.ceil(n / 64) * 64 if device.type == 'tpu' else n

    length = width(max(e.length for e in examples) - 1)
    targets = width(max(len(e.target) for e in examples))
    inputs, masks, positions, labels = [], [], [], []
    for e in examples:
        # At position len(prompt)-1 we predict target[0]. Do not shift these labels again.
        tokens = e.prompt + e.target[:-1]
        padding, ignored = length - len(tokens), targets - len(e.target)
        inputs.append(tokens + [pad] * padding)
        masks.append([1] * len(tokens) + [0] * padding)
        positions.append(list(range(len(e.prompt) - 1, len(tokens))) + [0] * ignored)
        labels.append(e.target + [-100] * ignored)

    def tensor(x):
        return torch.tensor(x, dtype=torch.long, device=device)

    return dict(input_ids=tensor(inputs), attention_mask=tensor(masks),
                logits_to_keep=tensor(positions), use_cache=False), tensor(labels)


def cross_entropy_sum(logits, labels):
    import torch.nn.functional as F

    return F.cross_entropy(logits.flatten(0, 1).float(), labels.flatten(), reduction='sum')


def loss_sum(model, batch, pad, device):
    inputs, labels = collate(batch, pad, device)
    with full.precision(model):
        base = getattr(model, 'module', model)
        weight = getattr(base, '_lai_mtp_weight', None)
        if weight is None or not base.training:
            return cross_entropy_sum(model(**inputs).logits, labels)
        from .mtp import positions_and_labels
        positions, targets = positions_and_labels(inputs, labels, base._lai_mtp_depth)
        # The model projects and checkpoints small chunks of vocabulary logits.
        # Both objectives still use the same global NTP denominator in update().
        return model(**inputs, mtp_positions=positions, mtp_targets=targets, mtp_main_labels=labels)


def moe_terms(model, batch, pad, device):
    from .architecture import capture_routes, routing_balance

    inputs, labels = collate(batch, pad, device)
    with capture_routes() as routes:
        logits = model(**inputs).logits
    balance, counts = routing_balance(routes, inputs['attention_mask'])
    return cross_entropy_sum(logits, labels), balance, counts


def batches(examples, n):
    for i in range(0, len(examples), n):
        yield examples[i:i + n]


def configure_device(name, *, local_rank=None):
    import torch

    if int(os.environ.get('WORLD_SIZE', '1')) != 1 and local_rank is None:
        raise ValueError('Under torchrun use --ddp for CPT/SFT/QAT; otherwise launch one process')
    if name == 'cuda':
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA unavailable: select a GPU runtime with CUDA-enabled PyTorch')
        torch.cuda.set_device(0 if local_rank is None else local_rank)
        torch.cuda.reset_peak_memory_stats()
        free, total = torch.cuda.mem_get_info()
        dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
        return torch.device('cuda', local_rank), dtype, dict(name=torch.cuda.get_device_name(),
                                                 free_bytes=free, total_bytes=total)
    if name == 'tpu':
        try:
            import torch_tpu  # noqa: F401 - registers the native backend
        except ImportError as exc:
            raise RuntimeError('Native TorchTPU required; see docs/kaggle-sft.md') from exc
        if not torch.accelerator.is_available() or torch.accelerator.current_accelerator().type != 'tpu':
            raise RuntimeError('No TPU device available')
        props = torch.tpu.get_device_properties()
        return torch.device('tpu'), torch.bfloat16, dict(
            name=props.name, total_bytes=props.hbm_bytes_per_device,
            torch_tpu=version('torch-tpu'), libtpu=version('libtpu'))
    return torch.device('cpu'), torch.float32, dict(name='CPU')


def create_model(args, dtype, device, hardware):
    import torch
    backend = getattr(args, 'attention_backend', 'eager')
    hardware['attention_backend'] = backend
    if device.type == 'cuda':
        from . import acceleration

        count = full.placement_count(device, getattr(args, 'split_model', False))
        devices = [torch.device('cuda', i if device.index is None else device.index) for i in range(count)]
        mode = getattr(args, 'gdn_kernels', 'auto')
        packages, dispatch = acceleration.gdn_plan(torch, devices, dtype, mode=mode,
                                                   required=getattr(args, 'require_gdn_kernels', False))
        from transformers.models.qwen3_5 import modeling_qwen3_5
        acceleration.route_gdn(modeling_qwen3_5, dispatch)
        acceleration.report_gdn(dispatch)
        hardware.update(gdn_kernel_packages=packages, gdn_kernel_dispatch=dispatch, gdn_mode=mode)
        if getattr(args, 'require_gdn_kernels', False):
            hardware['gdn_kernel_probe'] = 'passed'
    if args.method == 'full':
        return full.create(args, dtype, device, hardware)
    from peft import LoraConfig, TaskType, get_peft_model

    base = qwen.load_model(args.model, args.revision, dtype=dtype, attention_backend=backend)
    settings = args.architecture_config
    targets, extra_modules = TARGETS.copy(), None
    if settings['architecture'] != 'dense':
        from .architecture import ROUTER, apply_architecture, expert_lora_targets

        apply_architecture(base, settings['architecture'], settings['layers'],
                           settings['repeats'], settings['experts'])
        if settings['architecture'] == 'moe':
            expert_targets = expert_lora_targets(base)
            if len(expert_targets) != 3 * len(settings['layers']) * settings['experts']:
                raise RuntimeError('Every expert needs gate/up/down LoRA targets')
            targets.extend(expert_targets)
            extra_modules = [ROUTER]
    found = {name.split('.')[-1] for name, module in base.named_modules()
             if isinstance(module, torch.nn.Linear)}
    if set(TARGETS) - found:
        raise ValueError(f'Missing Qwen3.5 LoRA targets: {sorted(set(TARGETS) - found)}')
    config = LoraConfig(
        task_type=TaskType.CAUSAL_LM, target_modules=targets, r=args.rank,
        modules_to_save=extra_modules,
        lora_alpha=args.alpha, use_rslora=args.method == 'rslora', lora_dropout=0.0,
        bias='none', revision=args.revision)
    base.config.use_cache = False
    base.activation_checkpointing_enable(activation_checkpointing_kwargs={'use_reentrant': False})
    model = get_peft_model(base, config)
    trainable = {k: p for k, p in model.named_parameters() if p.requires_grad}
    def supported(name):
        return 'lora_' in name or (extra_modules and f'.{extra_modules[0]}.modules_to_save.' in name)

    if not trainable or any(not supported(k) or p.dtype != torch.float32 for k, p in trainable.items()):
        raise RuntimeError('Expected only fp32 LoRA weights and optional MoE routers to be trainable')
    if extra_modules and sum(f'.{extra_modules[0]}.modules_to_save.' in k
                             for k in trainable) != len(settings['layers']):
        raise RuntimeError('Expected one saved trainable router per MoE layer')
    # Count model, gradients and Adam moments. Activations/logits are additional.
    count = sum(p.numel() for p in trainable.values())
    required = sum(p.numel() * p.element_size() for p in model.parameters()) + 12 * count
    hardware.update(trainable_parameters=count, parameter_and_optimizer_bytes=required,
                    total_parameters=sum(p.numel() for p in model.parameters()))
    if required >= hardware.get('free_bytes', hardware.get('total_bytes', math.inf)):
        raise RuntimeError('Model and optimizer alone exceed available accelerator memory')
    return model.to(device)


def token_count(examples):
    return sum(len(e.target) for e in examples)


def validate(model, examples, batch_size, pad, device, budget=None):
    import torch

    model.eval()
    with torch.no_grad():
        total = 0.
        for rows in batches(examples, batch_size):
            if budget and budget.due():
                return None  # Caller checkpoints instead of publishing a partial validation loss.
            total += loss_sum(model, rows, pad, device).item()
    if not math.isfinite(total):
        raise FloatingPointError('Non-finite validation loss')
    return total / token_count(examples)


def update(model, optimizer, scaler, examples, batch_size, pad, device, *, routing=None, parallel=None):
    import torch

    if routing is not None:
        from .architecture import BALANCE_WEIGHT

    model.train()
    if parallel:
        group, wrapper, global_tokens, fallback = parallel
    else:
        count = token_count(examples)
    # Normalize by *all* supervised tokens in the optimizer step, including a short last batch.
    for _ in range(12):
        full.zero_grad(model, optimizer)
        total, total_balance, total_routes = 0., 0., None
        if parallel:
            from .distributed import backward
            total = backward(wrapper, examples, fallback, group, global_tokens, scaler, pad, device)
        elif routing is None and getattr(model, '_lai_mp_pipeline', None) is not None and len(examples) > batch_size:
            total = model._lai_mp_pipeline.backward(model, batches(examples, batch_size), pad, count, scaler)
        else:
            for group in batches(examples, batch_size):
                if routing is None:
                    ce = loss_sum(model, group, pad, device) / count
                    loss = ce
                else:
                    ce, balance, assigned = moe_terms(model, group, pad, device)
                    ce = ce / count
                    balance = balance * (token_count(group) / count)
                    loss = ce + BALANCE_WEIGHT * balance
                    total_balance = total_balance + balance.detach()
                    total_routes = assigned if total_routes is None else total_routes + assigned
                total = total + ce.detach()
                scaler.scale(loss).backward()
        if not torch.isfinite(total + total_balance).item():
            raise FloatingPointError('Non-finite train loss')
        if getattr(model, '_lai_full', False):
            full.check_gradients(model)
        scaler.unscale_(optimizer)
        norm = torch.nn.utils.clip_grad_norm_(
            full.gradient_parameters(model), 1.,
            foreach=False, error_if_nonfinite=not scaler.is_enabled())
        old_scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        if scaler.get_scale() >= old_scale:
            full.refreshed(model)
            if routing is not None:
                routing.update(router_balance_loss=total_balance.item(),
                               route_counts=total_routes.to(torch.int64).tolist())
            return total.item(), norm.item()
        # An FP16 overflow skipped the update. Retry exactly the same examples at lower scale.
    raise FloatingPointError('Persistent FP16 overflow; no optimizer step completed')


def adapter_state(model):
    return {k: p.detach().cpu() for k, p in model.named_parameters() if p.requires_grad}


def checkpoint(path, signature, step, model, optimizer, scaler, *, extra=None, wandb=None, lead=True):
    import torch

    if signature.get('distribution') == 'fsdp2':
        from .fsdp2 import portable_state
        weights, state = portable_state(model, optimizer, lead)
        if not lead:
            return
        weights = {'full': weights}
    else:
        state = optimizer.state_dict()
        state['state'] = {
            key: {k: v.cpu() if torch.is_tensor(v) else v for k, v in values.items()}
            for key, values in state['state'].items()}
        if signature.get('method') == 'full':
            # One model copy on disk, even with tied embeddings and repeated layers.
            weights = {'full': {k: p.detach() for k, p in full.weights(model).items()}}
        else:
            weights = {'adapter': adapter_state(model)}
    tmp = path.with_suffix('.tmp')
    torch.save(dict(signature=signature, step=step, **weights,
                    optimizer=state, scaler=scaler.state_dict(), extra=extra,
                    **({'wandb': wandb} if wandb is not None else {})), tmp)
    tmp.replace(path)


def resume(path, signature, model, optimizer, scaler, *, extra=None, tracking=None, lead=True):
    import torch

    state = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
    from .data_cache_compat import pre_cpt_tokens_match

    from .mp_pipeline import serial_resume
    if not (data_cache.resume_matches(state['signature'], signature)
            or pre_cpt_tokens_match(state['signature'], signature)
            or serial_resume(state['signature'], signature, data_cache.resume_matches)):
        raise ValueError('Resume mismatch: model, data or training settings changed')
    if signature.get('distribution') == 'fsdp2':
        from .fsdp2 import restore_state
        restore_state(model, optimizer, state, lead)
    else:
        params = {k: p for k, p in full.weights(model).items() if p.requires_grad}
        weights = state['full' if signature.get('method') == 'full' else 'adapter']
        if params.keys() != weights.keys():
            raise ValueError('Resume parameters do not match')
        with torch.no_grad():
            for k, p in params.items():
                if p.shape != weights[k].shape or p.dtype != weights[k].dtype:
                    raise ValueError(f'Resume parameter mismatch: {k}')
                p.copy_(weights[k])
        full.refreshed(model)
        optimizer.load_state_dict(state['optimizer'])
    scaler.load_state_dict(state['scaler'])
    if extra is not None:
        extra.update(state.get('extra') or {})
    if tracking is not None and 'wandb' in state:
        tracking['wandb'] = state['wandb']
    return state['step']


def write_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def run(args):
    with ExitStack() as stack:
        return train(args, stack)


def train(args, stack):
    whole = args.method == 'full'
    if getattr(args, 'mtp', False) and (not whole or args.device == 'tpu'):
        raise ValueError('MTP is supported for full-parameter CPT/SFT/QAT on CPU/CUDA only')
    settings = args.architecture_config
    if settings['architecture'] in RECURRENT and not whole:
        raise ValueError(f"{settings['architecture']} requires --method full")
    if whole and (settings['architecture'] == 'moe' or args.init_adapter):
        raise ValueError('Use full for Dense, DualLoop or LoopRes; pass --init-full instead of --init-adapter')
    if not whole and args.device == 'tpu' and args.stage != 'sft':
        raise ValueError('TPU adapter jobs support dense SFT only; select --method full for other stages')
    if not whole and args.init_full:
        raise ValueError('--init-full requires --method full')
    if not whole and settings['architecture'] != 'dense' and args.device == 'tpu':
        raise ValueError('MoE research prototypes require CUDA or CPU, not TPU')
    if not whole and settings['architecture'] != 'dense' and (args.stage != 'sft' or args.init_adapter):
        raise ValueError('MoE research prototypes must start from stock SFT')
    if args.stage == 'qat' and not (args.init_full or args.init_adapter):
        raise ValueError('QAT needs an SFT or RL --init-full or --init-adapter')
    if args.stage == 'cpt':
        from . import cpt, cpt_tokens, prepare_stage
        if args.init_adapter or args.init_full:
            raise ValueError('Start CPT from a fresh backbone')
        if args.train.name != 'train.jsonl' or args.validation != args.train.parent / 'validation.jsonl':
            raise ValueError('Supply the two files from a single CPT split')
        def verify_data():
            return prepare_stage.verify(args.train.parent, 'cpt')
    else:
        def verify_data():
            return verify_inputs(args.train, args.validation)
        if args.train.name != 'train.jsonl' or args.validation != args.train.parent / 'validation.jsonl':
            raise ValueError('Use train.jsonl and validation.jsonl from one training.prepare_sft run')
    group = None
    sharded = getattr(args, 'fsdp2', False)
    if getattr(args, 'ddp', False) or sharded:
        from . import distributed
        if settings['architecture'] == 'moe' or args.dry_run:
            raise ValueError('Distributed training does not support experimental MoE or --dry-run')
        group = distributed.Group.open(args.device, stack)
    lead = group is None or group.rank == 0
    budget = getattr(args, 'budget', None)
    backup_repo = getattr(args, 'backup_repo', None)
    if lead and backup_repo:
        from .timebox import private_api
        private_api(backup_repo)
    if not args.dry_run:
        if args.output.exists() or args.output.is_symlink():
            raise FileExistsError('Use a new output directory; never overwrite previous runs')
        from . import precision
        import torch

        device, _, hardware = configure_device(args.device, local_rank=group.local if group else None)
        dtype = precision.runtime(torch, args, device, hardware, group=group)
    args.model, args.revision = lineage.training_model(args, args.stage)
    tokenizer = qwen.load_tokenizer(args.model, args.revision)
    local_files = lineage.snapshot(args.model) if args.init_adapter or args.init_full or not args.dry_run else {}
    parent = None
    if whole:
        parent = full.resolve(args, tokenizer, local_files)
        settings = args.architecture_config
    if settings.get('gated_residual') and (not whole or args.stage not in ('cpt', 'sft')
                                           or args.device not in ('cpu', 'cuda', 'auto')):
        raise ValueError('Gated Residual supports full CPT/SFT on CPU or CUDA')
    if settings['architecture'] in RECURRENT and (
            args.stage not in ('cpt', 'sft') or args.device not in ('cpu', 'cuda', 'auto')):
        raise ValueError(f"{settings['architecture']} supports full CPT/SFT on CPU or CUDA")
    if args.init_adapter:
        parent = lineage.inspect(args.init_adapter, args.stage, args.model, args.revision,
                                 tokenizer, local_files)
        if (parent['rank'], parent['alpha'], parent['method'], parent['targets']) != (
                args.rank, args.alpha, args.method, sorted(TARGETS)):
            raise ValueError('Use the same rank, alpha, method and targets as the parent adapter')
    kind = 'cpt' if args.stage == 'cpt' else 'sft'
    cached = (cpt_tokens.load(args, stack, args.train.parent, tokenizer,
                              cap=args.validation_windows, group=group) if kind == 'cpt' else None)
    if cached is None:
        cached = data_cache.load(args, stack, args.train.parent, kind, tokenizer, verify_data,
                                 cap=args.validation_windows if kind == 'cpt' else None, group=group)
    if cached is not None:
        manifest, train, valid = cached
    else:
        manifest = verify_data()
        if kind == 'cpt':
            train = cpt.Corpus(args.train, tokenizer, args.max_length)
            stack.callback(train.close)
            valid = cpt.Corpus(args.validation, tokenizer, args.max_length, cap=args.validation_windows)
            stack.callback(valid.close)
        else:
            train, valid = [read_split(path, tokenizer, args.max_length)
                            for path in (args.train, args.validation)]
    splits = {}
    for name, rows in [('train', train), ('validation', valid)]:
        cached_counts = cached is not None or kind == 'cpt'
        splits[name] = dict(**manifest['files'][name],
                            supervised_tokens=rows.supervised if cached_counts else token_count(rows),
                            max_tokens=rows.longest if cached_counts else max(e.length for e in rows))
        if kind == 'cpt':
            splits[name]['used_windows'] = len(rows)
    if lead:
        print(json.dumps(splits), flush=True)
    if args.dry_run:
        return splits

    import torch
    torch.manual_seed(args.seed)
    model = create_model(args, dtype, device, hardware)
    from . import mp_pipeline

    mp_pipeline.configure(model, args, hardware)
    if parent and whole:
        full.initialize(model, args.init_full, parent)
    elif parent:
        lineage.initialize(model, args.init_adapter, parent)
    if sharded:
        from . import fsdp2
        fsdp2.wrap(model, device, group, dtype, args.fsdp_cpu_offload)
        hardware.update(
            sharded_parameters_per_rank=group.numbers(fsdp2.local_elements(model), device),
            fsdp_cpu_offload=args.fsdp_cpu_offload, compute_dtype=str(dtype).removeprefix('torch.'))
    if args.stage == 'qat':
        from . import qat
        scheme = qat.enable_full(model) if whole else qat.enable(model)
    optimizer = (full.optimizer(model, args.learning_rate, args.optimizer) if whole else
                 torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                   lr=args.learning_rate, weight_decay=0., foreach=False))
    scaler = torch.amp.GradScaler('cuda', enabled=dtype == torch.float16)
    pad = tokenizer.pad_token_id
    world = group.size if group else 1
    distribution = 'fsdp2' if sharded else 'ddp'
    if group:
        hardware.update(distribution=distribution, backend=group.backend, world_size=world)
    group_size = world * args.batch_size * args.gradient_accumulation
    steps_per_epoch = math.ceil(len(train) / group_size)
    stop = min(args.epochs * steps_per_epoch, args.max_steps or math.inf)
    # Local Kaggle snapshots can be replaced without changing their path. Bind resumes to
    # their actual weights and tokenizer as well as the train and validation checksums.
    signature = dict(stage=args.stage, parent=parent, model=args.model, revision=args.revision, dtype=str(dtype), snapshots=local_files,
                     source_sha256={Path(f).name: prepare_sft.file_hash(Path(f))
                                    for f in (__file__, qwen.__file__, data_cache.__file__)},
                     template_sha256=lineage.template_hash(tokenizer),
                     data=splits, seed=args.seed, batch_size=args.batch_size,
                     gradient_accumulation=args.gradient_accumulation, method=args.method,
                     lr=args.learning_rate, attention_backend=hardware['attention_backend'],
                     gdn_kernel_packages=hardware.get('gdn_kernel_packages', {}))
    if getattr(model, '_lai_mp_pipeline', None) is not None:
        signature['mp_pipeline'] = hardware['mp_pipeline']
        signature['source_sha256']['mp_pipeline.py'] = prepare_sft.file_hash(Path(mp_pipeline.__file__))
        if settings['architecture'] == 'dualloop':
            from . import mp_dual

            signature['source_sha256']['mp_dual.py'] = prepare_sft.file_hash(Path(mp_dual.__file__))
    if device.type == 'cuda':
        from . import acceleration
        signature.update(acceleration.gdn_signature(hardware))
        signature['source_sha256']['acceleration.py'] = prepare_sft.file_hash(Path(acceleration.__file__))
        if args.mixed_precision is not None or args.tf32 is not None:
            signature['tf32'] = hardware['tf32']
            signature['source_sha256']['precision.py'] = prepare_sft.file_hash(Path(precision.__file__))
    if whole:
        signature.update(full.signature(args))
        if getattr(args, 'mtp', False):
            from . import mtp
            signature['source_sha256']['mtp.py'] = prepare_sft.file_hash(Path(mtp.__file__))
        signature['source_sha256']['full.py'] = prepare_sft.file_hash(Path(full.__file__))
        if args.optimizer == 'muon':
            from . import optimizers
            signature['source_sha256']['optimizers.py'] = prepare_sft.file_hash(Path(optimizers.__file__))
        if args.device == 'tpu':
            from . import tpu_full
            signature['source_sha256']['tpu_full.py'] = prepare_sft.file_hash(Path(tpu_full.__file__))
    else:
        signature.update(rank=args.rank, alpha=args.alpha,
                         targets=sorted(model.peft_config['default'].target_modules))
    if args.stage == 'qat':
        signature['quantization'] = scheme
        signature['source_sha256']['qat.py'] = prepare_sft.file_hash(Path(qat.__file__))
    if args.stage == 'cpt':
        signature['max_length'] = args.max_length
        signature['source_sha256']['cpt.py'] = prepare_sft.file_hash(Path(cpt.__file__))
        signature['source_sha256']['cpt_tokens.py'] = prepare_sft.file_hash(Path(cpt_tokens.__file__))
    if whole or settings['architecture'] != 'dense':
        from . import architecture, architecture_config

        signature['architecture'] = settings
        signature['source_sha256'].update(
            {Path(f).name: prepare_sft.file_hash(Path(f))
             for f in (architecture.__file__, architecture_config.__file__)})
        if settings.get('gated_residual'):
            from . import gated_residual

            signature['source_sha256']['gated_residual.py'] = prepare_sft.file_hash(Path(gated_residual.__file__))
        if settings['architecture'] == 'loopres':
            from . import loop_res
            signature['source_sha256']['loop_res.py'] = prepare_sft.file_hash(Path(loop_res.__file__))
        if settings['architecture'] == 'dualloop':
            from . import dual_loop, loop_cache

            signature['source_sha256'].update(
                {Path(f).name: prepare_sft.file_hash(Path(f)) for f in (dual_loop.__file__, loop_cache.__file__)})
        if settings['architecture'] == 'moe':
            signature['router_balance_weight'] = architecture.BALANCE_WEIGHT
    if group:
        signature.update(distribution=distribution, world_size=world)
        signature['source_sha256']['distributed.py'] = prepare_sft.file_hash(Path(distributed.__file__))
        if sharded:
            signature['fsdp_cpu_offload'] = args.fsdp_cpu_offload
            signature['source_sha256']['fsdp2.py'] = prepare_sft.file_hash(Path(fsdp2.__file__))
            if args.optimizer != 'adamw':
                from . import fsdp_optimizers

                signature['source_sha256']['fsdp_optimizers.py'] = prepare_sft.file_hash(Path(fsdp_optimizers.__file__))
    tracking = {} if lead else None
    start = resume(args.resume, signature, model, optimizer, scaler, tracking=tracking,
                   lead=lead) if args.resume else 0
    wrapper = model if sharded else group.wrap(model, device) if group else None
    if start >= stop:
        raise ValueError('Nothing to resume: increase --epochs or --max-steps (absolute step cap)')
    out = args.output
    monitor = wandb_monitor.Monitor()
    if lead:
        out.mkdir(parents=True)
        monitor = wandb_monitor.start(args, out, args.stage, tracking.get('wandb'), stack)
    info = dict(signature=signature, hardware=hardware, start_step=start, stop_step=stop,
                epochs=args.epochs, max_length=args.max_length, manifest=manifest,
                versions={name: version(name) for name in ('torch', 'transformers', 'peft', 'accelerate')})
    if budget:
        info['budget'] = budget.info()
    if backup_repo:
        info['hf_backup_repo'] = backup_repo
    if monitor.identity is not None:
        info['wandb'] = monitor.identity
    if lead:
        write_json(out / 'run.json', info)
        print(json.dumps(hardware), flush=True)
    # DDP validates only on the unwrapped rank-0 replica. FSDP2 validation
    # requires every rank to enter the same collectives and forward batches.
    step, tokens, longest_update, saved = start, 0, 0., None

    def pause_if_due(estimate=0.):
        if not budget or not budget.requested(group, device, estimate=estimate):
            return False
        if lead:
            budget.pause(out, start, step, lambda path: checkpoint(path, signature, step, model, optimizer, scaler,
                                                                  wandb=monitor.identity),
                         already_saved=saved == step)
        return True

    if pause_if_due():
        return
    before = validate(model, valid, args.batch_size, pad, device, budget=budget) if lead or sharded else None
    if pause_if_due():
        return
    if lead:
        print(json.dumps(dict(step=start, validation_loss=before)), flush=True)
        monitor.mark(validation_loss_before=before)
    with ((out / 'metrics.jsonl').open('x', encoding='utf-8') if lead else open(os.devnull, 'w')) as log:
        for epoch in range(start // steps_per_epoch, args.epochs):
            rows = list(range(len(train)))
            random.Random(args.seed + epoch).shuffle(rows)
            for index, indices in enumerate(batches(rows, group_size)):
                if epoch * steps_per_epoch + index < start:
                    continue
                if pause_if_due(longest_update):
                    return
                t0 = perf_counter()
                parallel = None
                if group:
                    # Shard before reading rows. With an uneven tail every rank still runs the same
                    # number of backwards, but only real examples enter the token denominator.
                    micro = args.batch_size
                    offset = group.rank * micro
                    examples = [[train[i] for i in batch[offset:offset+micro]]
                                for batch in batches(indices, world * micro)]
                    rank_tokens = group.numbers(sum(token_count(batch) for batch in examples), device)
                    n = sum(rank_tokens)
                    parallel = (group, wrapper, n, train[indices[0]])
                else:
                    examples = [train[i] for i in indices]
                    n = token_count(examples)
                routing = {} if settings['architecture'] == 'moe' else None
                loss, norm = update(model, optimizer, scaler, examples, args.batch_size, pad, device,
                                    routing=routing, parallel=parallel)
                seconds = perf_counter() - t0
                longest_update = max(longest_update, seconds)
                step += 1
                tokens += n
                row = dict(step=step, epoch=epoch + 1, loss=loss, grad_norm=norm,
                           supervised_tokens=n, seconds=seconds, supervised_tokens_per_second=n / seconds)
                if routing is not None:
                    row['router_balance_loss'] = routing['router_balance_loss']
                    row['routing'] = dict(zip(settings['layers'], routing['route_counts'], strict=True))
                if group:
                    row['supervised_tokens_per_rank'] = rank_tokens
                if device.type == 'tpu':
                    row['peak_allocated_tpu_bytes'] = torch.accelerator.max_memory_allocated()
                if device.type == 'cuda':
                    row['peak_allocated_bytes'] = torch.cuda.max_memory_allocated()
                    if group:
                        row['peak_allocated_per_gpu'] = group.numbers(row['peak_allocated_bytes'], device)
                    elif whole:
                        row['peak_allocated_per_gpu'] = full.peaks(hardware)
                print(json.dumps(row, allow_nan=False), file=log, flush=True)
                if lead:
                    print(json.dumps(row), flush=True)
                    monitor.log(row)
                if (lead or sharded) and (step % args.save_every == 0 or step == stop):
                    checkpoint(out / 'checkpoint.pt', signature, step, model, optimizer, scaler,
                               wandb=monitor.identity, lead=lead)
                    saved = step
                if pause_if_due():
                    return
                if step == stop:
                    break
            if step == stop:
                break
    full.zero_grad(model, optimizer)
    after = validate(model, valid, args.batch_size, pad, device, budget=budget) if lead or sharded else None
    if pause_if_due() or not lead:
        return
    if whole:
        artifact = full.result(out)
    else:
        model.save_pretrained(out / 'adapter', state_dict=adapter_state(model),
                              safe_serialization=True, save_embedding_layers=False)
        tokenizer.save_pretrained(out / 'adapter')
        if settings['architecture'] != 'dense':
            write_json(out / 'adapter' / ARCHITECTURE_FILE, settings)
        artifact = dict(adapter_sha256=prepare_sft.file_hash(out / 'adapter/adapter_model.safetensors'))
    summary = dict(start_step=start, step=step, supervised_tokens_this_run=tokens, **artifact,
                   validation_loss_before=before, validation_loss_after=after)
    write_json(out / 'summary.json', summary)
    monitor.mark(validation_loss_after=after)
    if backup_repo:
        from .timebox import complete
        complete(out, backup_repo, step)
    print(json.dumps(summary), flush=True)
    return summary


def main(argv=None, *, stage=None, prog=None):
    from .arguments import (add_runtime, add_split, apply_training_parallelism,
                            check_attention_options, check_model_split, require_model_source, resolve_split)
    from .timebox import configure, origin
    started = origin(perf_counter())

    p = argparse.ArgumentParser(prog=prog, description=__doc__, allow_abbrev=False)
    if stage is None:
        p.add_argument('--stage', choices=('sft', 'cpt', 'qat'), default='sft')
    else:
        p.set_defaults(stage=stage)
    p.add_argument('--init-full', type=Path, help='previous full run directory, with checkpoint.pt + run/summary')
    p.add_argument('--init-adapter', type=Path, help='previous stage adapter, with run.json + summary.json beside it')
    p.add_argument('--validation-windows', type=int, default=128, help='bounded CPT validation sample')
    add_split(p, directory_only=stage is not None)
    add_runtime(p)
    from . import mp_pipeline
    mp_pipeline.add_option(p, argparse)
    data_cache.add_options(p)
    parallel = p.add_mutually_exclusive_group()
    parallel.add_argument('--ddp', action='store_true', help=argparse.SUPPRESS)
    parallel.add_argument('--fsdp2', action='store_true', help=argparse.SUPPRESS)
    p.add_argument('--fsdp-cpu-offload', action='store_true',
                   help='with --parallelism fsdp2 on CUDA and AdamW, keep shards on host CPU')
    p.add_argument('--nproc', type=int, metavar='N',
                   help='local workers with --parallelism ddp or fsdp2 (default: 2)')
    p.add_argument('--architecture', choices=ARCHITECTURES)
    p.add_argument('--architecture-layers', help='ascending, zero-indexed layer IDs, e.g. 8,9,10,11')
    p.add_argument('--moe-experts', type=int, help='experts per selected MoE layer (default: 2)')
    p.add_argument('--method', choices=('full', 'rslora', 'lora'), default='full')
    from . import mtp_config
    from .architecture_config import add_gated_residual_option

    mtp_config.add_options(p)
    add_gated_residual_option(p)
    p.add_argument('--optimizer', choices=('adafactor', 'adamw', 'muon'),
                   help='default: Adafactor for full training, AdamW for adapters; Muon requires full CPU/CUDA')
    p.add_argument('--learning-rate', type=float)
    p.add_argument('--max-length', type=int,
                   help=f'tokens per CPT window or conversation (default: {LOCAL_MAX_LENGTH} '
                        f'on CPU/CUDA; {TPU_MAX_LENGTH} on TPU)')
    for name, default in [('rank', None), ('alpha', None), ('epochs', 1), ('max-steps', None),
                          ('batch-size', 1), ('gradient-accumulation', 16),
                          ('save-every', 50)]:
        p.add_argument('--' + name, type=int, default=default)
    args = p.parse_args(argv)
    apply_training_parallelism(p, args, stage=args.stage)
    if args.mp_pipeline and not mp_pipeline.compatible(args):
        p.error('--mp-pipeline requires CUDA full CPT or SFT with --split-model and without MTP.')
    check_model_split(p, args, full=args.method == 'full',
                      ddp=args.ddp or args.fsdp2 or getattr(args, 'nproc', None) is not None)
    check_attention_options(p, args)
    from .precision import check_args as check_precision_args

    check_precision_args(p, args)
    if args.max_length is None:
        args.max_length = TPU_MAX_LENGTH if args.device == 'tpu' else LOCAL_MAX_LENGTH
    resolve_split(p, args)
    args.backup_repo, args.budget = configure(p, args, started)
    require_model_source(p, args)
    mtp_config.check_args(p, args, supported=args.method == 'full' and args.device != 'tpu')
    if args.gated_residual and (args.method != 'full' or args.stage not in ('cpt', 'sft') or args.device == 'tpu'):
        p.error('--gated-residual requires full CPT/SFT on CPU or CUDA')
    if args.gated_residual and args.architecture not in (None, 'dense', 'dualloop'):
        p.error('--gated-residual works with Dense and DualLoop, not LoopRes or MoE')
    if args.fsdp_cpu_offload and (not args.fsdp2 or args.device != 'cuda'):
        p.error('--fsdp-cpu-offload requires --fsdp2 on CUDA')
    if args.fsdp2:
        if (args.stage not in ('cpt', 'sft') or args.method != 'full'
                or args.device not in ('cpu', 'cuda') or args.dry_run or args.architecture == 'moe'):
            p.error('--fsdp2 supports full Dense/DualLoop/LoopRes CPT and SFT on CUDA/CPU, without --dry-run')
        if args.budget:
            p.error('--fsdp2 does not support --time-limit yet; use --max-steps and --save-every')
        if getattr(args, 'nproc', None) is None and 'LOCAL_RANK' not in os.environ:
            p.error('--fsdp2 needs --nproc N (N >= 2) or an external torchrun launcher')
        args.optimizer = args.optimizer or 'adamw'
        if args.fsdp_cpu_offload and args.optimizer != 'adamw':
            p.error('--fsdp-cpu-offload is currently supported with --optimizer adamw')
    args.optimizer = args.optimizer or ('adafactor' if args.method == 'full' else 'adamw')
    if args.method != 'full' and args.optimizer != 'adamw':
        p.error('Adapters require --optimizer adamw')
    if args.method == 'full' and args.device == 'tpu' and args.optimizer != 'adafactor':
        p.error('Full TPU training requires --optimizer adafactor')
    if args.optimizer == 'muon':
        import torch
        if not hasattr(torch.optim, 'Muon'):
            p.error('Muon requires the native torch.optim.Muon from the pinned PyTorch environment')
    if getattr(args, 'nproc', None) is not None:
        if args.ddp or args.dry_run or args.nproc < 2:
            p.error('--nproc requires N >= 2 and cannot be combined with --ddp or --dry-run')
        from .distributed import launch
        import sys
        flags = list(sys.argv[1:] if argv is None else argv)
        # Strip the launcher-only option. The ordinary parser has already validated the values.
        normalized = []
        it = iter(flags)
        parent_flags = ('--nproc', '--model', '--revision', '--stage', '--parallelism')
        parent_prefixes = tuple(f'{flag}=' for flag in parent_flags)
        for flag in it:
            if flag in parent_flags:
                next(it)
            elif flag != '--fsdp2' and not flag.startswith(parent_prefixes):
                normalized.append(flag)
        # Pin symbolic Hub refs once before starting ranks, so they cannot resolve different commits.
        model, revision = lineage.training_model(args, args.stage)
        normalized.extend(('--model', model))
        if revision is not None:
            normalized.extend(('--revision', revision))
        return launch(args.stage, normalized, args.nproc, args.device, fsdp2=args.fsdp2)
    if args.method == 'full' and (args.rank is not None or args.alpha is not None):
        p.error('Full training does not use --rank or --alpha. For adapters choose --method rslora or lora.')
    if args.method != 'full':
        args.rank = args.rank if args.rank is not None else 16
        args.alpha = args.alpha if args.alpha is not None else 8
    if args.learning_rate is None:
        if args.method == 'full':
            rates = full.LR if args.optimizer == 'adafactor' else full.ADAM_STYLE_LR
        else:
            rates = {'cpt': 5e-5, 'sft': 1e-4, 'qat': 5e-6}
        args.learning_rate = rates[args.stage]
    if args.max_length < 2:
        p.error('--max-length must be at least two')
    if not args.dry_run and not args.output:
        p.error('--output is required unless --dry-run')
    if any(value <= 0 or not math.isfinite(value) for key, value in vars(args).items()
           if type(value) in (int, float) and key != 'seed'):
        p.error('Training sizes and learning rate must be positive and finite')
    try:
        args.architecture_config = architecture_settings(
            args.architecture or 'dense', args.architecture_layers, experts=args.moe_experts,
            gated_residual=args.gated_residual)
    except ValueError as e:
        p.error(str(e))
    return run(args)


if __name__ == '__main__':
    main()
