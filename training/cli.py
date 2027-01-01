"""Train and evaluate KAI on GPU Linux, without a notebook or cloud account."""
import argparse
from importlib import import_module
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from .arguments import add_token_batching_options, check_token_batching_args

STAGES = ('cpt', 'sft', 'rl', 'qat')
COMMANDS = {
    'setup': 'install pinned training dependencies without replacing the installed PyTorch',
    'doctor': 'check imports, CUDA visibility, memory, backward, acceptance and optional CE parity',
    'verify': 'compare loss, gradients, GPU memory and throughput on matched training updates',
    'plan': 'recommend a GPU layout before starting full CPT or SFT',
    'clean': 'clean your TXT folder: clean --input TXT_DIR --output JSONL',
    'prepare': 'prepare or verify a split: prepare {cpt,sft,rl,qat} [options]',
    'sft-data': 'generate and review multi-turn SFT dialogues with external API credentials',
    'rl-data': 'generate or check offline zh-TW code-update tasks for RLVR',
    'smoke': 'run one full SFT update using synthetic or prepared examples',
    'train': 'train a stage: train {cpt,sft,rl,qat} --data DIR --output NEW_DIR [options]',
    'eval': 'compare a completed run against the base model',
    'evaluate': 'run quick or full multi-dataset validation on a saved checkpoint',
    'chat': 'chat with a saved KAI checkpoint in a local Gradio UI',
    'release': 'verify or approve a reviewed SFT Studio canary/release chain',
    'bench-train': 'compare full training updates or sweep CE chunk sizes and sequence lengths',
    'upload-checkpoint': 'retry one checkpoint backup to an explicitly named private Hugging Face repo',
    'restore-run': 'restore a completed stage from a private Hub backup for the next stage',
}


def _lastkv_smoke_seed(args, scratch, tokenizer):
    """Create a reviewed synthetic split that actually crosses the requested chunk seam."""
    import json
    from . import prepare_sft
    from .engine.examples import encode

    rows = json.loads(prepare_sft.SEED.read_text(encoding='utf-8'))
    minimum = args.lastkv_chunk_size + 2
    for index, row in enumerate(rows):
        turns = row['messages']
        example = encode(tokenizer, turns)
        # Each source remains distinct; extend the supervised answer rather than
        # adding ignored padding so the first update must use shared history.
        suffix = f'測試段落{index + 1}：'
        while example.length < minimum:
            before = turns[-1]['content']
            count = max(1, min(32, (minimum - example.length) // 8))
            while True:
                turns[-1]['content'] = before + suffix * count
                candidate = encode(tokenizer, turns)
                if candidate.length <= args.max_length:
                    break
                if count == 1:
                    # Fall back to a single neutral token-like character at a tight boundary.
                    turns[-1]['content'] = before + '。'
                    candidate = encode(tokenizer, turns)
                    break
                count = max(1, count // 2)
            if candidate.length <= example.length or candidate.length > args.max_length:
                raise ValueError('Could not construct a LastKV smoke example within --max-length; supply --data')
            example = candidate
        if example.length > args.max_length:
            raise ValueError('Default smoke examples exceed --max-length; supply --data or increase the length')
    source = Path(scratch) / 'lastkv-seed.json'
    source.write_text(json.dumps(rows, ensure_ascii=False), encoding='utf-8')
    return source


def smoke(argv):
    from . import full, optimizer_mix, prepare_sft, train, qwen
    from kai_model import loss_config, mtp_config, ple_config
    from kai_model.architecture_config import add_residual_options
    from .model_flags import add_loop_option, add_loop_layers_option, check_loop_layers, loop_flags
    from .model_flags import add_lastkv_option, check_lastkv
    from . import model_preset
    from .engine.options import LOCAL_MAX_LENGTH
    from .arguments import (add_attention_options, add_model_split, add_parallelism_option,
                            check_attention_options, check_model_split)
    from .progress import add_options as add_log_options
    from .timebox import add_options
    p = argparse.ArgumentParser(prog='kai smoke', description=COMMANDS['smoke'])
    add_options(p)
    add_log_options(p)
    add_model_split(p)
    add_parallelism_option(p)
    add_attention_options(p)
    p.add_argument('--output', type=Path, required=True, help='new directory on persistent storage')
    p.add_argument('--model', default=qwen.MODEL_ID, help='default: pinned Qwen3.5-0.8B; or a local snapshot')
    p.add_argument('--revision')
    p.add_argument('--data', type=Path, help='optional existing reviewed SFT split instead of synthetic rows')
    p.add_argument('--max-length', type=int, default=LOCAL_MAX_LENGTH)
    p.set_defaults(stage='sft')
    add_lastkv_option(p)
    model_preset.add_option(p)
    add_loop_option(p)
    add_loop_layers_option(p)
    add_residual_options(p)
    p.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    p.add_argument('--optimizer', choices=tuple(full.OPTIMIZER_IDS))
    optimizer_mix.add_option(p)
    p.add_argument('--wsd', action='store_true', help='exercise WSD in the one-update smoke run')
    p.add_argument('--nproc', type=int, metavar='N', help='smoke-test N data-parallel ranks on the same synthetic split')
    mtp_config.add_options(p)
    loss_config.add_options(p)
    ple_config.add_options(p)
    args = p.parse_args(argv)
    check_loop_layers(p, args)
    if args.max_length < 2:
        p.error('--max-length must be at least two')
    check_lastkv(p, args)
    mtp_config.check_args(p, args)
    loss_config.check_args(p, args)
    optimizer_mix.check_args(p, args)
    from . import mp_layout
    mp_layout.check(p, args)
    check_model_split(p, args, full=True, ddp=args.nproc is not None)
    if args.parallelism is not None and args.split_model:
        p.error('--parallelism cannot be combined with --split-model')
    check_attention_options(p, args)
    if args.nproc is not None and args.nproc < 2:
        p.error('--nproc must be at least two; omit it for a single process')
    if args.output.exists() or args.output.is_symlink():
        p.error('choose a new output directory')
    with TemporaryDirectory(prefix='kai-smoke-') as scratch:
        data = args.data or Path(scratch) / 'seed'
        if args.data is None:
            preparation = ['--output', str(data)]
            if args.lastkv_chunk_size is not None:
                args.revision = qwen.training_revision(args.model, args.revision)
                tokenizer = qwen.load_tokenizer(args.model, args.revision)
                source = _lastkv_smoke_seed(args, scratch, tokenizer)
                preparation += ['--input', str(source), '--reviewed']
            prepare_sft.main(preparation)
        result = train.main(['--data', str(data), '--output', str(args.output),
                           '--model', args.model, '--device', args.device, '--max-steps', '1',
                           '--max-length', str(args.max_length),
                           *(['--lastkv-chunk-size', str(args.lastkv_chunk_size)] if args.lastkv_chunk_size is not None else []),
                           *(['--optimizer', args.optimizer] if args.optimizer else []),
                           *(['--optimizer-config', str(args.optimizer_config)] if args.optimizer_config else []),
                           *(['--wsd'] if args.wsd else []),
                           *loop_flags(args.architecture, args.loop_layers, loop_lora=args.loop_lora,
                                       loop_lora_rank=args.loop_lora_rank),
                           *(['--block-attnres'] if args.block_attnres else []),
                           *(['--s0'] if args.s0 else []),
                           *(['--esc'] if args.esc else []),
                           *(['--gated-residual'] if args.gated_residual else []),
                           '--gradient-accumulation', '2' if args.parallelism == 'mp-pipeline' else '1',
                           '--save-every', '1',
                           '--attention-backend', args.attention_backend, '--gdn-kernels', args.gdn_kernels,
                           *(['--gdn-compile-workers', str(args.gdn_compile_workers)] if args.gdn_compile_workers else []),
                           *(['--require-gdn-kernels'] if args.require_gdn_kernels else []),
                           *[part for key in ('time_limit', 'upload_buffer', 'hf_repo', 'hf_upload_every') if getattr(args, key) is not None
                             for part in ('--'+key.replace('_','-'), str(getattr(args, key)))],
                           *(mtp_config.flags(args) if args.mtp else []),
                           *loss_config.flags(args),
                           *(['--ple'] if args.ple else []),
                           *(['--ple-groups', args.ple_groups] if args.ple_groups else []),
                           *(['--no-hf-upload'] if args.no_hf_upload or args.hf_repo is None else []),
                           *(['--parallelism', args.parallelism] if args.parallelism else []),
                           *(['--mp-size', str(args.mp_size)] if args.mp_size else []),
                           *(['--mp-cuts', ','.join(map(str, args.mp_cuts))] if args.mp_cuts else []),
                           *(['--split-model'] if args.split_model else []),
                           *(['--log-format', args.log_format] if args.log_format else []),
                           *(['--nproc', str(args.nproc)] if args.nproc is not None else []),
                           *(['--revision', args.revision] if args.revision else [])],
                          stage='sft', prog='kai smoke')
        if args.lastkv_chunk_size is not None:
            import torch

            saved = torch.load(args.output / 'checkpoint.pt', map_location='cpu', mmap=True, weights_only=True)
            gates = [p for name, p in saved['full'].items() if name.endswith('.kai_lastkv_gate')]
            if not gates or not any(bool(p.abs().max().item()) for p in gates):
                raise RuntimeError('Smoke did not update any LastKV blending gate; use data spanning multiple chunks')
        return result


def main(argv=None, *, started=None):
    import os
    from time import monotonic
    from .timebox import ORIGIN
    # A --nproc launcher passes its start to the local torchrun children. Fresh CLI
    # invocations otherwise get a new budget, including a resumed training session.
    if 'LOCAL_RANK' not in os.environ or ORIGIN not in os.environ:
        os.environ[ORIGIN] = str(monotonic() if started is None else started)
    args = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(prog='kai', description=__doc__,
        epilog='Pass --help to a command or stage, e.g. kai train cpt --help.')
    commands = parser.add_subparsers(dest='command', required=True)
    for name, desc in COMMANDS.items():
        commands.add_parser(name, help=desc, add_help=False)
    if not args:
        parser.print_help()
        return
    command = parser.parse_args(args[:1]).command
    tail = args[1:]
    if command in ('train', 'plan', 'doctor', 'bench-train'):
        batching_flags = ('--packing', '--token-budget', '--token-budget-scope',
                          '--packing-shuffle', '--no-packing-shuffle',
                          '--baseline-packing', '--baseline-token-budget',
                          '--baseline-token-budget-scope', '--baseline-packing-shuffle',
                          '--baseline-no-packing-shuffle')
        if (any(flag == '--global-batch-size' or flag.startswith('--global-batch-size=') for flag in tail)
                and any(flag in batching_flags or any(flag.startswith(name + '=') for name in batching_flags)
                        for flag in tail)):
            parser.error('token batching cannot be combined with --global-batch-size')
    if command in ('setup', 'doctor'):
        from . import container_runtime
        if command == 'doctor':
            from .experiment_report import run_reported
            return run_reported(command, tail, container_runtime.doctor)
        return container_runtime.setup(tail)
    if command == 'verify':
        from . import verify
        from .experiment_report import run_reported
        return run_reported(command, tail, verify.main)
    if command == 'plan':
        from . import plan_training
        from .experiment_report import run_reported
        return run_reported(command, tail, plan_training.main)
    if command == 'restore-run':
        return import_module('training.hub_resume').restore_main(tail)
    if command == 'upload-checkpoint':
        from .timebox import retry
        return retry(tail)
    if command == 'release':
        from . import release
        return release.main(tail)
    if command == 'sft-data':
        from sft_studio.cli import main as sft_data_main
        return sft_data_main(tail)
    if command == 'rl-data':
        return import_module('training.rl_tasks').main(tail)
    if command == 'smoke':
        from .progress import training_display
        with training_display('sft', tail):
            return smoke(tail)
    if command in ('prepare', 'train'):
        stage_parser = argparse.ArgumentParser(prog=f'kai {command}', description=COMMANDS[command])
        stage_parser.add_argument('stage', choices=STAGES)
        stage = stage_parser.parse_args(tail[:1]).stage
        flags = tail[1:]
        if command == 'prepare':
            if stage in ('cpt', 'rl'):
                return import_module('training.prepare_stage').main([stage, *flags])
            return import_module('training.prepare_sft').main(flags)
        from contextlib import ExitStack
        from .hub_resume import prepare_cli
        from .progress import training_display
        from .run_output import training_output
        with ExitStack() as contexts:
            try:
                flags = contexts.enter_context(training_output(flags))
                # Frozen RL probes reject --resume. Let the RL parser do so
                # before a repo-style resume could download a full checkpoint.
                if stage != 'rl' or not any(f.split('=', 1)[0] == '--probe-groups' for f in flags):
                    flags = prepare_cli(stage, flags)
            except (ValueError, OSError) as error:
                stage_parser.error(str(error))
            contexts.enter_context(training_display(stage, flags))
            try:
                if stage == 'rl':
                    return import_module('training.rl').main(flags, prog='kai train rl')
                if '-h' not in flags and '--help' not in flags:
                    batching_parser = argparse.ArgumentParser(prog=f'kai train {stage}', add_help=False,
                                                              allow_abbrev=False)
                    add_token_batching_options(batching_parser)
                    batching_args, _ = batching_parser.parse_known_args(flags)
                    resuming = any(flag == '--resume' or flag.startswith('--resume=') for flag in flags)
                    check_token_batching_args(batching_parser, batching_args, allow_missing_budget=resuming)
                return import_module('training.train').main(flags, stage=stage, prog=f'kai train {stage}')
            except FileExistsError as error:
                # The exclusive mkdir remains necessary in case a concurrent run wins after preflight.
                stage_parser.error(str(error))
    target = {'clean': 'training.clean_text', 'eval': 'evaluation.sft',
              'evaluate': 'training.evaluate', 'chat': 'training.chat',
              'bench-train': 'evaluation.training_speed'}
    main_command = import_module(target[command]).main
    if command == 'bench-train':
        from .experiment_report import run_reported
        return run_reported(command, tail, main_command)
    return main_command(tail)


if __name__ == '__main__':
    main()
