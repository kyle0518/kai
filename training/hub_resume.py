"""Resolve a private Hub backup before the public KAI CLI starts training."""
from pathlib import Path
import sys

from . import timebox, hub_generation as gen


def fetch_latest(repo, stage, *, revision=None, require_completed=False, return_revision=False):
    """Pin every file in a backup generation before handing it to the trainer."""
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import HfHubHTTPError

    try:
        api, info = timebox.private_api(repo, with_info=True)
        revision = gen.pin(info.sha if revision is None else revision, repo)
        latest = timebox.remote_path(stage)
        remote = gen.remote_files(latest, completed=True)
        items = {item.path: item for item in api.get_paths_info(
            repo, list(remote.values()), revision=revision, repo_type='model')}
        if latest not in items:
            raise ValueError(f'No {stage} checkpoint at {latest} in {repo}; '
                             'choose the original training stage or a local checkpoint.')

        def download(remote_path):
            item = items.get(remote_path)
            if item is None:
                raise ValueError(f'Incomplete Hub checkpoint generation: {remote_path} is missing')
            path = Path(hf_hub_download(repo_id=repo, filename=remote_path, revision=revision,
                                        repo_type='model', token=True))
            if not path.is_file() or path.stat().st_size != item.size:
                raise OSError('Downloaded checkpoint did not match the recorded Hub file size')
            return path

        if remote[gen.MANIFEST] in items:
            manifest = gen.parse_manifest(download(remote[gen.MANIFEST]), latest, stage)
            if require_completed and manifest['format'] != gen.COMPLETED_FORMAT:
                raise ValueError('This Hub generation is not a completed stage. '
                                 'Select its completed revision or resume training first.')
            # Check that every referenced file exists before downloading potentially
            # multi-gigabyte checkpoints. Never fall back to another revision.
            missing = [record['path'] for record in manifest['files'].values()
                       if record['path'] not in items]
            if missing:
                raise ValueError(f'Incomplete Hub checkpoint generation: missing {", ".join(missing)}')
            paths = {name: download(record['path']) for name, record in manifest['files'].items()}
            gen.verify_restored(paths, manifest, stage)
            path = paths[gen.PRIMARY]
        else:
            # Older backups saved only the ordinary checkpoint. They cannot
            # supply an engine's referenced best checkpoint, even if another
            # generation's best files happen to be present in the repository.
            if require_completed:
                raise ValueError('This legacy Hub backup has no verified completed-stage metadata')
            path = download(latest)
            state = gen.load_checkpoint(path, stage)
            extra = state.get('extra') or {}
            if not isinstance(extra, dict):
                raise ValueError('Invalid legacy checkpoint resume cursor')
            validation = extra.get('validation')
            if validation is not None and not isinstance(validation, dict):
                raise ValueError('Invalid legacy checkpoint validation state')
            if validation and validation.get('best_step') is not None:
                raise ValueError('Legacy Hub backup records a validation best checkpoint '
                                 'but has no generation manifest; resume from the original local '
                                 'checkpoint with its matching best files or re-upload that run.')
            print('KAI | Legacy Hub backup: size verified, no generation checksum or best pair.',
                  file=sys.stderr, flush=True)
    except HfHubHTTPError as exc:
        status = getattr(getattr(exc, 'response', None), 'status_code', None)
        raise ValueError(f'Could not restore from {repo}'
                         + (f' (HTTP {status})' if status is not None else '')
                         + '; check hf auth login, repo access and the backup path.') from None
    print(f'Resume checkpoint: {repo}@{revision}:{latest}', flush=True)
    return (path, revision) if return_revision else path


def _option(argv, name):
    values = []
    i = 0
    while i < len(argv):
        arg = argv[i]
        if arg == name and i+1 < len(argv) and not argv[i+1].startswith('--'):
            values.append((i+1, argv[i+1], False))
            i += 1
        elif arg.startswith(name+'='):
            values.append((i, arg.split('=', 1)[1], True))
        i += 1
    if len(values) > 1:
        raise ValueError(f'Pass {name} only once')
    return values[0] if values else None


def _has(argv, name):
    return any(arg == name or arg.startswith(name+'=') for arg in argv)


def _defaults(path, stage, argv):
    """Rebuild safe training flags from the checkpoint; user flags still take precedence."""
    import torch
    from .full import OPTIMIZER_IDS
    from .model_flags import check_resume_switches

    state = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
    sig = state.get('signature') if isinstance(state, dict) else None
    if not isinstance(sig, dict) or sig.get('stage') != stage:
        raise ValueError(f'Downloaded checkpoint is not a KAI {stage} checkpoint')
    if sig.get('method') != 'full':
        raise ValueError('Expected a full-parameter KAI checkpoint')
    from .model_preset import resume_flags
    check_resume_switches(sig, resume_flags(argv) if stage in ('cpt', 'sft') else argv)
    extra = []

    def set_if_omitted(flag, value):
        if value is not None and not _has(argv, flag):
            extra.extend((flag, str(value)))

    for key, flag in [('seed', '--seed'), ('lr', '--learning-rate'),
                      ('max_length', '--max-length'), ('attention_backend', '--attention-backend')]:
        set_if_omitted(flag, sig.get(key))
    # Plan-generated CUDA checkpoints record explicit precision in the
    # signature. Leaving these flags out selects the legacy runtime defaults
    # instead (on T4, even FP16), and drops the TF32 signature fields.
    if 'tf32' in sig:
        mode = {'torch.float32': 'off', 'torch.float16': 'fp16',
                'torch.bfloat16': 'bf16'}.get(sig.get('dtype'))
        set_if_omitted('--mixed-precision', mode)
        tf32 = sig['tf32']
        if isinstance(tf32, dict):
            enabled = tf32.get('matmul')
            if type(enabled) is bool and tf32.get('convolution') is enabled:
                set_if_omitted('--tf32', 'on' if enabled else 'off')
    if sig.get('optimizer') in OPTIMIZER_IDS.values():
        set_if_omitted('--optimizer', {v:k for k,v in OPTIMIZER_IDS.items()}[sig['optimizer']])
    if stage == 'rl':
        for key in ('group_size', 'max_new_tokens', 'validation_prompts'):
            set_if_omitted('--'+key.replace('_', '-'), sig.get(key))
    else:
        for key in ('batch_size', 'gradient_accumulation'):
            set_if_omitted('--'+key.replace('_', '-'), sig.get(key))
        arch = sig.get('architecture') or {}
        from kai_model.architecture_config import ARCHITECTURES

        if arch and arch.get('architecture') not in ARCHITECTURES:
            raise ValueError('Unsupported checkpoint architecture; this version trains Dense and Loop')
        if arch.get('architecture') == 'dualloop' and arch.get('layers'):
            # Make the inherited width explicit in the reconstructed Hub
            # command; the trainer still verifies it against the checkpoint.
            set_if_omitted('--loop-layers', len(arch['layers']))
        from . import mp_layout
        if sig.get('placement') in (mp_layout.LEGACY, mp_layout.VERSION):
            if not any(_has(argv, flag) for flag in ('--parallelism', '--split-model',
                                                    '--mp-pipeline', '--no-mp-pipeline')):
                extra.extend(('--parallelism', 'mp-pipeline' if sig.get('mp_pipeline') else 'mp'))
        if sig.get('mtp'):
            mtp = sig['mtp']
            if not any(_has(argv, name) for name in ('--mtp-depth', '--mtp-min-depth', '--mtp-max-depth')):
                if mtp.get('sampling'):
                    set_if_omitted('--mtp-min-depth', mtp['min_depth'])
                    set_if_omitted('--mtp-max-depth', mtp['depth'])
                else:
                    set_if_omitted('--mtp-depth', mtp.get('depth'))
            set_if_omitted('--mtp-weight', mtp.get('weight'))
        if sig.get('ple', {}).get('groups'):
            set_if_omitted('--ple-groups', ','.join(map(str, sig['ple']['groups'])))
        # New checkpoints record the requested cap in the sampling spec. Older
        # CPT checkpoints stored the observed prefix length in used_windows.
        valid = sig.get('data', {}).get('validation', {})
        sampling = valid.get('sampling') if isinstance(valid, dict) else None
        cap = sampling.get('cap') if isinstance(sampling, dict) else valid.get('used_windows')
        if cap is not None:
            set_if_omitted('--validation-windows', cap)
        validation = sig.get('validation') or {}
        if isinstance(validation, dict) and validation.get('eval_batch_size') is not None:
            set_if_omitted('--eval-batch-size', validation['eval_batch_size'])
    distribution = sig.get('distribution')
    if distribution in ('fsdp2', 'cp', 'ddp'):
        mode = 'cp-fsdp2' if distribution == 'fsdp2' and sig.get('context_parallel') else distribution
        if not any(_has(argv, flag) for flag in ('--fsdp2', '--ddp', '--parallelism')):
            extra.extend(('--parallelism', mode))
        if sig.get('fsdp_cpu_offload') and not _has(argv, '--fsdp-cpu-offload'):
            extra.append('--fsdp-cpu-offload')
        # An external torchrun must not recursively start more worker processes.
        import os
        if 'LOCAL_RANK' not in os.environ and not _has(argv, '--ddp'):
            set_if_omitted('--nproc', sig.get('world_size'))
    return extra


def prepare_cli(stage, argv):
    """Leave local resumes alone; route a repo resume back to that same private repo."""
    if '--help' in argv or '-h' in argv or not any(a.startswith('--resume') for a in argv):
        return argv
    opt = _option(argv, '--resume')
    if opt is None:
        return argv
    index, repo, attached = opt
    if repo.endswith('.pt') or not timebox.REPO.fullmatch(repo) or Path(repo).exists():
        return argv
    for required in ('--data', '--output'):
        if not _option(argv, required):
            raise ValueError(f'Resume from a private Hub repo requires {required}')
    if '--dry-run' in argv:
        raise ValueError('Hub repo resume downloads the full checkpoint; it cannot be combined with --dry-run')
    output_repo = _option(argv, '--hf-repo')
    if output_repo and '--no-hf-upload' in argv:
        raise ValueError('--hf-repo and --no-hf-upload are mutually exclusive')
    if output_repo and output_repo[1] != repo:
        raise ValueError('Hub resume backs up to the same repo; omit --hf-repo or name that same repo')
    path = fetch_latest(repo, stage)
    flags = list(argv)
    flags[index] = '--resume='+str(path) if attached else str(path)
    flags.extend(_defaults(path, stage, flags))
    if not output_repo and '--no-hf-upload' not in argv:
        flags.extend(('--hf-repo', repo))
    return flags


def restore_completed_run(repo, stage, output, *, revision=None):
    """Restore a verified completed backup as a canonical local --init-full directory."""
    import os
    import shutil
    from tempfile import TemporaryDirectory

    from .engine.checkpoints import _atomic_copy, _fsync_directory

    output = Path(output)
    if output.exists() or output.is_symlink():
        raise FileExistsError('Choose a new restore output directory')
    if not output.parent.is_dir():
        raise ValueError('Create the restore output parent directory first')
    source, pinned = fetch_latest(repo, stage, revision=revision, require_completed=True, return_revision=True)
    latest = timebox.remote_path(stage)
    manifest = gen.parse_manifest(source.with_name(gen.MANIFEST), latest, stage)
    sources = {name: source if name == gen.PRIMARY else source.with_name(name) for name in manifest['files']}
    gen.verify_restored(sources, manifest, stage)
    required = sum(record['bytes'] for record in manifest['files'].values())
    if shutil.disk_usage(output.parent).free < required:
        raise OSError('Insufficient disk space to restore the completed run; '
                      'choose persistent storage with capacity for the checkpoint generation')
    # Copy out of the HF cache rather than making the user depend on cache
    # lifetime, mutating cached files, or exposing an incomplete run.
    with TemporaryDirectory(prefix='.kai-restore-', dir=output.parent) as folder:
        temporary = Path(folder)
        for name, path in sources.items():
            target = temporary / name
            _atomic_copy(path, target)
            gen.check_file(target, manifest['files'][name])
        _atomic_copy(source.with_name(gen.MANIFEST), temporary / gen.MANIFEST)
        timebox.atomic_json(temporary / 'restore-origin.json', dict(repo=repo, revision=pinned, path=latest,
                                                                     files=manifest['files']))
        _fsync_directory(temporary)
        # Reserve the destination exclusively, then publish the whole verified
        # directory atomically. An interrupted copy cannot expose a run.
        output.mkdir()
        try:
            os.replace(temporary, output)
        except BaseException:
            try:
                output.rmdir()  # Remove only our still-empty reservation.
            except OSError:
                pass
            raise
        _fsync_directory(output.parent)
    return output


def restore_main(argv=None):
    import argparse

    parser = argparse.ArgumentParser(prog='kai restore-run', description='Restore a completed private Hub run for stage transfer.')
    parser.add_argument('--repo', required=True, metavar='OWNER/PRIVATE_REPO')
    parser.add_argument('--stage', choices=timebox.CHECKPOINT_STAGES, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--revision', metavar='COMMIT', help='immutable completed backup revision (default: repo head)')
    args = parser.parse_args(argv)
    if not timebox.REPO.fullmatch(args.repo):
        parser.error('--repo requires OWNER/PRIVATE_REPO')
    try:
        path = restore_completed_run(args.repo, args.stage, args.output, revision=args.revision)
    except (ValueError, OSError, RuntimeError) as error:
        parser.error(str(error))
    print(f'Restored completed {args.stage} run: {path}; use --init-full {path}', flush=True)
    return path
