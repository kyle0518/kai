"""Allocate unused child directories when a training output directory is reused."""
from contextlib import contextmanager
import os
from pathlib import Path
import sys

from .progress import option


def at_output(flags, path):
    """Replace the last --output occurrence, matching argparse's last-value rule."""
    result = list(flags)
    for i in range(len(result) - 1, -1, -1):
        if result[i].startswith('--output='):
            result[i] = '--output=' + str(path)
            return result
        if result[i] == '--output':
            result[i + 1] = str(path)
            return result
    raise ValueError('Missing --output')


@contextmanager
def claim_child(root, prefix='resume'):
    # The actual trainer still owns creation of the output directory and still refuses
    # to overwrite anything. An exclusive side-file keeps two launchers from handing
    # the same absent directory to their trainers. Interrupted runs leave artifacts
    # (and, after a hard kill, a reserved number) intact.
    for number in range(1, 1_000_000):
        path = root / f'{prefix}-{number:04d}'
        if path.exists() or path.is_symlink():
            continue
        lock = root / f'.{path.name}.pending'
        try:
            descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except FileExistsError:
            continue
        except OSError as error:
            raise ValueError(f'Cannot reserve an output directory under {root}: {error.strerror}') from error
        try:
            # An older launcher or an external user may have created it in between.
            if path.exists() or path.is_symlink():
                continue
            yield path
            return
        finally:
            owned = os.fstat(descriptor)
            os.close(descriptor)
            try:
                current = lock.lstat()
                if (current.st_dev, current.st_ino) == (owned.st_dev, owned.st_ino):
                    lock.unlink()
            except FileNotFoundError:
                pass
            except OSError as error:
                print(f'Could not release the output reservation {lock}: {error.strerror}',
                      file=sys.stderr, flush=True)
    raise ValueError(f'No available {prefix} directory under {root}')


@contextmanager
def training_output(flags):
    """Use a new child if the requested output directory already exists."""
    name = option(flags, '--output')
    if '--dry-run' in flags or '--help' in flags or '-h' in flags or not name:
        yield flags
        return
    root = Path(name)
    if root.is_symlink():
        raise ValueError(f'--output must not be a symlink: {root}')
    if not root.exists():
        yield flags
        return
    if not root.is_dir():
        raise ValueError(f'--output exists but is not a directory: {root}')
    # With --nproc, the parent reserves one child and forwards its explicit path.
    # Independent torchrun workers must not reserve different directories.
    if 'LOCAL_RANK' in os.environ:
        raise ValueError('To reuse an existing --output with DDP or FSDP2, launch with lai train ... --nproc N, '
                         'or pass a fresh --output path to torchrun.')
    prefix = 'resume' if option(flags, '--resume') else 'run'
    with claim_child(root, prefix) as path:
        print(f'Lai {prefix} output: {path}', file=sys.stderr, flush=True)
        yield at_output(flags, path)
