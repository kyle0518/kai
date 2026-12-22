"""Publish regenerated data without treating an arbitrary path as disposable."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import shutil
from tempfile import NamedTemporaryFile, mkdtemp


def _exists(path):
    return path.exists() or path.is_symlink()


def _existing(path):
    return FileExistsError(f'{path} already exists; use --check to verify existing data, '
                           'choose a new --output, or pass --overwrite to rebuild it')


def check_file(path, overwrite):
    if _exists(path):
        if path.is_symlink() or not path.is_file():
            raise FileExistsError(f'Cannot replace a symlink or non-regular file: {path}')
        if not overwrite:
            raise _existing(path)


@contextmanager
def staged_file(path, overwrite):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix='.kai-data-', delete=False) as temp:
        part = Path(temp.name)
    try:
        yield part
        check_file(path, overwrite)
        if overwrite:
            part.replace(path)
        else:
            # Unlike replace(), this fails if another writer created the final path.
            try:
                os.link(part, path)
            except FileExistsError:
                raise _existing(path) from None
    finally:
        part.unlink(missing_ok=True)


def check_inputs(output, paths, *, directory=False):
    output = output.resolve()
    for path in paths:
        source = Path(path).resolve()
        if source == output or (directory and output in source.parents):
            raise FileExistsError(f'Output would replace an input: {path}')


def check_split(path, overwrite, schema, files, nested):
    if not _exists(path):
        return
    if not overwrite:
        raise _existing(path)
    if path.is_symlink() or not path.is_dir():
        raise FileExistsError(f'Cannot replace a symlink or non-directory: {path}')
    entries = list(path.iterdir())
    if not entries:
        return
    marker = path / 'manifest.json'
    try:
        meta = json.loads(marker.read_text(encoding='utf-8')) if marker.is_file() and not marker.is_symlink() else None
    except (ValueError, OSError):
        meta = None
    if not isinstance(meta, dict) or meta.get('schema') != schema:
        raise FileExistsError(f'{path} is not an existing {schema} output; choose a new --output')
    for entry in entries:
        valid = not entry.is_symlink() and (
            (entry.name in files and entry.is_file()) or
            (entry.name in nested and entry.is_dir() and
             all(p.name in nested[entry.name] and not p.is_symlink() and p.is_file()
                 for p in entry.iterdir())))
        if not valid:
            raise FileExistsError(f'Cannot replace {path}: it contains an unrelated path: {entry.name}')


def publish_split(staged, output, overwrite, schema, files, nested):
    # Re-check after the build; validation and tokenization never touch the old output.
    check_split(output, overwrite, schema, files, nested)
    if not _exists(output):
        staged.rename(output)
        return
    # Keep the previous directory outside the build's TemporaryDirectory so a
    # failed rollback never cleans it up. Both renames stay on the same filesystem.
    backup = Path(mkdtemp(dir=output.parent, prefix='.kai-previous-'))
    old = backup / 'output'
    try:
        output.rename(old)
        try:
            # Check what was moved before deleting it, not just the original path.
            check_split(old, True, schema, files, nested)
            staged.rename(output)
        except BaseException:
            try:
                if _exists(output):
                    raise FileExistsError(output)
                old.rename(output)
            except OSError as exc:
                raise OSError(f'Could not restore {output}; the previous data are at {old}') from exc
            raise
    finally:
        if not _exists(old):
            backup.rmdir()
    shutil.rmtree(backup)
