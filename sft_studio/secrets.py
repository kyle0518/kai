"""Read provider credentials outside the checkout and never print their values."""
from __future__ import annotations

import os
from pathlib import Path
import re
import stat
import subprocess

ROOT = Path(__file__).resolve().parents[1]
ENV_KEYS = ('OPENAI_API_KEY', 'MISTRAL_API_KEY', 'GEMINI_API_KEY', 'GOOGLE_API_KEY')
ENV_TEMPLATE = """# KAI SFT Studio credentials. Keep this file outside the Git checkout.
# Environment variables with the same names take precedence over this file.
OPENAI_API_KEY=
MISTRAL_API_KEY=
GEMINI_API_KEY=
# GOOGLE_API_KEY may be used instead of GEMINI_API_KEY.
"""
KEY_NAME = re.compile(r'^[A-Z_][A-Z0-9_]*$')


def default_env_file():
    home = Path(os.environ.get('XDG_CONFIG_HOME') or (Path.home() / '.config'))
    return home / 'kai' / 'sft-studio.env'


def external_path(path, label, *, repo_root=ROOT):
    """Resolve a path and reject the checkout itself, including symlink aliases."""
    resolved = Path(path).expanduser().resolve()
    root = Path(repo_root).resolve()
    try:
        resolved.relative_to(root)
    except ValueError:
        return resolved
    raise ValueError(f'{label} must be outside the KAI checkout: {root}; got {resolved}')


def parse_env(text):
    """Parse a small, non-executable dotenv subset; no expansion or command execution."""
    values = {}
    for number, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith('#'):
            continue
        if line.startswith('export '):
            line = line[7:].lstrip()
        if '=' not in line:
            raise ValueError(f'Invalid secrets file line {number}: expected NAME=value')
        name, value = line.split('=', 1)
        name, value = name.strip(), value.strip()
        if not KEY_NAME.fullmatch(name) or name not in ENV_KEYS:
            raise ValueError(f'Invalid or unsupported secrets variable on line {number}: {name!r}')
        if name in values:
            raise ValueError(f'Duplicate secrets variable on line {number}: {name}')
        if value[:1] in ('\"', "'"):
            quote = value[0]
            if len(value) < 2 or value[-1] != quote:
                raise ValueError(f'Unclosed quote on secrets file line {number}')
            value = value[1:-1]
        values[name] = value
    return values


def check_permissions(path):
    mode = stat.S_IMODE(Path(path).stat().st_mode)
    if mode & 0o077:
        raise ValueError(f'Secrets file is accessible by group/other users: {path}; run chmod 600 {path}')


def load_secrets(env_file=None, *, environ=None, repo_root=ROOT):
    """Return (values, source path). Real environment variables take precedence."""
    env = os.environ if environ is None else environ
    selected = env_file or env.get('KAI_SFT_ENV_FILE') or default_env_file()
    path = external_path(selected, 'Secrets file', repo_root=repo_root)
    values = {}
    if path.exists():
        if not path.is_file():
            raise ValueError(f'Secrets path is not a file: {path}')
        check_permissions(path)
        values.update(parse_env(path.read_text(encoding='utf-8-sig')))
    for name in ENV_KEYS:
        if env.get(name):
            values[name] = env[name]
    if not values.get('GEMINI_API_KEY') and values.get('GOOGLE_API_KEY'):
        values['GEMINI_API_KEY'] = values['GOOGLE_API_KEY']
    return values, path


def create_env_file(path, *, repo_root=ROOT):
    """Create a mode-0600 template without overwriting an existing file."""
    path = external_path(path, 'Secrets file', repo_root=repo_root)
    if path.exists():
        if not path.is_file():
            raise ValueError(f'Secrets path is not a file: {path}')
        check_permissions(path)
        return path, False
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:
        check_permissions(path)
        return path, False
    with os.fdopen(fd, 'w', encoding='utf-8') as stream:
        stream.write(ENV_TEMPLATE)
    return path, True


def redact(text, secrets):
    result = str(text)
    for value in secrets.values():
        if value:
            result = result.replace(value, '<redacted>')
    return result


def _is_unborn_head(repo_root):
    try:
        symbolic = subprocess.run(['git', '-C', str(repo_root), 'symbolic-ref', '-q', 'HEAD'],
                                  capture_output=True)
        if symbolic.returncode != 0:
            return False
        reference = symbolic.stdout.strip()
        if not reference:
            return False
        exists = subprocess.run(['git', '-C', str(repo_root), 'show-ref', '--verify', '--quiet',
                                 os.fsdecode(reference)], capture_output=True)
    except OSError as error:
        raise ValueError('Unable to verify Git HEAD') from error
    if exists.returncode == 1:
        return True
    if exists.returncode != 0:
        raise ValueError('Unable to verify Git HEAD')
    return False


def _git_paths(repo_root, arguments, *, required):
    try:
        result = subprocess.run(['git', '-C', str(repo_root), *arguments],
                                capture_output=True)
    except OSError as error:
        raise ValueError('Unable to enumerate Git tracked files') from error
    if result.returncode:
        if not required and _is_unborn_head(repo_root):
            return set()
        raise ValueError('Unable to enumerate Git tracked files')
    return {os.fsdecode(part) for part in result.stdout.split(b'\0') if part}


def tracked_file_sets(repo_root=ROOT):
    index = _git_paths(repo_root, ['ls-files', '-z'], required=True)
    head = _git_paths(repo_root, ['ls-tree', '-r', '--name-only', '-z', 'HEAD'], required=False)
    return sorted(index | head), index, head


def tracked_files(repo_root=ROOT):
    paths, _, _ = tracked_file_sets(repo_root)
    return [Path(repo_root) / relative for relative in paths]


def _scan_stream(stream, needles, overlap):
    found = False
    tail = b''
    while True:
        chunk = stream.read(1024 * 1024)
        if not chunk:
            return found
        content = tail + chunk
        if any(needle in content for needle in needles):
            found = True
        tail = content[-overlap:] if overlap else b''


def _scan_worktree(path, needles, overlap, max_file_size):
    try:
        if max_file_size is not None and path.stat().st_size > max_file_size:
            return False
        with path.open('rb') as stream:
            return _scan_stream(stream, needles, overlap)
    except FileNotFoundError:
        # A deleted worktree file can still be present in the index or HEAD.
        return False
    except OSError as error:
        raise ValueError(f'Unable to scan tracked file: {path}') from error


def _scan_git_object(repo_root, spec, needles, overlap, *, required):
    try:
        process = subprocess.Popen(
            ['git', '-C', str(repo_root), 'show', spec],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        )
    except OSError as error:
        raise ValueError(f'Unable to scan Git object: {spec}') from error
    assert process.stdout is not None
    with process.stdout:
        found = _scan_stream(process.stdout, needles, overlap)
    returncode = process.wait()
    if returncode and required:
        raise ValueError(f'Unable to scan Git object: {spec}')
    # A newly added index entry naturally has no HEAD object.
    return bool(found and returncode == 0)


def find_tracked_secrets(secrets, *, repo_root=ROOT, max_file_size=None):
    """Scan working tree, index and HEAD; return paths only, never key material.

    This is intentionally not a full history scan. Read/enumeration failures raise
    instead of allowing the caller to print a misleading clean result.
    """
    needles = [value.encode() for value in secrets.values() if value]
    if not needles:
        return []
    overlap = max(map(len, needles)) - 1
    hits = set()
    paths, index_paths, head_paths = tracked_file_sets(repo_root)
    for relative in paths:
        path = Path(repo_root) / relative
        if _scan_worktree(path, needles, overlap, max_file_size):
            hits.add(relative)
            continue
        if relative in index_paths and _scan_git_object(
                repo_root, ':' + relative, needles, overlap, required=True):
            hits.add(relative)
            continue
        if relative in head_paths and _scan_git_object(
                repo_root, 'HEAD:' + relative, needles, overlap, required=True):
            hits.add(relative)
    return sorted(hits)
