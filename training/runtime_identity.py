"""Checkpoint-bound identity of the supported training dependency profile."""
from importlib import metadata
import json
from pathlib import Path

FIELD = 'runtime_profile'
SCHEMA = 'kai-runtime-profile-v1'


def record():
    """Validate and record actual package versions, not an environment label."""
    from .dependency_profiles import profile_for_runtime

    profile = profile_for_runtime()
    packages = {'torch': metadata.version('torch')}
    for name, expected in profile.package_pins().items():
        try:
            found = metadata.version(name)
        except metadata.PackageNotFoundError:
            found = 'missing'
        if found != expected:
            raise ValueError(f'{profile.name} runtime requires {name}=={expected}; found {found}. Run kai doctor.')
        packages[name] = found
    return dict(schema=SCHEMA, profile=profile.name, packages=packages)


def bind(signature):
    """Bind the measured dependency profile and compatibility adapters to the saved run."""
    from kai_model import hf_compat
    from . import dependency_profiles, prepare_sft

    signature[FIELD] = record()
    for module in (__import__(__name__, fromlist=['FIELD']), dependency_profiles, hf_compat):
        path = Path(module.__file__)
        signature['source_sha256'][path.name] = prepare_sft.file_hash(path)


def run_versions(path, signature):
    """Use adjacent metadata only if it belongs to this exact checkpoint."""
    try:
        info = json.loads((Path(path).parent / 'run.json').read_text(encoding='utf-8'))
    except (ValueError, OSError):
        return None
    if (not isinstance(info, dict) or info.get('signature') != signature
            or not isinstance(info.get('versions'), dict)):
        return None
    return info['versions']


def historical_profile(versions):
    """Old KAI releases supported the primary model API before the split."""
    from .dependency_profiles import PROFILES

    if not isinstance(versions, dict) or 'transformers' not in versions:
        return 'primary'
    return next((name for name, profile in PROFILES.items()
                 if versions['transformers'] == profile.transformers), None)


def parent_record(signature, versions=None):
    """Record the source profile for weights-only transfer; don't inherit optimizer."""
    identity = signature.get(FIELD)
    if identity is not None:
        return identity
    name = historical_profile(versions)
    evidence = ('recorded-transformers-version' if isinstance(versions, dict)
                and 'transformers' in versions else 'pre-profile-checkpoint')
    return dict(profile=name or 'unknown', evidence=evidence,
                **({'packages': versions} if isinstance(versions, dict) else {}))


def require_resume_profile(previous, current, versions=None):
    """Exact optimizer/data-cursor resume cannot silently cross stacks."""
    if not isinstance(previous, dict) or not isinstance(current, dict):
        raise ValueError('Resume requires a valid runtime identity')
    saved = previous.get(FIELD)
    if saved is not None:
        if saved != current:
            label = saved.get('profile', 'unknown') if isinstance(saved, dict) else 'unknown'
            raise ValueError(f'Resume runtime profile mismatch: checkpoint {label}, current '
                             f'{current.get("profile")}. Use the original dependency stack for --resume; '
                             'use --init-full for a compatible weights-only transfer from a completed run.')
        return
    # A checkpoint from the new source cannot shed its runtime field and
    # become a trusted historical checkpoint.
    if 'runtime_identity.py' in (previous.get('source_sha256') or {}):
        raise ValueError('Runtime identity is missing from a profile-aware checkpoint')
    inferred = historical_profile(versions)
    if inferred != 'primary' or current.get('profile') != 'primary':
        raise ValueError(f'Resume runtime profile mismatch: historical checkpoint '
                         f'{inferred or "unverified"}, current {current.get("profile")}. '
                         'Only the previously supported primary stack has a reviewed exact-resume bridge. '
                         'Use the original dependency stack or weights-only --init-full.')


def normalize_signature(previous, current, versions=None):
    """Allow reviewed historical source comparisons, never a cross-profile resume."""
    saved, present = previous.get(FIELD), current.get(FIELD)
    if present is None:
        return current if saved is None else None
    try:
        require_resume_profile(previous, present, versions)
    except ValueError:
        return None
    if saved is not None:
        return current
    from .runtime_profile_compat import before_profile
    return before_profile(previous, current)
