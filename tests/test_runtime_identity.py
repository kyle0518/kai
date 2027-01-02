"""Dependency profile identity is part of an exact optimizer resume."""
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import pytest

from training import runtime_identity as identity
from training import runtime_profile_compat as bridge
from training.engine.checkpoints import resume_signature_matches
from training.dependency_profiles import PROFILES


def profile(name):
    p = PROFILES[name]
    return dict(schema=identity.SCHEMA, profile=name,
                packages={'torch': p.torch + '+cpu', **p.package_pins()})


def sample():
    sources = {key: pair[1] for key, pair in bridge.REVIEWED.items()}
    sources.update(bridge.ADDED)
    signature = dict(stage='cpt', source_sha256=sources, data={'train':'a'},
                     runtime_profile=profile('primary'))
    old = dict(signature, source_sha256={key:pair[0] for key,pair in bridge.REVIEWED.items()})
    old.pop(identity.FIELD)
    return old, signature


def test_actual_profile_record_pins_and_hashes():
    signature = {'source_sha256': {}}
    identity.bind(signature)
    runtime = signature[identity.FIELD]
    p = PROFILES[runtime['profile']]
    assert runtime['packages']['transformers'] == p.transformers
    assert signature['source_sha256'] == bridge.ADDED
    for key, (old, current) in bridge.REVIEWED.items():
        folder = Path(__file__).resolve().parents[1]
        source = folder / 'training' / key
        if not source.exists():
            source = folder / 'kai_model' / key
        assert source.is_file()
        assert sha256(source.read_bytes()).hexdigest() == current, key


def test_same_profile_allowed_cross_profile_rejected():
    _, current = sample()
    assert resume_signature_matches(current,current,1)
    legacy = dict(current, runtime_profile=profile('legacy'))
    assert not resume_signature_matches(legacy,current,1)
    assert not resume_signature_matches(current,legacy,1)
    with pytest.raises(ValueError, match='Resume runtime profile mismatch'):
        identity.require_resume_profile(current,legacy[identity.FIELD])


def test_historical_primary_allowed_unreviewed_sources_and_legacy_rejected():
    previous,current = sample()
    assert resume_signature_matches(previous,current,1)
    assert not resume_signature_matches(previous,dict(current,runtime_profile=profile('legacy')),1)
    assert not resume_signature_matches(previous,dict(current,data={'train':'different'}),1)
    assert not resume_signature_matches(previous,current,1,versions={'transformers':'5.20.2'})
    assert not resume_signature_matches(previous,dict(current,runtime_profile=profile('legacy')),1,
                                        versions={'transformers':'5.20.2'})
    for key in bridge.ADDED:
        incomplete = dict(current,source_sha256={k:v for k,v in current['source_sha256'].items() if k!=key})
        assert not resume_signature_matches(previous,incomplete,1)

    for key in bridge.REVIEWED.keys() | bridge.ADDED.keys():
        tampered = dict(current,source_sha256=dict(current['source_sha256'], **{key:'bad'}))
        assert not resume_signature_matches(previous,tampered,1), key
    incomplete = dict(current)
    incomplete.pop(identity.FIELD)
    assert not resume_signature_matches(incomplete,current,1)


def test_lastkv_cache_lifetime_resume_pins_are_exact_on_both_profiles():
    from training.data_cache_compat import LASTKV_CACHE_LIFETIME

    previous, current = sample()
    old, new = LASTKV_CACHE_LIFETIME['lastkv.py']
    assert current['source_sha256']['lastkv.py'] == new
    assert resume_signature_matches(previous, current, 1)  # pre-profile primary
    for name in ('primary', 'legacy'):
        actual = dict(current, runtime_profile=profile(name))
        saved = dict(actual, source_sha256={**actual['source_sha256'], 'lastkv.py': old})
        assert resume_signature_matches(saved, actual, 1)
        assert not resume_signature_matches(dict(saved, data={'train':'different'}), actual, 1)
        tampered = dict(actual, source_sha256={**actual['source_sha256'], 'lastkv.py': 'bad'})
        assert not resume_signature_matches(saved, tampered, 1)
        other = 'legacy' if name == 'primary' else 'primary'
        assert not resume_signature_matches(saved, dict(actual, runtime_profile=profile(other)), 1)


def test_combined_memory_lifetime_and_mp_preflight_resume_pins_are_exact():
    from training.data_cache_compat import (
        LASTKV_CACHE_LIFETIME, MEMORY_LIFETIME, MP_PIPELINE_PREFLIGHT_ACCUMULATION,
    )

    previous, current = sample()
    changes = {**LASTKV_CACHE_LIFETIME, **MEMORY_LIFETIME, **MP_PIPELINE_PREFLIGHT_ACCUMULATION}
    actual_sources = {name: pair[1] for name, pair in changes.items()}
    older_sources = {name: pair[0] for name, pair in changes.items()}
    root = Path(__file__).resolve().parents[1]
    assert sha256((root / 'training' / 'mp_pipeline.py').read_bytes()).hexdigest() == actual_sources['mp_pipeline.py']
    current['source_sha256'].update(actual_sources)
    # Historical primary normalizes the profile-reviewed source files first,
    # then bridges the independently pinned optimizer lifetime-only changes.
    previous['source_sha256'].update({k: v for k, v in older_sources.items() if k not in bridge.REVIEWED})
    assert resume_signature_matches(previous, current, 1)
    for name in ('primary', 'legacy'):
        actual = dict(current, runtime_profile=profile(name))
        saved = dict(actual, source_sha256={**actual['source_sha256'], **older_sources})
        assert resume_signature_matches(saved, actual, 1)
        for key in changes:
            bad = dict(saved, source_sha256={**saved['source_sha256'], key:'unknown'})
            assert not resume_signature_matches(bad, actual, 1)
        assert not resume_signature_matches(dict(saved, data={'train':'different'}), actual, 1)
        other = 'legacy' if name == 'primary' else 'primary'
        assert not resume_signature_matches(saved, dict(actual, runtime_profile=profile(other)), 1)


def test_parent_profile_is_diagnostic_for_old_weights_only_lineage():
    previous,current=sample()
    previous['parent']={'stage':'cpt'}
    current['parent']={'stage':'cpt', identity.FIELD: {'profile':'primary','evidence':'pre-profile-checkpoint'}}
    assert resume_signature_matches(previous,current,1)
    assert not resume_signature_matches(previous,dict(current,parent=dict(current['parent'],stage='sft')),1)


def test_parent_record_respects_matching_metadata(tmp_path):
    p=tmp_path/'checkpoint.pt'
    previous,current=sample()
    import json
    (tmp_path/'run.json').write_text(json.dumps(dict(signature=current,versions={'transformers':'5.20.2'})))
    assert identity.run_versions(p,previous) is None
    assert identity.run_versions(p,current) == {'transformers':'5.20.2'}
    assert identity.parent_record(previous)['profile']=='primary'
    assert identity.parent_record(previous,{'transformers':'5.20.2'})['profile']=='legacy'
    assert identity.parent_record(current)==current[identity.FIELD]
