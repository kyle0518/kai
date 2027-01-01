"""Fresh formal-training length and legacy checkpoint migration regressions."""

from .fixtures.profile_bridge import live_expected
import json
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from training import wsd
from training.data_cache_compat import CONTEXT_DEFAULT, pre_cpt_tokens_match
from training.engine.checkpoints import resume_signature_matches
from training.engine.options import training_length
from training.planning.choices import context_lengths
from training.verification.options import parse


def options(stage='cpt', device='cpu', resume=None, length=None):
    return SimpleNamespace(stage=stage, device=device, resume=resume, max_length=length)


@pytest.mark.parametrize('stage', ('cpt', 'sft', 'qat'))
def test_new_full_training_target_matches_plan_and_preserves_explicit_lengths(stage):
    assert training_length(options(stage=stage)) == 4096
    assert training_length(options(stage=stage, device='cuda')) == 4096
    assert training_length(options(stage=stage, device='tpu')) == 512
    assert training_length(options(stage=stage, length=2048)) == 2048
    assert context_lengths(None, 32768)[:3] == (4096, 2048, 1024)
    assert context_lengths(None, 1536)[0] == 1536
    assert context_lengths(2048, 32768) == (2048,)


@pytest.mark.parametrize('argv', (['cpt'], ['cpt', '--dense'], ['sft'], ['sft', '--kai']))
def test_general_verify_uses_formal_context_but_can_pin_older_window(argv):
    assert parse(argv, started=0, description='fixture')[1].max_length == 4096
    assert parse([*argv, '--max-length', '2048'], started=0, description='fixture')[1].max_length == 2048


def test_focused_synthetic_verify_retains_diagnostic_length():
    assert parse(['cpt', '--focus', 'long-ce'], started=0, description='fixture')[1].max_length == 2048
    assert parse(['cpt', '--focus', 'combo', '--kai'], started=0, description='fixture')[1].max_length == 1024


@pytest.mark.parametrize('stage,length,legacy', [('cpt', 2048, False), ('sft', 1024, True), ('qat', 3072, True)])
def test_resume_uses_checkpoint_window_or_matching_legacy_metadata(tmp_path, stage, length, legacy):
    checkpoint = tmp_path / 'checkpoint.pt'
    sig = dict(stage=stage, method='full')
    if not legacy:
        sig['max_length'] = length
    torch.save(dict(signature=sig, step=1), checkpoint)
    if legacy:
        (tmp_path/'run.json').write_text(json.dumps(dict(signature=sig, max_length=length)))
    assert training_length(options(stage, resume=checkpoint)) == length
    assert training_length(options(stage, resume=checkpoint, length=length)) == length
    with pytest.raises(ValueError, match=f'recorded resume length {length}'):
        training_length(options(stage, resume=checkpoint, length=4096))


def test_old_sft_without_a_window_record_uses_historical_default_or_explicit(tmp_path, capsys):
    checkpoint = tmp_path/'checkpoint.pt'
    sig = dict(stage='sft', method='full')
    torch.save(dict(signature=sig), checkpoint)
    # A sidecar for another run must not supply an unrelated window.
    (tmp_path/'run.json').write_text(json.dumps(dict(signature=dict(sig, step=9), max_length=4096)))
    assert training_length(options('sft', resume=checkpoint)) == 2048
    assert 'historical default 2048' in capsys.readouterr().err
    assert training_length(options('sft', resume=checkpoint, length=1024)) == 1024


def test_exact_source_bridge_keeps_old_cpt_window_and_effective_data():
    current_sources = {k: v[1] for k, v in CONTEXT_DEFAULT.items()}
    old_sources = {k: v[0] for k, v in CONTEXT_DEFAULT.items()}
    for path, digest in current_sources.items():
        source = Path(__file__).resolve().parents[1] / 'training' / path
        assert sha256(source.read_bytes()).hexdigest() == live_expected(path, digest)
    current = dict(stage='cpt', max_length=2048, data={'train':'same'}, source_sha256=current_sources)
    old = dict(current, source_sha256=old_sources)
    assert pre_cpt_tokens_match(old, current)
    assert not pre_cpt_tokens_match(old, dict(current, max_length=4096))
    assert not pre_cpt_tokens_match(dict(old, data={'train':'other'}), current)
    assert not pre_cpt_tokens_match(old, dict(current, source_sha256={**current_sources, 'engine/options.py':'unreviewed'}))


def test_legacy_sft_signature_bridge_retains_wsd_schedule_compatibility():
    old_schedule = wsd.plan(50)
    previous = dict(stage='sft', data={'train':'same'}, lr_schedule=old_schedule,
                    source_sha256={k: v[0] for k,v in CONTEXT_DEFAULT.items()})
    current = dict(previous, max_length=1024,
                   lr_schedule=wsd.replan(old_schedule, 100, 10),
                   source_sha256={k: v[1] for k,v in CONTEXT_DEFAULT.items()})
    assert resume_signature_matches(previous,current,10)
    assert not resume_signature_matches(previous,dict(current,data={'train':'different'}),10)
    assert not resume_signature_matches(previous,dict(current,lr_schedule=wsd.plan(100)),10)
