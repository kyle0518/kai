"""KAI is one architecture at every entry point, including checkpoint resume."""
import json
import shlex

import pytest
import torch

from training import cli, hub_resume, model_preset, plan_training, verify


def test_plan_cpt_keeps_architecture_opt_in_and_preserves_individual_flags(monkeypatch):
    from .test_plan_training import card

    monkeypatch.setattr(plan_training, 'detect', lambda *_: ([card(0, 48)], 1, False, []))
    common = ['cpt', '--model', 'Qwen/Qwen3.5-0.8B', '--max-length', '1024',
              '--optimizer', 'mix', '--no-benchmark', '--json']
    for flags in ([], ['--ple'], [*model_preset.FLAGS, '--lastkv-chunk-size', '128']):
        result = plan_training.main([*common, *flags])
        command = shlex.split(result['recommended_usage'])
        assert '--kai' not in command
        assert set(model_preset.FLAGS).intersection(command) == set(model_preset.FLAGS).intersection(flags)
        assert bool(result.get('lastkv')) == ('--lastkv-chunk-size' in flags)
        if result.get('lastkv'):
            assert command[command.index('--lastkv-chunk-size') + 1] == '128'


def test_cpt_verify_defaults_are_isolated_from_plan_and_targeted_checks(monkeypatch):
    captured = []
    monkeypatch.setattr(verify, 'run', lambda args, torch: captured.append(args) or dict(ok=True))
    for flags in ([], ['--dense'], ['--ple'], ['--focus', 'gdn'], ['sft'], ['--optimizer', 'lion']):
        verify.main(flags)
    full, plain, partial, gdn, sft, override = captured
    assert full.kai and full.sweep and full.optimizer == 'mix' and full.repeats == 3
    assert full.max_length == 4096 and full.lastkv_chunk_size == 256 and full.mtp and full.ple
    # Explicit Dense/custom CPT still use the documented broad execution
    # sweep; only the automatic model preset is disabled. Targeted GDN and
    # plain SFT are not broad CPT sweeps.
    assert all(not opt.kai and opt.sweep for opt in (plain, partial))
    assert all(not opt.kai and not opt.sweep for opt in (gdn, sft))
    assert partial.ple and not partial.mtp and plain.architecture == 'dense'
    assert override.sweep and override.optimizer == 'lion'
    verify.main(['--dense', '--checks', 'ce'])
    assert captured[-1].sweep and not captured[-1].kai and captured[-1].checks == ['ce']
    for bad in (['--kai', '--dense'], ['--checks', 'ce', 'ce']):
        with pytest.raises(SystemExit):
            verify.main(bad)


def check_settings(settings, size):
    assert settings['architecture'] == 'dualloop'
    assert settings['lastkv_chunk_size'] == size
    assert all(settings[flag] for flag in ('loop_lora', 's0', 'block_attnres', 'gated_residual', 'esc'))


def test_kai_real_cpt_resume_and_eval(tmp_path):
    from training import evaluate
    from .resume_helpers import prepare_fixture

    prepare_fixture(tmp_path, layer_types=(['linear_attention'] * 3 + ['full_attention']) * 6)
    common = ['train', 'cpt', '--model', str(tmp_path / 'tiny'), '--data', str(tmp_path / 'cpt'),
              '--device', 'cpu', '--max-length', '16', '--optimizer', 'mix', '--gradient-accumulation', '1',
              '--eval-every', '0', '--validation-windows', '1', '--no-data-cache', '--no-hf-upload', '--no-wandb']

    def run(name, steps, *flags):
        folder = tmp_path / name
        cli.main([*common, '--output', str(folder), '--max-steps', str(steps), *flags])
        return torch.load(folder / 'checkpoint.pt', map_location='cpu', weights_only=True)

    first = run('first', 1, '--kai', '--lastkv-chunk-size', '4')
    check_settings(first['signature']['architecture'], 4)
    assert first['signature']['ple'] and first['signature']['mtp']
    assert first['signature']['optimizer_mix']['version'] == 2
    groups = {g['kai_role']: g['kai_peak_lr'] for g in first['optimizer']['param_groups']}
    assert groups['gates_norm_bias'] == 5e-6
    assert groups['lastkv_gates'] == 3e-4
    assert groups['architecture_gates'] == groups['s0_state'] == groups['loop_adapters'] == groups['ple_readers'] == 1e-4
    gates = [v for k, v in first['full'].items() if k.endswith('.kai_lastkv_gate')]
    assert len(gates) == 5 and all(gate.abs().max() > 5e-6 for gate in gates)
    path = tmp_path / 'first' / 'checkpoint.pt'
    hub_resume._defaults(path, 'cpt', ['--lastkv-chunk-size=4', '--kai'])
    with pytest.raises(ValueError, match='lastkv-chunk-size 4'):
        hub_resume._defaults(path, 'cpt', ['--kai'])
    resumed = run('resumed', 2, '--resume', str(path), '--lastkv-chunk-size=4', '--kai')
    direct = run('direct', 2, '--loop', '--loop-lora', '--s0', '--esc', '--block-attnres', '--gated-residual',
                 '--mtp', '--ple', '--lastkv-chunk-size', '4')
    torch.testing.assert_close(resumed['full'], direct['full'], atol=0, rtol=0)
    # A portable full checkpoint needs pinned configuration/tokenizer files,
    # not the original base safetensors (including the MTP branch).
    for original in (tmp_path / 'tiny').glob('*.safetensors'):
        original.unlink()
    model = evaluate.load_evaluation_model(resumed, torch.device('cpu'), attention_backend='sdpa')
    assert model.model.kai_lastkv_chunk_size == 4
    assert model.lm_head.weight is model.model.embed_tokens.weight
    for name, weight in model.named_parameters():
        torch.testing.assert_close(weight, resumed['full'][name], atol=0, rtol=0)
    ids = torch.arange(1, 11).unsqueeze(0)
    with torch.no_grad():
        cached = model.generate(ids, max_new_tokens=2, do_sample=False, use_cache=True, pad_token_id=0)
        uncached = model.generate(ids, max_new_tokens=2, do_sample=False, use_cache=False, pad_token_id=0)
    assert torch.equal(cached, uncached)


def test_kai_v1_mix_checkpoint_preserves_optimizer_layout_on_resume(tmp_path):
    from training import data_cache_compat as compat
    from .resume_helpers import prepare_fixture
    from .test_mixed_optimizer import legacy_config

    prepare_fixture(tmp_path, layer_types=(['linear_attention'] * 3 + ['full_attention']) * 6)
    settings = tmp_path / 'legacy_mix.json'
    settings.write_text(json.dumps(legacy_config()))
    flags = ['train', 'cpt', '--model', str(tmp_path / 'tiny'), '--data', str(tmp_path / 'cpt'),
             '--device', 'cpu', '--max-length', '16', '--gradient-accumulation', '1',
             '--kai', '--lastkv-chunk-size', '4', '--eval-every', '0', '--validation-windows', '1',
             '--no-data-cache', '--no-hf-upload', '--no-wandb']

    def run(name, steps, *extra):
        folder = tmp_path / name
        cli.main([*flags, '--output', str(folder), '--max-steps', str(steps), *extra])
        return torch.load(folder / 'checkpoint.pt', weights_only=True, map_location='cpu')

    first = run('legacy_first', 1, '--optimizer', 'mix', '--optimizer-config', str(settings))
    # Confirm this checkpoint has the exact v1 group order and update rules, and
    # simulate the reviewed source fingerprints of a pre-v2 checkpoint.
    assert first['signature']['optimizer_mix'] == legacy_config()
    peaks = {g['kai_role']: g['kai_peak_lr'] for g in first['optimizer']['param_groups']}
    assert peaks['gates_norm_bias'] == 5e-6 and 'lastkv_gates' not in peaks
    assert peaks['ple_readers'] == 2e-5
    for name, (before, after) in compat.MIX_ADAPTATION_RATES.items():
        assert first['signature']['source_sha256'][name] == after
        first['signature']['source_sha256'][name] = before
    checkpoint = tmp_path / 'legacy_v1.pt'
    torch.save(first, checkpoint)
    resumed = run('legacy_resume', 2, '--resume', str(checkpoint))
    direct = run('legacy_direct', 2, '--optimizer', 'mix', '--optimizer-config', str(settings))
    torch.testing.assert_close(resumed['full'], direct['full'], atol=0, rtol=0)
    torch.testing.assert_close(resumed['optimizer']['state'], direct['optimizer']['state'], atol=0, rtol=0)
    assert resumed['optimizer']['param_groups'] == direct['optimizer']['param_groups']
    assert resumed['signature']['optimizer_mix'] == direct['signature']['optimizer_mix'] == legacy_config()


@pytest.mark.parametrize('options, size', [
    (['--kai'], 256), (['--lastkv-chunk-size=64', '--kai'], 64), (['--kai', '--lastkv-chunk-size', '128'], 128),
])
def test_kai_plan_command_and_verify_have_same_settings(monkeypatch, options, size):
    from .test_plan_training import card
    from training.verification import recipe
    from training.planning import hardware

    monkeypatch.setattr(plan_training, 'detect', lambda *_: ([card(0, 48)], 1, False, []))
    model = ['--model', 'Qwen/Qwen3.5-0.8B', '--optimizer', 'mix', '--max-length', '1024']
    report = plan_training.main(['cpt', '--no-benchmark', '--json', *model, *options])
    flags = shlex.split(report['recommended_usage'])
    assert '--kai' in flags and '--loop' not in flags
    assert report['lastkv']['chunk_size'] == size
    assert report['ple'] and report['mtp'] and not report.get('mp_pipeline')
    assert '--lastkv-chunk-size' in model_preset.resume_flags(flags)

    def check(args, _torch):
        config = dict(num_hidden_layers=24, model_type='qwen3_5_text')
        actual = recipe.model_options(args, config)
        assert actual['architecture_config'] == hardware.architecture_for(args, 24)
        check_settings(actual['architecture_config'], size)
        assert actual['ple_groups'] and actual['mtp_depth'] == 2
        return dict(ok=True)

    monkeypatch.setattr(verify, 'run', check)
    verify.main(['cpt', *model, *options])
