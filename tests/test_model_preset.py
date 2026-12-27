"""KAI is one architecture at every entry point, including checkpoint resume."""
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
    assert full.max_length == 1024 and full.lastkv_chunk_size == 256 and full.mtp and full.ple
    assert all(not opt.kai and not opt.sweep for opt in (plain, partial, gdn, sft))
    assert partial.ple and not partial.mtp
    assert override.sweep and override.optimizer == 'lion'
    for bad in (['--kai', '--dense'], ['--dense', '--checks', 'ce'], ['--checks', 'ce', 'ce']):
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
    gates = [v for k, v in first['full'].items() if k.endswith('.kai_lastkv_gate')]
    assert len(gates) == 5 and all(gate.abs().sum() > 0 for gate in gates)
    path = tmp_path / 'first' / 'checkpoint.pt'
    hub_resume._defaults(path, 'cpt', ['--lastkv-chunk-size=4', '--kai'])
    with pytest.raises(ValueError, match='lastkv-chunk-size 4'):
        hub_resume._defaults(path, 'cpt', ['--kai'])
    resumed = run('resumed', 2, '--resume', str(path), '--lastkv-chunk-size=4', '--kai')
    direct = run('direct', 2, '--loop', '--loop-lora', '--s0', '--esc', '--block-attnres', '--gated-residual',
                 '--mtp', '--ple', '--lastkv-chunk-size', '4')
    torch.testing.assert_close(resumed['full'], direct['full'], atol=0, rtol=0)
    model = evaluate.load_evaluation_model(resumed, torch.device('cpu'))
    assert model.model.kai_lastkv_chunk_size == 4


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
