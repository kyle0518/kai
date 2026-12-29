"""Fixed workload, attribution direction, independent controls and real recipe wiring."""
from contextlib import nullcontext
import json
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import torch

from training import plan_benchmark, qwen, verify
from training.benchmarking import checks, weights as verify_weights
from training.planning import hardware
from training.planning.display import architecture_label


@pytest.fixture
def simulate(monkeypatch, tmp_path):
    clock = [0.]
    monkeypatch.setattr(verify, 'perf_counter', lambda: clock[0])
    monkeypatch.setattr(verify_weights, 'snapshot', lambda: nullcontext(None))
    monkeypatch.setattr(hardware, 'model_revision', lambda *args: 'rev')
    config = dict(num_hidden_layers=24, max_position_embeddings=4096, model_type='qwen3_5_text')
    monkeypatch.setattr(qwen, 'config_for_model', lambda *_: NS(to_dict=lambda: config))

    attempts = [0]

    def run(*options, rates=(), changes=None, elapsed=10, device='cpu', expect_failure=False):
        calls = []
        def worker(layout, visible, *, payload, **kwargs):
            i = len(calls)
            calls.append(payload)
            clock[0] += elapsed
            spec = payload['workload']
            rate = rates[i] if i < len(rates) else 100.
            row = dict(status='passed', gradients=[.25, .125], first_loss=4., first_grad_norm=3.,
                       tokens_per_second=rate, effective_tokens_per_second=rate,
                       step_seconds=[100 / rate] * payload['samples'], warmup_seconds=1.,
                       measured_peak_bytes=[] if device == 'cpu' else [100] * len(layout.cards),
                       supervised_tokens=spec['supervised_tokens'], effective_tokens=spec['effective_tokens'],
                       gdn_dispatch=['torch'])
            if payload['compile_mode'] != 'off':
                row.update(compile=dict(mode=payload['compile_mode'], graphs=2), warmup_seconds=5.)
            return {**row, **(changes or {}).get(i, {})}

        monkeypatch.setattr(plan_benchmark, 'worker_command', worker)
        command = ['cpt', '--model', 'local', '--device', device, '--mixed-precision', 'off',
                   '--focus', 'combo', '--optimizer', 'mix', '--max-length', '32', *options]
        if expect_failure:
            attempts[0] += 1
            if '--json' in command:
                path = Path(command[command.index('--json') + 1])
            else:
                path = tmp_path / f'failure-{attempts[0]}.json'
                command.extend(('--json', str(path)))
            with pytest.raises(SystemExit):
                verify.main(command)
            return json.loads(path.read_text()) if path.exists() else None, calls
        return verify.main(command), calls
    return run


def test_combo_direction_keeping_same_model_and_examples(simulate, capsys):
    result, calls = simulate('--loop', '--loop-lora', '--s0', '--esc', '--block-attnres', '--ple',
                             '--examples', '4', '--batch-size', '1', '--streamed', '--chunk-size', '17',
                             '--compile', 'mlp', '--activation-checkpointing', 'mixer',
                             rates=(125, 100, 125, 125, 105, 100, 125))
    assert result['matched'] == 4
    assert [r['name'] for r in result['runs']] == [
        'combined', 'without-compile', 'without-checkpoint', 'without-ce', 'all-off',
        'repeat-without-compile', 'repeat-combined']
    combo, eager, checkpoint, standard, plain, again, last = calls
    assert combo == last and eager == again
    assert combo['architecture_config']['architecture'] == 'dualloop'
    assert combo['architecture_config']['loop_lora_rank'] == 8
    assert combo['ple_groups'] == (1, 3, 5)
    assert combo['linear_ce'] == dict(backend='streamed', chunk_size=17)
    for other, key in [(eager, 'compile_mode'), (checkpoint, 'activation_checkpointing'), (standard, 'linear_ce')]:
        assert {k for k in combo if combo[k] != other[k]} == {key}
    assert plain['activation_checkpointing'] == 'full' and plain['compile_mode'] == 'off'
    assert plain['linear_ce'] == {'backend': 'standard'}
    for p in calls:
        assert p['optimizer_mix'] == combo['optimizer_mix']
        assert p['workload'] == combo['workload'] and p['workload']['effective_tokens'] == 4 * 31
        assert p['architecture_config'] == combo['architecture_config']
        assert p['ple_groups'] == combo['ple_groups'] and p['microbatches'] == 4
    effect = result['effects'][0]
    assert effect['speed_delta'] == pytest.approx(.25)
    assert effect['verdict'] == 'CONFIRMED' and effect['break_even_updates'] == 21
    assert effect['peak_saving'] is None
    assert result['effects'][-1]['speed_delta'] == pytest.approx(125 / 105 - 1)
    assert all('gradients' not in row for row in result['runs'])
    assert 'Loop + Loop LoRA + S0 + Block AttnRes + ESC + PLE' in capsys.readouterr().out


def test_combo_common_examples_physical_budget_and_per_component_filter(simulate):
    result, calls = simulate('--packing', 'bfd', '--token-budget', '40', '--ablate', 'packing', 'ce')
    assert [e['feature'] for e in result['effects']] == ['packing', 'ce']
    assert len(calls) == 3 and calls[0]['workload']['packing'] == 'bfd'
    from training.verification.workload import batch_shapes
    packed, padded = calls[0]['workload'], calls[1]['workload']
    assert padded['packing'] == 'off' and padded['grouping'] == 'physical-bfd-v1'
    assert sorted(row for rank in packed['ranks'] for batch in rank for row in batch) == sorted(row for rank in padded['ranks'] for batch in rank for row in batch)
    assert packed['token_budget'] == padded['token_budget'] == 40
    assert all(b * n <= 40 for rank in batch_shapes(padded) for b, n in rank)
    assert calls[2]['workload'] == calls[0]['workload']
    assert calls[1]['activation_checkpointing'] == calls[0]['activation_checkpointing']


def test_kai_even_all_off_keeps_the_architecture(simulate):
    result, calls = simulate('--kai', '--lastkv-chunk-size', '8')
    assert result['max_sample_chunks'] == 4 and result['runs'][-1]['name'] == 'all-off'
    assert len(calls) == 4
    for p in calls:
        assert p['architecture_config'] == result['architecture']
        assert p['lastkv_chunk_size'] == p['architecture_config']['lastkv_chunk_size'] == 8
        assert p['ple_groups'] and p['mtp_depth'] == 2 and p['verify_lastkv_blend']
        assert p['optimizer_mix'] == result['optimizer_mix']


def test_lastkv_control_only_changes_lastkv_on_kai(simulate, capsys):
    result, calls = simulate('--focus', 'lastkv', '--kai', '--lastkv-chunk-size=8',
                             changes={1: dict(gate_grad_norm=.1, gated_layers=5,
                                              history_grad_norms=dict(key=.1, value=.2))})
    control, treatment = calls
    assert result['lastkv_control'] == 'without-lastkv'
    assert 'LastKV vs without-lastkv' in capsys.readouterr().out
    assert 'lastkv_chunk_size' not in control
    assert dict(control['architecture_config'], lastkv_chunk_size=8) == treatment['architecture_config']
    assert control['architecture_config']['architecture'] == 'dualloop'
    assert control['ple_groups'] and control['mtp_depth'] == 2
    assert {k for k in treatment if treatment[k] != control.get(k)} == {
        'architecture_config', 'lastkv_chunk_size', 'verify_lastkv_gates'}


@pytest.mark.parametrize('rate,verdict', [(100., 'HARMFUL'), (125., 'INCONCLUSIVE')])
def test_detect_reverse_regression_and_noise(simulate, rate, verdict):
    result, calls = simulate('--ablate', 'ce', rates=(100., 125., 125., rate))
    assert result['effects'][0]['verdict'] == verdict
    assert calls[0] == calls[3] and calls[1] == calls[2]


def test_oom_and_deadline_do_not_invent_comparisons(simulate):
    result, calls = simulate('--budget-seconds', '32', changes={1: dict(status='oom', error='VRAM')})
    assert [e['verdict'] for e in result['effects']] == ['OOM', 'SIMILAR', 'SKIPPED']
    assert len(calls) == 3 and result['matched'] == 1
    assert 'speed_delta' not in result['effects'][0]
    _, calls = simulate(changes={0: dict(status='oom', error='VRAM')}, expect_failure=True)
    assert len(calls) == 1


@pytest.mark.parametrize('bad', [dict(first_loss=4.1), dict(supervised_tokens=12), dict(gradients=[]),
                                 dict(gdn_dispatch=['fla']), dict(first_grad_norm=0),
                                 dict(gradients=[.4, .1]), dict(step_seconds=[1.])])
def test_invalid_evidence_fails_even_with_another_valid_pair(simulate, bad, tmp_path):
    out = tmp_path / 'run.json'
    _, calls = simulate('--json', str(out), changes={1: bad}, expect_failure=True)
    result = json.loads(out.read_text())
    assert len(calls) == 4 and not result['ok'] and result['failed']
    assert result['effects'][0]['verdict'] == 'MISMATCH'
    assert result['matched'] == 2


def test_fixed_shards_and_independent_fsdp_knobs(simulate):
    result, calls = simulate('--parallelism', 'fsdp2', '--nproc', '2', '--fsdp-policy', 'keep-accumulate',
                             '--fsdp-prefetch-depth', '2', '--ablate', 'fsdp-keep', 'fsdp-accumulate', 'fsdp-prefetch')
    assert [(p['fsdp_policy'], p['fsdp_prefetch_depth']) for p in calls] == [
        ('keep-accumulate', 2), ('accumulate', 2), ('keep', 2), ('keep-accumulate', 0)]
    assert all(p['mode'] == 'fsdp2' and p['workload'] == calls[0]['workload'] for p in calls)
    assert result['matched'] == 3 and len(calls[0]['workload']['ranks']) == 2


def test_mp_pipeline_and_vram_gain_against_same_partition(simulate, monkeypatch):
    from .test_mp_execution import costs
    budget = dict(mp_costs=costs(), config=dict(num_hidden_layers=24, max_position_embeddings=128))
    monkeypatch.setattr(hardware, 'model_budget', lambda *_: ('rev', budget))
    monkeypatch.setattr(torch.cuda, 'device_count', lambda: 2)
    monkeypatch.setattr(torch.cuda, 'mem_get_info', lambda i: (18, 20))
    monkeypatch.setattr(torch.cuda, 'get_device_name', lambda i: 'mock')
    result, calls = simulate('--parallelism', 'mp-pipeline', '--mp-size', '2', '--mp-cuts', '1',
                             '--loss-backend', 'standard', '--examples', '4', device='cuda',
                             changes={2: dict(measured_peak_bytes=[200, 90])})
    assert [p['mp_pipeline'] for p in calls] == [True, True, False, False]
    assert all(p['mode'] == 'split' and p['mp_cuts'] == (1,) and p['workload'] == calls[0]['workload'] for p in calls)
    assert result['effects'][1]['peak_saving'] == .5
    assert result['effects'][1]['feature'] == 'pipeline'


def test_combined_mtp_depth_and_rank_are_locked(simulate):
    _, calls = simulate('--loop', '--loop-lora', '--loop-lora-rank', '4', '--mtp', '--mtp-depth', '2',
                        '--ablate', 'checkpoint')
    assert all(p['mtp_depth'] == p['mtp_min_depth'] == 2 and p['architecture_config']['loop_lora_rank'] == 4
               for p in calls)


@pytest.mark.parametrize('bad', [
    ['--focus', 'ce', '--activation-checkpointing', 'alternate'], ['--focus', 'compile', '--compile', 'off'],
    ['--fused', '--streamed'], ['--loop-lora'], ['--ablate', 'compile'], ['--ablate', 'ce', 'ce'],
    ['--parallelism', 'mp-pipeline'], ['--h2d-prefetch', 'on'], ['--fsdp-policy', 'keep'],
    ['--packing', 'bfd', '--batch-size', '1'], ['--parallelism', 'ddp', '--ddp-batched-grad-copy', '--examples', '2'],
    ['--logit-chunk-size', '31', '--chunk-size', '32'], ['--batch-size', '0'],
    ['--loss-backend', 'standard', '--activation-checkpointing', 'full']])
def test_invalid_recipe_never_launches_a_worker(simulate, bad):
    _, calls = simulate(*bad, expect_failure=True)
    assert not calls


def test_plan_architecture_banner():
    assert 'no KAI architecture extensions' in architecture_label({'architecture': 'dense'})
    assert architecture_label(dict(architecture='loop', loop_lora={'rank': 8}, s0=True)) == 'Loop + Loop LoRA + S0'


def test_combined_worker_must_execute_the_selected_features():
    policy = dict(backend='chunked', chunk_size=32)
    payload = dict(linear_ce=policy, activation_checkpointing='mixer', h2d_prefetch='off', compile_mode='off')
    model = NS(_kai_linear_ce=policy)
    checks.audit_worker(payload, model, dict(activation_checkpointing='mixer'))
    with pytest.raises(RuntimeError, match='activation'):
        checks.audit_worker(payload, model, dict(activation_checkpointing='full'))
    with pytest.raises(RuntimeError, match='pipeline'):
        checks.audit_worker(dict(payload, mp_pipeline=True), model, dict(activation_checkpointing='mixer'))
    with pytest.raises(RuntimeError, match='LastKV'):
        checks.audit_worker(dict(payload, architecture_config=dict(lastkv_chunk_size=8)), model, {})
    model.model = NS(kai_lastkv_chunk_size=8)
    checks.audit_worker(dict(payload, architecture_config=dict(lastkv_chunk_size=8)),
                              model, dict(activation_checkpointing='mixer'))
    for key, addition in [('PLE', dict(ple_groups=[1])), ('MTP', dict(mtp_depth=2)),
                          ('Loop', dict(architecture_config=dict(architecture='dualloop', layers=[0, 1])))]:
        with pytest.raises(RuntimeError, match=key):
            checks.audit_worker({**payload, **addition}, NS(_kai_linear_ce=policy), {})


def test_sweep_marks_budget_exhaustion_partial_and_rejects_missing_evidence(simulate):
    args = ['--focus', 'all', '--kai', '--lastkv-chunk-size', '8', '--checks', 'checkpoint', 'ce']
    report, calls = simulate(*args, '--budget-seconds', '25', expect_failure=True)
    assert len(calls) == 2 and calls[1]['activation_checkpointing'] == 'alternate'
    assert report['coverage']['matched'] == 1 and not report['coverage']['complete']
    assert report['coverage']['pending_groups'] == ['checkpoint', 'ce']
    assert not report['ok']
    _, calls = simulate(*args, changes={1: dict(gradients=[])}, expect_failure=True)
    assert calls
