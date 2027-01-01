"""Production model defaults, full smoke, safe padding and exact source compatibility."""

from .fixtures.profile_bridge import live_expected
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import json

import pytest
import torch

from training import cli, data_cache_compat, qwen, train


def test_08b_default_and_old_2b_pins_remain_explicit():
    assert qwen.MODEL_ID == 'Qwen/Qwen3.5-0.8B'
    assert qwen.MODEL_REVISION == '2fc06364715b967f1860aea9cf38778875588b17'
    assert qwen.REVISIONS['Qwen/Qwen3.5-2B'] == '15852e8c16360a2fea060d615a32b45270f8a8fc'
    assert qwen.REVISIONS['Qwen/Qwen3.5-2B-Base'] == 'b1485b2fa6dfa1287294f269f5fb618e03d52d7c'


def test_right_padding_guard_is_used_even_without_mtp():
    from training import activations

    class Intercept:
        _kai_amp = None
        _kai_mtp_weight = None
        def __init__(self, safe):
            self.model = SimpleNamespace(kai_lastkv_chunk_size=256, _kai_right_padding_causal=safe)
        def __call__(self, **inputs):
            mask = inputs['attention_mask']
            if self.model._kai_right_padding_causal:
                assert mask is None
            else:
                torch.testing.assert_close(mask, prepared.inputs['attention_mask'])
            return SimpleNamespace(logits=torch.zeros((*prepared.labels.shape, 5)))

    device = torch.device('cpu')
    prepared = activations.collate([train.Example([1], [2] * 301), train.Example([1], [3] * 512)], 0, device)
    assert prepared.inputs['attention_mask'].sum() == 813
    train.loss_sum(Intercept(False), prepared, 0, device)
    train.loss_sum(Intercept(True), prepared, 0, device)


def test_runtime_source_bridge_exact_and_refuses_changed_mask_arithmetic():
    pairs = data_cache_compat.MODEL_RUNTIME_FIXES
    latest = {name: pair[1] for name, pair in pairs.items()}
    old = {name: pair[0] for name, pair in pairs.items()}
    from hashlib import sha256
    root = Path(__file__).resolve().parents[1]
    # Keep this migration's historical endpoint for the compatibility checks;
    # the later CPT continuation release advances only the trainer source pin.
    continuation = data_cache_compat.CPT_CONTINUATION_SOURCES['train.py']
    assert latest['train.py'] == continuation[0]
    telemetry = data_cache_compat.LR_TELEMETRY
    assert telemetry['train.py'][0] == continuation[1]
    assert telemetry['rl.py'][0] == latest['rl.py']
    tracking = data_cache_compat.CPT_WANDB_CONTINUOUS
    assert tracking['train.py'][0] == telemetry['train.py'][1]
    timer = data_cache_compat.CHECKPOINT_TIMER
    assert timer['train.py'][0] == tracking['train.py'][1]
    assert timer['rl.py'][0] == telemetry['rl.py'][1]
    expected = {**latest, **{name: pair[1] for name, pair in telemetry.items()},
                **{name: pair[1] for name, pair in tracking.items()},
                **{name: pair[1] for name, pair in timer.items()}}
    assert {name: live_expected(name, value) for name, value in expected.items()} == {name: sha256((root / ('kai_model' if name == 'lastkv.py' else 'training') / name).read_bytes()).hexdigest()
                        for name in expected}
    current = dict(stage='cpt', model=qwen.MODEL_ID, revision=qwen.MODEL_REVISION,
                   architecture={'lastkv_chunk_size': 256}, mtp={'depth': 2},
                   attention_backend='sdpa', source_sha256=latest)
    previous = dict(current, source_sha256=old)
    assert data_cache_compat.pre_cpt_tokens_match(previous, current)
    for name in latest:
        assert not data_cache_compat.pre_cpt_tokens_match(previous, dict(current, source_sha256={**latest, name: 'unknown'}))
    for name in ('train.py', 'qwen.py', 'lastkv.py'):
        assert not data_cache_compat.pre_cpt_tokens_match(
            previous, dict(current, source_sha256={k: v for k, v in latest.items() if k != name}))
    rl_new = {k: v for k,v in latest.items() if k != 'lastkv.py'}
    rl_old = {k: v for k,v in old.items() if k != 'lastkv.py'}
    rl_current = dict(stage='rl', architecture={'architecture':'dense'}, source_sha256=rl_new)
    assert data_cache_compat.pre_cpt_tokens_match(dict(rl_current, source_sha256=rl_old), rl_current)
    rl_telemetry_current = dict(rl_current, source_sha256={
        **rl_new, 'train.py': telemetry['train.py'][1], 'rl.py': telemetry['rl.py'][1]})
    rl_pre_telemetry = dict(rl_current, source_sha256={**rl_new, 'train.py': continuation[1]})
    assert data_cache_compat.pre_cpt_tokens_match(rl_pre_telemetry, rl_telemetry_current)
    assert data_cache_compat.pre_cpt_tokens_match(dict(rl_current, source_sha256=rl_old), rl_telemetry_current)
    for name in telemetry:
        drift = dict(rl_telemetry_current, source_sha256={**rl_telemetry_current['source_sha256'], name: 'unknown'})
        assert not data_cache_compat.pre_cpt_tokens_match(rl_pre_telemetry, drift)
        missing = dict(rl_telemetry_current, source_sha256={k: v for k, v in rl_telemetry_current['source_sha256'].items() if k != name})
        assert not data_cache_compat.pre_cpt_tokens_match(rl_pre_telemetry, missing)
    standalone = {k: v for k, v in current.items() if k != 'mtp'}
    assert data_cache_compat.pre_cpt_tokens_match(dict(standalone, source_sha256=old), standalone)
    for modified in (dict(standalone, float8={'recipe': 'tensorwise'}),
                     dict(standalone, attention_backend='eager'), dict(standalone, model='a/local/model')):
        assert not data_cache_compat.pre_cpt_tokens_match(dict(modified, source_sha256=old), modified)


@pytest.mark.parametrize('size, parameters', [('0.8B', 813585767), ('4B', 4378340931)])
def test_actual_pinned_kai_model_sizing_and_memory(size, parameters):
    from kai_model import architecture, mtp, ple_config
    from training import model_preset, optimizer_mix, chat
    from training.planning.hardware import architecture_for

    config = qwen.config_for_model('Qwen/Qwen3.5-' + size)
    args = model_preset.enable(SimpleNamespace())
    settings = architecture_for(args, config.num_hidden_layers)
    groups = ple_config.default_for_model(config.num_hidden_layers, config.model_type,
                                          len(settings['layers']), settings['layers'])
    _, cls = qwen.text_classes(config.model_type)
    with torch.device('meta'):
        model = cls(config)
        model.tie_weights()
        mtp.attach(model, mtp.Predictor(config), .3, 2)
        architecture.compose_model(model, settings, ple_index=dict(version=ple_config.VERSION,
                                   groups=list(groups), excluded=[], bigram=[], trigram=[]))
    assert all(p.is_meta for p in model.parameters())
    assert sum(p.numel() for p in model.parameters()) == parameters
    assert model.model.embed_tokens.weight is model.lm_head.weight
    roles = optimizer_mix.parameter_roles(model)
    assert set(roles.values()) == set(optimizer_mix.ROLES)
    model.config._attn_implementation = 'eager'
    eager = chat.generation_memory_bytes(model, 128*1024, 128*1024+256)
    model.config._attn_implementation = 'sdpa'
    sdpa = chat.generation_memory_bytes(model, 128*1024, 128*1024+256)
    assert eager > sdpa
    if size == '4B':
        assert parameters * 4 > 16 * 2**30  # old fixed FP32 chat cannot fit this device
        assert parameters * 2 < 16 * 2**30


def test_inference_dtype_selection_for_t4_and_ampere():
    from training.evaluate import inference_dtype
    assert inference_dtype(torch.device('cpu'), 'auto') == torch.float32
    with patch('torch.cuda.get_device_capability', return_value=(7, 5)):
        assert inference_dtype(torch.device('cuda'), 'auto') == torch.float16
        with pytest.raises(ValueError, match='BF16'):
            inference_dtype(torch.device('cuda'), 'bf16')
    with patch('torch.cuda.get_device_capability', return_value=(8, 0)):
        assert inference_dtype(torch.device('cuda'), 'auto') == torch.bfloat16


def test_full_kai_smoke_executes_lastkv_and_can_load_checkpoint(tmp_path):
    from kai_model import ple_config
    from tests.resume_helpers import prepare_fixture
    from training import evaluate

    prepare_fixture(tmp_path, layer_types=(['linear_attention'] * 3 + ['full_attention']) * 6)
    run = tmp_path / 'smoke'
    with patch.dict(ple_config.ROWS_BY_VERSION, {ple_config.VERSION: 256}):
        cli.main(['smoke', '--model', str(tmp_path/'tiny'), '--device', 'cpu', '--kai',
                  '--optimizer', 'mix', '--lastkv-chunk-size', '4', '--data', str(tmp_path/'sft'),
                  '--output', str(run)])
        state = evaluate.load_checkpoint(run/'checkpoint.pt')
        assert state['signature']['architecture']['lastkv_chunk_size'] == 4
        assert state['signature']['mtp'] and state['signature']['ple']
        for name in ('loop_lora', 'block_attnres', 's0', 'esc', 'gated_residual'):
            assert state['signature']['architecture'][name]
        gates = [p for n, p in state['full'].items() if n.endswith('.kai_lastkv_gate')]
        assert len(gates) == 5 and any(g.abs().max() > 0 for g in gates)
        model = evaluate.load_evaluation_model(state, torch.device('cpu'), attention_backend='sdpa')
        assert model.model.kai_lastkv_chunk_size == 4
        with torch.no_grad():
            output = model.generate(torch.tensor([[3, 5, 8, 9, 10]]), use_cache=True, max_new_tokens=2,
                                    do_sample=False, pad_token_id=0)
        assert output.size(1) > 5


def test_default_chunk_smoke_seed_actually_exceeds_chunk(tmp_path):
    from tests.fixtures.qwen import tiny_model
    from training.engine.examples import encode
    from training import prepare_sft

    tiny_model(tmp_path/'tiny')
    tok = qwen.load_tokenizer(str(tmp_path/'tiny'))
    seed = cli._lastkv_smoke_seed(SimpleNamespace(lastkv_chunk_size=256, max_length=2048), tmp_path, tok)
    rows = json.loads(seed.read_text())
    assert all(258 <= encode(tok, row['messages']).length <= 2048 for row in rows)
    # Also exercise dataset audit, not just unprepared raw JSON.
    prepare_sft.main(['--input', str(seed), '--reviewed', '--output', str(tmp_path/'split')])
    assert (tmp_path/'split/train.jsonl').is_file() and (tmp_path/'split/validation.jsonl').is_file()
