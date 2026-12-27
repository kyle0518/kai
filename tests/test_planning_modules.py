"""Direct CPU contracts for the extracted Plan modules and their facade."""
from types import SimpleNamespace

from training import plan_training as plan
from training.plan_memory import Peak
from training.planning import candidates, options, preflight
from training.planning.layouts import Layout
from training.planning.search import SearchSpace


def test_plan_options_keep_architecture_switches_opt_in():
    _, args = options.parse(['cpt', '--ple', '--no-benchmark'])
    assert args.ple and not args.kai
    assert not args.mtp and not args.esc and not args.lastkv_chunk_size
    assert args.goal == 'fit' and args.batch_size == 1 and not args._fixed_batch

    _, args = options.parse(['cpt', '--lastkv-chunk-size', '64', '--kai', '--no-benchmark'])
    assert args.kai and args.architecture == 'loop'
    assert all(getattr(args, name) for name in ('loop_lora', 's0', 'block_attnres', 'esc',
                                               'gated_residual', 'ple', 'mtp'))
    assert args.lastkv_chunk_size == 64


def test_preflight_reports_missing_cuda_before_model_preparation():
    _, args = options.parse(['cpt', '--no-benchmark'])
    result = preflight.inventory(args, SimpleNamespace(), [], [])
    allowed = preflight.eligible_optimizers(args, SimpleNamespace(), [], False, result)
    assert allowed is None
    assert result['recommendation'] is None
    assert 'Could not read free memory' in result['reason']
    assert result['requested_optimizer'] == args.optimizer == 'auto'


def test_facade_and_candidate_module_share_layout_order_and_estimator(monkeypatch):
    from .test_plan_training import PlanTests, card

    cards = [card(0, 64), card(1, 64)]
    calls = []

    def forecast(shape, states, **kwargs):
        calls.append((kwargs['mode'], len(states), kwargs['max_length']))
        return (Peak(plan.GIB, plan.GIB, plan.GIB),) * len(states)

    monkeypatch.setattr(plan, 'estimate', forecast)
    facade = list(plan.layouts(cards, PlanTests.budget, goal='throughput', optimizer='adafactor',
                               batch_size=1, max_length=128, nccl=True))
    direct = list(candidates.layouts(cards, PlanTests.budget, goal='throughput', optimizer='adafactor',
                                     batch_size=1, max_length=128, nccl=True, forecast_memory=forecast))
    assert facade == direct
    assert calls and all(mode in {'single', 'ddp', 'split', 'fsdp2'} for mode, _, _ in calls)


def test_search_space_forwards_token_shape_and_caches_it_per_request():
    from .test_plan_training import card

    _, args = options.parse(['cpt', '--no-benchmark', '--optimizer', 'adafactor', '--max-length', '128',
                             '--packing', 'bfd', '--token-budget', '64', '--gradient-accumulation', '2'])
    args._global_units = None
    cards = [card(0, 64)]
    layout_calls = []
    shape_calls = []

    def layouts(_cards, _budget, **kwargs):
        layout_calls.append(kwargs)
        yield Layout('single', tuple(cards), (Peak(plan.GIB, plan.GIB, plan.GIB),),
                     'bf16', True, linear_ce=kwargs.get('linear_ce'))

    def memory_shape(length, budget, *, packing, args=None, revision=None):
        shape_calls.append((length, budget, packing))
        return 1, max(length, budget)

    metadata = {'context_limit': 2048, 'by_optimizer': {'adafactor': {'linear_ce': None}}}
    search = SearchSpace(args, cards, False, 'rev', metadata, ('adafactor',),
                         layouts=layouts, memory_shape=memory_shape)
    found = list(search.candidates_at(128, batch=1))
    assert len(found) == 1 and found[0].optimizer == 'adafactor'
    assert layout_calls[0]['token_batching'] is True
    assert layout_calls[0]['max_length'] == 128
    assert layout_calls[0]['activation_checkpointing'] == args.activation_checkpointing
    assert shape_calls == [(128, 64, True)]
    assert search._token_shape(args, 128, 'single', ()) == (1, 128)
    assert shape_calls == [(128, 64, True)]


def test_search_space_select_filters_contexts_that_cannot_form_two_lastkv_chunks():
    import pytest

    _, args = options.parse(['cpt', '--no-benchmark', '--optimizer', 'adafactor', '--lastkv-chunk-size', '256'])
    args._global_units = None
    metadata = {'context_limit': 2048, 'by_optimizer': {'adafactor': {'linear_ce': None}}}
    search = SearchSpace(args, [], False, 'rev', metadata, ('adafactor',),
                         layouts=lambda *a, **kw: (), memory_shape=lambda *a, **kw: (1, 128))
    seen = []

    def candidates_at(length, batch=None):
        seen.append(length)
        return ()

    search.candidates_at = candidates_at
    decision = search.select()
    assert seen == [2048, 1024, 512]
    assert decision.max_length == 2048 and decision.choice is None

    search.metadata['context_limit'] = 256
    with pytest.raises(ValueError, match='LastKV needs a longer context'):
        search.select()
