"""Direct CPU contracts for the extracted Plan modules and their facade."""
from types import SimpleNamespace

from training import plan_training as plan
from training.plan_memory import Peak
from training.planning import candidates, options, preflight
from training.planning import report as report_module
from training.planning import search as search_module
from training.planning.layouts import Layout
from training.planning.search import SearchSpace


class FalseyCallable:
    def __init__(self, fn):
        self.fn = fn

    def __bool__(self):
        return False

    def __call__(self, *args, **kwargs):
        return self.fn(*args, **kwargs)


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


def test_report_module_production_hooks_build_a_recommendation(monkeypatch):
    from .test_plan_training import PlanTests, card

    _, args = options.parse(['cpt', '--no-benchmark', '--optimizer', 'adafactor', '--max-length', '128'])
    budget = dict(PlanTests.budget, parameters=100, config={}, linear_ce=dict(backend='standard'))
    monkeypatch.setattr(report_module, 'detect', lambda _: ([card(0, 64)], 1, False, []))
    monkeypatch.setattr(report_module, 'model_budget', lambda *_: ('rev', budget))
    result = report_module.report(args, SimpleNamespace(optim=SimpleNamespace(Muon=object())))
    assert result['recommendation'] == 'single'
    assert result['optimizer'] == 'adafactor' and result['max_length'] == 128
    assert result['recommended_usage'].startswith('./kai train cpt')


def test_report_keeps_legacy_hook_call_signatures(monkeypatch, tmp_path):
    from .test_plan_training import PlanTests, card

    output = tmp_path / 'existing'
    output.mkdir()
    planned_output = output / 'run-0001'
    _, args = options.parse(['cpt', '--no-benchmark', '--optimizer', 'adafactor', '--max-length', '128',
                             '--output', str(output)])
    budget = dict(PlanTests.budget, parameters=100, config={}, linear_ce=dict(backend='standard'))
    cards = [card(0, 64)]
    calls = []
    original_eligible_optimizers = plan.eligible_optimizers

    def eligible_optimizers(args, torch, cards, nccl, result):
        assert '_plan_output_checker' not in result
        assert not hasattr(args, '_plan_output_checker')
        calls.append('eligible_optimizers')
        return original_eligible_optimizers(args, torch, cards, nccl, result)

    def unused_output(requested, stage):
        calls.append('unused_output')
        assert (requested, stage) == (str(output), 'cpt')
        return str(planned_output)

    class LegacySearchSpace:
        def __init__(self, args, cards, nccl, revision, metadata, allowed, *, layouts, memory_shape):
            self.budgets = {allowed[0]: metadata}
            self.candidates_at = lambda *_: ()
            calls.append('SearchSpace')

        def select(self):
            return SimpleNamespace(choice=None, candidates=(), max_length=128)

    monkeypatch.setattr(plan, 'detect', lambda _: (cards, 1, False, []))
    monkeypatch.setattr(plan, 'model_budget', lambda *_: ('rev', budget))
    monkeypatch.setattr(plan, 'eligible_optimizers', eligible_optimizers)
    monkeypatch.setattr(plan, 'unused_output', unused_output)
    monkeypatch.setattr(plan, 'SearchSpace', LegacySearchSpace)
    result = plan.report(args, SimpleNamespace(optim=SimpleNamespace(Muon=object())))
    assert calls == ['eligible_optimizers', 'unused_output', 'SearchSpace']
    assert '_plan_output_checker' not in result
    assert result['recommendation'] is None
    assert any(str(planned_output) in note for note in result['notes'])


def test_facade_defers_and_forwards_layout_primitive_patches(monkeypatch):
    from .test_plan_training import PlanTests, card
    from .test_mp_execution import costs

    cards = [card(0, 64), card(1, 64)]
    calls = []

    def forecast(shape, states, **kwargs):
        calls.append(('estimate', kwargs['mode']))
        return (Peak(plan.GIB, plan.GIB, plan.GIB),) * len(states)

    def fsdp_state(*args, **kwargs):
        calls.append(('fsdp_state', args[1]))
        return original_fsdp_state(*args, **kwargs)

    original_fsdp_state = plan.fsdp_state
    pending = plan.layouts(cards, PlanTests.budget, goal='fit', optimizer='adafactor', batch_size=1,
                           max_length=128, nccl=True, parallelism='fsdp2', nproc=2, modes=('fsdp2',))
    monkeypatch.setattr(plan, 'estimate', forecast)
    monkeypatch.setattr(plan, 'fsdp_state', fsdp_state)
    assert [item.mode for item in pending] == ['fsdp2']
    assert ('fsdp_state', 2) in calls and ('estimate', 'fsdp2') in calls

    calls.clear()
    original_stage_estimator = plan.stage_estimator
    original_mp_groups = plan.mp_groups

    def stage_estimator(*args, **kwargs):
        calls.append(('stage_estimator', kwargs['mode']))
        return original_stage_estimator(*args, **kwargs)

    def mp_groups(*args, **kwargs):
        calls.append(('mp_groups', args[1]))
        yield from original_mp_groups(*args, **kwargs)

    monkeypatch.setattr(plan, 'stage_estimator', stage_estimator)
    monkeypatch.setattr(plan, 'mp_groups', mp_groups)
    budget = dict(PlanTests.budget, parameters=100, mp_costs=costs(4))
    found = list(plan.layouts(cards, budget, goal='fit', optimizer='adafactor', batch_size=1,
                              max_length=128, nccl=False, modes=('split',), measure=True))
    assert found and all(item.mode == 'split' for item in found)
    assert ('stage_estimator', 'split') in calls
    assert ('mp_groups', 2) in calls


def test_candidate_module_accepts_falsey_injected_dependencies():
    from .test_plan_training import PlanTests, card
    from .test_mp_execution import costs

    cards = [card(0, 64), card(1, 64)]
    calls = []

    def forecast(shape, states, **kwargs):
        calls.append('estimate')
        return (Peak(plan.GIB, plan.GIB, plan.GIB),) * len(states)

    def fsdp_state(*args, **kwargs):
        calls.append('fsdp_state')
        return candidates.fsdp_state(*args, **kwargs)

    def stage_estimator(*args, **kwargs):
        calls.append('stage_estimator')
        return candidates.stage_estimator(*args, **kwargs)

    def mp_groups(*args, **kwargs):
        calls.append('mp_groups')
        yield from candidates.mp_groups(*args, **kwargs)

    budget = dict(PlanTests.budget, parameters=100, mp_costs=costs(4))
    found = list(candidates.layouts(
        cards, budget, goal='fit', optimizer='adafactor', batch_size=1, max_length=128,
        nccl=True, modes=('fsdp2', 'split'), measure=True,
        forecast_memory=FalseyCallable(forecast), fsdp_state_fn=FalseyCallable(fsdp_state),
        stage_estimator_fn=FalseyCallable(stage_estimator), mp_groups_fn=FalseyCallable(mp_groups)))
    assert found and {item.mode for item in found} == {'fsdp2', 'split'}
    assert set(calls) == {'estimate', 'fsdp_state', 'stage_estimator', 'mp_groups'}


def test_facade_recommend_uses_patchable_choose_and_layouts(monkeypatch):
    from .test_plan_training import PlanTests, card

    calls = []
    layout = object()

    def layouts(*args, **kwargs):
        calls.append(('layouts', kwargs['goal']))
        yield layout

    def choose(candidates, goal):
        calls.append(('choose', goal))
        return tuple(candidates)

    monkeypatch.setattr(plan, 'layouts', layouts)
    monkeypatch.setattr(plan, 'choose', choose)
    result = plan.recommend([card(0, 64)], PlanTests.budget, goal='fit', optimizer='adafactor',
                            batch_size=1, max_length=128, nccl=False, parallelism='ddp')
    assert result == (layout,)
    assert calls == [('choose', 'throughput'), ('layouts', 'throughput')]


def test_facade_estimator_patch_applies_between_yields(monkeypatch):
    from .test_plan_training import PlanTests, card

    cards = [card(0, 64), card(1, 64)]
    pending = plan.layouts(cards, PlanTests.budget, goal='fit', optimizer='adafactor', batch_size=1,
                           max_length=128, nccl=False, modes=('single',))
    next(pending)
    calls = []

    def forecast(shape, states, **kwargs):
        calls.append(kwargs['mode'])
        return (Peak(plan.GIB, plan.GIB, plan.GIB),) * len(states)

    monkeypatch.setattr(plan, 'estimate', forecast)
    next(pending)
    assert calls == ['single']


def test_facade_report_forwards_patchable_dependencies(monkeypatch):
    captured = {}

    def build(args, torch, *, progress=None, hooks=None):
        captured.update(args=args, torch=torch, progress=progress, hooks=hooks)
        return {}

    monkeypatch.setattr(plan, 'build_report', build)
    args, torch, progress = object(), object(), object()
    assert plan.report(args, torch, progress=progress) == {}
    hooks = captured['hooks']
    assert (captured['args'], captured['torch'], captured['progress']) == (args, torch, progress)
    for name in ('copy_fn', 'detect', 'inventory', 'eligible_optimizers', 'model_budget', 'compatible_model',
                 'search_space', 'layouts', 'batching_memory_shape', 'batching_policy', 'batching_metrics',
                 'bucket_row_limit', 'compare_layouts', 'smaller_settings', 'command', 'unused_output',
                 'layout_options', 'layout_report', 'public_architecture'):
        facade_name = {'search_space': 'SearchSpace', 'copy_fn': 'copy'}.get(name, name)
        assert getattr(hooks, name) is getattr(plan, facade_name)


def test_candidate_module_resolves_estimator_patches_between_yields(monkeypatch):
    from .test_plan_training import PlanTests, card

    cards = [card(0, 64), card(1, 64)]
    pending = candidates.layouts(cards, PlanTests.budget, goal='fit', optimizer='adafactor', batch_size=1,
                                 max_length=128, nccl=False, modes=('single',))
    next(pending)
    calls = []

    def forecast(shape, states, **kwargs):
        calls.append(kwargs['mode'])
        return (Peak(plan.GIB, plan.GIB, plan.GIB),) * len(states)

    monkeypatch.setattr(candidates, 'estimate', forecast)
    next(pending)
    assert calls == ['single']


def test_search_space_resolves_module_policy_patches_at_use(monkeypatch):
    _, args = options.parse(['cpt', '--no-benchmark', '--optimizer', 'adafactor', '--max-length', '128',
                             '--packing', 'bfd', '--token-budget', '64'])
    args._global_units = None
    metadata = {'context_limit': 2048, 'by_optimizer': {'adafactor': {'linear_ce': None}}}
    search = SearchSpace(args, [], False, 'rev', metadata, ('adafactor',),
                         layouts=lambda *a, **kw: (), memory_shape=lambda *a, **kw: (1, 128))
    calls = []

    def policy(*args, **kwargs):
        calls.append(kwargs)
        return SimpleNamespace(token_budget=64, packing=True, bucket=False)

    monkeypatch.setattr(search_module, 'batching_policy', policy)
    assert search._token_shape(args, 128, 'single', ()) == (1, 128, 64)
    assert calls and calls[0]['world'] == 1


def test_search_space_accepts_falsey_policy_and_bucket_hooks():
    _, args = options.parse(['cpt', '--no-benchmark', '--optimizer', 'adafactor', '--max-length', '128',
                             '--packing', 'bfd', '--token-budget', '64'])
    args._global_units = None
    metadata = {'context_limit': 2048, 'by_optimizer': {'adafactor': {'linear_ce': None}}}
    policy_calls = []
    row_calls = []

    def policy(*args, **kwargs):
        policy_calls.append(kwargs)
        return SimpleNamespace(token_budget=64, packing=True, bucket=True)

    def row_limit(*args):
        row_calls.append(args)
        return 3

    search = SearchSpace(args, [], False, 'rev', metadata, ('adafactor',),
                         layouts=lambda *a, **kw: (), memory_shape=lambda *a, **kw: (1, 128),
                         batching_policy_fn=FalseyCallable(policy),
                         bucket_row_limit_fn=FalseyCallable(row_limit))
    assert search._token_shape(args, 128, 'single', ()) == (1, 128, 3)
    assert search._token_shape(args, 128, 'single', ()) == (1, 128, 3)
    assert len(policy_calls) == 2 and len(row_calls) == 1
    assert row_calls[0][1:] == ('rev', 128, 64)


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
    assert search._token_shape(args, 128, 'single', ()) == (1, 128, 64)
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
