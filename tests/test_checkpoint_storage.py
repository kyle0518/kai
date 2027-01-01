"""Ordinary checkpoint retention and filesystem/runtime failure protection."""

from .fixtures.profile_bridge import live_expected
import errno
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from training import checkpoint_storage as storage, cli, plan_training
from training.engine import checkpoints

GIB = 1 << 30


def test_keep_one_default_and_ordered_history(tmp_path, monkeypatch):
    from training import prepare_stage
    from .test_sft import tiny_model

    model = tmp_path / 'tiny'
    tiny_model(model)
    prepare_stage.prepare('cpt', tmp_path / 'data')
    base = ['train','cpt','--model',str(model),'--device','cpu','--data',str(tmp_path/'data'),
            '--batch-size','1','--gradient-accumulation','1','--max-steps','3',
            '--save-every','1','--eval-every','0','--no-wandb','--no-data-cache','--no-hf-upload']
    for name, flags, expected in [('default', [], ['checkpoint.pt']),
            ('three', ['--keep-checkpoints','3'], ['checkpoint.prev.2.pt','checkpoint.prev.pt','checkpoint.pt'])]:
        out = tmp_path/name
        result = cli.main([*base,'--output',str(out),*flags])
        assert result['step'] == 3
        assert sorted(p.name for p in out.glob('checkpoint*.pt')) == expected
        info = json.loads((out / 'run.json').read_text())
        assert info['keep_checkpoints'] == (3 if flags else 1)


def test_ordered_backups_and_failed_publication_preserve_good_files(tmp_path, monkeypatch):
    path = tmp_path / 'checkpoint.pt'
    for step in range(1, 6):
        checkpoints._publish_checkpoint(path, dict(step=step), 3)
    previous = checkpoints.previous_checkpoint(path)
    older = checkpoints.ordinary_previous(path, 2)
    assert [torch.load(p, weights_only=True)['step'] for p in (path,previous,older)] == [5,4,3]
    good = {p: p.read_bytes() for p in (path,previous,older)}

    def fails(payload, handle):
        handle.write(b'partial')
        raise OSError(errno.ENOSPC, 'No space left on device')

    with monkeypatch.context() as m:
        m.setattr(torch, 'save', fails)
        with pytest.raises(OSError, match='No space left on device'):
            checkpoints._publish_checkpoint(path, dict(step=6), 3)
    assert all(p.read_bytes() == content for p, content in good.items())
    assert not path.with_suffix('.tmp').exists()

    path.write_bytes(b'corrupt primary')
    previous.write_bytes(b'corrupt previous')
    assert checkpoints.resolve_checkpoint(path) == older
    checkpoints._publish_checkpoint(path, dict(step=7), 1)
    assert list(tmp_path.glob('checkpoint*.pt')) == [path]


def test_runtime_write_check_and_foreign_temp(tmp_path, monkeypatch):
    path = tmp_path / 'checkpoint.pt'
    checkpoints._publish_checkpoint(path, dict(step=1), 1)
    old = path.read_bytes()
    with monkeypatch.context() as m:
        m.setattr(storage.shutil, 'disk_usage', lambda *_: SimpleNamespace(free=0))
        with pytest.raises(OSError, match='Insufficient disk space'):
            checkpoints._publish_checkpoint(path, dict(step=2), 1)
    assert path.read_bytes() == old and not path.with_suffix('.tmp').exists()
    path.with_suffix('.tmp').write_bytes(b'owned elsewhere')
    with pytest.raises(FileExistsError):
        checkpoints._publish_checkpoint(path, dict(step=2), 1)
    assert path.with_suffix('.tmp').read_bytes() == b'owned elsewhere'


def test_plan_storage_works_without_benchmark_and_includes_output_destination(tmp_path, monkeypatch):
    from .test_plan_training import PlanTests, card

    fake = SimpleNamespace(optim=torch.optim)
    monkeypatch.setattr(plan_training, 'detect', lambda _: ([card(0,64)], 1, False, []))
    budget = dict(PlanTests.budget, parameters=1000000, shapes=((1000,1000),))
    monkeypatch.setattr(plan_training, 'model_budget', lambda *_: ('rev', budget))
    output = tmp_path / 'not-created' / 'run'
    seen = []
    def usage(path):
        seen.append(path)
        return SimpleNamespace(free=35 << 20)
    monkeypatch.setattr(storage.shutil, 'disk_usage', usage)
    _, args = plan_training.parse_options(['cpt','--no-benchmark','--optimizer','adamw',
                                           '--max-length','128','--output',str(output)])
    report = plan_training.report(args, fake)
    assert not report['recommendation'] and 'Insufficient disk space' in report['reason']
    assert report['checkpoint_storage']['max_keep_checkpoints'] == 0
    assert seen == [tmp_path] and not output.exists()

    monkeypatch.setattr(storage.shutil, 'disk_usage', lambda path: SimpleNamespace(free=GIB))
    _, args = plan_training.parse_options(['cpt','--no-benchmark','--optimizer','adamw',
                        '--max-length','128','--output',str(output),'--keep-checkpoints','4'])
    report = plan_training.report(args, fake)
    assert report['recommendation'] and report['checkpoint_storage']['ordinary_peak_copies'] == 5
    assert '--keep-checkpoints 4' in report['recommended_usage']
    assert report['checkpoint_storage']['required_bytes'] == 5*report['checkpoint_storage']['checkpoint_bytes']


def test_training_low_space_fails_before_update_or_output_creation(tmp_path, monkeypatch):
    from training import prepare_stage, train
    from .test_sft import tiny_model
    tiny_model(tmp_path / 'tiny')
    prepare_stage.prepare('cpt', tmp_path / 'data')
    monkeypatch.setattr(storage.shutil, 'disk_usage', lambda *_: SimpleNamespace(free=0))
    monkeypatch.setattr(train, 'update', lambda *a, **k: pytest.fail('should not train'))
    out = tmp_path/'missing-run'
    with pytest.raises(OSError, match='Insufficient disk space'):
        cli.main(['train','cpt','--model',str(tmp_path/'tiny'),'--device','cpu','--data',str(tmp_path/'data'),
                  '--batch-size','1','--gradient-accumulation','1','--max-steps','2','--eval-every','0',
                  '--output',str(out),'--no-data-cache','--no-wandb','--no-hf-upload'])
    assert not out.exists()


def test_exact_source_bridge():
    from hashlib import sha256
    from training.data_cache_compat import (
        CHECKPOINT_STORAGE, MODEL_RUNTIME_FIXES, CPT_CONTINUATION_SOURCES,
        LR_TELEMETRY, CPT_WANDB_CONTINUOUS, CHECKPOINT_TIMER, CONTEXT_DEFAULT, pre_cpt_tokens_match)

    root = Path(__file__).resolve().parents[1] / 'training'
    # Keep the older storage bridge as a historical anchor, then verify the
    # exact combined runtime source digests and its chain back to that anchor.
    names = set(CHECKPOINT_STORAGE) | {'qwen.py', 'full.py', 'engine/signature.py'}
    sources = {name: sha256((root / name).read_bytes()).hexdigest() for name in names}
    before = {name: pair[0] for name,pair in CHECKPOINT_STORAGE.items()}
    before['qwen.py'] = MODEL_RUNTIME_FIXES['qwen.py'][0]
    before['full.py'] = CPT_CONTINUATION_SOURCES['full.py'][0]
    before['engine/signature.py'] = CONTEXT_DEFAULT['engine/signature.py'][0]
    latest = {**CHECKPOINT_STORAGE, **MODEL_RUNTIME_FIXES, **CPT_CONTINUATION_SOURCES,
              **LR_TELEMETRY, **CPT_WANDB_CONTINUOUS, **CHECKPOINT_TIMER, **CONTEXT_DEFAULT}
    expected = {name: latest[name][1] for name in names}
    assert sources == {name: live_expected(name, digest) for name, digest in expected.items()}
    previous = dict(stage='cpt', data={'train': 'same'}, source_sha256=before)
    current = dict(previous, source_sha256=expected)
    assert pre_cpt_tokens_match(previous,current)
    assert not pre_cpt_tokens_match(dict(previous,data={'train':'changed'}),current)
    assert not pre_cpt_tokens_match(previous, dict(current,source_sha256={**sources,'engine/options.py':'unknown'}))


@pytest.mark.parametrize('parallelism, asynchronous', [('ddp', False), ('ddp', True), ('fsdp2', False), ('fsdp2', True)])
def test_two_rank_ordinary_enospc_is_visible_to_both_ranks(tmp_path, parallelism, asynchronous):
    import os
    import sys
    import textwrap
    from .test_sft import tiny_model
    from training import prepare_stage
    from .process_utils import run_command

    if os.getenv('KAI_TEST_DISTRIBUTED') != '1' and os.getenv('GITHUB_ACTIONS') != 'true':
        pytest.skip('requires a runner allowing Gloo sockets')
    tiny_model(tmp_path / 'tiny')
    prepare_stage.prepare('cpt', tmp_path / 'data')
    worker = tmp_path / 'worker.py'
    worker.write_text(textwrap.dedent("""
        import errno, os, sys
        from pathlib import Path
        import torch
        from training import train

        save = torch.save
        def injected(payload, handle, *args, **kwargs):
            if (isinstance(payload, dict) and payload.get('step') == 2
                    and hasattr(handle, 'name') and str(handle.name).endswith('checkpoint.tmp')):
                assert os.environ['RANK'] == '0'
                handle.write(b'partial')
                raise OSError(errno.ENOSPC, 'injected checkpoint disk full')
            return save(payload, handle, *args, **kwargs)
        torch.save = injected
        try:
            train.main(sys.argv[1:], stage='cpt')
        except BaseException as error:
            Path('error-' + os.environ['RANK']).write_text(str(error))
            # Exit cleanly after recording to avoid launcher killing the other
            # rank before its Python exception handler has written its result.
        else:
            raise AssertionError('training unexpectedly returned')
    """))
    out = tmp_path / 'run'
    env = {**os.environ, 'HF_HUB_OFFLINE':'1','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1',
           'PYTHONPATH':str(Path(__file__).resolve().parents[1])}
    flags = ['--parallelism',parallelism,'--device','cpu','--model','tiny','--data','data',
             '--batch-size','1','--gradient-accumulation','1','--save-every','1','--max-steps','3','--epochs','20',
             '--eval-every','0','--output','run','--no-data-cache','--no-wandb','--no-hf-upload']
    if asynchronous:
        flags += ['--async-checkpoint-mib','32']
    proc = run_command([sys.executable,'-m','torch.distributed.run','--standalone','--nproc-per-node=2',
                        str(worker),*flags],cwd=tmp_path,env=env,text=True,capture_output=True,timeout=90)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    for rank in (0,1):
        assert 'injected checkpoint disk full' in (tmp_path/f'error-{rank}').read_text()
    assert torch.load(out/'checkpoint.pt',weights_only=True)['step'] == 1
    assert not (out/'checkpoint.tmp').exists() and not (out/'summary.json').exists()


def test_postgather_publication_result_and_gather_failure_are_distinct(tmp_path, monkeypatch):
    from training import fsdp2
    import torch.distributed as dist

    model = torch.nn.Linear(2, 2)
    optimizer = torch.optim.AdamW(model.parameters())
    scaler = torch.amp.GradScaler('cuda', enabled=False)
    gathered = []
    broadcasts = []
    group = SimpleNamespace(rank=0)

    def gather(model, optimizer, lead):
        gathered.append(lead)
        return ({'weight': model.weight.detach()}, optimizer.state_dict()) if lead else (None, None)

    def broadcast(shared, src):
        assert src == 0
        if group.rank == 0:
            broadcasts.append(shared[0])
        else:
            shared[0] = broadcasts[-1]

    def denied(*_):
        raise OSError(errno.ENOSPC, 'injected disk full')

    monkeypatch.setattr(fsdp2, 'portable_state', gather)
    monkeypatch.setattr(dist, 'broadcast_object_list', broadcast)
    monkeypatch.setattr(checkpoints, '_publish_checkpoint', denied)
    args = (tmp_path / 'checkpoint.pt', {'distribution':'fsdp2'}, 2, model, optimizer, scaler)
    with pytest.raises(RuntimeError, match='injected disk full'):
        checkpoints.checkpoint(*args, group=group, rotate=1)
    group.rank = 1
    with pytest.raises(RuntimeError, match='injected disk full'):
        checkpoints.checkpoint(*args, group=group, lead=False, rotate=1)
    assert gathered == [True, False] and len(broadcasts) == 1
    # A broken gather has no known shared collective boundary.
    monkeypatch.setattr(fsdp2, 'portable_state', lambda *_: (_ for _ in ()).throw(RuntimeError('gather failure')))
    with pytest.raises(RuntimeError, match='gather failure'):
        checkpoints.checkpoint(*args, group=group, lead=False)
    assert len(broadcasts) == 1
