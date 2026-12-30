"""The periodic writer overlaps disk I/O only. Publication and pause still wait."""
from copy import deepcopy
from threading import Event, current_thread, main_thread

import pytest
import torch

from training import prepare_stage, sft, train
from training.engine import checkpoints
from .resume_helpers import assert_checkpoint_equal
from .test_sft import tiny_model


def components():
    model = torch.nn.Linear(16, 8)
    optimizer = torch.optim.AdamW(model.parameters())
    model(torch.rand(2, 16)).sum().backward()
    optimizer.step()
    return model, optimizer, torch.amp.GradScaler('cuda', enabled=False)


def test_snapshot_owns_weights_optimizer_and_metadata(tmp_path, monkeypatch):
    path = tmp_path / 'checkpoint.pt'
    model, opt, scaler = components()
    writer = checkpoints.CheckpointWriter(4)
    extra = dict(attempt=4, phase='train', cursor=[1, 2])
    expected = deepcopy((model.state_dict(), opt.state_dict(), extra))
    writing, release = Event(), Event()
    publish = checkpoints._publish_checkpoint
    def blocked(*args):
        assert current_thread() is not main_thread()
        writing.set()
        assert release.wait(10)
        publish(*args)
    monkeypatch.setattr(checkpoints, '_publish_checkpoint', blocked)
    try:
        assert checkpoints.checkpoint(path, {}, 3, model, opt, scaler, extra=extra, writer=writer)
        assert writing.wait(10) and not path.exists() and not writer.drain(wait=False)
        with pytest.raises(RuntimeError, match='Drain'):
            checkpoints.checkpoint(path, {}, 4, model, opt, scaler, extra=extra, writer=writer)
        opt.step()
        extra['cursor'].append(3)
        extra.update(attempt=5, phase='publish')
        release.set()
        assert writer.drain()[0] == (3, 4, 'train')
        assert writer.report()['completed'] == 1
    finally:
        release.set()
        writer.close()
    state = torch.load(path, weights_only=True)
    assert state['extra'] == expected[2]
    assert_checkpoint_equal(dict(full=expected[0], optimizer=expected[1], scaler={}), state)


def test_too_large_falls_back_before_copying(tmp_path, monkeypatch):
    path = tmp_path / 'checkpoint.pt'
    model, opt, scaler = components()
    writer = checkpoints.CheckpointWriter(1)
    def never(*a, **kw):
        pytest.fail('A synchronous fallback must not submit a background write')
    monkeypatch.setattr(writer.pool, 'submit', never)
    try:
        checkpoints.checkpoint(path, {}, 1, model, opt, scaler, extra={'x': torch.ones(262144)}, writer=writer)
        assert writer.report()['peak_staged_tensor_bytes'] == 0
        assert writer.report()['synchronous_fallbacks'] == 1
        assert torch.load(path, weights_only=True)['step'] == 1
    finally:
        writer.close()


def test_failed_background_write_is_reported_and_previous_primary_survives(tmp_path, monkeypatch):
    path = tmp_path / 'checkpoint.pt'
    values = components()
    checkpoints.checkpoint(path, {}, 1, *values)
    original = path.read_bytes()
    writer = checkpoints.CheckpointWriter(1)
    def partial(payload, handle):
        handle.write(b'incomplete')
        raise OSError('simulated disk failure')
    monkeypatch.setattr(torch, 'save', partial)
    checkpoints.checkpoint(path, {}, 2, *values, writer=writer)
    with pytest.raises(OSError, match='simulated disk failure'):
        writer.close()
    assert path.read_bytes() == original
    assert checkpoints.resolve_checkpoint(path) == path and writer.completed == 0


@pytest.fixture
def cpt(tmp_path):
    model = tmp_path / 'tiny'
    tiny_model(model)
    prepare_stage.prepare('cpt', tmp_path / 'data')
    def run(name, *args):
        return sft.main(['--model', str(model), '--device', 'cpu', '--stage', 'cpt',
                         '--data', str(tmp_path / 'data'), '--batch-size', '1', '--gradient-accumulation', '1',
                         '--max-steps', '3', '--optimizer', 'mix', '--save-every', '1', '--keep-checkpoints', '2', '--no-data-cache',
                         '--no-hf-upload', '--no-wandb', '--output', str(tmp_path / name), *args])
    return run


def test_actual_training_overlaps_and_can_restart_from_the_interrupted_write(tmp_path, monkeypatch, cpt):
    original_backend = torch.backends.mkldnn.enabled
    cpt('control', '--eval-every', '0')
    assert torch.backends.mkldnn.enabled == original_backend
    publish, update = checkpoints._publish_checkpoint, train.update
    writing, release = Event(), Event()
    calls = 0
    def blocked(path, state, rotate):
        if state['step'] == 1:
            writing.set()
            assert release.wait(15)
        publish(path, state, rotate)
    def interrupt(*a, **kw):
        nonlocal calls
        calls += 1
        if calls == 2:
            assert writing.wait(15)
            try:
                update(*a, **kw)
                raise RuntimeError('simulated shutdown')
            finally:
                release.set()
        return update(*a, **kw)
    with monkeypatch.context() as m:
        m.setattr(checkpoints, '_publish_checkpoint', blocked)
        m.setattr(train, 'update', interrupt)
        with pytest.raises(RuntimeError, match='simulated shutdown'):
            cpt('interrupted', '--eval-every', '0', '--async-checkpoint-mib', '32')
    path = tmp_path / 'interrupted/checkpoint.pt'
    state = torch.load(path, weights_only=True)
    assert state['step'] == state['extra']['attempt'] == 1
    assert state['extra']['phase'] == 'train'
    assert not (tmp_path / 'interrupted/summary.json').exists()
    run = cpt('restart', '--eval-every', '0', '--resume', str(path), '--async-checkpoint-mib', '32')
    assert run['async_checkpoint']['completed'] == 1
    for name in ('checkpoint.pt', 'checkpoint.prev.pt'):
        a, b = (torch.load(tmp_path / folder / name, weights_only=True) for folder in ('control', 'restart'))
        assert a['signature'] == b['signature']
        assert a['extra']['phase'] == b['extra']['phase']
        assert_checkpoint_equal(a, b)


def test_validation_sees_a_durable_checkpoint_and_disk_errors_stop_publication(tmp_path, monkeypatch, cpt):
    validation = train.validate
    count = 0
    def check(*a, **kw):
        nonlocal count
        count += 1
        if count > 1:
            state = torch.load(tmp_path / 'ok/checkpoint.pt', weights_only=True)
            assert state['step'] == count - 1
        return validation(*a, **kw)
    with monkeypatch.context() as m:
        m.setattr(train, 'validate', check)
        run = cpt('ok', '--eval-every', '1', '--async-checkpoint-mib', '32', '--save-best')
    assert count == 4 and run['async_checkpoint']['completed'] == 2
    assert 0 < run['async_checkpoint']['peak_staged_tensor_bytes'] <= 32 << 20
    def failed(*args):
        raise OSError('background disk full')
    monkeypatch.setattr(checkpoints, '_publish_checkpoint', failed)
    with pytest.raises(OSError, match='background disk full'):
        cpt('bad', '--eval-every', '0', '--async-checkpoint-mib', '32')
    assert not (tmp_path / 'bad/summary.json').exists()


def test_plan_passes_the_opt_in_limit_without_crediting_disk_speed(tmp_path, monkeypatch):
    from .test_plan_autotune import plan
    doc, calls = plan(tmp_path, monkeypatch, lambda p: 100, '--async-checkpoint-mib', '2048')
    assert '--async-checkpoint-mib 2048' in doc['recommended_usage']
    assert not any('async_checkpoint_mib' in p for p in calls)
    with pytest.raises(SystemExit):
        plan(tmp_path, monkeypatch, lambda p: 100, '--async-checkpoint-mib', '-1')


def test_pause_only_uploads_a_finished_snapshot(tmp_path, monkeypatch):
    from training import cli, timebox

    tiny_model(tmp_path / 'tiny')
    prepare_stage.prepare('cpt', tmp_path / 'data')
    now, uploads = [1000.], []
    real_update = train.update
    def expire(*a, **kw):
        result = real_update(*a, **kw)
        now[0] += 95.
        return result
    def observe(file, repo, path_in_repo):
        uploads.append(torch.load(file, weights_only=True))
        return {'revision': 'test', 'bytes': 1}
    monkeypatch.setattr(timebox, 'monotonic', lambda: now[0])
    monkeypatch.setattr(timebox, 'private_api', lambda *_: object())
    monkeypatch.setattr(timebox, 'upload', observe)
    monkeypatch.setattr(train, 'update', expire)
    out = tmp_path / 'paused'
    cli.main(['train', 'cpt', '--model', str(tmp_path / 'tiny'), '--device', 'cpu',
              '--data', str(tmp_path / 'data'), '--max-steps', '3', '--async-checkpoint-mib', '32',
              '--batch-size', '1', '--gradient-accumulation', '1', '--eval-every', '0',
              '--save-every', '1', '--no-wandb', '--time-limit', '100s', '--upload-buffer', '10s',
              '--hf-repo', 'org/private', '--output', str(out)], started=1000.)
    assert len(uploads) == 1 and uploads[0]['step'] == 1 and uploads[0]['extra']['phase'] == 'train'
    assert (out / 'pause.json').exists() and not (out / 'checkpoint.prev.pt').exists()
