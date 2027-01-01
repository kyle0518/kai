"""Separate real CPT corpora, actual optimizer updates, offline fake W&B and Hub."""

from .fixtures.profile_bridge import live_expected
from contextlib import ExitStack, redirect_stdout
import io
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pytest

from training import cli, prepare_stage, timebox, train
from .fake_hub import Hub
from .fixtures.qwen import tiny_model
from .test_wandb import FakeWandb


def save_source(path, docs):
    path.write_text(''.join(json.dumps(row, ensure_ascii=False)+'\n' for row in docs), encoding='utf-8')
    return path


def test_real_A_pause_B_resume_B_then_C_with_fixed_validation_and_backups():
    import torch
    with TemporaryDirectory() as folder, ExitStack() as stack:
        root=Path(folder)
        stack.enter_context(redirect_stdout(io.StringIO()))
        stack.enter_context(patch.dict(os.environ, HF_HUB_OFFLINE='1', KAI_LOG_FORMAT='json'))
        for key in ('HF_CHECKPOINT_REPO', 'WANDB_PROJECT', 'WANDB_ENTITY'):
            os.environ.pop(key,None)
        stack.callback(torch.set_num_threads,torch.get_num_threads())
        torch.set_num_threads(1)
        model=root/'model';tiny_model(model)
        a,b,c=[root/name for name in ('data-a','data-b','data-c')]
        seeds=prepare_stage.SEEDS['cpt']
        src=save_source(root/'a.jsonl',seeds[:3])
        cli.main(['prepare','cpt','--input',str(src),'--output',str(a),'--validation-fraction','0.34','--no-progress'])
        val=(a/'validation.jsonl').read_bytes()
        held=json.loads(val.splitlines()[0])['text']
        src=save_source(root/'b.jsonl',[*seeds[3:5],dict(doc_id='copied validation',text=held)])
        cli.main(['prepare','cpt','--input',str(src),'--output',str(b),'--fixed-validation',str(a),'--no-progress'])
        assert (b/'validation.jsonl').read_bytes()==val
        assert prepare_stage.verify(b,'cpt')['counts']['fixed_validation_excluded']==1
        assert all(json.loads(line)['text']!=held for line in (b/'train.jsonl').read_text().splitlines())
        src=save_source(root/'c.jsonl',seeds[5:])
        cli.main(['prepare','cpt','--input',str(src),'--output',str(c),'--fixed-validation',str(b),'--no-progress'])
        assert (c/'validation.jsonl').read_bytes()==val
        hub=Hub();repo='test/private';fake=FakeWandb()
        stack.enter_context(patch.dict(sys.modules,wandb=fake))
        wandb_kwargs=[];init=fake.init
        def capture_init(**kwargs):
            wandb_kwargs.append(kwargs.copy());return init(**kwargs)
        stack.enter_context(patch.object(fake,'init',side_effect=capture_init))
        stack.enter_context(patch.object(timebox,'private_api',side_effect=hub.private_api))
        stack.enter_context(patch('huggingface_hub.hf_hub_download',side_effect=lambda **kw:hub.download(root/'cache',**kw)))
        common=['train','cpt','--device','cpu','--batch-size','1','--gradient-accumulation','1','--max-length','64',
                '--epochs','10','--eval-every','0','--no-data-cache','--optimizer','adamw','--hf-upload-every','0']
        def cmd(data, out, *options):
            return cli.main([*common,'--data',str(data),'--output',str(out),*map(str,options)])
        def state(path): return torch.load(path/'checkpoint.pt',map_location='cpu',weights_only=True)
        runa,restored,part,finished,reference,runc=[root/name for name in ('run-a','restored-a','part-b','run-b','ref-b','run-c')]
        cmd(a,runa,'--model',model,'--max-steps','1','--hf-repo',repo,'--wandb-project','kai','--wandb-entity','team')
        arev=hub.heads[repo];astate=state(runa)
        run_id=astate['wandb']['id']
        assert astate['wandb']['cpt']['optimizer_step_offset']==0
        # The server can be ahead of A's durable checkpoint by an attempt.
        # It must not swallow the first update of the newly opened B segment.
        fake.events.append((run_id,2,dict(optimizer_step=1,skipped=1,cpt_dataset_number=1)))
        fake.summaries[run_id]['optimizer_step']=1
        cli.main(['restore-run','--repo',repo,'--stage','cpt','--output',str(restored),'--revision',arev])
        assert json.loads((restored/'restore-origin.json').read_text())['revision']==arev
        with pytest.raises((ValueError,SystemExit)):
            cmd(b,root/'incorrect-resume','--resume',runa/'checkpoint.pt','--max-steps','2','--no-hf-upload','--no-wandb')
        # Stop after exactly one real B update before its two-step target;
        # the fake clock triggers the ordinary resumable timeout publication.
        now=[1000.];update=train.update
        def after_update(*args,**kwargs):
            result=update(*args,**kwargs);now[0]=1093.;return result
        with patch.object(timebox,'monotonic',side_effect=lambda:now[0]), patch.object(train,'update',side_effect=after_update):
            result=cli.main([*common,'--data',str(b),'--output',str(part),'--init-full',str(restored),
                             '--max-steps','3','--stop-after','100s','--upload-buffer','10s','--hf-repo',repo],started=1000.)
        assert (part/'pause.json').is_file() and not (part/'summary.json').exists()
        bpart=state(part);assert bpart['step']==1
        assert {int(v['step']) for v in bpart['optimizer']['state'].values()}=={1}
        assert bpart['wandb']['id']==run_id
        assert bpart['wandb']['cpt']['optimizer_step_offset']==1
        assert bpart['wandb']['cpt']['attempt_offset']==2
        assert fake.calls[-1]['resume']=='must'
        assert fake.events[-1][1]==3
        assert fake.events[-1][2]['optimizer_step']==2
        assert fake.events[-1][2]['cpt_local_optimizer_step']==1
        assert fake.events[-1][2]['cpt_dataset_number']==2
        # Simulate B logging local update 2 after its most recent durable checkpoint.
        # Resume must recompute that update locally but append only local update 3.
        fake.events.append((run_id,4,dict(optimizer_step=3,cpt_dataset_number=2,
                                        cpt_local_optimizer_step=2,cpt_local_attempt=2)))
        fake.summaries[run_id]['optimizer_step']=3
        history=bpart['signature']['parent']['cpt_history']
        assert len(history)==1 and history[0]['hub']['revision']==arev
        assert history[0]['train_sha256']==astate['signature']['data']['train']['sha256']
        assert bpart['signature']['data']['validation']['sha256']==astate['signature']['data']['validation']['sha256']
        assert bpart['signature']['data']['train']['sha256']!=astate['signature']['data']['train']['sha256']
        with pytest.raises((ValueError,OSError,SystemExit)):
            cmd(c,root/'premature-c','--init-full',part,'--max-steps','1','--no-hf-upload','--no-wandb')
        cmd(b,reference,'--init-full',restored,'--max-steps','3','--no-hf-upload','--no-wandb')
        # Latest is B's paused checkpoint. Same-data resume must not need A's weights.
        restored.rename(root/'lost-parent')
        result=cmd(b,finished,'--resume',repo,'--max-steps','3','--hf-repo',repo)
        assert (result['start_step'],result['step'])==(1,3)
        resumed=state(finished);control=state(reference)
        torch.testing.assert_close(resumed['full'],control['full'],atol=0,rtol=0)
        torch.testing.assert_close(resumed['optimizer'],control['optimizer'],atol=0,rtol=0)
        assert resumed['wandb']==bpart['wandb']
        assert fake.calls[-1]['resume']=='must'
        brev=hub.heads[repo];assert brev!=arev
        cmd(c,runc,'--init-full',finished,'--max-steps','1','--hf-repo',repo)
        final=state(runc)
        assert final['step']==1 and len(final['signature']['parent']['cpt_history'])==2
        assert final['signature']['parent']['cpt_history'][-1]['hub']['revision']==brev
        assert final['signature']['data']['validation']['sha256']==astate['signature']['data']['validation']['sha256']
        assert {astate['wandb']['id'],bpart['wandb']['id'],final['wandb']['id']}=={run_id}
        assert fake.calls[-1]['resume']=='must'
        assert final['wandb']['cpt']['optimizer_step_offset']==4
        assert final['wandb']['cpt']['attempt_offset']==5
        assert fake.run.summary['cpt_dataset_number']==3
        assert fake.run.summary['cpt_parent_wandb_run_id']==resumed['wandb']['id']
        assert [event[1] for event in fake.events]==[1,2,3,4,5,6]
        assert [event[2]['optimizer_step'] for event in fake.events]==[1,1,2,3,4,5]
        assert [event[2]['cpt_dataset_number'] for event in fake.events]==[1,1,2,2,2,3]
        assert fake.events[4][2]['cpt_local_optimizer_step']==3
        assert fake.events[5][2]['cpt_local_optimizer_step']==1
        assert [call['resume'] for call in fake.calls]==['never','must','must','must']
        assert set(fake.summaries[run_id]) >= {'cpt_segment_1','cpt_segment_2','cpt_segment_3'}
        assert fake.run.summary['optimizer_step']==5
        assert fake.run.summary['attempt']==6
        before_events=list(fake.events)
        # A later dataset has already been recorded; an old B resume must not
        # silently splice a branch into the same W&B run.
        with pytest.raises(ValueError,match='later CPT dataset'):
            cmd(b,root/'old-b', '--resume',part/'checkpoint.pt','--max-steps','3','--no-hf-upload')
        assert fake.events==before_events
        receipt=json.loads((runc/'backup.json').read_text())['remote']
        assert receipt['cpt_lineage']['dataset_number']==3
        assert receipt['cpt_lineage']['history'][-1]['hub']['revision']==brev
        assert receipt['cpt_lineage']['train_sha256']==final['signature']['data']['train']['sha256']
        assert len({key for _,key in hub.revisions}) >= 4
        old=root/'restore-old-a'
        cli.main(['restore-run','--repo',repo,'--stage','cpt','--output',str(old),'--revision',arev])
        assert state(old)['step']==1
        from training.prepare_sft import file_hash
        assert file_hash(old/'checkpoint.pt')==file_hash(runa/'checkpoint.pt')


def test_full_kai_continuation_inherits_ple_index_and_every_architecture_part():
    import torch
    from safetensors.torch import load_file, save_file
    from training import qwen
    from kai_model import mtp, ple_config
    with TemporaryDirectory() as folder, ExitStack() as stack:
        root=Path(folder)
        stack.enter_context(redirect_stdout(io.StringIO()))
        stack.enter_context(patch.dict(os.environ,HF_HUB_OFFLINE='1',KAI_LOG_FORMAT='json'))
        stack.callback(torch.set_num_threads,torch.get_num_threads())
        torch.set_num_threads(1)
        model=root/'model'
        tiny_model(model,(('linear_attention',)*3+('full_attention',))*6)
        config=model/'config.json';value=json.loads(config.read_text())
        value['text_config'].update(mtp_num_hidden_layers=1,mtp_use_dedicated_embeddings=False)
        config.write_text(json.dumps(value))
        auxiliary=mtp.Predictor(qwen.load_model(str(model),dtype=torch.float32).config)
        shard=next(model.glob('*.safetensors'))
        save_file({**load_file(shard),**{'mtp.'+k:v.contiguous() for k,v in auxiliary.state_dict().items()}},shard,metadata={'format':'pt'})
        a,b=root/'a',root/'b';seeds=prepare_stage.SEEDS['cpt']
        cli.main(['prepare','cpt','--input',str(save_source(root/'a.jsonl',seeds[:3])),'--output',str(a),'--no-progress'])
        cli.main(['prepare','cpt','--input',str(save_source(root/'b.jsonl',seeds[3:])),'--output',str(b),'--fixed-validation',str(a),'--no-progress'])
        base=['train','cpt','--device','cpu','--max-length','32','--validation-windows','2','--gradient-accumulation','1',
              '--max-steps','1','--no-wandb','--no-hf-upload','--no-data-cache']
        runa,runb=root/'run-a',root/'run-b'
        first=cli.main([*base,'--model',str(model),'--data',str(a),'--output',str(runa),'--kai',
                        '--lastkv-chunk-size','8','--loop-lora-rank','4','--mtp-depth','3','--mtp-weight','0.2'])
        with patch.object(ple_config,'build',side_effect=AssertionError('must not rebuild trained PLE keys')):
            second=cli.main([*base,'--init-full',str(runa),'--data',str(b),'--output',str(runb)])
        left,right=[torch.load(p/'checkpoint.pt',map_location='cpu',weights_only=True,mmap=True) for p in (runa,runb)]
        assert first['validation_loss_after']==second['validation_loss_before']
        for key in ('architecture','ple','mtp'):
            assert left['signature'][key]==right['signature'][key]
        assert left['ple_index']==right['ple_index']
        assert left['full'].keys()==right['full'].keys()
        with pytest.raises(SystemExit):
            cli.main([*base,'--init-full',str(runa),'--data',str(b),'--output',str(root/'wrong'),
                      '--lastkv-chunk-size','16'])


@pytest.mark.parametrize('version', [1, 2])
def test_source_bridge_preserves_same_data_only(version):
    from training import data_cache_compat as compat, optimizer_mix
    from .test_mixed_optimizer import legacy_config
    from training.prepare_sft import file_hash

    root = Path(__file__).resolve().parents[1]
    continuation = compat.CPT_CONTINUATION_SOURCES
    runtime = compat.MODEL_RUNTIME_FIXES
    mix = compat.MIX_ADAPTATION_RATES
    # Check the source pins against the checkout, then exercise the complete
    # migration chain (not just train.py). RL and lineage.py are not recorded
    # by CPT's execution signature.
    telemetry = compat.LR_TELEMETRY
    tracking = compat.CPT_WANDB_CONTINUOUS
    timer = compat.CHECKPOINT_TIMER
    context = compat.CONTEXT_DEFAULT
    pairs = {**runtime, **mix, **continuation, **telemetry, **tracking, **timer, **context}
    sources = {}
    for name, pair in pairs.items():
        folder = 'kai_model' if name == 'lastkv.py' else 'training'
        assert file_hash(root / folder / name) == live_expected(name, pair[1])
        if name not in ('lineage.py', 'rl.py'):
            sources[name] = pair[1]
    config = legacy_config() if version == 1 else optimizer_mix.load()
    current = dict(stage='cpt', data={'train': {'sha256': 'data-a'}},
                   architecture={'lastkv_chunk_size': 4}, mtp={'enabled': True},
                   optimizer=optimizer_mix.ID, optimizer_mix=config,
                   source_sha256=sources)

    def before(signature, changes):
        old = signature['source_sha256'].copy()
        for name in old.keys() & changes.keys():
            assert old[name] == changes[name][1]
            old[name] = changes[name][0]
        return dict(signature, source_sha256=old)

    pre_context = before(current, context)
    pre_timer = before(pre_context, timer)
    pre_tracking = before(pre_timer, tracking)
    pre_telemetry = before(pre_tracking, telemetry)
    prior = before(pre_telemetry, continuation)
    pre_runtime = before(prior, runtime)
    historic = before(pre_runtime, mix)
    candidates = [pre_context, pre_timer, pre_tracking, pre_telemetry, prior, pre_runtime]
    if version == 1:
        candidates.append(historic)
    else:
        assert not compat.pre_cpt_tokens_match(historic, current)
    for old in candidates:
        assert compat.pre_cpt_tokens_match(old, current)
        assert not compat.pre_cpt_tokens_match(dict(old, data={'train': {'sha256': 'data-b'}}), current)
        assert not compat.pre_cpt_tokens_match(dict(old, optimizer_mix=(
            optimizer_mix.load() if version == 1 else legacy_config())), current)
        for name in sources:
            drift = dict(current, source_sha256={**sources, name: 'not-reviewed'})
            assert not compat.pre_cpt_tokens_match(old, drift)


def test_fixed_validation_blocks_absent_series_and_rejected_alias_in_next_dataset(tmp_path):
    seeds=prepare_stage.SEEDS['cpt']
    a,b,c=[tmp_path/name for name in ('a','b','c')]
    validation=dict(doc_id='海島 第1冊',text=seeds[0]['text'])
    old_train=dict(doc_id='其他長篇',text=seeds[1]['text']*5)
    prepare_stage.prepare('cpt',a,[save_source(tmp_path/'a.jsonl',[validation,old_train])],
                          budget=prepare_stage.tokens(validation['text']))
    rejected=dict(doc_id='海島 第2冊',family_id='橋接別名',text=seeds[2]['text'])
    fresh=dict(doc_id='新資料',text=seeds[3]['text'])
    out=prepare_stage.prepare('cpt',b,[save_source(tmp_path/'b.jsonl',[rejected,fresh])],fixed_validation=a)
    assert out['counts']['fixed_validation_excluded']==1
    assert prepare_stage.audit.digest(['family_id','橋接別名']) in out['fixed_validation_aliases']
    later=dict(doc_id='改名的新分冊',family_id='橋接別名',text=seeds[4]['text'])
    fresh2=dict(doc_id='另外新資料',text=seeds[5]['text'])
    out2=prepare_stage.prepare('cpt',c,[save_source(tmp_path/'c.jsonl',[later,fresh2])],fixed_validation=b)
    assert out2['counts']['fixed_validation_excluded']==1
    assert (a/'validation.jsonl').read_bytes()==(b/'validation.jsonl').read_bytes()==(c/'validation.jsonl').read_bytes()
    assert json.loads((c/'train.jsonl').read_text())['text']==fresh2['text']
