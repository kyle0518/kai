"""Ownership and accumulation witnesses for every caller of Plan's peak model."""
from dataclasses import replace
from types import SimpleNamespace as NS

import pytest
import torch

from training import mp_pipeline, plan_memory


@pytest.mark.parametrize('hidden',[16,40])
def test_fsdp_root_owns_auxiliary_modules_not_the_serial_mp_layers(hidden):
    from torch import nn
    with torch.device('meta'):
        model=nn.Module(); model.model=decoder=nn.Module()
        decoder.layers=nn.ModuleList(nn.Linear(hidden,hidden,bias=False) for _ in range(2))
        decoder.embed_tokens=nn.Embedding(128,hidden)
        model.lm_head=nn.Linear(hidden,128,bias=False); model.lm_head.weight=decoder.embed_tokens.weight
        decoder.cores=((0,1),); decoder.schedule=(0,1,0,1)
        decoder.loop_gates=nn.ModuleList([nn.Linear(hidden,1,bias=False)])
        decoder.kai_ple=nn.Module(); decoder.kai_ple.settings={'layers':(0,)}
        decoder.kai_ple.readers=nn.ModuleDict({'0':nn.Linear(hidden,4,bias=False)})
        cfg=NS(hidden_size=hidden,intermediate_size=hidden*4,vocab_size=128,num_attention_heads=2,
               head_dim=hidden//2,linear_num_value_heads=4,linear_key_head_dim=8,linear_value_head_dim=8,
               layer_types=('linear_attention','full_attention'),num_key_value_heads=1)
        shape=plan_memory.Shape.from_model(model,cfg)
    root,layers=shape.fsdp_ownership
    physical_ids={id(p) for layer in decoder.layers for p in layer.parameters()}
    assert layers==tuple(sum(p.numel() for p in layer.parameters()) for layer in decoder.layers)
    assert root==sum(p.numel() for p in model.parameters() if id(p) not in physical_ids)
    auxiliary=sum(p.numel() for p in decoder.loop_gates.parameters())+sum(p.numel() for p in decoder.kai_ple.readers.parameters())
    assert root-shape.shared_elements==auxiliary
    assert sum(shape.layer_elements)-sum(layers)==auxiliary
    old=replace(shape,fsdp_root_elements=None,fsdp_layer_elements=())
    def peak(s,mode):
        states=((0,0),)* (2 if mode in ('split','fsdp2','ddp') else 1)
        return plan_memory.estimate(s,states,mode=mode,cut=1 if mode=='split' else None,batch_size=1,
                                    max_length=64,mixed_precision='bf16',gradient_accumulation=2,
                                    linear_ce=dict(backend='chunked',chunk_size=16))
    for mode in ('single','ddp','split'):
        assert peak(shape,mode)==peak(old,mode)
    expected=6*auxiliary+4*(max(layers)-max(shape.layer_elements))
    assert all(a.backward-b.backward==expected for a,b in zip(peak(shape,'fsdp2'),peak(old,'fsdp2'),strict=True))


@pytest.mark.parametrize('lastkv',[False,True])
def test_mp_pipeline_preflight_uses_configured_accumulation(monkeypatch,lastkv):
    args=NS(device='cuda',split_model=True,method='full',stage='cpt',mtp=False,mp_pipeline=True,
            gradient_accumulation=7,batch_size=2,max_length=4096)
    model=NS(model=NS(**({'kai_lastkv_chunk_size':256} if lastkv else {})),config=NS())
    hardware={'mixed_precision':'bf16','partitions':[dict(end_layer=1,parameters_gradients_state_bytes=2,
                largest_update_bytes=3,free_bytes=1),dict(end_layer=2,parameters_gradients_state_bytes=4,
                largest_update_bytes=5,free_bytes=1)]}
    monkeypatch.setattr(plan_memory.Shape,'from_model',lambda *_: None)
    def estimate(*_a,**kwargs):
        assert kwargs['mode']=='split' and kwargs['mp_pipeline']
        assert kwargs['gradient_accumulation']==7 and kwargs['pipeline_window']==2
        assert kwargs['max_length']==4096 and kwargs['batch_size']==2
        return (NS(required=10),NS(required=10))
    monkeypatch.setattr(plan_memory,'estimate',estimate)
    with pytest.raises(RuntimeError,match='pipeline needs an estimated'):
        mp_pipeline.configure(model,args,hardware)


def test_verify_independent_lane_estimates_actual_accumulation(monkeypatch):
    from training.verification import parallel
    from .test_plan_capacity_witness import MODEL_BUDGET
    batch=[[[0,128,127]],[[1,64,63]]]
    spec=dict(ranks=[batch],packing='off')
    arm=NS(workload=lambda _:spec,policy={'backend':'chunked','chunk_size':32},packed=False,
           checkpointing='full',dense_attention='sdpa')
    exp=NS(precision='bf16',args=NS(activation_offload_mib=0))
    model=dict(MODEL_BUDGET,mtp_depth=0)
    original=plan_memory.stage_estimator
    calls=[]
    def stage(*a,**kwargs):
        calls.append(kwargs['gradient_accumulation'])
        return original(*a,**kwargs)
    monkeypatch.setattr(plan_memory,'stage_estimator',stage)
    assert parallel._required(exp,model,True,arm)>0
    assert calls==[2,2]
