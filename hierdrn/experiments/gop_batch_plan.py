"""Explicit GOP-only matrix; every case has independent model/Adam state."""
import hashlib
import json
import re
from .gop_backbones import BACKBONES, gop_backbone_config

SOURCE_TAG='hierdrn-gop-batch-v1'
PROTOCOLS=('train2000_val500','train2500_test2500_each_epoch')


def make_plan(*,batch_name='GOP_Class_NoClass',protocol=PROTOCOLS[0],seeds=(42,43,44),
              backbones=BACKBONES,word_weight=1.,class_on_weight=1.,variants=('Class','NoClass')):
    if not isinstance(batch_name,str) or not re.fullmatch('[A-Za-z0-9][A-Za-z0-9_-]{0,19}',batch_name):
        raise ValueError('Batch name: 1..20 letters/digits/underscore/hyphen')
    if protocol not in PROTOCOLS:raise ValueError('Unknown batch protocol')
    seeds=tuple(seeds);backbones=tuple(backbones)
    if not seeds or len(set(seeds))!=len(seeds) or any(type(s) is not int or s not in (42,43,44) for s in seeds):
        raise ValueError('Choose unique seeds42/43/44')
    if not backbones or len(set(backbones))!=len(backbones) or any(b not in BACKBONES for b in backbones):
        raise ValueError('Choose unique registered GOP backbones')
    if type(class_on_weight) not in (int,float) or class_on_weight<=0:
        raise ValueError('Class-enabled cases need a positive Class weight')
    variants=tuple(variants)
    if variants not in (('Class','NoClass'),('Class',)):
        raise ValueError('Choose Class only or Class followed by NoClass')
    cases=[]
    for mode in variants:
        enabled=mode=='Class'
        for backbone in backbones:
            for seed in seeds:
                name=f'{batch_name}_{mode}_{backbone}_s{seed}'
                cfg=gop_backbone_config(backbone,seed=seed,epochs=50,run_name=name,
                    word_loss_weight=word_weight,class_loss_weight=class_on_weight if enabled else 0.)
                cases.append(dict(case_id=f'{mode.lower()}-{backbone.lower()}-seed{seed}',
                    backbone=backbone,seed=seed,class_enabled=enabled,run_name=name,
                    word_loss_weight=cfg.word_loss_weight,class_loss_weight=cfg.class_loss_weight))
    plan=dict(schema='gop_batch_plan_v1',batch_name=batch_name,protocol=protocol,epochs_per_run=50,
        backbones=list(backbones),seeds=list(seeds),variants=list(variants),
        fresh_model_and_optimizer_each_case=True,feature_policy='GOP84 plus reference phone IDs; stress branches disabled',
        cases=cases,total_runs=len(cases))
    plan['plan_id']=hashlib.sha256(json.dumps(plan,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()[:12]
    return plan
