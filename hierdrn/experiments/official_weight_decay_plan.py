"""Controlled AdamW decay matrix on the unchanged GRU/stress/CNN131 model."""
import hashlib
import json
import math
from types import MappingProxyType
from .official_cnn_plan import make_plan as cnn_plan

STUDY='official_gru_weight_decay_v1'
SCHEMA='official_gru_weight_decay_plan_v1'
SOURCE_TAG='hierdrn-official-gru-wd-v1'
DECAYS=MappingProxyType({'WD0':0.,'WD1e4':.0001,'WD1e3':.001,'WD1e2':.01})
POLICY='matrix_weights_only_v1'


def optimizer_spec(weight_decay):
    if type(weight_decay) not in (int,float) or not math.isfinite(weight_decay) or weight_decay not in DECAYS.values():
        raise ValueError('Weight decay: 0 / 0.0001 / 0.001 / 0.01')
    return dict(name='AdamW',lr=.001,weight_decay=float(weight_decay),betas=[.9,.999],
        eps=1e-8,amsgrad=False,decay_policy=POLICY)


def make_plan(*,batch_name='GOP2500_GRU_WD',seeds=(42,43,44),
              weight_decays=tuple(DECAYS.values()),word_weight=1.,class_weight=1.):
    values=tuple(weight_decays)
    if not values or len(set(values))!=len(values):raise ValueError('Choose unique registered decay values')
    for value in values:optimizer_spec(value)
    if 0. not in values:raise ValueError('Keep the AdamW weight_decay=0 control')
    # Canonical order makes equivalent form input use the same durable plan.
    variants={k:optimizer_spec(v) for k,v in DECAYS.items() if v in values}
    plan=cnn_plan(batch_name=batch_name,seeds=seeds,cnn_variants=('K131',),
        word_weight=word_weight,class_weight=class_weight)
    base_cases=plan['cases'];cases=[]
    for label,spec in variants.items():
        for case in base_cases:
            cases.append(dict(case,case_id=f'adamw-{label.lower()}-gru-seed{case["seed"]}',
                run_name=f'{batch_name}_{label}_GRU_s{case["seed"]}',
                optimizer_variant=label,optimizer_spec=spec))
    plan.update(schema=SCHEMA,optimizer_study=STUDY,optimizer_variants=variants,
        weight_decays=[s['weight_decay'] for s in variants.values()],
        optimizer_control='WD0',cases=cases,total_runs=len(cases),
        feature_policy=plan['feature_policy']+'; fixed GRU/MHSA/Unit+Word CNN131',
        optimization_policy='AdamW lr0.001; only matrix weight decay varies; fresh model/optimizer per case')
    plan.pop('plan_id')
    plan['plan_id']=hashlib.sha256(json.dumps(plan,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()[:12]
    return plan
