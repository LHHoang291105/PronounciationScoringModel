"""GRU plus fixed stress inputs; registered CNN and Phone-MHSA controls."""
from dataclasses import replace
import hashlib
import json
from types import MappingProxyType
from .official_stress_plan import make_plan as stress_plan
from .stress_backbones import stress_backbone_config

KERNELS=MappingProxyType({'K131':(1,3,1),'K353':(3,5,3),'K151':(1,5,1)})
VARIANTS=tuple(KERNELS)+('NO_CNN','NO_MHSA')
STUDY='official_gru_cnn_v1'
SOURCE_TAG='hierdrn-official-gru-cnn-v1'


def kernel_values(variant):
    if variant not in VARIANTS:raise ValueError('Choose a registered CNN variant')
    return None if variant=='NO_CNN' else list(KERNELS['K131' if variant=='NO_MHSA' else variant])


def cnn_config(variant,*,seed=42,run_name='',word_weight=1.,class_weight=1.):
    if variant not in VARIANTS:raise ValueError('Choose a registered CNN variant')
    base=stress_backbone_config('GRU',seed=seed,run_name=run_name,
        word_loss_weight=word_weight,class_loss_weight=class_weight,
        stress_mode='multi_only',adapter_type='mlp',use_reference_stress=True)
    if variant=='NO_CNN':
        return replace(base,unit=replace(base.unit,use_cnn=False),word=replace(base.word,use_cnn=False))
    if variant=='NO_MHSA':
        return replace(base,phone_use_mhsa=False)
    first,middle,last=KERNELS[variant]
    def branch(options):
        return replace(options,cnn_operator='conv1d',cnn_input_kernel_size=first,
            cnn_kernel_size=middle,cnn_output_kernel_size=last)
    return replace(base,unit=branch(base.unit),word=branch(base.word))


def make_plan(*,batch_name='GOP2500_GRU_CNN',seeds=(42,43,44),
              cnn_variants=tuple(KERNELS),word_weight=1.,class_weight=1.):
    if not cnn_variants or len(set(cnn_variants))!=len(cnn_variants) or any(v not in VARIANTS for v in cnn_variants):
        raise ValueError('Choose unique registered CNN variants')
    base=stress_plan(batch_name=batch_name,seeds=seeds,backbones=('GRU',),
        word_weight=word_weight,class_weight=class_weight)
    seed_cases=base['cases'];cases=[]
    for variant in cnn_variants:
        for case in seed_cases:
            name=f'{batch_name}_{variant}_GRU_s{case["seed"]}'
            cnn_config(variant,seed=case['seed'],run_name=name,word_weight=word_weight,class_weight=class_weight)
            cases.append(dict(case,case_id=f'cnn-{variant.lower()}-gru-seed{case["seed"]}',
                run_name=name,cnn_variant=variant,cnn_kernels=kernel_values(variant)))
    base.update(schema='official_gru_cnn_plan_v1',cnn_study=STUDY,
        cnn_variants=list(cnn_variants),cnn_kernels={k:kernel_values(k) for k in cnn_variants},
        cases=cases,total_runs=len(cases),primary_selection='minimum_test_word_mse_exploratory',
        cnn_scope='Same kernel triplet at Unit and Word; depth3 at both; no other architecture change')
    if 'NO_CNN' in cnn_variants:
        base['cnn_scope']='NO_CNN removes both Unit and Word convolution branches; remaining architecture unchanged'
    if 'NO_MHSA' in cnn_variants:
        base['phone_attention_ablation']='NO_MHSA bypasses only Phone-level MHSA; keeps GRU, output dropout/norm and Unit/Word CNN131'
    base.pop('plan_id')
    base['plan_id']=hashlib.sha256(json.dumps(base,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()[:12]
    return base
