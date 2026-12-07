"""Explicit official Train/Test stress matrix; default remains one LSTM seed42."""
import hashlib
import json
from .gop_batch_plan import make_plan as base_plan
from .stress_backbones import stress_backbone_config,stress_features,feature_id


def make_plan(*,batch_name='GOP2500_Stress42',word_weight=1.,class_weight=1.,
              stress_mode='multi_only',adapter_type='mlp',use_reference_stress=True,
              backbones=('BASELINE_LSTM',),seeds=(42,)):
    plan=base_plan(batch_name=batch_name,protocol='train2500_test2500_each_epoch',
        seeds=seeds,backbones=backbones,variants=('Class',),
        word_weight=word_weight,class_on_weight=class_weight)
    config=stress_backbone_config('BASELINE_LSTM',seed=42,word_loss_weight=word_weight,
        class_loss_weight=class_weight,stress_mode=stress_mode,adapter_type=adapter_type,
        use_reference_stress=use_reference_stress)
    if stress_mode=='none':raise ValueError('This study requires learner stress input')
    fid=feature_id(config)
    plan.update(schema='official_gop_stress_plan_v1',stress_mode=stress_mode,adapter_type=adapter_type,
        use_reference_stress=use_reference_stress,stress_features=stress_features(config),feature_id=fid,
        feature_policy='GOP84 + reference phone IDs + learner Stress-LPR + optional canonical reference stress')
    for case in plan['cases']:
        label='LSTM' if case['backbone']=='BASELINE_LSTM' else case['backbone']
        case.update(case_id=f'stress-F{fid}-{case["backbone"].lower()}-seed{case["seed"]}',
            run_name=f'{batch_name}_F{fid}_{label}_s{case["seed"]}')
    plan.pop('plan_id')
    plan['plan_id']=hashlib.sha256(json.dumps(plan,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()[:12]
    return plan
