"""GOP plus learner/reference stress, CE supervision, all7backbones x3seeds."""
import hashlib
import json
from .gop_batch_plan import make_plan as base_plan
from .gop_backbones import BACKBONES
from .stress_backbones import stress_backbone_config,stress_features,feature_id


def make_plan(*,batch_name='GOP_Stress_CE',seeds=(42,43,44),backbones=BACKBONES,
              word_weight=1.,class_weight=1.,stress_mode='multi_only',adapter_type='mlp',
              use_reference_stress=True,protocol='train2000_val500'):
    if protocol!='train2000_val500':raise ValueError('Stress batch uses frozen Train2000/Validation500')
    plan=base_plan(batch_name=batch_name,protocol=protocol,seeds=seeds,backbones=backbones,
        word_weight=word_weight,class_on_weight=class_weight)
    config=stress_backbone_config(plan['backbones'][0],word_loss_weight=word_weight,class_loss_weight=class_weight,
        stress_mode=stress_mode,adapter_type=adapter_type,use_reference_stress=use_reference_stress)
    fid=feature_id(config)
    cases=[dict(c) for c in plan['cases'] if c['class_enabled']]
    for case in cases:
        case['case_id']=f'stress-F{fid}-{case["backbone"].lower()}-seed{case["seed"]}'
        case['run_name']=f'{batch_name}_{case["backbone"]}_s{case["seed"]}'
    plan.update(schema='gop_stress_batch_plan_v1',stress_mode=stress_mode,adapter_type=adapter_type,
        use_reference_stress=use_reference_stress,stress_features=stress_features(config),feature_id=fid,
        variants=['ClassCE'],cases=cases,total_runs=len(cases),
        feature_policy='GOP84 plus reference phone IDs plus configured learner/reference stress; frozen sidecars')
    plan.pop('plan_id')
    plan['plan_id']=hashlib.sha256(json.dumps(plan,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()[:12]
    return plan
