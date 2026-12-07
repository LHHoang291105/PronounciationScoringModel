"""Phone-MSE training: original full Class architecture, seven backbones x3seeds."""
import hashlib
import json
from .gop_batch_plan import make_plan as ce_plan
from .gop_backbones import BACKBONES


def make_plan(*,batch_name='GOP_PhoneMSE',seeds=(42,43,44),backbones=BACKBONES,
              word_weight=1.,phone_mse_weight=1.,protocol='train2000_val500'):
    if protocol!='train2000_val500':raise ValueError('Phone MSE v1 uses frozen Train2000/Validation500')
    plan=ce_plan(batch_name=batch_name,protocol=protocol,seeds=seeds,backbones=backbones,
        word_weight=word_weight,class_on_weight=phone_mse_weight)
    cases=[dict(c) for c in plan['cases'] if c['class_enabled']]
    for case in cases:
        case['case_id']='phonemse-'+case['backbone'].lower()+'-seed'+str(case['seed'])
        case['run_name']=f'{batch_name}_{case["backbone"]}_s{case["seed"]}'
    plan.update(schema='gop_phone_mse_plan_v1',phone_supervision='mse_class_expectation',
        variants=['PhoneMSE'],cases=cases,total_runs=len(cases),ce_training_weight=0.)
    plan.pop('plan_id')
    plan['plan_id']=hashlib.sha256(json.dumps(plan,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()[:12]
    return plan
