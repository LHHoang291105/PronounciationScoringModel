"""Exactly three fresh GRU/stress/CNN131 runs with all encoder stacks DCA."""
from dataclasses import replace
import hashlib
import json
from .official_cnn_plan import cnn_config, make_plan as cnn_plan

STUDY='official_gru_dca_all_v1'
SOURCE_TAG='hierdrn-official-gru-dca-all-v1'
DCA_SPEC=dict(version='grnv3_fig3_split_qkv_fig4_encoder_v1',
    scopes=['input_encoder','phoneme_unit_cga','word_level'],depths=[2,3,3],
    history='input_and_all_raw_residual_block_contributions',
    routing='relu_per_feature_bias_plus_input_dependent_projection_of_layernorm_history',
    qkv='three_independent_GRNv3_routers',output='GRNv3_full_history',
    attention='bidirectional_with_padding_mask',paper='https://arxiv.org/abs/2502.06785')


def dca_config(*,seed=42,run_name='',word_weight=1.,class_weight=1.):
    return replace(cnn_config('K131',seed=seed,run_name=run_name,
        word_weight=word_weight,class_weight=class_weight),transformer_type='dca')


def make_plan(*,batch_name='GOP2500_GRU_DCA_All',seeds=(42,43,44),word_weight=1.,class_weight=1.):
    plan=cnn_plan(batch_name=batch_name,seeds=seeds,cnn_variants=('K131',),
                  word_weight=word_weight,class_weight=class_weight)
    plan.update(schema='official_gru_dca_plan_v1',dca_study=STUDY,dca_spec=DCA_SPEC.copy())
    for case in plan['cases']:
        name=f'{batch_name}_s{case["seed"]}'
        dca_config(seed=case['seed'],run_name=name,word_weight=word_weight,class_weight=class_weight)
        case.update(case_id=f'dca-all-gru-seed{case["seed"]}',run_name=name)
    plan.pop('plan_id')
    plan['plan_id']=hashlib.sha256(json.dumps(plan,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()[:12]
    return plan
