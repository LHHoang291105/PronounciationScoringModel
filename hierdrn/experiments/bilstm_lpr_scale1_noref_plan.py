"""GOP84/phone IDs + LPR All with unit scale, without reference embedding."""
from dataclasses import replace
from .validation13_plan import config_for

STUDY='validation13_bilstm_lpr_scale1_noref_v1'
NAME='HierDRN_BiLSTM_GOP_LPR_All_Scale1_NoReference_FiveSeeds.ipynb'
SOURCE_TAG='hierdrn-bilstm-lpr-scale1-noref-v1'
BUILDER='scripts/build_bilstm_lpr_scale1_noref_notebook.py'


def validate_case(case):
    expected=dict(features='gop_stress',backbone='BILSTM',posterior_features='lpr',
        sidecar_mode='all_nucleus_tagged',word_weight=1.,class_weight=1.,
        stress_loss_weight=1.,stress_scale=1.,use_reference_stress=False)
    if any(case.get(k)!=v or type(case.get(k)) is not type(v) for k,v in expected.items()):
        raise ValueError('Keep BiLSTM LPR All, scale1, no Reference embedding, Class/Word1/1, alpha1')
    seed=case.get('seed')
    if type(seed) is not int or seed not in (42,43,44,45,46):raise ValueError('Seeds42..46')
    if case.get('case_id')!=f'lpr1-noref-bilstm-seed{seed}':raise ValueError('Use isolated case IDs')


def config_for_case(case):
    validate_case(case)
    return replace(config_for(case),stress_mode='all_nucleus_tagged',stress_scale=1.,
                   use_reference_stress=False)


def make_plan(*,seeds=(42,43,44,45,46)):
    if len(seeds)<2 or len(set(seeds))!=len(seeds):raise ValueError('At least2 unique seeds required')
    cases=[]
    for seed in seeds:
        case=dict(case_id=f'lpr1-noref-bilstm-seed{seed}',features='gop_stress',backbone='BILSTM',
            posterior_features='lpr',sidecar_mode='all_nucleus_tagged',word_weight=1.,class_weight=1.,
            stress_loss_weight=1.,stress_scale=1.,use_reference_stress=False,seed=seed)
        config_for_case(case);cases.append(case)
    return dict(study=STUDY,cases=cases,total_runs=len(cases),seeds=list(seeds),
        stress_weights=[1.],backbones=['BILSTM'],representations=['lpr'],modes=['all_nucleus_tagged'],
        stress_scale=1.,use_reference_stress=False,reference_scale=0.,
        dataset_profile='stress_stratified_v2',epochs=50,batch_size=25,
        optimizer='Adam',learning_rate=.001,optimizer_betas=[.9,.999],optimizer_epsilon=1e-8,
        weight_decay=0.,gradient_clip_norm=1.,lr_schedule='constant',warmup_steps=0,
        loss='ClassCE+(AccuracyMSE+StressMSE+TotalMSE)/3',word_denominator=3,
        word_readout='mean_of_phone_predictions_v1',class_loss_weight=1.,word_loss_weight=1.,
        selection='minimum_validation_mean_word_mse',selection_weighted=False,tie_break='earliest_epoch',
        test_used_for_selection=False,fresh_initialization=True,keep_full_epoch_archives=True,
        cnn_padding_policy='mask_input_and_intermediate_convolutions_v1',prior_test_exploration_disclosed=True)
