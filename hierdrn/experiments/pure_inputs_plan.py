"""Two explicitly named inputs; neither has phone or reference embeddings."""
from dataclasses import replace
from .gop_backbones import gop_backbone_config

STUDY='validation13_bilstm_pure_inputs_v1'
NAME='HierDRN_BiLSTM_PureGOP_vs_GOP_LPR_NoEmbeddings_FiveSeeds.ipynb'
SOURCE_TAG='hierdrn-bilstm-pure-gop-lpr-noemb-v1'
BUILDER='scripts/build_pure_inputs_notebook.py'
MODES=('gop','gop_lpr')


def validate_case(case):
    mode=case.get('input_mode')
    if mode not in MODES:raise ValueError('Choose pure GOP or GOP+Stress-LPR')
    expected=dict(features='gop_only' if mode=='gop' else 'gop_stress',backbone='BILSTM',
        word_weight=1.,class_weight=1.,stress_loss_weight=1.,
        stress_scale=0. if mode=='gop' else 1.,use_reference_stress=False,use_phone_embedding=False)
    if any(case.get(k)!=v or type(case.get(k)) is not type(v) for k,v in expected.items()):
        raise ValueError('Keep declared pure inputs: no embeddings, alpha1, Class/Word1/1')
    seed=case.get('seed')
    if type(seed) is not int or seed not in (42,43,44,45,46):raise ValueError('Seeds42..46')
    if case.get('case_id')!=f'pure-{mode}-bilstm-seed{seed}':raise ValueError('Use isolated pure-input IDs')


def config_for_case(case):
    validate_case(case)
    cfg=gop_backbone_config('BILSTM',seed=case['seed'],epochs=50,run_name=case['case_id'],
        word_loss_weight=1.,class_loss_weight=1.)
    return replace(cfg,use_phone_embedding=False,use_reference_stress=False,
        stress_mode='none' if case['input_mode']=='gop' else 'all_nucleus_tagged',
        stress_scale=case['stress_scale'])


def make_plan(*,seeds=(42,43,44,45,46),input_modes=MODES):
    if len(seeds)<2 or len(set(seeds))!=len(seeds):raise ValueError('At least2 unique seeds required')
    if not input_modes or len(set(input_modes))!=len(input_modes) or any(m not in MODES for m in input_modes):
        raise ValueError('Unique registered input modes required')
    cases=[]
    for mode in input_modes:
        for seed in seeds:
            c=dict(case_id=f'pure-{mode}-bilstm-seed{seed}',input_mode=mode,
                features='gop_only' if mode=='gop' else 'gop_stress',backbone='BILSTM',
                word_weight=1.,class_weight=1.,stress_loss_weight=1.,
                stress_scale=0. if mode=='gop' else 1.,use_reference_stress=False,use_phone_embedding=False,seed=seed)
            config_for_case(c);cases.append(c)
    return dict(study=STUDY,cases=cases,total_runs=len(cases),seeds=list(seeds),input_modes=list(input_modes),
        stress_weights=[1.],backbones=['BILSTM'],use_phone_embedding=False,use_reference_stress=False,
        declared_inputs={'gop':['GOP84'],'gop_lpr':['GOP84','Wang2LPR_All_MLP_scale1']},
        dataset_profile='stress_stratified_v2',epochs=50,batch_size=25,
        optimizer='Adam',learning_rate=.001,optimizer_betas=[.9,.999],optimizer_epsilon=1e-8,
        weight_decay=0.,gradient_clip_norm=1.,lr_schedule='constant',warmup_steps=0,
        loss='ClassCE+(AccuracyMSE+StressMSE+TotalMSE)/3',word_denominator=3,
        word_readout='mean_of_phone_predictions_v1',class_loss_weight=1.,word_loss_weight=1.,
        selection='minimum_validation_mean_word_mse',selection_weighted=False,tie_break='earliest_epoch',
        test_used_for_selection=False,fresh_initialization=True,keep_full_epoch_archives=True,
        cnn_padding_policy='mask_input_and_intermediate_convolutions_v1',prior_test_exploration_disclosed=True)
