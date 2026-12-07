"""Controlled BiLSTM + LPR All study; fixed split and selection criterion."""
import math

STUDY='validation13_bilstm_lpr_sum11_github_v1'
NAME='HierDRN_BiLSTM_LPR_All_StressLoss_SUM_Class1_Word1_FiveSeeds_NoDrive.ipynb'
SOURCE_TAG='hierdrn-bilstm-lpr-sum11-github-resume-v1'


def validate_case(case):
    expected=dict(features='gop_stress',backbone='BILSTM',posterior_features='lpr',
        sidecar_mode='all_nucleus_tagged',word_weight=1.,class_weight=1.,word_reduction='sum',word_loss_denominator=1)
    if any(case.get(k)!=v for k,v in expected.items()):raise ValueError('Keep BiLSTM + LPR All, Word/Class 1/1')
    alpha=case.get('stress_loss_weight')
    if type(alpha) not in (int,float) or not math.isfinite(alpha) or alpha not in (1.,1.5,2.):
        raise ValueError('Stress weight must be 1, 1.5 or 2')
    if type(case.get('seed')) is not int or case['seed'] not in (42,43,44,45,46):
        raise ValueError('Training seeds: 42 through 46')


def make_plan(*,stress_weights=(1.,1.5,2.),seeds=(42,43,44,45,46)):
    if not stress_weights or len(set(stress_weights))!=len(stress_weights):raise ValueError('Unique stress weights required')
    if len(seeds)<2 or len(set(seeds))!=len(seeds):raise ValueError('At least two unique seeds required for sample SD')
    cases=[]
    for alpha in stress_weights:
        for seed in seeds:
            alpha_id=f'{alpha:g}'.replace('.','p')
            case=dict(case_id=f'gh-c1w1-sum-sw{alpha_id}-bilstm-lpr-all-seed{seed}',features='gop_stress',
                backbone='BILSTM',posterior_features='lpr',sidecar_mode='all_nucleus_tagged',
                seed=seed,word_weight=1.,class_weight=1.,word_reduction='sum',word_loss_denominator=1,stress_loss_weight=alpha)
            validate_case(case);cases.append(case)
    return dict(study=STUDY,cases=cases,total_runs=len(cases),seeds=list(seeds),
        stress_weights=list(stress_weights),backbones=['BILSTM'],representations=['lpr'],
        modes=['all_nucleus_tagged'],dataset_profile='stress_stratified_v2',epochs=50,
        optimizer='Adam',learning_rate=.001,weight_decay=0.,batch_size=25,
        loss='ClassCE+AccuracyMSE+alpha*StressMSE+TotalMSE',word_denominator=1,word_reduction='sum',class_loss_weight=1.,word_loss_weight=1.,
        selection='minimum_validation_mean_word_mse',selection_weighted=False,
        tie_break='earliest_epoch',test_used_for_selection=False,fresh_initialization=True,storage='Colab_local_plus_GitHub_each_completed_epoch')
