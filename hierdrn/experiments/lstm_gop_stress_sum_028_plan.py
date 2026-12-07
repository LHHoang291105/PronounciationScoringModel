"""Controlled LSTM GOP-only SUM study; fixed split and selection criterion."""
import math

STUDY='validation13_lstm_gop_stress_sum_028_v1'
NAME='HierDRN_LSTM_GOPOnly_StressLoss_SUM_Class02_Word08_FiveSeeds.ipynb'
SOURCE_TAG='hierdrn-lstm-gop-stress-sum-c02-w08-v1'


def validate_case(case):
    expected=dict(features='gop_only',backbone='BASELINE_LSTM',word_loss_denominator=1,word_weight=.8,class_weight=.2)
    if any(case.get(k)!=v for k,v in expected.items()):raise ValueError('Keep LSTM GOP-only SUM, Word/Class 0.8/0.2')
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
            case=dict(case_id=f'c02w08-stresssumw{alpha_id}-lstm-gop-seed{seed}',features='gop_only',
                backbone='BASELINE_LSTM',word_loss_denominator=1,
                seed=seed,word_weight=.8,class_weight=.2,stress_loss_weight=alpha)
            validate_case(case);cases.append(case)
    return dict(study=STUDY,cases=cases,total_runs=len(cases),seeds=list(seeds),
        stress_weights=list(stress_weights),backbones=['BASELINE_LSTM'],input_features=['GOP84','reference_phoneme_ids'],dataset_profile='stress_stratified_v2',epochs=50,
        optimizer='Adam',learning_rate=.001,weight_decay=0.,batch_size=25,class_loss_weight=.2,word_loss_weight=.8,
        loss='0.2*ClassCE+0.8*(AccuracyMSE+alpha*StressMSE+TotalMSE)',word_denominator=1,
        selection='minimum_validation_mean_word_mse',selection_weighted=False,
        tie_break='earliest_epoch',test_used_for_selection=False,fresh_initialization=True)
