"""Two isolated Word-feature-mean studies; alpha1/1.5/2 x seeds42..46."""
import math
from .validation13_plan import config_for

STUDY = 'validation13_bilstm_lpr_word_feature_mean_v1'
SOURCE_TAG = 'hierdrn-bilstm-lpr-word-feature-mean-v3'
BUILDER = 'scripts/build_word_feature_mean_notebooks.py'
READOUT = 'feature_mean_before_linear_v1'
MODES = {'c02w08_sum': (.2, .8, 'sum', 1),
         'c1w1_mean3': (1., 1., 'mean3', 3)}
NAMES = {
    'c02w08_sum': 'HierDRN_BiLSTM_LPR_All_WordFeatureMean_SUM_Class02_Word08_FiveSeeds.ipynb',
    'c1w1_mean3': 'HierDRN_BiLSTM_LPR_All_WordFeatureMean_Mean3_Class1_Word1_FiveSeeds.ipynb',
}


def formula(mode):
    if mode not in MODES: raise ValueError('Choose c02w08_sum or c1w1_mean3')
    return ('0.2*ClassCE + 0.8*(AccuracyMSE + alpha*StressMSE + TotalMSE)' if mode == 'c02w08_sum'
            else 'ClassCE + (AccuracyMSE + alpha*StressMSE + TotalMSE)/3')


def validate_case(case):
    mode = case.get('loss_mode')
    if mode not in MODES: raise ValueError('Unknown feature-mean loss mode')
    cw, ww, reduction, denominator = MODES[mode]
    expected = dict(features='gop_stress', backbone='BILSTM', posterior_features='lpr',
        sidecar_mode='all_nucleus_tagged', class_weight=cw, word_weight=ww,
        word_reduction=reduction, word_loss_denominator=denominator, word_readout=READOUT)
    if any(case.get(k) != v for k, v in expected.items()):
        raise ValueError('Keep BiLSTM LPR All and the selected readout/objective')
    a, s = case.get('stress_loss_weight'), case.get('seed')
    if type(a) not in (int,float) or not math.isfinite(a) or a not in (1.,1.5,2.):
        raise ValueError('Stress weights:1/1.5/2')
    if type(s) is not int or s not in (42,43,44,45,46): raise ValueError('Seeds42..46')
    wanted = f'wfm-{mode}-sw{a:g}-s{s}'.replace('1.5','1p5')
    if case.get('case_id') != wanted: raise ValueError('Case ID differs from mode/alpha/seed')


def make_plan(*, mode, stress_weights=(1.,1.5,2.), seeds=(42,43,44,45,46)):
    formula(mode)
    if not stress_weights or len(set(stress_weights)) != len(stress_weights):
        raise ValueError('Unique alpha required')
    if len(seeds)<2 or len(set(seeds)) != len(seeds): raise ValueError('At least2 unique seeds required')
    cw, ww, reduction, denominator = MODES[mode]
    cases = []
    for a in stress_weights:
        for s in seeds:
            c = dict(case_id=f'wfm-{mode}-sw{a:g}-s{s}'.replace('1.5','1p5'),
                loss_mode=mode, features='gop_stress', backbone='BILSTM', posterior_features='lpr',
                sidecar_mode='all_nucleus_tagged', class_weight=cw, word_weight=ww,
                word_reduction=reduction, word_loss_denominator=denominator,
                word_readout=READOUT, stress_loss_weight=a, seed=s)
            validate_case(c); config_for(c); cases.append(c)
    return dict(study=STUDY, loss_mode=mode, word_readout=READOUT, cases=cases,
        total_runs=len(cases), seeds=list(seeds), stress_weights=list(stress_weights),
        backbones=['BILSTM'], representations=['lpr'], modes=['all_nucleus_tagged'],
        word_reduction=reduction, class_loss_weight=cw, word_loss_weight=ww,
        word_denominator=denominator, loss=formula(mode), dataset_profile='stress_stratified_v2',
        epochs=50, batch_size=25, optimizer='Adam', learning_rate=.001, weight_decay=0.,
        selection='minimum_validation_mean_word_mse', selection_weighted=False,
        tie_break='earliest_epoch', test_used_for_selection=False, fresh_initialization=True)
