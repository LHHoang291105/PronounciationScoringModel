"""BiLSTM LPR All, Class/Word .2/.8, separate SUM and fixed /3 studies."""
import math

STUDY='validation13_bilstm_lpr_loss_028_reductions_v1'
SOURCE_TAG='hierdrn-bilstm-lpr-c02-w08-reductions-v1'
BUILDER='scripts/build_bilstm_lpr_loss_028_notebooks.py'
NAMES={r:f'HierDRN_BiLSTM_LPR_All_StressLoss_{label}_Class02_Word08_FiveSeeds.ipynb'
    for r,label in (('mean3','Mean3'),('sum','SUM'))}


def formula(reduction):
    if reduction not in NAMES:raise ValueError('Choose mean3 or sum')
    return '0.2*ClassCE + 0.8*(AccuracyMSE + alpha*StressMSE + TotalMSE)'+('/3' if reduction=='mean3' else '')


def validate_case(case):
    reduction=case.get('word_reduction')
    if reduction not in NAMES:raise ValueError('Choose mean3 or sum')
    expected=dict(features='gop_stress',backbone='BILSTM',posterior_features='lpr',
        sidecar_mode='all_nucleus_tagged',word_weight=.8,class_weight=.2,
        word_loss_denominator=3 if reduction=='mean3' else 1)
    if any(case.get(k)!=v for k,v in expected.items()):raise ValueError('Keep BiLSTM LPR All and Class/Word0.2/0.8')
    alpha=case.get('stress_loss_weight')
    if type(alpha) not in (int,float) or not math.isfinite(alpha) or alpha not in (1.,1.5,2.):
        raise ValueError('Stress weights: 1/1.5/2')
    if type(case.get('seed')) is not int or case['seed'] not in (42,43,44,45,46):raise ValueError('Seeds42..46')


def make_plan(*,reduction='mean3',stress_weights=(1.,1.5,2.),seeds=(42,43,44,45,46)):
    formula(reduction)
    if not stress_weights or len(set(stress_weights))!=len(stress_weights):raise ValueError('Unique Stress weights required')
    if len(seeds)<2 or len(set(seeds))!=len(seeds):raise ValueError('At least two unique seeds for sample SD')
    cases=[]
    for alpha in stress_weights:
        for seed in seeds:
            alpha_id=f'{alpha:g}'.replace('.','p')
            case=dict(case_id=f'c02w08-{reduction}-sw{alpha_id}-bilstm-lpr-all-s{seed}',
                features='gop_stress',backbone='BILSTM',posterior_features='lpr',sidecar_mode='all_nucleus_tagged',
                word_reduction=reduction,word_loss_denominator=3 if reduction=='mean3' else 1,
                seed=seed,word_weight=.8,class_weight=.2,stress_loss_weight=alpha)
            validate_case(case);cases.append(case)
    return dict(study=STUDY,cases=cases,total_runs=len(cases),seeds=list(seeds),stress_weights=list(stress_weights),
        backbones=['BILSTM'],representations=['lpr'],modes=['all_nucleus_tagged'],
        word_reduction=reduction,word_denominator=3 if reduction=='mean3' else 1,
        class_loss_weight=.2,word_loss_weight=.8,loss=formula(reduction),dataset_profile='stress_stratified_v2',
        epochs=50,batch_size=25,optimizer='Adam',learning_rate=.001,weight_decay=0.,
        selection='minimum_validation_mean_word_mse',selection_weighted=False,tie_break='earliest_epoch',
        test_used_for_selection=False,fresh_initialization=True)
