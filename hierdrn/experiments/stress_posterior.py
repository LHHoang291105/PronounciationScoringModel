"""Separate posterior representation study on the unchanged frozen V2 split."""
import hashlib
import json

STUDY='validation13_stress_posterior_v1'
SOURCE_TAG='hierdrn-validation13-stress-lpp-v1'
DATA_TAG='data-validation13-stress-stratified-v2'
BACKBONES=('BASELINE_LSTM','BILSTM','GRU','NO_RECURRENT')
NAME='HierDRN_StressLPP_LPR_Train2240_Val260_Test2500_FourBackbones_ThreeSeeds.ipynb'


def make_plan(*,representations=('lpp_lpr',),modes=('all_nucleus_tagged',)):
    if not representations or len(set(representations))!=len(representations) or any(x not in ('lpr','lpp_lpr') for x in representations):
        raise ValueError('Choose unique lpr/lpp_lpr representations')
    if not modes or len(set(modes))!=len(modes) or any(x not in ('multi_only','all_nucleus_tagged') for x in modes):
        raise ValueError('Choose unique multi_only/all_nucleus_tagged modes')
    cases=[]
    for representation in representations:
        for mode in modes:
            for backbone in BACKBONES:
                for seed in (42,43,44):
                    key=f'{representation}-'+('multi' if mode=='multi_only' else 'all')+f'-{backbone.lower()}-seed{seed}'
                    cases.append(dict(case_id=key,features='gop_stress',backbone=backbone,seed=seed,
                        word_weight=1.,class_weight=1.,posterior_features=representation,sidecar_mode=mode))
    plan=dict(study=STUDY,dataset_profile='stress_stratified_v2',protocol='train2240_val260_test2500',
        representations=list(representations),modes=list(modes),seeds=[42,43,44],backbones=list(BACKBONES),
        cases=cases,total_runs=len(cases),epochs=50,selection='minimum_validation_mean_word_mse',
        tie_break='earliest_epoch',test_used_for_selection=False,loss_weights=dict(word=1.,classification=1.),
        optimizer=dict(type='Adam',lr=.001,weight_decay=0.),fresh_initialization=True,
        stress_scale=.1,reference_scale=.1,report_standard_deviation='sample_ddof1_all3seeds')
    plan['plan_id']=hashlib.sha256(json.dumps(plan,sort_keys=True).encode()).hexdigest()[:16]
    return plan
