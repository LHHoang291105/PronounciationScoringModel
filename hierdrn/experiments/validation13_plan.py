"""Fixed speaker-disjoint validation study; no Test-driven selection."""
import hashlib
import json
import math
from .gop_backbones import gop_backbone_config
from .stress_backbones import stress_backbone_config

STUDY = 'validation13_four_backbones_v1'
SOURCE_TAG = 'hierdrn-validation13-four-v1'
DATA_TAG = 'data-validation13-v1'
RESULT_REPOSITORY = 'LHHoang291105/PronuciationAIResult'
BACKBONES = ('BASELINE_LSTM', 'BILSTM', 'GRU', 'NO_RECURRENT')
FEATURES = ('gop_only', 'gop_stress')


def config_for(case):
    factory = stress_backbone_config if case['features'] == 'gop_stress' else gop_backbone_config
    return factory(case['backbone'], seed=case['seed'], epochs=50, run_name=case['case_id'],
                   word_loss_weight=case['word_weight'], class_loss_weight=case['class_weight'])


def make_plan(*, seeds=(42, 43, 44), features=FEATURES, word_weight=1., class_weight=1., dataset_profile='original13'):
    if dataset_profile not in ('original13','stress_stratified_v2'):
        raise ValueError('Unknown frozen dataset profile')
    if not seeds or len(set(seeds)) != len(seeds) or any(type(s) is not int or s not in (42,43,44) for s in seeds):
        raise ValueError('Choose unique training seeds from 42,43,44')
    if not features or len(set(features)) != len(features) or any(f not in FEATURES for f in features):
        raise ValueError('Choose gop_only, gop_stress, or both')
    if any(type(v) not in (int,float) or not math.isfinite(v) or v <= 0 for v in (word_weight,class_weight)):
        raise ValueError('This CE study needs positive Word and Class weights')
    cases = [dict(case_id=f'{feature}-{backbone.lower()}-seed{seed}', features=feature,
                  backbone=backbone, seed=seed, word_weight=float(word_weight), class_weight=float(class_weight))
             for feature in features for backbone in BACKBONES for seed in seeds]
    result = dict(study=STUDY, protocol='train2240_val260_test2500', seeds=list(seeds),
        features=list(features), backbones=list(BACKBONES), epochs=50, batch_size=25,
        optimizer=dict(type='Adam',lr=.001,weight_decay=0.), selection='minimum_validation_mean_word_mse',
        tie_break='earliest_epoch', test_evaluation='selected_checkpoint_only_after_epoch50',
        split_seed=42, shared_fixed_split=True, cases=cases, total_runs=len(cases),
        report_standard_deviation='sample_ddof1; undefined until at least2 seeds; final requires all requested seeds',
        prior_test_exploration_disclosed=True, result_repository=RESULT_REPOSITORY)
    for case in cases:
        config_for(case)
    if dataset_profile != 'original13':result['dataset_profile']=dataset_profile
    result['plan_id'] = hashlib.sha256(json.dumps(result,sort_keys=True).encode()).hexdigest()[:16]
    return result


def best_entry(entries):
    if not entries:
        raise ValueError('No completed validation epochs')
    if [e['epoch'] for e in entries] != list(range(1,len(entries)+1)):
        raise ValueError('Validation epochs are not contiguous')
    return min(entries, key=lambda e:(e['validation']['word_loss_0_to_2'],e['epoch']))
