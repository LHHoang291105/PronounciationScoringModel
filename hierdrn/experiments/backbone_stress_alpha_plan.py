"""Three additional recurrent backbones, paired with the completed BiLSTM study."""
from copy import deepcopy
from hierdrn.experiments.bilstm_lpr_stress_alpha_plan import make_plan as bilstm_plan
from hierdrn.experiments.stress_loss_plan import validate_case as original_validate

STUDY = 'validation13_backbone_lpr_stress_alpha_v1'
SOURCE_TAG = 'hierdrn-lpr-stress-alpha-backbones-v1'
BUILDER = 'scripts/build_backbone_stress_alpha_notebooks.py'
BACKBONES = ('BASELINE_LSTM', 'GRU', 'NO_RECURRENT')
LABELS = {'BASELINE_LSTM': 'LSTM', 'GRU': 'GRU', 'NO_RECURRENT': 'NO_RECURRENT'}
NOTEBOOKS = {b: f'HierDRN_{LABELS[b]}_LPR_All_StressAlpha_CNNPaddingFix_FiveSeeds.ipynb' for b in BACKBONES}


def validate_case(case):
    if case.get('backbone') not in BACKBONES:
        raise ValueError('Choose LSTM, GRU or NO_RECURRENT; retain completed BiLSTM separately')
    original_validate(dict(case, backbone='BILSTM'))
    alpha = f"{case['stress_loss_weight']:g}".replace('.', 'p')
    expected = f"backbone-sw{alpha}-{case['backbone'].lower()}-lpr-all-seed{case['seed']}"
    if case['case_id'] != expected:
        raise ValueError('Use isolated backbone Stress-alpha IDs')


def make_plan(*, backbones=BACKBONES, stress_weights=(1., 1.5, 2.), seeds=(42, 43, 44, 45, 46)):
    if not backbones or len(set(backbones)) != len(backbones) or any(b not in BACKBONES for b in backbones):
        raise ValueError('Choose unique supported backbones')
    template = bilstm_plan(stress_weights=stress_weights, seeds=seeds)
    plan = {k: deepcopy(v) for k, v in template.items() if k != 'cases'}
    cases = []
    for backbone in backbones:
        for old in template['cases']:
            case = dict(old, backbone=backbone)
            alpha = f"{case['stress_loss_weight']:g}".replace('.', 'p')
            case['case_id'] = f"backbone-sw{alpha}-{backbone.lower()}-lpr-all-seed{case['seed']}"
            validate_case(case)
            cases.append(case)
    plan.update(study=STUDY, backbones=list(backbones), cases=cases, total_runs=len(cases))
    return plan
