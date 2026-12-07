"""Instructor-requested Stress-alpha ablation; reuse the existing BiLSTM model."""
from hierdrn.experiments.stress_loss_plan import make_plan as original_plan
from hierdrn.experiments.stress_loss_plan import validate_case as original_validate

STUDY = 'validation13_bilstm_lpr_stress_alpha_paddingfix_v1'
NAME = 'HierDRN_BiLSTM_LPR_All_StressAlpha_CNNPaddingFix_FiveSeeds.ipynb'
SOURCE_TAG = 'hierdrn-bilstm-lpr-stress-alpha-paddingfix-v1'
BUILDER = 'scripts/build_bilstm_lpr_stress_alpha_notebook.py'


def validate_case(case):
    original_validate(case)
    alpha = f"{case['stress_loss_weight']:g}".replace('.', 'p')
    if case['case_id'] != f"teacher-sw{alpha}-bilstm-lpr-all-seed{case['seed']}":
        raise ValueError('Use the isolated instructor Stress-alpha case IDs')


def make_plan(*, stress_weights=(1., 1.5, 2.), seeds=(42, 43, 44, 45, 46)):
    plan = original_plan(stress_weights=stress_weights, seeds=seeds)
    plan['study'] = STUDY
    for case in plan['cases']:
        alpha = f"{case['stress_loss_weight']:g}".replace('.', 'p')
        case['case_id'] = f"teacher-sw{alpha}-bilstm-lpr-all-seed{case['seed']}"
        validate_case(case)
    plan.update(
        cnn_padding_policy='mask_input_and_intermediate_convolutions_v1',
        word_readout='mean_of_phone_predictions_v1',
        optimizer_betas=[.9, .999], optimizer_epsilon=1e-8,
        gradient_clip_norm=1., lr_schedule='constant', warmup_steps=0,
        class_loss_weight=1., word_loss_weight=1.,
        baseline_alpha=1., keep_full_epoch_archives=True,
        prior_test_exploration_disclosed=True,
    )
    return plan
