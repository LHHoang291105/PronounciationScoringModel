"""Three-seed LR-only ablation on the frozen speaker-disjoint V2 split."""
import math
from copy import deepcopy

STUDY = 'validation13_bilstm_lpr_lr_warmup_decay_v1'
TAG = 'hierdrn-bilstm-lpr-warmup-decay-v1'
NAME = 'HierDRN_BiLSTM_LPR_All_Class1_Word1_LRWarmupDecay_ThreeSeeds.ipynb'
BUILDER = 'scripts/build_bilstm_lpr_lr_notebook.py'
SELECTION = 'maximum_validation_word_stress_pcc'
SCHEDULE = dict(schema='linear_step_warmup_epoch_decay_v1', base_lr=.001,
                warmup_steps=100, milestones=[20,25,30,35,40,45], gamma=.5)


def lr_at(step, epoch):
    """1-based optimizer update and epoch; decay applies AFTER a milestone epoch."""
    if type(step) is not int or step < 1 or type(epoch) is not int or not 1 <= epoch <= 50:
        raise ValueError('Require positive update and epoch1..50')
    return .001 * min(step / 100, 1.) * .5 ** sum(epoch > m for m in SCHEDULE['milestones'])


def schedule_state(steps, epochs):
    if type(steps) is not int or steps < 0 or type(epochs) is not int or not 0 <= epochs <= 50:
        raise ValueError('Invalid durable LR position')
    if (epochs == 0) != (steps == 0):
        raise ValueError('Epoch/update position differs')
    return dict(policy=deepcopy(SCHEDULE), completed_steps=steps, completed_epochs=epochs,
                last_used_lr=None if not steps else lr_at(steps, epochs))


def make_plan():
    cases = [dict(case_id=f'lrwarmup-bilstm-lpr-all-seed{s}', features='gop_stress',
                  backbone='BILSTM', seed=s, word_weight=1., class_weight=1.,
                  posterior_features='lpr', sidecar_mode='all_nucleus_tagged') for s in (42,43,44)]
    return dict(study=STUDY, cases=cases, total_runs=3, seeds=[42,43,44], backbones=['BILSTM'],
                representations=['lpr'], modes=['all_nucleus_tagged'], epochs=50, batch_size=25,
                dataset_profile='stress_stratified_v2', protocol='train2240_val260_test2500',
                loss='ClassCE+(AccuracyMSE+StressMSE+TotalMSE)/3', stress_loss_alpha=1,
                class_weight=1., word_weight=1., optimizer=dict(type='Adam',betas=[.9,.999],
                eps=1e-8,weight_decay=0.), lr_schedule=deepcopy(SCHEDULE), gradient_clip_norm=1.,
                selection=SELECTION, tie_break='earliest_epoch', fixed_reference_epoch=50,
                fresh_initialization=True, test_used_for_selection=False,
                cnn_padding_policy='mask_input_and_intermediate_convolutions_v1',
                word_readout='mean_of_phone_predictions_v1')


def best_entry(entries):
    if not entries or [e['epoch'] for e in entries] != list(range(1,len(entries)+1)):
        raise ValueError('Need contiguous completed validation epochs')
    candidates=[]
    for e in entries:
        value=e['validation']['word']['stress']
        pcc=value.get('pcc')
        if value.get('pcc_defined',pcc is not None) and isinstance(pcc,(float,int)) and math.isfinite(pcc):
            candidates.append(e)
    if not candidates:
        raise ValueError('All Validation Stress PCC values are undefined')
    return min(candidates,key=lambda e:(-e['validation']['word']['stress']['pcc'],e['epoch']))
