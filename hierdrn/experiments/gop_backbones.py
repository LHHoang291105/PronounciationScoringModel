"""Seven controlled GOP-only backbones; one change relative to BASELINE_LSTM.

Features/backbone controls stay registered. Loss weights are explicit study
parameters; compare backbones at the same pair of weights.
"""
from dataclasses import replace
from types import MappingProxyType
import hashlib
import json
from .reviewed_config import ReviewedConfig


BACKBONES = (
    'BASELINE_LSTM', 'BILSTM', 'GRU', 'CNN_K5',
    'NO_RECURRENT', 'NO_CNN', 'NO_GATES',
)
DESCRIPTIONS = MappingProxyType({
    'BASELINE_LSTM': 'LSTM + Conv1d kernel3 + feature gates',
    'BILSTM': 'Only phone recurrent becomes BiLSTM (64 per direction)',
    'GRU': 'Only phone recurrent becomes unidirectional GRU128',
    'CNN_K5': 'Only the middle Conv1d kernel becomes5 at unit AND word CGA',
    'NO_RECURRENT': 'Only recurrent is removed; phone MHSA remains',
    'NO_CNN': 'Convolution branches removed at unit AND word CGA',
    'NO_GATES': 'Feature gates removed at unit AND word CGA; cross-attention remains',
})


def gop_backbone_config(backbone='BASELINE_LSTM', *, seed=42, epochs=50, run_name='',
                        word_loss_weight=.8, class_loss_weight=.2):
    if type(backbone) is not str or backbone not in BACKBONES:
        raise ValueError('Choose exactly one registered GOP backbone')
    if type(run_name) is not str:
        raise ValueError('RUN_NAME must be a string; empty means automatic')
    # Validate weights before constructing an automatic name. A weight hash
    # keeps distinct loss experiments apart, including very small float changes.
    import math
    for value in (word_loss_weight, class_loss_weight):
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError('Loss weights must be finite nonnegative numbers')
    if word_loss_weight <= 0:
        raise ValueError('Word loss weight must be positive')
    loss_hash = hashlib.sha256(json.dumps([float(word_loss_weight), float(class_loss_weight)],
        separators=(',', ':')).encode()).hexdigest()[:8]
    base = ReviewedConfig(seed=seed, epochs=epochs,
        run_name=run_name or f'GOP_{backbone}_seed{seed}_L{loss_hash}',
        stress_mode='none', use_reference_stress=False,
        use_class_head=class_loss_weight > 0, word_loss_weight=word_loss_weight,
        class_loss_weight=class_loss_weight)
    if backbone in ('BILSTM', 'GRU', 'NO_RECURRENT'):
        return replace(base, phone_recurrent_type={
            'BILSTM': 'bilstm', 'GRU': 'gru', 'NO_RECURRENT': 'none'}[backbone])
    if backbone == 'CNN_K5':
        return replace(base, unit=replace(base.unit, cnn_kernel_size=5),
            word=replace(base.word, cnn_kernel_size=5))
    if backbone == 'NO_CNN':
        return replace(base, unit=replace(base.unit, use_cnn=False),
            word=replace(base.word, use_cnn=False))
    if backbone == 'NO_GATES':
        return replace(base, unit=replace(base.unit, use_gates=False),
            word=replace(base.word, use_gates=False))
    return base
