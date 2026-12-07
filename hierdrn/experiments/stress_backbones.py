"""Controlled existing backbones with optional learner/reference stress inputs."""
from dataclasses import replace
import hashlib
import json
from .gop_backbones import gop_backbone_config


STUDY = 'gop_stress_backbones_v1'
SOURCE_TAG = 'gop-stress-backbones-v1'


def stress_features(config):
    return dict(stress_mode=config.stress_mode,
        adapter_type=config.adapter_type if config.stress_mode != 'none' else None,
        reference_stress_enabled=config.use_reference_stress,
        stress_scale=.1, reference_scale=.1, hidden_dimension=128)


def feature_id(config):
    return hashlib.sha256(json.dumps(stress_features(config), sort_keys=True,
        separators=(',', ':')).encode()).hexdigest()[:8]


def stress_backbone_config(backbone='BASELINE_LSTM', *, seed=42, epochs=50,
        run_name='', word_loss_weight=1., class_loss_weight=1.,
        stress_mode='multi_only', adapter_type='mlp', use_reference_stress=True):
    base = gop_backbone_config(backbone, seed=seed, epochs=epochs, run_name=run_name,
        word_loss_weight=word_loss_weight, class_loss_weight=class_loss_weight)
    # ReviewedConfig validates enum types, feature combinations and strict bools.
    config = replace(base, stress_mode=stress_mode, adapter_type=adapter_type,
        use_reference_stress=use_reference_stress)
    if not run_name:
        loss_id = hashlib.sha256(json.dumps([float(word_loss_weight), float(class_loss_weight)],
            separators=(',', ':')).encode()).hexdigest()[:8]
        config = replace(config, run_name=f'GOP_S_{backbone}_s{seed}_F{feature_id(config)}_L{loss_id}')
    return config
