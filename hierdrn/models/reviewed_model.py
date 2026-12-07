"""Reviewed optional backbone with one real phone-quality Class linear.

No Phone Accuracy regression head, Prediction linear, fake unit logits or PUR.
Selective fusion retains the documented scalar-source gating interpretation.
"""
import torch
from torch import nn
from hierdrn.config import StressFusionConfig, ReferenceStressFusionConfig
from hierdrn.experiments.reviewed_config import ReviewedConfig
from .input_fusion_encoder import InputFusionEncoder
from .phoneme_level_module import PhonemeLevelModule
from .phoneme_unit_cga_module import PhonemeUnitCGAModule
from .word_level_scoring_module import WordLevelScoringModule


class ReviewedHierDRN(nn.Module):
    def __init__(self, config):
        super().__init__()
        if type(config) is not ReviewedConfig:
            raise ValueError('Expected ReviewedConfig')
        self.config = config
        self.input_encoder = InputFusionEncoder(84, 43, num_layers=config.input_transformer_layers,
            use_phone_embedding=config.use_phone_embedding,
            fusion_use_layernorm=config.input_fusion_use_layernorm,
            fusion_dropout=config.input_fusion_dropout,
            stress_config=StressFusionConfig(enabled=config.stress_mode != 'none',
                stress_mode=config.stress_mode, adapter_type=config.adapter_type, scale=config.stress_scale),
            reference_config=ReferenceStressFusionConfig(config.use_reference_stress, .1))
        self.phoneme_level = PhonemeLevelModule(dropout=config.phone_dropout,
            recurrent_type=config.phone_recurrent_type, use_cat_projection=config.phone_use_cat_projection,
            use_residual=config.phone_use_residual, use_layernorm=config.phone_use_layernorm,
            use_mhsa=config.phone_use_mhsa)
        self.phoneme_unit_cga = PhonemeUnitCGAModule(**config.unit.model_kwargs())
        self.word_level = WordLevelScoringModule(**config.word.model_kwargs(),
            project_before_cga=config.word_project_before_cga)
        self.class_linear = nn.Linear(128, 3) if config.use_class_head else None
        if config.transformer_type == 'dca':
            from .deep_cross_attention import replace_all_transformers
            replace_all_transformers(self)

    def forward_batch(self, batch, *, word_feature_mean=False):
        if type(word_feature_mean) is not bool:
            raise ValueError('word_feature_mean must be bool')
        inputs = batch['inputs']
        pad = inputs['padding_mask']
        valid = inputs['phone_valid_mask']
        if pad.dtype != torch.bool or valid.dtype != torch.bool or not torch.equal(valid, ~pad):
            raise ValueError('Expected True-valid phone mask and opposite padding mask')
        if not valid.any(1).all() or (pad[:, :-1] & valid[:, 1:]).any():
            raise ValueError('Require nonempty right-padded utterances')
        if inputs['audio_features'].shape != (*pad.shape, 84) or inputs['phone_ids'].shape != pad.shape:
            raise ValueError('Expected GOP84 and aligned phone IDs')
        if inputs['phone_ids'].dtype != torch.long or not torch.equal(inputs['phone_ids'] == 0, pad):
            raise ValueError('Phone IDs must use 0 only at padding')
        if ((inputs['phone_ids'][valid] < 4) | (inputs['phone_ids'][valid] > 42)).any():
            raise ValueError('Valid phones cannot use unused vocabulary IDs')
        if not torch.isfinite(inputs['audio_features'][valid]).all():
            raise ValueError('Nonfinite valid GOP')
        kwargs = {}
        if self.config.stress_mode != 'none':
            if batch['stress_mode'] != self.config.stress_mode:
                raise ValueError('Batch stress mode differs')
            kwargs.update(stress_lpr=inputs['stress_lpr'],
                stress_lpr_valid=batch['stress']['stress_lpr_valid'], stress_mode=batch['stress_mode'])
        if self.config.use_reference_stress:
            kwargs.update(reference_stress_ids=inputs['reference_stress_ids'],
                reference_stress_mask=inputs['reference_stress_mask'])
        encoded = self.input_encoder(inputs['audio_features'].masked_fill(pad[..., None], 0),
            inputs['phone_ids'], pad, **kwargs)
        phone = self.phoneme_level(encoded['x1'], pad)
        unit = self.phoneme_unit_cga(encoded['x2'], phone['phn_out'], pad)
        readout = {}
        if word_feature_mean:
            readout = dict(word_mapping=batch['alignment']['phone_to_word'],
                           word_count=len(batch['alignment']['word_keys']))
        word = self.word_level(encoded['X'], encoded['x3'], phone['phn_out'], unit['word_out'],
            phone['phn_strategy_all'], unit['unit_strategy_all'], pad, **readout)
        result = dict(score_seq=word['score_seq'], input=encoded, phoneme=phone,
            phoneme_unit=unit, word=word)
        if word_feature_mean:
            result.update(word_predictions=word['word_predictions'],
                          word_readout='feature_mean_before_linear_v1')
        if self.class_linear is not None:
            result['phone_quality_logits'] = self.class_linear(unit['word_out']).masked_fill(pad[..., None], 0)
        return result


def make_reviewed_model(config):
    """Copy same-shaped shared weights from a fixed reference construction.

    Architecture, dropout and feature options cannot advance shared component
    initialization. Removed/new tensors are reported, not silently loaded.
    """
    if type(config) is not ReviewedConfig:
        raise ValueError('Expected ReviewedConfig')
    from dataclasses import replace
    reference = replace(ReviewedConfig(), seed=config.seed, run_name=config.run_name,
        use_reference_stress=True, stress_mode='multi_only')
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(config.seed)
        anchor = ReviewedHierDRN(reference)
        torch.random.default_generator.manual_seed(config.seed + 19019)
        model = ReviewedHierDRN(config)
    source = anchor.state_dict()
    state = model.state_dict()
    copied, initialized = [], []
    for k, v in state.items():
        if k in source and source[k].shape == v.shape:
            state[k] = source[k].clone()
            copied.append(k)
        else:
            initialized.append(k)
    model.load_state_dict(state, strict=True)
    return model, dict(copied=copied, initialized=initialized,
        absent=sorted(set(source) - set(state)), scheme='fixed_reference_common_tensors_v1')
