"""Reuse reviewed data/model/training with separate stress-study identity."""
from hierdrn.experiments.stress_backbones import (
    STUDY, stress_backbone_config, stress_features, feature_id)
from hierdrn.experiments.gop_backbones import DESCRIPTIONS
from .reviewed_runtime import ReviewedBundle, source_identity


STUDY_SOURCE_FILES = (
    'src/hierdrn/experiments/gop_backbones.py',
    'src/hierdrn/experiments/stress_backbones.py',
    'src/hierdrn/training/stress_backbone_runtime.py',
    'src/hierdrn/training/github_store.py',
    'src/hierdrn/training/phone_display.py',
    'scripts/build_gop_backbones_notebook.py',
    'scripts/build_gop_stress_notebook.py',
    'notebooks/HierDRN_GOP_Stress_Backbones.ipynb',
)


class StressBackboneBundle(ReviewedBundle):
    def __init__(self, repo, data, backbone='BASELINE_LSTM', *, seed=42, epochs=50,
            run_name='', word_loss_weight=1., class_loss_weight=1.,
            stress_mode='multi_only', adapter_type='mlp', use_reference_stress=True):
        self.backbone_id = backbone
        self.selection = dict(backbone=backbone, seed=seed, epochs=epochs,
            run_name=run_name, word_loss_weight=word_loss_weight,
            class_loss_weight=class_loss_weight, stress_mode=stress_mode,
            adapter_type=adapter_type, use_reference_stress=use_reference_stress)
        super().__init__(repo, data, stress_backbone_config(**self.selection))
        self.expected = dict(self.expected, source_files=list(dict.fromkeys(
            [*self.expected['source_files'], *STUDY_SOURCE_FILES])))
        self.source = source_identity(self.repo, self.expected)

    def verify(self, strict=False):
        if self.config != stress_backbone_config(**self.selection):
            raise ValueError('Stress-study config differs from the selected condition')
        super().verify(strict=strict)

    def contract(self):
        result = super().contract()
        result.update(study=STUDY, backbone_id=self.backbone_id,
            backbone_description=DESCRIPTIONS[self.backbone_id],
            feature_policy='original_gopt_GOP84_phone_ids_optional_stress_lpr_and_reference',
            stress_features=stress_features(self.config), feature_id=feature_id(self.config),
            stress_lpr_enabled=self.config.stress_mode != 'none',
            reference_stress_enabled=self.config.use_reference_stress,
            checkpoint_selection='validation_word_stress_pcc', automatic_matrix=False)
        return result
