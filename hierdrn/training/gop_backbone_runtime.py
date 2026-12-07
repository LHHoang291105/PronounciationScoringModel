"""Fixed-feature backbone study on the reviewed Word/Class runtime."""
from pathlib import Path
from hierdrn.experiments.gop_backbones import gop_backbone_config, DESCRIPTIONS
from .reviewed_runtime import ReviewedBundle, source_identity


STUDY_SOURCE_FILES = (
    'src/hierdrn/experiments/gop_backbones.py',
    'src/hierdrn/training/gop_backbone_runtime.py',
    'scripts/build_gop_backbones_notebook.py',
    'notebooks/HierDRN_GOP_Backbones.ipynb',
    'src/hierdrn/training/github_store.py',
    'src/hierdrn/training/phone_display.py',
)


class GOPBackboneBundle(ReviewedBundle):
    def __init__(self, repo, data, backbone='BASELINE_LSTM', *, seed=42, epochs=50, run_name='',
                 word_loss_weight=.8, class_loss_weight=.2):
        self.backbone_id = backbone
        self.loss_weights = (word_loss_weight, class_loss_weight)
        config = gop_backbone_config(backbone, seed=seed, epochs=epochs, run_name=run_name,
            word_loss_weight=word_loss_weight, class_loss_weight=class_loss_weight)
        super().__init__(repo, data, config)
        # Reuse the unchanged input archive. Extend only the executing-source
        # identity so study selector/notebook edits cannot bypass runtime locks.
        self.expected = dict(self.expected, source_files=list(dict.fromkeys(
            [*self.expected['source_files'], *STUDY_SOURCE_FILES])))
        self.source = source_identity(Path(repo), self.expected)

    def verify(self, strict=False):
        expected = gop_backbone_config(self.backbone_id, seed=self.config.seed,
            epochs=self.config.epochs, run_name=self.config.run_name,
            word_loss_weight=self.loss_weights[0], class_loss_weight=self.loss_weights[1])
        if self.config != expected:
            raise ValueError('GOP backbone study settings changed outside the registered condition')
        super().verify(strict=strict)

    def contract(self):
        result = super().contract()
        result.update(study='gop_backbones_loss_v2', backbone_id=self.backbone_id,
            backbone_description=DESCRIPTIONS[self.backbone_id],
            feature_policy='original_gopt_GOP84_plus_reference_phone_ids_only',
            stress_lpr_enabled=False, reference_stress_enabled=False,
            comparison='one_backbone_change_at_a_time_at_equal_loss_weights', automatic_matrix=False)
        return result
