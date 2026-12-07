"""C2-K: reused legacy baseline; see StressLPR_C2K provenance and parity reports."""
import torch
import torch.nn as nn

from .input_fusion_encoder import InputFusionEncoder
from .phoneme_level_module import PhonemeLevelModule
from .phoneme_unit_cga_module import PhonemeUnitCGAModule
from .word_level_scoring_module import WordLevelScoringModule
from .stress_fusion import load_baseline_weights

class HierDRNModel(nn.Module):
    """
    Unified HierDRN-inspired Pronunciation Assessment Model wrapper.
    Connects:
    1. InputFusionEncoder
    2. PhonemeLevelModule
    3. PhonemeUnitCGAModule
    4. WordLevelScoringModule
    """
    def __init__(
        self,
        gop_dim,
        phone_vocab_size,
        hidden_dim=128,
        num_classes=3,
        num_heads=4,
        ffn_dim=256,
        num_layers=2,
        dropout=0.1,
        conv_expansion=2,
        score_min=0.0,
        score_max=10.0,
        conv_depth=3,
        cga_tf_layers=3,
        bound_scores=True,
        *,
        stress_config=None, architecture_variant="baseline", reference_config=None,
        unified_config=None
    ):
        super().__init__()
        # Store mandatory attributes
        self.gop_dim = gop_dim
        self.phone_vocab_size = phone_vocab_size
        self.hidden_dim = hidden_dim
        self.num_classes = num_classes
        from hierdrn.config import HierDRNRuntimeConfig, StressFusionConfig, ReferenceStressFusionConfig
        self.unified_model_spec = None
        if unified_config is None:
            # V1 validation and operator choices remain unchanged.
            stress_config=StressFusionConfig() if stress_config is None else stress_config
            if isinstance(stress_config,dict):stress_config=StressFusionConfig.from_dict(stress_config)
            reference_config=ReferenceStressFusionConfig() if reference_config is None else reference_config
            checked=HierDRNRuntimeConfig(gop_dim,phone_vocab_size,hidden_dim=hidden_dim,
                num_heads=num_heads,stress=stress_config,architecture_variant=architecture_variant,reference=reference_config)
            self.architecture_variant=checked.architecture_variant
            recurrent={"A1_BiLSTM":"bilstm","A2_GRU":"gru","A4_NO_LSTM":"none"}.get(architecture_variant,"lstm")
            cga_options=dict(kernel_size=5 if architecture_variant=="A3_CNN_K5" else 3,
                use_cnn=architecture_variant!="A4_NO_CNN",use_gates=architecture_variant!="A4_NO_GATED_ATTENTION")
        else:
            from hierdrn.experiments.unified_config import ResolvedExperiment, FIXED_SETTINGS
            if type(unified_config) is not ResolvedExperiment:
                raise ValueError("unified_config must be a resolved Unified V2 config")
            if architecture_variant != "baseline" or stress_config is not None or reference_config is not None:
                raise ValueError("Do not mix V1 overrides with a Unified V2 config")
            actual = (gop_dim, phone_vocab_size, hidden_dim, num_classes, num_heads,
                      ffn_dim, num_layers, dropout, conv_expansion, conv_depth,
                      cga_tf_layers, bound_scores, score_min, score_max)
            f = FIXED_SETTINGS
            expected = (f['gop_dim'], f['phone_vocab_size'], f['hidden_dim'], 3,
                        f['num_heads'], f['ffn_dim'], f['input_transformer_layers'],
                        f['dropout'], f['conv_expansion'], f['conv_depth'],
                        f['cga_tf_layers'], f['bound_scores'], 0.0, 10.0)
            if actual != expected:
                raise ValueError("Unified V2 model dimensions/settings are fixed")
            spec = unified_config.feature
            stress_config = StressFusionConfig(enabled=spec.lpr_enabled,
                stress_mode=spec.stress_mode, adapter_type=spec.adapter_type or 'linear',
                mlp_hidden_dim=f['mlp_hidden_dim'], scale=f['stress_scale'])
            reference_config = ReferenceStressFusionConfig(spec.reference_enabled, f['reference_scale'])
            a = unified_config.architecture
            recurrent = a.recurrent_type
            cga_options = dict(kernel_size=a.cnn_kernel_size if a.use_cnn else 3,
                               use_cnn=a.use_cnn, use_gates=a.use_gated_attention,
                               cnn_operator=a.cnn_operator)
            self.architecture_variant = 'unified_v2'
            self.unified_model_spec = dict(fixed_settings=dict(f),
                feature=spec.to_dict(), architecture=a.to_dict())

        # Submodules
        self.input_encoder = InputFusionEncoder(
            gop_dim=gop_dim,
            phone_vocab_size=phone_vocab_size,
            hidden_dim=hidden_dim,
            num_heads=num_heads,
            ffn_dim=ffn_dim,
            num_layers=num_layers,
            dropout=dropout,
            stress_config=stress_config,reference_config=reference_config
        )

        self.phoneme_level = PhonemeLevelModule(
            hidden_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,recurrent_type=recurrent
        )
        # 2.5 Optional Phoneme Score Head (for L_phn auxiliary loss)
        self.phn_score_head = nn.Linear(hidden_dim, 1)

        # 3. Phoneme-unit / CGA Module
        self.phoneme_unit_cga = PhonemeUnitCGAModule(
            hidden_dim=hidden_dim,
            num_heads=num_heads,
            ffn_dim=ffn_dim,
            dropout=dropout,
            conv_expansion=conv_expansion,
            num_classes=num_classes,
            conv_depth=conv_depth,
            cga_tf_layers=cga_tf_layers,**cga_options
        )

        self.word_level = WordLevelScoringModule(
            hidden_dim=hidden_dim,
            num_heads=num_heads,
            ffn_dim=ffn_dim,
            dropout=dropout,
            conv_expansion=conv_expansion,
            score_min=score_min,
            score_max=score_max,
            conv_depth=conv_depth,
            cga_tf_layers=cga_tf_layers,
            bound_scores=bound_scores,**cga_options
        )



    @classmethod
    def from_config(cls, config):
        """Factory for the actual baseline, not the design-only ModelConfig."""
        from dataclasses import fields
        from hierdrn.config import HierDRNRuntimeConfig
        from hierdrn.experiments.unified_config import UnifiedExperimentConfig, ResolvedExperiment
        if type(config) in (UnifiedExperimentConfig, ResolvedExperiment):
            return cls.from_unified_config(config)
        if not isinstance(config, HierDRNRuntimeConfig):
            raise ValueError("config must be HierDRNRuntimeConfig")
        kwargs = {f.name: getattr(config, f.name) for f in fields(config) if f.name not in ("stress","reference")}
        return cls(**kwargs, stress_config=config.stress,reference_config=config.reference)

    @classmethod
    def from_unified_config(cls, config):
        """Construct V2 operators; use make_unified_model for paired initialization."""
        from hierdrn.experiments.unified_config import UnifiedExperimentConfig, ResolvedExperiment, FIXED_SETTINGS
        if type(config) is UnifiedExperimentConfig:
            config = config.resolve()
        if type(config) is not ResolvedExperiment:
            raise ValueError("Expected a Unified V2 configuration")
        f = FIXED_SETTINGS
        return cls(f['gop_dim'], f['phone_vocab_size'], hidden_dim=f['hidden_dim'],
                   num_heads=f['num_heads'], ffn_dim=f['ffn_dim'],
                   num_layers=f['input_transformer_layers'], dropout=f['dropout'],
                   conv_expansion=f['conv_expansion'], conv_depth=f['conv_depth'],
                   cga_tf_layers=f['cga_tf_layers'], bound_scores=f['bound_scores'],
                   unified_config=config)

    def forward_batch(self, batch):
        """Use only encoder inputs and feature masks from the C2-F collator.

        Targets are not read. Predictions stay [B,L,3]; existing word grouping
        can reduce predictions once per word, never the LPR inputs.
        """
        inputs = batch["inputs"]
        phone_valid = inputs["phone_valid_mask"]
        padding = inputs["padding_mask"]
        if (phone_valid.dtype != torch.bool or padding.dtype != torch.bool
                or not torch.equal(phone_valid, ~padding)):
            raise ValueError("phone_valid_mask must equal ~padding_mask")
        config = self.input_encoder.stress_config
        kwargs = {}
        if config.active:
            if batch["stress_mode"] != config.stress_mode:
                raise ValueError("Batch stress_mode differs from model configuration")
            kwargs = dict(stress_lpr=inputs["stress_lpr"],
                          stress_lpr_valid=batch["stress"]["stress_lpr_valid"],
                          stress_mode=batch["stress_mode"])
        if self.input_encoder.reference_config.enabled:
            kwargs.update(reference_stress_ids=inputs.get("reference_stress_ids"),
                          reference_stress_mask=inputs.get("reference_stress_mask"))
        return self(inputs["audio_features"], inputs["phone_ids"], padding, **kwargs)

    def load_baseline_state_dict(self, state_dict):
        """Explicit legacy warm-start; never silently ignore missing heads/base layers."""
        return load_baseline_weights(self, state_dict, "input_encoder.stress_adapter.")

    def forward(self, gop_feats, phone_ids, phone_mask, *, stress_lpr=None, stress_lpr_valid=None, stress_mode=None,
                reference_stress_ids=None,reference_stress_mask=None):
        """
        Forward pass connecting all hierarchical levels.
        Args:
            gop_feats (torch.Tensor): GOP features, shape [B, L, gop_dim]
            phone_ids (torch.Tensor): Shifted phone IDs, shape [B, L]
            phone_mask (torch.Tensor): Mask where True = padding, shape [B, L]

        Returns:
            dict: Containing nested outputs and top-level prediction shortcuts.
        """
        # Mandatory validations
        assert gop_feats.dim() == 3
        assert phone_ids.dim() == 2
        assert phone_mask.dim() == 2

        B, L, gop_dim = gop_feats.shape

        assert phone_ids.shape == (B, L)
        assert phone_mask.shape == (B, L)
        assert gop_dim == self.gop_dim
        assert phone_ids.dtype == torch.long
        assert phone_mask.dtype == torch.bool
        assert phone_ids.min().item() >= 0
        assert phone_ids.max().item() < self.phone_vocab_size

        # 1. Input Fusion Encoder
        input_outputs = self.input_encoder(gop_feats, phone_ids, phone_mask,
                                           stress_lpr=stress_lpr, stress_lpr_valid=stress_lpr_valid,
                                           stress_mode=stress_mode,reference_stress_ids=reference_stress_ids,
                                           reference_stress_mask=reference_stress_mask)

        # 2. Phoneme-level Module
        phn_outputs = self.phoneme_level(input_outputs["x1"], phone_mask)

        # 3. Phoneme-unit / CGA Module
        unit_outputs = self.phoneme_unit_cga(
            x2=input_outputs["x2"],
            phn_out=phn_outputs["phn_out"],
            phone_mask=phone_mask
        )

        # 4. Word-level Scoring Module
        word_outputs = self.word_level(
            X=input_outputs["X"],
            x3=input_outputs["x3"],
            phn_out=phn_outputs["phn_out"],
            word_out=unit_outputs["word_out"],
            phn_strategy_all=phn_outputs["phn_strategy_all"],
            unit_strategy_all=unit_outputs["unit_strategy_all"],
            phone_mask=phone_mask
        )

        # 5. Phoneme Score Prediction (L_phn auxiliary loss)
        # Bounded to [0, 2] like word scores
        phn_score_pred = 2.0 * torch.sigmoid(self.phn_score_head(phn_outputs["phn_out"])).squeeze(-1) # [B, L]
        phn_score_pred = phn_score_pred.masked_fill(phone_mask, 0.0)

        # 6. Final Outputs
        out = {
            "score_seq": word_outputs["score_seq"], # [B, L, 3]
            "phn_score_pred": phn_score_pred,       # [B, L]
            "score_pred_legacy_debug": word_outputs.get("score_pred_legacy_debug"),

            # Unit classification logits (forced to dummy zeros because SpeechOcean762 lacks unit labels)
            "unit_i_logits": torch.zeros(B, L, self.num_classes, device=gop_feats.device),
            "unit_r_logits": torch.zeros(B, L, self.num_classes, device=gop_feats.device),
            "unit_t_logits": torch.zeros(B, L, self.num_classes, device=gop_feats.device),
        }

        return {
            "input": input_outputs,
            "phoneme": phn_outputs,
            "phoneme_unit": unit_outputs,
            "word": word_outputs,

            "score_seq": word_outputs["score_seq"],
            **out
        }
