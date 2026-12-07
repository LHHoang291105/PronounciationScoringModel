"""C2-K: reused legacy baseline; see StressLPR_C2K provenance and parity reports."""
import torch
import torch.nn as nn
from .stress_fusion import StressFusionConfig, load_baseline_weights

class InputFusionEncoder(nn.Module):
    """
    Input Fusion Encoder for HierDRN-inspired pronunciation assessment model.
    Fuses acoustic features and linguistic representations, passes them through a
    Transformer Encoder layer with padding masks, and projects the fused representation
    into three separate paths (x1 for phoneme, x2 for unit, x3 for word level).
    """
    def __init__(self, gop_dim, phone_vocab_size, hidden_dim=128, num_heads=4, ffn_dim=256, num_layers=2, dropout=0.1, *, stress_config=None, reference_config=None, fusion_use_layernorm=True, fusion_dropout=None, use_phone_embedding=True):
        super().__init__()
        self.gop_dim = gop_dim
        self.phone_vocab_size = phone_vocab_size
        self.hidden_dim = hidden_dim

        # Branches
        self.audio_proj = nn.Linear(gop_dim, hidden_dim)
        if type(use_phone_embedding) is not bool:raise ValueError('use_phone_embedding must be bool')
        self.phone_emb = nn.Embedding(phone_vocab_size, hidden_dim, padding_idx=0) if use_phone_embedding else None
        self.fusion_norm = nn.LayerNorm(hidden_dim) if fusion_use_layernorm else nn.Identity()
        self.dropout = nn.Dropout(dropout if fusion_dropout is None else fusion_dropout)

        # Transformer Encoder Block
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=ffn_dim,
            dropout=dropout,
            activation='relu',
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers
        )

        # Output Projections (three branches for downstream layers)
        self.proj_x1 = nn.Linear(hidden_dim, hidden_dim)
        self.proj_x2 = nn.Linear(hidden_dim, hidden_dim)
        self.proj_x3 = nn.Linear(hidden_dim, hidden_dim)

        if stress_config is None:
            stress_config = StressFusionConfig()
        elif isinstance(stress_config, dict):
            stress_config = StressFusionConfig.from_dict(stress_config)
        if not isinstance(stress_config, StressFusionConfig):
            raise ValueError("stress_config must be StressFusionConfig, dict or None")
        self.stress_config = stress_config
        self.stress_adapter = None
        if stress_config.active:
            try:
                from hierdrn.config import StressLPRAdapterConfig
                from hierdrn.models.stress_lpr_adapter import StressLPRAdapter
            except ImportError as error:
                raise ImportError("Enabled stress fusion requires PronunciationScoringAI/src on PYTHONPATH") from error
            # Adding an optional module must not change initialization of legacy downstream layers.
            with torch.random.fork_rng(devices=[]):
                self.stress_adapter = StressLPRAdapter(StressLPRAdapterConfig(
                    hidden_dim=hidden_dim, enabled=True, mode=stress_config.stress_mode,
                    adapter_type=stress_config.adapter_type, mlp_hidden_dim=stress_config.mlp_hidden_dim))
        from hierdrn.config import ReferenceStressFusionConfig
        if reference_config is None:reference_config=ReferenceStressFusionConfig()
        if not isinstance(reference_config,ReferenceStressFusionConfig):raise ValueError("Expected ReferenceStressFusionConfig")
        self.reference_config=reference_config
        self.reference_embedding=None
        if reference_config.enabled:
            from .reference_stress_embedding import ReferenceStressEmbedding
            with torch.random.fork_rng(devices=[]):
                self.reference_embedding=ReferenceStressEmbedding(hidden_dim)

    def load_baseline_state_dict(self, state_dict):
        return load_baseline_weights(self, state_dict, "stress_adapter.")

    def forward(self, gop_feats, phone_ids, phone_mask, *, stress_lpr=None, stress_lpr_valid=None, stress_mode=None,
                reference_stress_ids=None, reference_stress_mask=None):
        """
        Args:
            gop_feats (torch.Tensor): Acoustic GOPT features of shape [B, L, gop_dim]
            phone_ids (torch.Tensor): Linguist shifted phone IDs of shape [B, L]
            phone_mask (torch.Tensor): Boolean mask of shape [B, L] where True = padding

        Returns:
            dict: {
                "X": Fused encoder output of shape [B, L, hidden_dim]
                "x1": Representation for phoneme level [B, L, hidden_dim]
                "x2": Representation for phoneme-unit level [B, L, hidden_dim]
                "x3": Representation for word level [B, L, hidden_dim]
                "audio_feat": Acoustic projected features (debug output)
                "phone_feat": Phone embedding features (debug output)
                "fused_input": Pre-transformer input fusion (debug output)
            }
        """
        # 1. Project acoustic features and lookup linguistic embeddings
        audio_feat = self.audio_proj(gop_feats) # [B, L, hidden_dim]
        # Disabled means no lookup parameters and no numeric use of phone IDs.
        phone_feat = self.phone_emb(phone_ids) if self.phone_emb is not None else torch.zeros_like(audio_feat)

        # 2. Element-wise additive fusion
        fused_input = audio_feat + phone_feat # [B, L, hidden_dim]
        if stress_mode is not None and stress_mode != self.stress_config.stress_mode:
            raise ValueError("Batch stress_mode differs from encoder configuration")
        stress_embedding = None
        scaled_stress_embedding = None
        if self.stress_adapter is not None and self.stress_config.scale != 0:
            stress_embedding = self.stress_adapter(stress_lpr, stress_lpr_valid, ~phone_mask)
            scaled_stress_embedding = self.stress_config.scale * stress_embedding
            if not torch.isfinite(scaled_stress_embedding).all().item():
                raise ValueError("Nonfinite scaled stress embedding")
            fused_input = fused_input + scaled_stress_embedding
        reference_embedding=None
        scaled_reference_embedding=None
        if self.reference_embedding is not None:
            reference_embedding=self.reference_embedding(reference_stress_ids,reference_stress_mask,phone_mask)
            scaled_reference_embedding=self.reference_config.scale*reference_embedding
            if not torch.isfinite(scaled_reference_embedding).all().item():raise ValueError("Nonfinite reference embedding")
            fused_input=fused_input+scaled_reference_embedding
        fused_input = self.fusion_norm(fused_input)
        fused_input = self.dropout(fused_input)
        fused_input = fused_input.masked_fill(phone_mask.unsqueeze(-1), 0.0)

        # 3. Transformer Encoder Block processing
        X = self.transformer_encoder(fused_input, src_key_padding_mask=phone_mask)
        X = X.masked_fill(phone_mask.unsqueeze(-1), 0.0)

        # 4. Downstream branches projections and masking
        x1 = self.proj_x1(X)
        x2 = self.proj_x2(X)
        x3 = self.proj_x3(X)

        x1 = x1.masked_fill(phone_mask.unsqueeze(-1), 0.0)
        x2 = x2.masked_fill(phone_mask.unsqueeze(-1), 0.0)
        x3 = x3.masked_fill(phone_mask.unsqueeze(-1), 0.0)

        outputs = {
            "X": X,
            "x1": x1,
            "x2": x2,
            "x3": x3,
            "audio_feat": audio_feat,
            "phone_feat": phone_feat,
            "fused_input": fused_input
        }
        if stress_embedding is not None:
            outputs["stress_embedding"] = stress_embedding
            outputs["scaled_stress_embedding"] = scaled_stress_embedding
        if reference_embedding is not None:
            outputs["reference_stress_embedding"]=reference_embedding
            outputs["scaled_reference_stress_embedding"]=scaled_reference_embedding
        return outputs
