"""C2-K: reused legacy baseline; see StressLPR_C2K provenance and parity reports."""
import torch
import torch.nn as nn

from .cga_conv_block import CGAConvBlock, ZeroConvBranch


class WordLevelScoringModule(nn.Module):
    """
    Word-level Scoring Module for HierDRN-inspired pronunciation assessment.
    Fuses representations from the Input Fusion Encoder (X, x3), Phoneme Level Module (phn_out),
    and Phoneme-unit Module (word_out).
    Applies CGA Module (Conv Block ∥ Transformer → ⊕) per Fig. 4, then
    score-specific projections, gated attention, and Multi-Head Cross-Attention (MHCA)
    to produce score representations based on internal strategy branches:
    Total (T), Accuracy (I), and Stress (R).
    Merges branch outputs with strategy context tokens using Selective Modality Fusion.
    Finally, computes phone-position score sequence 'score_seq' [B, L, 3] representing
    [accuracy, stress, total]. A legacy sample-level pooled score 'score_pred_legacy_debug' [B, 3]
    is also generated for legacy debugging purposes.
    """
    def __init__(
        self,
        hidden_dim=128,
        num_heads=4,
        ffn_dim=256,
        dropout=0.1,
        conv_expansion=2,
        score_min=0.0,
        score_max=10.0,
        conv_depth=3,
        cga_tf_layers=3,
        bound_scores=True, *, kernel_size=3, use_cnn=True, use_gates=True, cnn_operator='conv1d',
        fusion_use_layernorm=True, fusion_dropout=None, context_use_residual=True,
        context_use_layernorm=True, context_dropout=None, project_before_cga=False,
        input_kernel_size=1, output_kernel_size=1
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.score_min = score_min
        self.score_max = score_max
        self.bound_scores = bound_scores

        # 1. Feature Fusion Layers
        self.total_fusion = nn.Linear(hidden_dim * 4, hidden_dim)
        self.total_norm = nn.LayerNorm(hidden_dim) if fusion_use_layernorm else nn.Identity()
        self.dropout = nn.Dropout(dropout)
        self.fusion_dropout = nn.Dropout(dropout if fusion_dropout is None else fusion_dropout)
        self.context_dropout = nn.Dropout(dropout if context_dropout is None else context_dropout)
        self.context_use_residual = context_use_residual
        self.project_before_cga = project_before_cga

        # 1.5 CGA Module for Word Level (Fig. 3 & Fig. 4)
        # Conv Branch
        self.conv_block = CGAConvBlock(
            hidden_dim=hidden_dim,
            conv_expansion=conv_expansion,
            depth=conv_depth,
            dropout=dropout,kernel_size=kernel_size,operator=cnn_operator,
            input_kernel_size=input_kernel_size,output_kernel_size=output_kernel_size
        ) if use_cnn else ZeroConvBranch()
        # Transformer Branch
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=ffn_dim,
            dropout=dropout,
            activation="relu",
            batch_first=True
        )
        self.cga_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=cga_tf_layers
        )
        self.cga_norm = nn.LayerNorm(hidden_dim) if context_use_layernorm else nn.Identity()

        # 2. Score Branch Projections
        self.score_proj_T = nn.Linear(hidden_dim, hidden_dim)
        self.score_proj_I = nn.Linear(hidden_dim, hidden_dim)
        self.score_proj_R = nn.Linear(hidden_dim, hidden_dim)

        # 3. Gated Attention Layers
        self.score_gate_T = nn.Linear(hidden_dim * 3, hidden_dim) if use_gates else None
        self.score_gate_I = nn.Linear(hidden_dim * 3, hidden_dim) if use_gates else None
        self.score_gate_R = nn.Linear(hidden_dim * 3, hidden_dim) if use_gates else None

        # 4. Cross-Attention Exceptions Projections and MHCA Layers
        self.except_T_proj = nn.Linear(hidden_dim * 2, hidden_dim)
        self.except_I_proj = nn.Linear(hidden_dim * 2, hidden_dim)
        self.except_R_proj = nn.Linear(hidden_dim * 2, hidden_dim)

        self.mhca_T = nn.MultiheadAttention(hidden_dim, num_heads, dropout=dropout, batch_first=True)
        self.mhca_I = nn.MultiheadAttention(hidden_dim, num_heads, dropout=dropout, batch_first=True)
        self.mhca_R = nn.MultiheadAttention(hidden_dim, num_heads, dropout=dropout, batch_first=True)

        self.score_norm_T = nn.LayerNorm(hidden_dim)
        self.score_norm_I = nn.LayerNorm(hidden_dim)
        self.score_norm_R = nn.LayerNorm(hidden_dim)

        # 5. Selective Modality Fusion Layers
        self.select_T = nn.Linear(hidden_dim * 3, 3)
        self.select_I = nn.Linear(hidden_dim * 3, 3)
        self.select_R = nn.Linear(hidden_dim * 3, 3)

        # 6. Score Prediction Heads
        self.pred_T = nn.Linear(hidden_dim, 1)
        self.pred_I = nn.Linear(hidden_dim, 1)
        self.pred_R = nn.Linear(hidden_dim, 1)

    def forward(
        self,
        X,
        x3,
        phn_out,
        word_out,
        phn_strategy_all,
        unit_strategy_all,
        phone_mask, *, word_mapping=None, word_count=None
    ):
        """
        Args:
            X (torch.Tensor): [B, L, D]
            x3 (torch.Tensor): [B, L, D]
            phn_out (torch.Tensor): [B, L, D]
            word_out (torch.Tensor): [B, L, D]
            phn_strategy_all (torch.Tensor): [B, 3, D]
            unit_strategy_all (torch.Tensor): [B, 3, D]
            phone_mask (torch.Tensor): [B, L] (True = padding)

        Returns:
            dict: Containing score_seq [B, L, 3] representing [accuracy, stress, total]
                  and score_pred_legacy_debug [B, 3] representing legacy average pooled scores.
        """
        # 0. Input Validations
        assert X.dim() == 3, f"X dim must be 3, got {X.dim()}"
        assert x3.dim() == 3, f"x3 dim must be 3, got {x3.dim()}"
        assert phn_out.dim() == 3, f"phn_out dim must be 3, got {phn_out.dim()}"
        assert word_out.dim() == 3, f"word_out dim must be 3, got {word_out.dim()}"
        assert phn_strategy_all.dim() == 3, f"phn_strategy_all dim must be 3, got {phn_strategy_all.dim()}"
        assert unit_strategy_all.dim() == 3, f"unit_strategy_all dim must be 3, got {unit_strategy_all.dim()}"
        assert phone_mask.dim() == 2, f"phone_mask dim must be 2, got {phone_mask.dim()}"

        B, L, D = X.shape

        assert x3.shape == (B, L, D), f"x3 shape mismatch: got {x3.shape}"
        assert phn_out.shape == (B, L, D), f"phn_out shape mismatch: got {phn_out.shape}"
        assert word_out.shape == (B, L, D), f"word_out shape mismatch: got {word_out.shape}"
        assert phn_strategy_all.shape == (B, 3, D), f"phn_strategy_all shape mismatch: got {phn_strategy_all.shape}"
        assert unit_strategy_all.shape == (B, 3, D), f"unit_strategy_all shape mismatch: got {unit_strategy_all.shape}"
        assert phone_mask.shape == (B, L), f"phone_mask shape mismatch: got {phone_mask.shape}"
        assert D == self.hidden_dim, f"X last dim must match hidden_dim {self.hidden_dim}, got {D}"
        assert phone_mask.dtype == torch.bool, f"phone_mask dtype must be torch.bool, got {phone_mask.dtype}"

        # 1. Feature Fusion
        fusion_in = torch.cat([x3, phn_out, word_out, X], dim=-1)  # [B, L, 4D]
        total_input = self.total_fusion(fusion_in)                # [B, L, D]
        total_input = self.total_norm(total_input)
        total_input = self.fusion_dropout(total_input)
        total_input = total_input.masked_fill(phone_mask.unsqueeze(-1), 0.0)

        # 1.5 CGA Module: Conv Block ∥ Transformer Encoder → ⊕ (Fig. 3 & Fig. 4)
        if self.project_before_cga:
            # Explicit assumption: three projected streams share the context
            # operators. Each stream runs separately through CNN/Transformer;
            # the paper does not specify parameter sharing at this location.
            streams = torch.stack([self.score_proj_T(total_input),
                self.score_proj_I(total_input), self.score_proj_R(total_input)], dim=1)
            context_input = streams.reshape(B * 3, L, D).masked_fill(
                phone_mask[:, None, :, None].expand(-1, 3, -1, D).reshape(B * 3, L, D), 0)
            context_mask = phone_mask[:, None, :].expand(-1, 3, -1).reshape(B * 3, L)
        else:
            context_input, context_mask = total_input, phone_mask
        conv_out = self.conv_block(context_input, context_mask)
        conv_out = conv_out.masked_fill(context_mask.unsqueeze(-1), 0.0)

        cga_attn_out = self.cga_encoder(
            context_input,
            src_key_padding_mask=context_mask
        )
        cga_attn_out = cga_attn_out.masked_fill(context_mask.unsqueeze(-1), 0.0)

        total_cga = self.cga_norm(
            (context_input if self.context_use_residual else 0) + self.context_dropout(conv_out) + self.context_dropout(cga_attn_out)
        )
        total_cga = total_cga.masked_fill(context_mask.unsqueeze(-1), 0.0)

        # 2. Score Branch Projections (input: total_cga after CGA)
        if self.project_before_cga:
            score_T, score_I, score_R = total_cga.reshape(B, 3, L, D).unbind(1)
        else:
            score_T = self.score_proj_T(total_cga)
            score_I = self.score_proj_I(total_cga)
            score_R = self.score_proj_R(total_cga)

        score_T = score_T.masked_fill(phone_mask.unsqueeze(-1), 0.0)
        score_I = score_I.masked_fill(phone_mask.unsqueeze(-1), 0.0)
        score_R = score_R.masked_fill(phone_mask.unsqueeze(-1), 0.0)

        # 3. Word-Level Gated Attention
        score_cat = torch.cat([score_T, score_I, score_R], dim=-1)  # [B, L, 3D]

        gate_T = torch.sigmoid(self.score_gate_T(score_cat)) if self.score_gate_T is not None else torch.ones_like(score_T)
        gate_I = torch.sigmoid(self.score_gate_I(score_cat)) if self.score_gate_I is not None else torch.ones_like(score_I)
        gate_R = torch.sigmoid(self.score_gate_R(score_cat)) if self.score_gate_R is not None else torch.ones_like(score_R)

        score_g_T = score_T * gate_T
        score_g_I = score_I * gate_I
        score_g_R = score_R * gate_R

        score_g_T = score_g_T.masked_fill(phone_mask.unsqueeze(-1), 0.0)
        score_g_I = score_g_I.masked_fill(phone_mask.unsqueeze(-1), 0.0)
        score_g_R = score_g_R.masked_fill(phone_mask.unsqueeze(-1), 0.0)

        # 4. Multi-Head Cross-Attention (MHCA) across branches
        except_T = self.except_T_proj(torch.cat([score_g_I, score_g_R], dim=-1))
        except_I = self.except_I_proj(torch.cat([score_g_T, score_g_R], dim=-1))
        except_R = self.except_R_proj(torch.cat([score_g_T, score_g_I], dim=-1))

        att_T, _ = self.mhca_T(
            score_g_T,
            except_T,
            except_T,
            key_padding_mask=phone_mask,
            need_weights=False
        )
        att_I, _ = self.mhca_I(
            score_g_I,
            except_I,
            except_I,
            key_padding_mask=phone_mask,
            need_weights=False
        )
        att_R, _ = self.mhca_R(
            score_g_R,
            except_R,
            except_R,
            key_padding_mask=phone_mask,
            need_weights=False
        )

        score_att_T = self.score_norm_T(score_g_T + self.dropout(att_T))
        score_att_I = self.score_norm_I(score_g_I + self.dropout(att_I))
        score_att_R = self.score_norm_R(score_g_R + self.dropout(att_R))

        score_att_T = score_att_T.masked_fill(phone_mask.unsqueeze(-1), 0.0)
        score_att_I = score_att_I.masked_fill(phone_mask.unsqueeze(-1), 0.0)
        score_att_R = score_att_R.masked_fill(phone_mask.unsqueeze(-1), 0.0)

        # 5. Selective Modality Fusion
        phn_strategy_T = phn_strategy_all[:, 0:1, :].expand(-1, L, -1)
        phn_strategy_I = phn_strategy_all[:, 1:2, :].expand(-1, L, -1)
        phn_strategy_R = phn_strategy_all[:, 2:3, :].expand(-1, L, -1)

        unit_strategy_T = unit_strategy_all[:, 0:1, :].expand(-1, L, -1)
        unit_strategy_I = unit_strategy_all[:, 1:2, :].expand(-1, L, -1)
        unit_strategy_R = unit_strategy_all[:, 2:3, :].expand(-1, L, -1)

        fusion_T = torch.stack([score_att_T, phn_strategy_T, unit_strategy_T], dim=2)  # [B, L, 3, D]
        fusion_I = torch.stack([score_att_I, phn_strategy_I, unit_strategy_I], dim=2)  # [B, L, 3, D]
        fusion_R = torch.stack([score_att_R, phn_strategy_R, unit_strategy_R], dim=2)  # [B, L, 3, D]

        cat_T = torch.cat([score_att_T, phn_strategy_T, unit_strategy_T], dim=-1)      # [B, L, 3D]
        cat_I = torch.cat([score_att_I, phn_strategy_I, unit_strategy_I], dim=-1)      # [B, L, 3D]
        cat_R = torch.cat([score_att_R, phn_strategy_R, unit_strategy_R], dim=-1)      # [B, L, 3D]

        # Selective Modality Fusion follows the paper formulation using sigmoid-generated modality weights.
        # The three modality weights are independent gates and are not constrained to sum to 1.
        weight_T = torch.sigmoid(self.select_T(cat_T))                       # [B, L, 3]
        weight_I = torch.sigmoid(self.select_I(cat_I))                       # [B, L, 3]
        weight_R = torch.sigmoid(self.select_R(cat_R))                       # [B, L, 3]

        score_out_T = (fusion_T * weight_T.unsqueeze(-1)).sum(dim=2)
        score_out_I = (fusion_I * weight_I.unsqueeze(-1)).sum(dim=2)
        score_out_R = (fusion_R * weight_R.unsqueeze(-1)).sum(dim=2)

        score_out_T = score_out_T.masked_fill(phone_mask.unsqueeze(-1), 0.0)
        score_out_I = score_out_I.masked_fill(phone_mask.unsqueeze(-1), 0.0)
        score_out_R = score_out_R.masked_fill(phone_mask.unsqueeze(-1), 0.0)

        # 6. Optional feature pooling AFTER Selective Fusion, BEFORE the heads.
        # Grouping uses only alignment; expert labels are never encoder inputs.
        word_predictions = None
        if word_mapping is not None:
            from .word_feature_pooling import mean_word_features
            feature_T = mean_word_features(score_out_T, phone_mask, word_mapping, word_count)
            feature_I = mean_word_features(score_out_I, phone_mask, word_mapping, word_count)
            feature_R = mean_word_features(score_out_R, phone_mask, word_mapping, word_count)
            predictions = [self.pred_I(feature_I).squeeze(-1),
                           self.pred_R(feature_R).squeeze(-1),
                           self.pred_T(feature_T).squeeze(-1)]
            if self.bound_scores:
                predictions = [2.0 * torch.sigmoid(p) for p in predictions]
            word_predictions = torch.stack(predictions, dim=-1)
            # Compatibility view only: repeat each WORD prediction at its phones.
            # Loss/export consume word_predictions directly, without re-pooling.
            safe_mapping = word_mapping.masked_fill(phone_mask, 0)
            broadcast = word_predictions[safe_mapping]
            score_seq_I, score_seq_R, score_seq_T = broadcast.unbind(-1)
        else:
            if word_count is not None:
                raise ValueError('word_count requires word_mapping')
            # 6. Score Prediction Heads
            if self.bound_scores:
                score_seq_T = 2.0 * torch.sigmoid(self.pred_T(score_out_T)).squeeze(-1)  # [B, L]
                score_seq_I = 2.0 * torch.sigmoid(self.pred_I(score_out_I)).squeeze(-1)  # [B, L]
                score_seq_R = 2.0 * torch.sigmoid(self.pred_R(score_out_R)).squeeze(-1)  # [B, L]
            else:
                score_seq_T = self.pred_T(score_out_T).squeeze(-1)                       # [B, L]
                score_seq_I = self.pred_I(score_out_I).squeeze(-1)                       # [B, L]
                score_seq_R = self.pred_R(score_out_R).squeeze(-1)                       # [B, L]

        score_seq_T = score_seq_T.masked_fill(phone_mask, 0.0)
        score_seq_I = score_seq_I.masked_fill(phone_mask, 0.0)
        score_seq_R = score_seq_R.masked_fill(phone_mask, 0.0)

        # 7. Sample-Level Pooling (legacy debug only)
        valid_mask = (~phone_mask).float()
        denom = valid_mask.sum(dim=1).clamp(min=1.0)

        pred_I = (score_seq_I * valid_mask).sum(dim=1) / denom
        pred_R = (score_seq_R * valid_mask).sum(dim=1) / denom
        pred_T = (score_seq_T * valid_mask).sum(dim=1) / denom

        score_pred_legacy_debug = torch.stack([pred_I, pred_R, pred_T], dim=-1)          # [B, 3]

        return {
            "word_predictions": word_predictions,
            "total_input": total_input,

            "cga_conv_out": conv_out,
            "cga_attn_out": cga_attn_out,
            "total_cga": total_cga,

            "score_T": score_T,
            "score_I": score_I,
            "score_R": score_R,
            "score_cat": score_cat,

            "gate_T": gate_T,
            "gate_I": gate_I,
            "gate_R": gate_R,

            "score_g_T": score_g_T,
            "score_g_I": score_g_I,
            "score_g_R": score_g_R,

            "score_att_T": score_att_T,
            "score_att_I": score_att_I,
            "score_att_R": score_att_R,

            "fusion_T": fusion_T,
            "fusion_I": fusion_I,
            "fusion_R": fusion_R,

            "select_weight_T": weight_T,
            "select_weight_I": weight_I,
            "select_weight_R": weight_R,

            "score_out_T": score_out_T,
            "score_out_I": score_out_I,
            "score_out_R": score_out_R,

            "score_seq_T": score_seq_T,
            "score_seq_I": score_seq_I,
            "score_seq_R": score_seq_R,

            "score_seq": torch.stack([score_seq_I, score_seq_R, score_seq_T], dim=-1),
            "score_pred_legacy_debug": score_pred_legacy_debug
        }
