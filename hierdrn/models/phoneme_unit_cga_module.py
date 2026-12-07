"""C2-K: reused legacy baseline; see StressLPR_C2K provenance and parity reports."""
import torch
import torch.nn as nn

from .cga_conv_block import CGAConvBlock, ZeroConvBranch


class PhonemeUnitCGAModule(nn.Module):
    """
    Phoneme-unit / CGA Module for HierDRN-inspired pronunciation assessment.
    Fuses acoustic representation (x2) and phoneme representation (phn_out).
    Prepends 3 trainable strategy tokens at the phoneme-unit level.
    Applies CGA via parallel CGAConvBlock and Transformer branches (Fig. 4).
    Separates the strategy tokens and processes the base features using gated attention and
    Multi-Head Cross-Attention (MHCA) across initial (i), rhyme (r), and tone (t) unit branches.
    Outputs auxiliary logits and a unified word-level representation (word_out).
    """
    def __init__(
        self,
        hidden_dim=128,
        num_heads=4,
        ffn_dim=256,
        dropout=0.1,
        conv_expansion=2,
        num_classes=3,
        conv_depth=3,
        cga_tf_layers=3, *, kernel_size=3, use_cnn=True, use_gates=True, cnn_operator='conv1d',
        fusion_use_layernorm=True, fusion_dropout=None, context_use_residual=True,
        context_use_layernorm=True, context_dropout=None, input_kernel_size=1, output_kernel_size=1
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.num_classes = num_classes

        # 1. Input Fusion Layers
        self.fusion_linear = nn.Linear(hidden_dim * 2, hidden_dim)
        self.fusion_norm = nn.LayerNorm(hidden_dim) if fusion_use_layernorm else nn.Identity()
        self.dropout = nn.Dropout(dropout)
        self.fusion_dropout = nn.Dropout(dropout if fusion_dropout is None else fusion_dropout)
        self.context_dropout = nn.Dropout(dropout if context_dropout is None else context_dropout)
        self.context_use_residual = context_use_residual

        # 2. Trainable Strategy Tokens (phoneme-unit level)
        self.unit_strategy_tokens = nn.Parameter(torch.randn(3, hidden_dim) * 0.02)

        # 3. CGA Convolution Branch (Fig. 4 — ×depth Conv Block)
        self.conv_block = CGAConvBlock(
            hidden_dim=hidden_dim,
            conv_expansion=conv_expansion,
            depth=conv_depth,
            dropout=dropout,kernel_size=kernel_size,operator=cnn_operator,
            input_kernel_size=input_kernel_size,output_kernel_size=output_kernel_size
        ) if use_cnn else ZeroConvBranch()

        # 4. CGA Global Context Branch (Fig. 4 — ×cga_tf_layers Transformer Encoder)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=ffn_dim,
            dropout=dropout,
            activation="relu",
            batch_first=True
        )
        self.global_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=cga_tf_layers
        )

        # 5. Branch Fusion LayerNorm
        self.cga_norm = nn.LayerNorm(hidden_dim) if context_use_layernorm else nn.Identity()

        # 6. Branch Projections (unit_i, unit_r, unit_t)
        self.proj_i = nn.Linear(hidden_dim, hidden_dim)
        self.proj_r = nn.Linear(hidden_dim, hidden_dim)
        self.proj_t = nn.Linear(hidden_dim, hidden_dim)

        # 7. Gated Attention Layers
        self.gate_i = nn.Linear(hidden_dim * 3, hidden_dim) if use_gates else None
        self.gate_r = nn.Linear(hidden_dim * 3, hidden_dim) if use_gates else None
        self.gate_t = nn.Linear(hidden_dim * 3, hidden_dim) if use_gates else None

        # 8. Cross-Attention Exceptions Projections and MHCA Layers
        self.except_i_proj = nn.Linear(hidden_dim * 2, hidden_dim)
        self.except_r_proj = nn.Linear(hidden_dim * 2, hidden_dim)
        self.except_t_proj = nn.Linear(hidden_dim * 2, hidden_dim)

        self.mhca_i = nn.MultiheadAttention(hidden_dim, num_heads, dropout=dropout, batch_first=True)
        self.mhca_r = nn.MultiheadAttention(hidden_dim, num_heads, dropout=dropout, batch_first=True)
        self.mhca_t = nn.MultiheadAttention(hidden_dim, num_heads, dropout=dropout, batch_first=True)

        self.norm_i = nn.LayerNorm(hidden_dim)
        self.norm_r = nn.LayerNorm(hidden_dim)
        self.norm_t = nn.LayerNorm(hidden_dim)

        # 9. Unified Word-level Projection
        self.word_out_proj = nn.Linear(hidden_dim * 3, hidden_dim)
        self.word_out_norm = nn.LayerNorm(hidden_dim)

    def forward(self, x2, phn_out, phone_mask):
        """
        Args:
            x2 (torch.Tensor): [B, L, D]
            phn_out (torch.Tensor): [B, L, D]
            phone_mask (torch.Tensor): [B, L] (True = padding, False = valid phone)

        Returns:
            dict: Containing all required intermediate outputs and logits.
        """
        # 0. Input Validations
        assert x2.dim() == 3, f"x2 dim must be 3, got {x2.dim()}"
        assert phn_out.dim() == 3, f"phn_out dim must be 3, got {phn_out.dim()}"
        assert phone_mask.dim() == 2, f"phone_mask dim must be 2, got {phone_mask.dim()}"

        B, L, D = x2.shape

        assert phn_out.shape == (B, L, D), f"phn_out shape mismatch: got {phn_out.shape}"
        assert phone_mask.shape == (B, L), f"phone_mask shape mismatch: got {phone_mask.shape}"
        assert D == self.hidden_dim, f"x2 last dim must match hidden_dim {self.hidden_dim}, got {D}"
        assert phone_mask.dtype == torch.bool, f"phone_mask dtype must be torch.bool, got {phone_mask.dtype}"

        # 1. Fusion Layer at Input
        fusion_in = torch.cat([x2, phn_out], dim=-1)  # [B, L, 2D]
        unit_input = self.fusion_linear(fusion_in)    # [B, L, D]
        unit_input = self.fusion_norm(unit_input)
        unit_input = self.fusion_dropout(unit_input)
        unit_input = unit_input.masked_fill(phone_mask.unsqueeze(-1), 0.0)

        # 2. Add 3 Trainable heads
        strategy_tokens = self.unit_strategy_tokens.unsqueeze(0).expand(B, -1, -1)  # [B, 3, D]
        word_input = torch.cat([strategy_tokens, unit_input], dim=1)           # [B, L+3, D]

        # Extend Padding Mask
        strategy_mask = torch.zeros(B, 3, dtype=torch.bool, device=phone_mask.device)
        word_mask = torch.cat([strategy_mask, phone_mask], dim=1)              # [B, L+3]

        # Confirm shape and alignment assertions
        assert word_input.shape == (B, L + 3, D)
        assert word_mask.shape == (B, L + 3)
        assert word_mask[:, :3].sum().item() == 0
        assert torch.equal(word_mask[:, 3:], phone_mask)

        # 3. CGA Convolution Branch (Fig. 4 — CGAConvBlock ×depth)
        conv_out = self.conv_block(word_input, word_mask)
        conv_out = conv_out.masked_fill(word_mask.unsqueeze(-1), 0.0)

        # 4. CGA Global Context Branch (Fig. 4 — Transformer Encoder ×cga_tf_layers)
        attn_out = self.global_encoder(
            word_input,
            src_key_padding_mask=word_mask
        )
        attn_out = attn_out.masked_fill(word_mask.unsqueeze(-1), 0.0)

        # 5. Branch Fusion: element-wise add (⊕) per Fig. 4
        cga_ctx = self.cga_norm(
            (word_input if self.context_use_residual else 0) + self.context_dropout(conv_out) + self.context_dropout(attn_out)
        )
        cga_ctx = cga_ctx.masked_fill(word_mask.unsqueeze(-1), 0.0)

        # 6. Separate heads and base outputs
        unit_strategy_T = cga_ctx[:, 0:1, :]
        unit_strategy_I = cga_ctx[:, 1:2, :]
        unit_strategy_R = cga_ctx[:, 2:3, :]
        unit_strategy_all = cga_ctx[:, :3, :]

        word_out_base = cga_ctx[:, 3:, :]
        word_out_base = word_out_base.masked_fill(phone_mask.unsqueeze(-1), 0.0)

        # 7. Project base output into three branches
        unit_i = self.proj_i(word_out_base)
        unit_r = self.proj_r(word_out_base)
        unit_t = self.proj_t(word_out_base)

        unit_i = unit_i.masked_fill(phone_mask.unsqueeze(-1), 0.0)
        unit_r = unit_r.masked_fill(phone_mask.unsqueeze(-1), 0.0)
        unit_t = unit_t.masked_fill(phone_mask.unsqueeze(-1), 0.0)

        # 8. Gated Attention
        unit_cat = torch.cat([unit_i, unit_r, unit_t], dim=-1)  # [B, L, 3D]

        gate_i = torch.sigmoid(self.gate_i(unit_cat)) if self.gate_i is not None else torch.ones_like(unit_i)
        gate_r = torch.sigmoid(self.gate_r(unit_cat)) if self.gate_r is not None else torch.ones_like(unit_r)
        gate_t = torch.sigmoid(self.gate_t(unit_cat)) if self.gate_t is not None else torch.ones_like(unit_t)

        unit_g_i = unit_i * gate_i
        unit_g_r = unit_r * gate_r
        unit_g_t = unit_t * gate_t

        unit_g_i = unit_g_i.masked_fill(phone_mask.unsqueeze(-1), 0.0)
        unit_g_r = unit_g_r.masked_fill(phone_mask.unsqueeze(-1), 0.0)
        unit_g_t = unit_g_t.masked_fill(phone_mask.unsqueeze(-1), 0.0)

        # 9. Multi-Head Cross-Attention (MHCA)
        except_i = self.except_i_proj(torch.cat([unit_g_r, unit_g_t], dim=-1))
        except_r = self.except_r_proj(torch.cat([unit_g_i, unit_g_t], dim=-1))
        except_t = self.except_t_proj(torch.cat([unit_g_i, unit_g_r], dim=-1))

        att_i, _ = self.mhca_i(
            unit_g_i,
            except_i,
            except_i,
            key_padding_mask=phone_mask,
            need_weights=False
        )
        att_r, _ = self.mhca_r(
            unit_g_r,
            except_r,
            except_r,
            key_padding_mask=phone_mask,
            need_weights=False
        )
        att_t, _ = self.mhca_t(
            unit_g_t,
            except_t,
            except_t,
            key_padding_mask=phone_mask,
            need_weights=False
        )

        unit_att_i = self.norm_i(unit_g_i + self.dropout(att_i))
        unit_att_r = self.norm_r(unit_g_r + self.dropout(att_r))
        unit_att_t = self.norm_t(unit_g_t + self.dropout(att_t))

        unit_att_i = unit_att_i.masked_fill(phone_mask.unsqueeze(-1), 0.0)
        unit_att_r = unit_att_r.masked_fill(phone_mask.unsqueeze(-1), 0.0)
        unit_att_t = unit_att_t.masked_fill(phone_mask.unsqueeze(-1), 0.0)

        # 10. Unified Word Output (word_out)
        word_out = self.word_out_proj(
            torch.cat([unit_att_i, unit_att_r, unit_att_t], dim=-1)
        )
        word_out = self.word_out_norm(word_out)
        word_out = word_out.masked_fill(phone_mask.unsqueeze(-1), 0.0)
        return {
            "unit_input": unit_input,
            "word_input": word_input,
            "word_mask": word_mask,

            "cga_conv_out": conv_out,
            "cga_attn_out": attn_out,
            "cga_ctx": cga_ctx,

            "unit_strategy_T": unit_strategy_T,
            "unit_strategy_I": unit_strategy_I,
            "unit_strategy_R": unit_strategy_R,
            "unit_strategy_all": unit_strategy_all,

            "word_out_base": word_out_base,

            "unit_i": unit_i,
            "unit_r": unit_r,
            "unit_t": unit_t,
            "unit_cat": unit_cat,

            "gate_i": gate_i,
            "gate_r": gate_r,
            "gate_t": gate_t,

            "unit_g_i": unit_g_i,
            "unit_g_r": unit_g_r,
            "unit_g_t": unit_g_t,

            "unit_att_i": unit_att_i,
            "unit_att_r": unit_att_r,
            "unit_att_t": unit_att_t,

            "word_out": word_out,
        }
