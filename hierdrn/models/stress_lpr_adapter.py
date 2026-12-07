"""Shared phone-aligned Stress-LPR projections, reused by optional HierDRN fusion.

Inputs contain class-based ratios, not reference embeddings or observed stress
labels. True phone_valid_mask means a real phone, unlike Transformer padding.
Mode-specific eligibility comes exclusively from the existing DataLoader mask.
"""
from __future__ import annotations

import torch
from torch import nn

from hierdrn.config import StressLPRAdapterConfig


class StressLPRAdapter(nn.Module):
    """Linear or Linear(2,H)->GELU->Linear(H,D), then exact masked_fill gating.

    Forward: float [B,L,2], bool feature-valid [B,L], bool phone-valid [B,L]
    -> float [B,L,hidden_dim]. Devices/dtypes must match module parameters.

    Invalid inputs are sanitized BEFORE Linear for finite parameter gradients:
    simply masking Linear(NaN) afterward can still cause 0*NaN in backward.
    The decisive output gate is AFTER projection, so Linear bias cannot escape.
    Active nonfinite inputs/outputs fail explicitly. No in-place input changes.

    With mode=none or enabled=False, both LPR arguments may be None (the loader
    omits them in none). All output is zero and backward yields zero parameter
    gradients. Supplied tensors still undergo shape/device/dtype validation.
    There is no nucleus filtering, pooling, normalization, dropout, or optimizer.
    """

    def __init__(self, config: StressLPRAdapterConfig):
        super().__init__()
        if not isinstance(config, StressLPRAdapterConfig):
            raise ValueError("config must be StressLPRAdapterConfig")
        self.config = config
        self.hidden_dim = config.hidden_dim
        # Preserve C2-H Linear structure/state_dict keys exactly.
        if config.adapter_type == "linear":
            self.projection = nn.Linear(2, config.hidden_dim, bias=config.bias)
        else:
            self.projection = nn.Sequential(
                nn.Linear(2, config.mlp_hidden_dim, bias=config.bias),
                nn.GELU(),
                nn.Linear(config.mlp_hidden_dim, config.hidden_dim, bias=config.bias),
            )

    def forward(self, stress_lpr, stress_lpr_valid, phone_valid_mask):
        weight = next(self.projection.parameters())
        if (not isinstance(phone_valid_mask, torch.Tensor) or phone_valid_mask.ndim != 2
                or phone_valid_mask.dtype != torch.bool or 0 in phone_valid_mask.shape):
            raise ValueError("phone_valid_mask must be nonempty bool [B,L], True=real phone")
        if phone_valid_mask.device != weight.device:
            raise ValueError("Masks, LPR and parameters must share a device")
        use_branch = self.config.enabled and self.config.mode != "none"
        if stress_lpr is None and stress_lpr_valid is None:
            if use_branch:
                raise ValueError("Enabled adapter requires LPR and its validity mask")
            stress_lpr = weight.new_zeros((*phone_valid_mask.shape, 2))
            stress_lpr_valid = torch.zeros_like(phone_valid_mask)
        if (not isinstance(stress_lpr, torch.Tensor) or stress_lpr.ndim != 3
                or stress_lpr.shape != (*phone_valid_mask.shape, 2) or not stress_lpr.is_floating_point()):
            raise ValueError("stress_lpr must be floating [B,L,2] matching phone_valid_mask")
        if (not isinstance(stress_lpr_valid, torch.Tensor) or stress_lpr_valid.dtype != torch.bool
                or stress_lpr_valid.shape != phone_valid_mask.shape):
            raise ValueError("stress_lpr_valid must be bool [B,L] matching phone_valid_mask")
        if stress_lpr.device != weight.device or stress_lpr_valid.device != weight.device:
            raise ValueError("Masks, LPR and parameters must share a device")
        if stress_lpr.dtype != weight.dtype:
            raise ValueError("LPR dtype must match projection parameters; cast explicitly")
        active = stress_lpr_valid & phone_valid_mask
        if not use_branch:
            active = torch.zeros_like(active)
        if not torch.isfinite(stress_lpr[active]).all().item():
            raise ValueError("Nonfinite active Stress-LPR input")
        safe = stress_lpr.masked_fill(~active.unsqueeze(-1), 0.0)
        projected = self.projection(safe)
        # Final gate AFTER Linear: zeros include bias, padding and every invalid nucleus.
        encoded = projected.masked_fill(~active.unsqueeze(-1), 0.0)
        if not torch.isfinite(encoded).all().item():
            raise ValueError("Nonfinite active Stress-LPR projection")
        return encoded
