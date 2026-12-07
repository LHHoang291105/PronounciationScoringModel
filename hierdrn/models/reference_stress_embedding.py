"""Encode reference stress only; neither learner stress nor Stress-GOP.

Phase B codes are preserved: 0 PAD, 1 consonant/NA/unresolved, 2 unstressed,
3 primary, 4 secondary. Only codes 2--4 contribute a learned embedding.
Consonants and unresolved vowels intentionally contribute zero to this stress
branch. Their shared Phase B code cannot distinguish them: retain the mapping's
word status for diagnostics. Padding remains distinguished by phone_mask.

reference_stress_mask is label availability, NOT an attention mask. Future
Transformer attention must keep using phone_mask (True=padding), including
valid consonants and vowels without an explicit stress label.
"""

from __future__ import annotations

import torch
from torch import nn


class ReferenceStressEmbedding(nn.Module):
    """Independent, gated lookup with configurable output dimension.

    Inputs: long IDs [B,L], boolean reference mask [B,L] (True=labeled vowel),
    boolean phone_mask [B,L] (True=padding). Output: float [B,L,D] on the
    parameter device/dtype. No positional encoding, dropout, projection, gold
    quality scores, word eligibility filtering, or Transformer integration.

    IDs and masks must agree with Phase B exactly. Invalid contracts raise
    rather than repairing or inferring labels. All-padding rows are supported.
    Known labels remain encoded even in words without/exceeding one primary;
    contrast eligibility is a separate word-level decision.
    """

    def __init__(self, embedding_dim: int):
        super().__init__()
        if type(embedding_dim) is not int or embedding_dim <= 0:
            raise ValueError("embedding_dim must be a positive integer")
        self.embedding_dim = embedding_dim
        self.embedding = nn.Embedding(5, embedding_dim, padding_idx=0)

    def forward(self, reference_stress_ids, reference_stress_mask, phone_mask):
        tensors = (reference_stress_ids, reference_stress_mask, phone_mask)
        names = ("reference_stress_ids", "reference_stress_mask", "phone_mask")
        for value, name in zip(tensors, names):
            if not isinstance(value, torch.Tensor) or value.ndim != 2:
                raise ValueError(f"{name} must be a tensor [B,L]")
        if reference_stress_ids.dtype != torch.long:
            raise ValueError("reference_stress_ids must have dtype torch.long")
        if reference_stress_mask.dtype != torch.bool or phone_mask.dtype != torch.bool:
            raise ValueError("Both masks must have dtype torch.bool")
        if any(t.shape != reference_stress_ids.shape for t in tensors):
            raise ValueError("IDs and masks must have identical [B,L] shapes")
        if any(size == 0 for size in reference_stress_ids.shape):
            raise ValueError("Batch and sequence dimensions must be nonempty")
        if any(t.device != self.embedding.weight.device for t in tensors):
            raise ValueError("IDs, masks and module parameters must share a device")
        if ((reference_stress_ids < 0) | (reference_stress_ids > 4)).any().item():
            raise ValueError("Reference stress IDs must be in [0,4]")
        if not torch.equal(reference_stress_ids == 0, phone_mask):
            raise ValueError("ID 0 must identify exactly phone_mask=True padding")
        expected_reference_mask = (reference_stress_ids >= 2) & ~phone_mask
        if not torch.equal(reference_stress_mask, expected_reference_mask):
            raise ValueError("reference_stress_mask must mark exactly explicit stress IDs 2/3/4")

        encoded = self.embedding(reference_stress_ids)
        # masked_fill gives exact zero even if an inactive lookup row is nonfinite.
        # Multiplication by zero would allow NaN/Inf from inactive rows to escape.
        active = reference_stress_mask & ~phone_mask
        return encoded.masked_fill(~active.unsqueeze(-1), 0.0)
