"""Phone-aligned Stress-LPR contract; no detector/model/data-file mutation.

Class-based ratios are not position-based stress contrasts. All shapes are
[B,L], except the two LPR/competitor columns [B,L,2]. True padding always means
no real phone. Word properties (nucleus count, single flag, position contrast)
are broadcast to real phones in that word; no word/target is dropped.

Detector availability, computable ratio availability, and feature-use policy
are separate. Missing F0 alone does NOT invalidate inference: Wang's fallback
can produce a finite prediction, whose quality flag must stay in provenance.
"""
from dataclasses import dataclass

import torch

from hierdrn.config import StressLPRConfig


@dataclass(frozen=True)
class StressLPRContract:
    reference_class: torch.Tensor
    competitor_class_ids: torch.Tensor
    raw_stress_lpr: torch.Tensor
    stress_lpr: torch.Tensor
    detector_valid: torch.Tensor
    stress_lpr_available: torch.Tensor
    stress_lpr_valid: torch.Tensor
    nucleus_mask: torch.Tensor
    nucleus_count: torch.Tensor
    single_nucleus_flag: torch.Tensor
    position_contrast_valid: torch.Tensor
    padding_mask: torch.Tensor
    word_ids: torch.Tensor
    mode: str

    @property
    def feature_valid_mask(self):
        return self.stress_lpr_valid


def build_stress_contract(reference_ids, nucleus_mask, word_ids, padding_mask,
                          detector_lpr, detector_valid, config):
    """Inputs: Phase B IDs, PURE-phone nucleus mask, original word IDs, padding,
    canonical class-based LPR and a separate inference-valid flag.

    reference_class stays 0/1/2 even if detector fails or multi_only blocks use;
    -1 is reserved for unavailable reference (including consonants/padding).
    position_contrast_valid is deliberately strict: >=2 nuclei, complete
    references, exactly one canonical primary, and all nucleus predictions valid.
    Thus GOING can have valid class ratios while its primary-position mask is
    False. This is eligibility, not evidence of correct observed pronunciation.
    """
    if not isinstance(config, StressLPRConfig):
        raise ValueError("config must be StressLPRConfig")
    if not isinstance(reference_ids, torch.Tensor) or reference_ids.ndim != 2 or 0 in reference_ids.shape:
        raise ValueError("Reference IDs must be nonempty [B,L]")
    shape, device = reference_ids.shape, reference_ids.device
    for value in (nucleus_mask, word_ids, padding_mask, detector_valid):
        if not isinstance(value, torch.Tensor) or value.shape != shape or value.device != device:
            raise ValueError("Metadata shape/device mismatch")
    if reference_ids.dtype != torch.long or word_ids.dtype != torch.long:
        raise ValueError("Reference and word IDs must be long")
    if any(t.dtype != torch.bool for t in (nucleus_mask, padding_mask, detector_valid)):
        raise ValueError("Masks must be bool")
    if not isinstance(detector_lpr, torch.Tensor) or detector_lpr.shape != (*shape, 2) or detector_lpr.device != device or not detector_lpr.is_floating_point():
        raise ValueError("LPR must be floating [B,L,2] on metadata device")
    if ((reference_ids < 0) | (reference_ids > 4)).any():
        raise ValueError("Phase B IDs must be in [0,4]")
    if not torch.equal(reference_ids == 0, padding_mask):
        raise ValueError("Phase B ID 0 must match padding exactly")
    if (word_ids[padding_mask] != -1).any() or (word_ids[~padding_mask] < 0).any():
        raise ValueError("Word IDs must be >=0 at real phones and -1 at padding")
    if (nucleus_mask & padding_mask).any() or (detector_valid & (~nucleus_mask | padding_mask)).any():
        raise ValueError("Detector valid/nucleus masks cannot identify padding or consonants")
    if ((reference_ids >= 2) & ~nucleus_mask).any():
        raise ValueError("Explicit vowel reference on a non-nucleus")
    known = reference_ids >= 2
    available = known & detector_valid
    if not torch.isfinite(detector_lpr[available]).all():
        raise ValueError("Nonfinite available LPR")
    count = torch.zeros_like(word_ids)
    position = torch.zeros_like(padding_mask)
    for b in range(shape[0]):
        seen, previous = set(), None
        for i in range(shape[1]):
            if padding_mask[b,i]:
                continue
            wid = int(word_ids[b,i])
            if wid != previous:
                if wid in seen:
                    raise ValueError("Word ID reappears noncontiguously")
                seen.add(wid)
                phones = (word_ids[b] == wid) & ~padding_mask[b]
                nuclei = phones & nucleus_mask[b]
                n = int(nuclei.sum())
                count[b,phones] = n
                eligible = (n >= 2 and bool(known[b,nuclei].all())
                            and int((reference_ids[b,nuclei] == 3).sum()) == 1
                            and bool(detector_valid[b,nuclei].all()))
                position[b,phones] = eligible
                previous = wid
    single = (count == 1) & ~padding_mask
    used = available & ((count >= 2) if config.mode == "multi_only" else ~padding_mask)
    reference = (reference_ids - 2).masked_fill(~known, -1)
    lookup = torch.tensor([[1,2], [0,2], [0,1]], device=device)
    competitors = lookup[reference.clamp_min(0)].masked_fill(~known[...,None], -1)
    raw = detector_lpr.masked_fill(~available[...,None], 0)
    return StressLPRContract(reference, competitors, raw, raw.masked_fill(~used[...,None], 0),
                             detector_valid.clone(), available, used, nucleus_mask.clone(), count,
                             single, position, padding_mask.clone(), word_ids.clone(), config.mode)
