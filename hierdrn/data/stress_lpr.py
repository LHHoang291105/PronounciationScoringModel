"""Full two-competitor class-posterior ratios, never acoustic likelihood ratios."""
from dataclasses import dataclass

import torch


def canonical_logits(wang_logits):
    if wang_logits.ndim != 3 or wang_logits.shape[-1] != 3 or not wang_logits.is_floating_point():
        raise ValueError("Expected floating Wang logits [W,S,3]")
    return wang_logits[..., [0, 2, 1]]


@dataclass(frozen=True)
class StressLPR:
    values: torch.Tensor
    valid_mask: torch.Tensor
    reference_class: torch.Tensor
    competitor_class_ids: torch.Tensor


def pairwise_stress_lpr(logits, reference_ids, reference_mask, prediction_valid_mask):
    """logits already use canonical [unstressed,primary,secondary] order.

    Phase B IDs are converted only after inference. Invalid metadata is -1,
    invalid LPR is exactly zero, and invalid entries must not enter statistics.
    """
    if logits.ndim != 3 or logits.shape[-1] != 3 or not logits.is_floating_point():
        raise ValueError("Expected floating logits [W,S,3]")
    for t in (reference_ids, reference_mask, prediction_valid_mask):
        if t.shape != logits.shape[:2] or t.device != logits.device:
            raise ValueError("Shape/device mismatch")
    if reference_ids.dtype != torch.long or reference_mask.dtype != torch.bool or prediction_valid_mask.dtype != torch.bool:
        raise ValueError("Expected long reference IDs and bool masks")
    if ((reference_ids < 0) | (reference_ids > 4)).any():
        raise ValueError("Phase B reference IDs must be in [0,4]")
    if not torch.equal(reference_mask, reference_ids >= 2):
        raise ValueError("Reference mask and Phase B IDs disagree")
    if not torch.isfinite(logits[prediction_valid_mask]).all():
        raise ValueError("Nonfinite active prediction")
    safe_logits = logits.masked_fill(~prediction_valid_mask[..., None], 0)
    logp = torch.log_softmax(safe_logits, dim=-1)
    valid = reference_mask & prediction_valid_mask
    ref = (reference_ids - 2).clamp(0, 2)
    choices = torch.tensor([[1, 2], [0, 2], [0, 1]], device=logits.device)[ref]
    values = logp.gather(-1, ref[..., None]) - logp.gather(-1, choices)
    return StressLPR(values.masked_fill(~valid[..., None], 0), valid,
                     ref.masked_fill(~valid, -1), choices.masked_fill(~valid[..., None], -1))


def scatter_lpr_to_phones(result, nucleus_phone_indices, phone_word_ids, word_ids):
    """Scatter one utterance; reject duplicate indices and wrong word identity."""
    if nucleus_phone_indices.shape != result.valid_mask.shape or len(word_ids) != result.values.shape[0]:
        raise ValueError("Mapping shape mismatch")
    length = len(phone_word_ids)
    values = torch.zeros((length, 2), dtype=result.values.dtype)
    mask = torch.zeros(length, dtype=torch.bool)
    refs = torch.full((length,), -1, dtype=torch.long)
    competitors = torch.full((length, 2), -1, dtype=torch.long)
    seen = set()
    for w in range(len(word_ids)):
        for s in range(nucleus_phone_indices.shape[1]):
            index = int(nucleus_phone_indices[w, s])
            if index == -1:
                if result.valid_mask[w, s]:
                    raise ValueError("Valid LPR has no phone mapping")
                continue
            if not 0 <= index < length or index in seen or int(phone_word_ids[index]) != int(word_ids[w]):
                raise ValueError("Duplicate/out-of-range/wrong-word nucleus mapping")
            seen.add(index)
            if result.valid_mask[w, s]:
                values[index] = result.values[w, s]
                mask[index] = True
                refs[index] = result.reference_class[w, s]
                competitors[index] = result.competitor_class_ids[w, s]
    return StressLPR(values, mask, refs, competitors)
