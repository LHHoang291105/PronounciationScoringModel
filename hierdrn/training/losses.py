"""SpeechOcean762 supervised losses on existing labels, one record per word.

The word reducer reuses C2-F prediction mean pooling without changing the model.
This is an explicit implementation assumption, not a pooling rule specified by
Pang et al. Paper Eq.22's unit classification cannot run without unit labels.
An optional phone MSE is an implementation extension, disabled by default.
"""
from dataclasses import asdict, dataclass
import math

import torch
from torch import nn
from hierdrn.data.dataset import HEAD_NAMES, pool_phone_predictions


@dataclass(frozen=True)
class LossConfig:
    word_weight: float = 1.0
    phone_weight: float = 0.0
    phone_error_scale: float = 1.0

    def __post_init__(self):
        for name, value in asdict(self).items():
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if self.word_weight + self.phone_weight == 0 or self.phone_error_scale == 0:
            raise ValueError("At least one supervised loss and a positive phone_error_scale are required")


def masked_mse(prediction, target, valid):
    """Select before arithmetic, so masked NaNs cannot leak into gradients."""
    if (prediction.shape != target.shape or valid.shape != target.shape
            or valid.dtype != torch.bool or not prediction.is_floating_point()
            or not target.is_floating_point()):
        raise ValueError("MSE expects matching floating tensors and boolean validity")
    if not (prediction.device == target.device == valid.device):
        raise ValueError("MSE tensors must share a device")
    p, t = prediction[valid], target[valid]
    if not torch.isfinite(p).all() or not torch.isfinite(t).all():
        raise ValueError("Nonfinite supervised prediction or target")
    return (p - t).square().mean() if p.numel() else prediction.reshape(-1)[:0].sum()


def word_view(outputs, batch):
    """Read explicit per-word predictions, or use the legacy phone-score mean."""
    if tuple(batch["head_names"]) != HEAD_NAMES or tuple(batch["word_score_range"]) != (0., 2.):
        raise ValueError("Expected accuracy/stress/total heads and normalized [0,2] word scores")
    if outputs.get('word_readout') == 'feature_mean_before_linear_v1':
        predictions = outputs['word_predictions']
        if not isinstance(predictions, torch.Tensor) or not predictions.is_floating_point():
            raise ValueError('Expected floating per-word predictions')
    else:
        if 'word_predictions' in outputs:
            raise ValueError('Explicit word predictions require a known readout')
        predictions = pool_phone_predictions(outputs["score_seq"], batch)
    target = batch["targets"]["word_scores"].to(predictions.device)
    word_valid = batch["targets"]["word_target_valid"].to(predictions.device)
    if (predictions.shape != target.shape or predictions.shape[-1] != 3
            or word_valid.shape != target.shape[:1] or word_valid.dtype != torch.bool):
        raise ValueError("Invalid flat unique-word target shape or mask")
    keys = batch["alignment"]["word_keys"]
    if len(keys) != len(target) or len(set(keys)) != len(keys):
        raise ValueError("Duplicate or missing word identity")
    valid = word_valid[:, None].expand_as(target)
    if "word_score_valid" in batch["targets"]:
        per_head = batch["targets"]["word_score_valid"].to(predictions.device)
        if per_head.shape != target.shape or per_head.dtype != torch.bool:
            raise ValueError("word_score_valid must be bool [N_words,3]")
        valid = valid & per_head
    if (not torch.isfinite(target[valid]).all() or
            ((target[valid] < 0) | (target[valid] > 2)).any()):
        raise ValueError("Valid word labels must be finite in [0,2]; explicitly mask missing labels")
    return predictions, target, valid


class HierDRNSupervisedLoss(nn.Module):
    """word_weight*MSE_words + phone_weight*scale^2*MSE_valid_phones.

    No targets are passed to the encoder; feature-valid stress masks are never
    read here. Unit classification, PUR and stress-position loss are unsupported.
    """
    def __init__(self, config=LossConfig()):
        super().__init__()
        if not isinstance(config, LossConfig):
            raise ValueError("Expected LossConfig")
        self.config = config

    def forward(self, outputs, batch):
        prediction, target, valid = word_view(outputs, batch)
        word_loss = masked_mse(prediction, target, valid)
        head_losses = {name: masked_mse(prediction[:, i], target[:, i], valid[:, i])
                       for i, name in enumerate(HEAD_NAMES)}
        # An unused phoneme head remains disconnected, rather than reporting a
        # zero gradient as evidence that it contributed to word-only supervision.
        phone_loss = prediction.reshape(-1)[:0].sum()
        phone_count = 0
        if self.config.phone_weight > 0:
            p = outputs["phn_score_pred"]
            t = batch["targets"]["phone_accuracy"].to(p.device)
            phone_valid = batch["inputs"]["phone_valid_mask"].to(p.device)
            padding = batch["inputs"]["padding_mask"].to(p.device)
            if phone_valid.dtype != torch.bool or not torch.equal(phone_valid, ~padding):
                raise ValueError("Phone validity/padding masks disagree")
            if "phone_accuracy_valid" in batch["targets"]:
                labels_valid = batch["targets"]["phone_accuracy_valid"].to(p.device)
                if labels_valid.shape != t.shape or labels_valid.dtype != torch.bool:
                    raise ValueError("phone_accuracy_valid must be bool [B,L]")
                phone_valid = phone_valid & labels_valid
            if p.shape != t.shape or phone_valid.shape != p.shape:
                raise ValueError("Phone prediction/target shape mismatch")
            if not torch.isfinite(t[phone_valid]).all() or ((t[phone_valid] < 0) | (t[phone_valid] > 2)).any():
                raise ValueError("Valid phone labels must be finite in [0,2]")
            phone_count = int(phone_valid.sum())
            phone_loss = masked_mse(p, t, phone_valid) * self.config.phone_error_scale ** 2
        word_labels = int(valid.sum())
        if self.config.word_weight * word_labels + self.config.phone_weight * phone_count == 0:
            raise ValueError("No supervised labels for any enabled loss")
        total = self.config.word_weight * word_loss + self.config.phone_weight * phone_loss
        if not torch.isfinite(total):
            raise ValueError("Nonfinite total loss")
        return dict(loss=total, word_loss=word_loss, phone_loss=phone_loss,
                    head_losses=head_losses, word_predictions=prediction,
                    word_label_valid=valid, word_records=int(valid.any(1).sum()),
                    word_label_count=word_labels, phone_label_count=phone_count)
