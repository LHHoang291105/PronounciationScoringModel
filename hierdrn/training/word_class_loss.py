"""Word MSE plus explicit phone CE (default) or expected-score MSE supervision."""
import torch
from torch import nn
from torch.nn import functional as F
from hierdrn.experiments.reviewed_config import ReviewedConfig
from .losses import word_view, masked_mse


class WordClassLoss(nn.Module):
    def __init__(self, config):
        super().__init__()
        if type(config) is not ReviewedConfig:
            raise ValueError('Expected ReviewedConfig')
        self.config = config

    def forward(self, outputs, batch):
        prediction, target, word_valid = word_view(outputs, batch)
        if not word_valid.any():
            raise ValueError('No valid word labels')
        word = masked_mse(prediction, target, word_valid)
        quality = prediction.reshape(-1)[:0].sum()
        count = 0
        if self.config.use_class_head:
            logits = outputs['phone_quality_logits']
            q = batch['targets']['phone_quality_distribution']
            valid = batch['targets']['phone_quality_valid']
            phone_valid = batch['inputs']['phone_valid_mask']
            if (logits.shape != (*phone_valid.shape, 3) or q.shape != logits.shape or
                valid.shape != phone_valid.shape or valid.dtype != torch.bool or
                q.device != logits.device or valid.device != logits.device or
                not q.is_floating_point() or (valid & ~phone_valid).any()):
                raise ValueError('Quality shapes, masks, devices or dtype differ')
            selected, truth = logits[valid], q[valid]
            if not len(truth):
                raise ValueError('No real classification labels')
            if (not torch.isfinite(selected).all() or not torch.isfinite(truth).all() or
                (truth < 0).any() or (truth > 1).any() or
                not torch.allclose(truth.sum(-1), torch.ones_like(truth[:, 0]), atol=1e-6, rtol=0)):
                raise ValueError('Invalid logits or expert class distribution')
            quality = -(truth * F.log_softmax(selected, -1)).sum(-1).mean()
            count = int(valid.sum())
        total = self.config.word_loss_weight * word + self.config.class_loss_weight * quality
        if not torch.isfinite(total):
            raise ValueError('Nonfinite loss')
        return dict(loss=total, word_loss=word, class_loss=quality,
            word_predictions=prediction, word_label_valid=word_valid,
            word_records=int(word_valid.any(-1).sum()), class_count=count)


class WordPhoneMSELoss(WordClassLoss):
    """Same three-logit head; optimize the expected phone score, CE diagnostic only."""
    def forward(self,outputs,batch):
        if not self.config.use_class_head:raise ValueError('Phone MSE requires the existing phone head')
        result=super().forward(outputs,batch)
        valid=batch['targets']['phone_quality_valid']
        p=outputs['phone_quality_logits'][valid].softmax(-1)
        q=batch['targets']['phone_quality_distribution'][valid]
        phone=((p[:,1]+2*p[:,2])-(q[:,1]+2*q[:,2])).square().mean()
        result.update(phone_mse_loss=phone,
            loss=self.config.word_loss_weight*result['word_loss']+self.config.class_loss_weight*phone)
        if not torch.isfinite(result['loss']):raise ValueError('Nonfinite Phone MSE objective')
        return result


def criterion(bundle):
    mode=getattr(bundle,'phone_supervision','soft_target_ce')
    if mode=='mse_class_expectation':return WordPhoneMSELoss(bundle.config)
    if mode=='soft_target_ce':return WordClassLoss(bundle.config)
    raise ValueError('Unknown phone supervision objective')
