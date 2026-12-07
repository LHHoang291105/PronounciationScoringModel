"""ClassCE + AccuracyMSE + alpha*StressMSE + TotalMSE; no division by3."""
import math
import torch
from .word_class_loss import WordClassLoss
from .losses import word_view,masked_mse
from . import validation13_runtime as runtime


class WeightedStressSumLoss(WordClassLoss):
    def __init__(self,config,alpha):
        super().__init__(config)
        if type(alpha) not in (int,float) or not math.isfinite(alpha) or alpha not in (1.,1.5,2.):
            raise ValueError('Expected Stress weight 1/1.5/2')
        self.alpha=alpha
    def forward(self,outputs,batch):
        result=super().forward(outputs,batch)
        prediction,target,valid=word_view(outputs,batch)
        if not torch.equal(valid,valid[:,:1].expand_as(valid)):
            raise ValueError('Equal A/S/T word masks required for the SUM study')
        heads=[masked_mse(prediction[:,i],target[:,i],valid[:,i]) for i in range(3)]
        weighted=heads[0]+self.alpha*heads[1]+heads[2]
        result['loss']=self.config.word_loss_weight*weighted+self.config.class_loss_weight*result['class_loss']
        result.update(accuracy_loss=heads[0],stress_loss=heads[1],total_score_loss=heads[2],weighted_word_loss=weighted)
        if not torch.isfinite(result['loss']):raise ValueError('Nonfinite weighted Stress loss')
        return result


def training_step(model,optimizer,bundle,raw):
    runtime.require_colab_cuda()
    if next(model.parameters()).device.type!='cuda':raise RuntimeError('No CPU optimizer updates')
    model.train();optimizer.zero_grad(set_to_none=True)
    batch=bundle.prepare(raw,'cuda')
    result=WeightedStressSumLoss(bundle.config,bundle.case['stress_loss_weight'])(model.forward_batch(batch),batch)
    result['loss'].backward()
    grads=[p.grad for p in model.parameters() if p.grad is not None]
    if not grads or not all(torch.isfinite(g).all() for g in grads):raise RuntimeError('Nonfinite gradient')
    torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
    optimizer.step()
    return {k:float(result[k].detach()) for k in
        ('loss','word_loss','class_loss','weighted_word_loss','accuracy_loss','stress_loss','total_score_loss')}


def add_weighted_metrics(metrics,bundle):
    metrics=dict(metrics)
    alpha=bundle.case['stress_loss_weight']
    metrics['stress_loss_weight']=alpha
    # Preserve the unweighted mean for checkpoint selection; optimize the SUM.
    a,s,t=(metrics['word'][h]['mse_0_to_2'] for h in ('accuracy','stress','total'))
    weighted=a+alpha*s+t
    metrics['word_sum_mse_0_to_2']=a+s+t
    metrics['word_loss_denominator']=1
    metrics['weighted_word_loss_0_to_2']=weighted
    metrics['selection_word_loss_0_to_2']=metrics['word_loss_0_to_2']
    metrics['total_loss']=bundle.config.word_loss_weight*weighted+bundle.config.class_loss_weight*metrics['classification']['cross_entropy']
    return metrics


def evaluate_weighted(model,bundle,partition,epoch):
    metrics,words,phones=runtime.evaluate(model,bundle,partition,epoch)
    return add_weighted_metrics(metrics,bundle),words,phones
