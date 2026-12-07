"""Reuse audited mean/SUM criteria; change only the explicit .2/.8 objective."""
import torch
from hierdrn.experiments.bilstm_lpr_loss_028_plan import validate_case
from .weighted_stress_loss import WeightedStressLoss,add_weighted_metrics as mean_metrics
from .lstm_gop_stress_sum_loss import WeightedStressSumLoss,add_weighted_metrics as sum_metrics
from . import validation13_runtime as runtime


def criterion(bundle):
    validate_case(bundle.case)
    if (bundle.config.word_loss_weight,bundle.config.class_loss_weight)!=(.8,.2):
        raise ValueError('Class/Word coefficients changed')
    cls=WeightedStressLoss if bundle.case['word_reduction']=='mean3' else WeightedStressSumLoss
    return cls(bundle.config,bundle.case['stress_loss_weight'])


def training_step(model,optimizer,bundle,raw):
    runtime.require_colab_cuda()
    if next(model.parameters()).device.type!='cuda':raise RuntimeError('No CPU optimizer updates')
    model.train();optimizer.zero_grad(set_to_none=True)
    batch=bundle.prepare(raw,'cuda')
    result=criterion(bundle)(model.forward_batch(batch),batch)
    result['loss'].backward()
    gradients=[p.grad for p in model.parameters() if p.grad is not None]
    if not gradients or not all(torch.isfinite(g).all() for g in gradients):raise RuntimeError('Nonfinite gradient')
    torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
    optimizer.step()
    return {k:float(result[k].detach()) for k in
        ('loss','word_loss','class_loss','weighted_word_loss','accuracy_loss','stress_loss','total_score_loss')}


def add_weighted_metrics(metrics,bundle):
    validate_case(bundle.case)
    if (bundle.config.word_loss_weight,bundle.config.class_loss_weight)!=(.8,.2):
        raise ValueError('Class/Word coefficients changed')
    fn=mean_metrics if bundle.case['word_reduction']=='mean3' else sum_metrics
    result=fn(metrics,bundle)
    result.update(word_reduction=bundle.case['word_reduction'],word_loss_denominator=bundle.case['word_loss_denominator'],
        class_loss_weight=.2,word_loss_weight=.8)
    return result


def evaluate_weighted(model,bundle,partition,epoch):
    metrics,words,phones=runtime.evaluate(model,bundle,partition,epoch)
    return add_weighted_metrics(metrics,bundle),words,phones
