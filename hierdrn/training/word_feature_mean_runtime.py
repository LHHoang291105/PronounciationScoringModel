"""Reuse the existing weighted losses/evaluator with explicit Word predictions."""
import torch
from hierdrn.experiments.word_feature_mean_plan import validate_case, READOUT
from .weighted_stress_loss import WeightedStressLoss, add_weighted_metrics as mean_metrics
from .lstm_gop_stress_sum_loss import WeightedStressSumLoss, add_weighted_metrics as sum_metrics
from . import validation13_runtime as runtime


def criterion(bundle):
    validate_case(bundle.case)
    if (bundle.config.class_loss_weight, bundle.config.word_loss_weight) != (bundle.case['class_weight'], bundle.case['word_weight']):
        raise ValueError('Loss coefficients changed')
    cls = WeightedStressLoss if bundle.case['word_reduction']=='mean3' else WeightedStressSumLoss
    return cls(bundle.config, bundle.case['stress_loss_weight'])


def training_step(model, optimizer, bundle, raw):
    runtime.require_colab_cuda()
    if next(model.parameters()).device.type!='cuda': raise RuntimeError('No CPU optimizer updates')
    model.train(); optimizer.zero_grad(set_to_none=True)
    batch=bundle.prepare(raw,'cuda')
    outputs=model.forward_batch(batch)
    if outputs.get('word_readout')!=READOUT: raise ValueError('Feature-mean readout required')
    result=criterion(bundle)(outputs,batch)
    result['loss'].backward()
    gradients=[p.grad for p in model.parameters() if p.grad is not None]
    if not gradients or not all(torch.isfinite(g).all() for g in gradients):
        raise RuntimeError('Nonfinite gradient')
    torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
    optimizer.step()
    return {k:float(result[k].detach()) for k in ('loss','word_loss','class_loss',
        'weighted_word_loss','accuracy_loss','stress_loss','total_score_loss')}


def add_weighted_metrics(metrics,bundle):
    criterion(bundle)
    fn=mean_metrics if bundle.case['word_reduction']=='mean3' else sum_metrics
    result=fn(metrics,bundle)
    result.update(word_readout=READOUT, loss_mode=bundle.case['loss_mode'],
        word_reduction=bundle.case['word_reduction'], word_loss_denominator=bundle.case['word_loss_denominator'],
        class_loss_weight=bundle.config.class_loss_weight, word_loss_weight=bundle.config.word_loss_weight)
    return result


def evaluate_weighted(model,bundle,partition,epoch):
    metrics,words,phones=runtime.evaluate(model,bundle,partition,epoch)
    return add_weighted_metrics(metrics,bundle),words,phones
