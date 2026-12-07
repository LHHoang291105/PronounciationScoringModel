"""Explicit decoupled decay groups; no model construction or optimizer updates."""
import torch
from hierdrn.experiments.official_weight_decay_plan import optimizer_spec


def parameter_groups(model,spec):
    if type(spec) is not dict or spec!=optimizer_spec(spec.get('weight_decay')):
        raise ValueError('Optimizer spec differs from the registered AdamW experiment')
    selected={True:[],False:[]};names={True:[],False:[]}
    seen=set()
    for name,param in model.named_parameters():
        if not param.requires_grad:continue
        if id(param) in seen:raise ValueError('Duplicate trainable parameter')
        seen.add(id(param));decay=param.ndim>=2
        selected[decay].append(param);names[decay].append(name)
    if not seen:raise ValueError('No trainable model parameters')
    groups=[];record=[]
    for decay in (True,False):
        if not selected[decay]:continue
        weight=spec['weight_decay'] if decay else 0.
        label='matrix_weights' if decay else 'bias_and_norm'
        groups.append(dict(params=selected[decay],weight_decay=weight,param_names=names[decay],group_name=label))
        record.append(dict(name=label,weight_decay=weight,parameter_names=names[decay],
            tensors=len(selected[decay]),parameters=sum(p.numel() for p in selected[decay])))
    return groups,dict(spec=dict(spec),groups=record)


def make_adamw(model,spec):
    groups,record=parameter_groups(model,spec)
    optimizer=torch.optim.AdamW(groups,lr=spec['lr'],betas=tuple(spec['betas']),eps=spec['eps'],
        amsgrad=spec['amsgrad'],weight_decay=0.)
    optimizer.hierdrn_optimizer_record=record
    return optimizer
