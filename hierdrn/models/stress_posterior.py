"""Add normalized Wang Stress-LPP explicitly alongside the two saved LPRs.

The two full competitor ratios and canonical reference class determine all three
class posteriors. Reconstruction adds a representation, not new acoustic evidence
or recovered raw logits. Feature masks remain the frozen sidecar's policy.
"""
import torch
from torch import nn
from .reviewed_model import make_reviewed_model

LPP_COLUMNS=('stress_lpp_unstressed','stress_lpp_primary','stress_lpp_secondary')
LPR_COLUMNS=('stress_lpr_reference_vs_competitor_1','stress_lpr_reference_vs_competitor_2')


def posterior_features(lpr,reference_class,feature_valid,phone_valid,*,representation='lpp_lpr',competitors=None):
    if representation not in ('lpr','lpp_lpr'):raise ValueError('Choose lpr or lpp_lpr')
    if (not isinstance(lpr,torch.Tensor) or lpr.ndim!=3 or lpr.shape[-1]!=2 or not lpr.is_floating_point()):
        raise ValueError('Expected floating [B,L,2] LPR')
    for value,dtype in ((reference_class,torch.long),(feature_valid,torch.bool),(phone_valid,torch.bool)):
        if not isinstance(value,torch.Tensor) or value.shape!=lpr.shape[:2] or value.dtype!=dtype or value.device!=lpr.device:
            raise ValueError('Reference and masks must match LPR shape/device/dtype')
    active=feature_valid & phone_valid
    if ((reference_class[active]<0)|(reference_class[active]>2)).any():raise ValueError('Missing active canonical reference class')
    if not torch.isfinite(lpr[active]).all():raise ValueError('Nonfinite active LPR')
    safe=lpr.masked_fill(~active[...,None],0)
    if representation=='lpr':return safe
    ref=reference_class.masked_fill(~active,0)
    choices=torch.tensor([[1,2],[0,2],[0,1]],device=lpr.device,dtype=torch.long)[ref]
    if competitors is not None:
        if (not isinstance(competitors,torch.Tensor) or competitors.shape!=lpr.shape or competitors.dtype!=torch.long or competitors.device!=lpr.device
            or not torch.equal(competitors[active],choices[active])):raise ValueError('LPR competitor order differs')
    # Set reference logit to0 and competitor logits to -LPR, then normalize.
    relative=safe.new_zeros((*safe.shape[:2],3)).scatter(-1,choices,-safe)
    lpp=torch.log_softmax(relative,dim=-1).masked_fill(~active[...,None],0)
    result=torch.cat((lpp,safe),dim=-1)
    if not torch.isfinite(result[active]).all():raise ValueError('Nonfinite active posterior features')
    return result


class MaskedPosteriorProjection(nn.Module):
    def __init__(self,config):
        super().__init__();self.config=config
        if config.adapter_type=='linear':self.projection=nn.Linear(5,config.hidden_dim,bias=config.bias)
        else:self.projection=nn.Sequential(nn.Linear(5,config.mlp_hidden_dim,bias=config.bias),nn.GELU(),
            nn.Linear(config.mlp_hidden_dim,config.hidden_dim,bias=config.bias))
    def forward(self,features,feature_valid,phone_valid):
        weight=next(self.parameters())
        if (features.shape!=(*phone_valid.shape,5) or feature_valid.shape!=phone_valid.shape
            or feature_valid.dtype!=torch.bool or phone_valid.dtype!=torch.bool or features.dtype!=weight.dtype
            or any(t.device!=weight.device for t in (features,feature_valid,phone_valid))):
            raise ValueError('Invalid posterior adapter inputs')
        active=feature_valid & phone_valid
        if not self.config.enabled or self.config.mode=='none':active=torch.zeros_like(active)
        if not torch.isfinite(features[active]).all():raise ValueError('Nonfinite active posterior input')
        output=self.projection(features.masked_fill(~active[...,None],0)).masked_fill(~active[...,None],0)
        if not torch.isfinite(output).all():raise ValueError('Nonfinite projected posterior')
        return output


class StressPosteriorModel(nn.Module):
    """Existing architecture with an explicit5-input stress MLP, no warm start.

    Existing tensors use the freshly seeded baseline initialization. The added
    LPP columns start at0; the two LPR columns retain the same random baseline
    values. This preserves initial functions while allowing LPP weights to learn.
    """
    def __init__(self,config,representation='lpp_lpr'):
        super().__init__()
        if representation not in ('lpr','lpp_lpr') or config.stress_mode=='none':raise ValueError('Active stress representation required')
        self.config,self.representation=config,representation
        self.core,self.initialization=make_reviewed_model(config)
        if representation=='lpp_lpr':
            old=self.core.input_encoder.stress_adapter
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(config.seed+29019)
                new=MaskedPosteriorProjection(old.config)
            old_state=old.state_dict();new_state=new.state_dict()
            for name,value in new_state.items():
                if name in old_state and value.shape==old_state[name].shape:value.copy_(old_state[name])
            first='projection.weight' if config.adapter_type=='linear' else 'projection.0.weight'
            new_state[first].zero_();new_state[first][:,3:].copy_(old_state[first])
            new.load_state_dict(new_state,strict=True);self.core.input_encoder.stress_adapter=new
            self.initialization=dict(self.initialization,extra_lpp_columns='zero',trained_weights_loaded=False)
    def forward_batch(self,batch,*,word_feature_mean=False):
        if self.representation=='lpr':return self.core.forward_batch(batch,word_feature_mean=word_feature_mean)
        inputs=batch['inputs'];metadata=batch['stress']
        values=posterior_features(inputs['stress_lpr'],metadata['reference_class'],metadata['stress_lpr_valid'],
            inputs['phone_valid_mask'],competitors=metadata['competitor_class_ids'])
        adapted=dict(batch,inputs=dict(inputs,stress_lpr=values))
        return self.core.forward_batch(adapted,word_feature_mean=word_feature_mean)
