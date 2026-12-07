"""Optional English PUR experiment; deliberately separate from frozen baselines.

Bounded rewards and English head mapping are adaptations, not paper-exact PUR.
Canonical-ID supervision is valid only for unanimous-correct phones and does not
verify recognition of learner errors. Forward never reads expert targets.
"""
from dataclasses import dataclass,asdict
import math
import torch
from torch import nn
from torch.nn import functional as F
from .pur import PURUnitHeads,PaperPURReward
from hierdrn.training.losses import HierDRNSupervisedLoss,masked_mse


@dataclass(frozen=True)
class EnglishPURConfig:
    enabled: bool=True
    reward_scale: float=0.1
    quality_weight: float=0.1
    decoder_weight: float=0.1
    seed: int=42
    cnn_operator: str='conv1d'
    max_epochs: int=5

    def __post_init__(self):
        if type(self.enabled) is not bool:raise ValueError('enabled must be bool')
        for name in ('reward_scale','quality_weight','decoder_weight'):
            value=getattr(self,name)
            if type(value) not in (int,float) or not math.isfinite(value) or not 0<=value<=1:
                raise ValueError(name+' must be finite in[0,1]')
        if type(self.seed) is not int or self.seed not in (42,43,44):raise ValueError('Invalid seed')
        if type(self.max_epochs) is not int or not 1<=self.max_epochs<=50:raise ValueError('Epoch budget1..50')
        if self.cnn_operator not in ('conv1d','conv2d_time_feature'):raise ValueError('Invalid CNN operator')
        if self.enabled and (self.quality_weight<=0 or self.decoder_weight<=0):
            raise ValueError('Enabled experiment needs both supervised heads')

    def to_dict(self):return asdict(self)


class EnglishPURModel(nn.Module):
    def __init__(self,backbone,vocabulary,config):
        super().__init__()
        if type(config) is not EnglishPURConfig:raise ValueError('Expected EnglishPURConfig')
        self.backbone=backbone;self.config=config;self.phone_vocabulary=tuple(vocabulary)
        self.decoder_vocabulary=('<PAD>',)+tuple(p for p in vocabulary if p!='<PAD>' and not p.startswith('<UNUSED'))
        mapping=[self.decoder_vocabulary.index(p) if p in self.decoder_vocabulary else 0 for p in vocabulary]
        self.register_buffer('decoder_id_lookup',torch.tensor(mapping,dtype=torch.long),persistent=True)
        self.pur_heads=None
        if config.enabled:
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(config.seed+70193)
                self.pur_heads=PURUnitHeads(backbone.hidden_dim,self.decoder_vocabulary)

    def forward_batch(self,batch):
        base=self.backbone.forward_batch(batch)
        if self.pur_heads is None:return base
        valid=batch['inputs']['phone_valid_mask'];padding=batch['inputs']['padding_mask']
        if not torch.equal(valid,~padding):raise ValueError('Phone validity/padding mismatch')
        h=base['phoneme_unit']['word_out_base']
        heads=self.pur_heads(h,valid)
        lookup=self.decoder_id_lookup
        refs=lookup[batch['inputs']['phone_ids']]
        if (refs[valid]==0).any():raise ValueError('Valid reference uses a non-speech vocabulary row')
        predicted=[];references=[];qualities=[];locations=[]
        word_keys=batch['alignment']['word_keys'];mapping=batch['alignment']['phone_to_word']
        if not torch.equal(mapping>=0,valid):raise ValueError('Word alignment differs from phone mask')
        for i,(uid,wid) in enumerate(word_keys):
            b=batch['utt_ids'].index(uid);positions=mapping[b]==i
            if not positions.any():raise ValueError('Word without phone positions')
            locations.append((b,positions))
            predicted.append(heads['prediction_ids'][b][positions].tolist())
            references.append(refs[b][positions].tolist())
            qualities.append(heads['standardness_expected'][b][positions].detach().mean())
        q=torch.stack(qualities)
        raw=PaperPURReward(self.decoder_vocabulary)(predicted,references,q)
        lengths=q.new_tensor([len(r) for r in references])
        # Explicit bounded English adaptation. No expert quality targets here.
        reward=(0.5*(1/(1+raw['edit_distance'].to(q.dtype)/lengths)+q/2)).detach()
        if not torch.isfinite(reward).all() or ((reward<0)|(reward>1)).any():
            raise ValueError('Bounded reward invalid')
        per_phone=h.new_zeros(valid.shape)
        for i,(b,positions) in enumerate(locations):per_phone[b,positions]=reward[i]
        word=dict(base['word']);scores=[]
        for key,head_name in (('I','accuracy'),('R','stress'),('T','total')):
            features=word['score_out_'+key]
            # No invented Mandarin tone->English Stress mapping. Stress reward=0.
            fused=features if key=='R' else features+self.config.reward_scale*per_phone[...,None]
            score=2*torch.sigmoid(getattr(self.backbone.word_level,'pred_'+key)(fused)).squeeze(-1)
            score=score.masked_fill(padding,0);scores.append(score)
            word['score_seq_'+key]=score
        sequence=torch.stack(scores,-1)
        mean=(sequence*valid[...,None]).sum(1)/valid.sum(1).clamp(min=1)[:,None]
        word.update(score_seq=sequence,score_pred_legacy_debug=mean)
        output=dict(base);output.update(word=word,score_seq=sequence,score_pred_legacy_debug=mean)
        output['pur']=dict(heads=heads,reference_decoder_ids=refs,
            word_edit_distance=raw['edit_distance'],paper_raw_reward=raw['reward'],
            bounded_reward=reward,phone_reward=per_phone,word_keys=word_keys,
            variant='english_bounded_v1_accuracy_total',recognition_validated=False)
        return output


class EnglishPURLoss(nn.Module):
    def __init__(self,base_loss_config,config):
        super().__init__();self.base=HierDRNSupervisedLoss(base_loss_config);self.config=config

    def forward(self,outputs,batch):
        result=self.base(outputs,batch)
        if not self.config.enabled:return result
        target=batch['targets'];heads=outputs['pur']['heads'];valid=batch['inputs']['phone_valid_mask']
        quality=target['pur_quality_probabilities'];quality_valid=target['pur_quality_valid']
        trusted=target['pur_recognition_valid'];ids=target['pur_recognition_ids']
        if (quality.shape!=(*valid.shape,3) or quality_valid.shape!=valid.shape
                or trusted.shape!=valid.shape or ids.shape!=valid.shape
                or quality_valid.dtype!=torch.bool or trusted.dtype!=torch.bool or ids.dtype!=torch.long
                or (quality_valid&~valid).any() or (trusted&~quality_valid).any()):
            raise ValueError('Invalid auxiliary label shapes/masks')
        if not quality_valid.any():raise ValueError('No real quality labels')
        q=quality[quality_valid]
        if not torch.isfinite(q).all() or (q<0).any() or not torch.allclose(q.sum(-1),torch.ones_like(q[:,0])):
            raise ValueError('Invalid expert quality probabilities')
        if (trusted & (quality[...,2]!=1)).any():raise ValueError('Recognition target must be unanimous-correct')
        if trusted.any() and not torch.equal(ids[trusted],outputs['pur']['reference_decoder_ids'][trusted]):
            raise ValueError('Trusted recognition IDs differ from aligned reference')
        classification=-(q*F.log_softmax(heads['standardness_logits'][quality_valid],-1)).sum(-1).mean()
        if trusted.any():
            decoder=F.cross_entropy(heads['prediction_logits'][trusted],ids[trusted])
        else:decoder=heads['prediction_scalar'].reshape(-1)[:0].sum()
        total=result['loss']+self.config.quality_weight*classification+self.config.decoder_weight*decoder
        if not torch.isfinite(total):raise ValueError('Nonfinite PUR loss')
        return dict(**{k:v for k,v in result.items() if k!='loss'},loss=total,
            pur_quality_loss=classification,pur_decoder_loss=decoder,
            pur_quality_count=int(quality_valid.sum()),pur_recognition_count=int(trusted.sum()))
