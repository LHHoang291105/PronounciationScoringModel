"""Isolated PUR building blocks. Not connected to HierDRN or its training runner.

The learned scalar-to-symbol decoder is an explicit experimental assumption:
the paper does not specify it. Its raw scalar is not a pronunciation score.
Paper rewards can be numerically extreme; this module does not silently clamp,
normalize or insert them into the controlled English baseline.
"""
import math
from numbers import Integral
import torch
from torch import nn


def _vocabulary(vocabulary):
    if (type(vocabulary) is not tuple or len(vocabulary)<2 or vocabulary[0]!='<PAD>'
            or any(type(v) is not str or not v for v in vocabulary)
            or len(set(vocabulary))!=len(vocabulary)):
        raise ValueError('Explicit unique vocabulary required, PAD at0')
    return vocabulary


class PURUnitHeads(nn.Module):
    """h[B,L,D] -> scalar -> learned vocabulary decoder, and quality logits3.

    No labels, reference IDs, word scores, CTC, pretrained teacher, or targets are
    read here. The caller decides which representation and valid supervision to
    use. Argmax gives a sequence aligned to the input positions, not a complete
    insertion/deletion-capable speech recognizer.
    """
    def __init__(self,hidden_dim,vocabulary,decoder_hidden_dim=32):
        super().__init__()
        if any(type(v) is not int or v<=0 for v in (hidden_dim,decoder_hidden_dim)):
            raise ValueError('Positive integer head dimensions required')
        self.vocabulary=_vocabulary(vocabulary);self.hidden_dim=hidden_dim
        self.prediction_linear=nn.Linear(hidden_dim,1)
        self.prediction_decoder=nn.Sequential(nn.Linear(1,decoder_hidden_dim),nn.GELU(),
            nn.Linear(decoder_hidden_dim,len(vocabulary)))
        self.class_linear=nn.Linear(hidden_dim,3)

    def forward(self,h,phone_valid_mask):
        valid=phone_valid_mask
        if (h.ndim!=3 or h.shape[-1]!=self.hidden_dim or not h.is_floating_point()
                or valid.shape!=h.shape[:2] or valid.dtype!=torch.bool or valid.device!=h.device):
            raise ValueError('Expected floating h[B,L,D], bool True-valid mask[B,L]')
        if not torch.isfinite(h[valid]).all():raise ValueError('Nonfinite valid head input')
        x=h.masked_fill(~valid[...,None],0)
        scalar=self.prediction_linear(x).squeeze(-1)
        logits=self.prediction_decoder(scalar[...,None])
        # Padding is never a decoded speech symbol. Use a finite sentinel.
        class_mask=torch.arange(len(self.vocabulary),device=h.device)==0
        logits=logits.masked_fill(class_mask,torch.finfo(logits.dtype).min)
        probabilities=logits.softmax(-1).masked_fill(~valid[...,None],0)
        tokens=logits.argmax(-1).masked_fill(~valid,0).detach()
        quality=self.class_linear(x)
        quality_probabilities=quality.softmax(-1).masked_fill(~valid[...,None],0)
        return dict(prediction_scalar=scalar.masked_fill(~valid,0),
            prediction_logits=logits.masked_fill(~valid[...,None],0),
            prediction_probabilities=probabilities,prediction_ids=tokens,
            standardness_logits=quality.masked_fill(~valid[...,None],0),
            standardness_probabilities=quality_probabilities,
            standardness_expected=(quality_probabilities*quality.new_tensor([0,1,2])).sum(-1),
            standardness_class=quality.argmax(-1).masked_fill(~valid,-1).detach())


def levenshtein_tokens(prediction,reference):
    """Distance on symbol sequences, not floating scores or numeric ID geometry."""
    for sequence in (prediction,reference):
        if not isinstance(sequence,(tuple,list)) or any(
                not isinstance(v,Integral) or isinstance(v,bool) or v<=0 for v in sequence):
            raise ValueError('Sequences must contain positive discrete non-PAD IDs')
    previous=list(range(len(reference)+1))
    for i,p in enumerate(prediction,1):
        current=[i]
        for j,r in enumerate(reference,1):
            current.append(min(previous[j]+1,current[-1]+1,previous[j-1]+int(p!=r)))
        previous=current
    return previous[-1]


class PaperPURReward(nn.Module):
    """Eq14 raw reward per word/unit: alpha*(1/(distance+epsilon)+quality).

    Quality must be a model prediction, not an expert target at inference.
    The vocabulary is shared explicitly with the prediction decoder/reference.
    All rewards are detached. No English Accuracy/Stress/Total mapping is assumed.
    """
    def __init__(self,vocabulary,alpha=1.,epsilon=1e-4):
        super().__init__();self.vocabulary=_vocabulary(vocabulary)
        if any(type(v) not in (int,float) or not math.isfinite(v) or v<=0 for v in (alpha,epsilon)):
            raise ValueError('Positive finite alpha/epsilon required')
        self.alpha=alpha;self.epsilon=epsilon

    @torch.no_grad()
    def forward(self,predictions,references,quality_scores):
        if (not isinstance(predictions,(list,tuple)) or not isinstance(references,(list,tuple))
                or len(predictions)!=len(references) or not isinstance(quality_scores,torch.Tensor)
                or quality_scores.shape!=(len(predictions),) or not quality_scores.is_floating_point()
                or not torch.isfinite(quality_scores).all()
                or ((quality_scores<0)|(quality_scores>2)).any()):
            raise ValueError('One finite predicted quality score[0,2] per word/unit required')
        distances=[]
        for p,r in zip(predictions,references):
            distance=levenshtein_tokens(p,r)
            if any(v>=len(self.vocabulary) for v in (*p,*r)):raise ValueError('Token outside shared vocabulary')
            distances.append(distance)
        d=torch.tensor(distances,dtype=torch.float64,device=quality_scores.device)
        reward=self.alpha*(1/(d+self.epsilon)+quality_scores.detach().double())
        if not torch.isfinite(reward).all():raise ValueError('Nonfinite PUR reward')
        return dict(edit_distance=d.to(torch.long),reward=reward)


def aggregate_mandarin_rewards(initial,rhyme,tone):
    """Eq15-17, T/I/R of the Mandarin task; R is NOT English Word Stress."""
    if (initial.shape!=rhyme.shape or initial.shape!=tone.shape
            or initial.device!=rhyme.device or initial.device!=tone.device
            or any(not torch.isfinite(x).all() for x in (initial,rhyme,tone))):
        raise ValueError('Three matching finite unit rewards required')
    return dict(T=(initial.detach()+rhyme.detach()+tone.detach())/3,
                I=initial.detach(),R=(rhyme.detach()+tone.detach())/2)
