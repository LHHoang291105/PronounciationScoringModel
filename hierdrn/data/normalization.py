"""Immutable acoustic normalizer fitted only on explicitly frozen Train IDs.

No labels or Stress-LPR are read by fit. No NPZ/sidecar is changed. All padding
is excluded from statistics and remains exactly zero in the processed batch.
"""
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from hierdrn.config import _Validated, _decode, _unique_object, _reject_constant, _require
from hierdrn.training.protocol import NormalizationPolicy, canonical_hash, check_hash


def file_hash(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as stream:
        for data in iter(lambda:stream.read(1024*1024),b""):h.update(data)
    return h.hexdigest()


@dataclass(frozen=True)
class FeatureStatistics(_Validated):
    source: str
    variant: str
    source_path: str
    source_sha256: str
    feature_columns: tuple[str, ...]
    fit_utterance_ids: tuple[str, ...]
    validation_utterance_ids: tuple[str, ...]
    valid_phone_count: int
    mean: tuple[float, ...]
    std: tuple[float, ...]
    scale: tuple[float, ...]
    minimum: tuple[float, ...]
    maximum: tuple[float, ...]
    epsilon: float = 1e-8
    variance_ddof: int = 0
    small_variance_scale: float = 1.0

    def _validate(self):
        _require(all(s.strip() for s in (self.source,self.variant,self.source_path)),"Missing feature provenance")
        check_hash(self.source_sha256)
        n=len(self.feature_columns)
        _require(n>0 and len(set(self.feature_columns))==n and all(self.feature_columns),"Invalid feature schema")
        _require(self.fit_utterance_ids and self.validation_utterance_ids and self.valid_phone_count>0,"Missing fit population")
        train,val=set(self.fit_utterance_ids),set(self.validation_utterance_ids)
        _require(len(train)==len(self.fit_utterance_ids) and len(val)==len(self.validation_utterance_ids) and not train&val,
                 "Fit/Validation IDs duplicate or overlap")
        _require(self.epsilon==1e-8 and self.variance_ddof==0 and self.small_variance_scale==1.,"Unregistered variance policy")
        for vector in (self.mean,self.std,self.scale,self.minimum,self.maximum):
            _require(len(vector)==n,"Statistics/feature dimensions differ")
        for mean,std,scale,lo,hi in zip(self.mean,self.std,self.scale,self.minimum,self.maximum):
            _require(std>=0 and lo<=hi and lo-1e-9*max(1,abs(mean))<=mean<=hi+1e-9*max(1,abs(mean)),"Invalid feature statistics")
            _require(scale==(1. if std<=self.epsilon else std),"Invalid zero-variance scale")

    @property
    def small_variance_channels(self):
        return tuple(name for name,std in zip(self.feature_columns,self.std) if std<=self.epsilon)

    @property
    def fit_ids_sha256(self):
        return canonical_hash(self.fit_utterance_ids)

    def to_json(self):
        return json.dumps(asdict(self),indent=2,sort_keys=True,allow_nan=False)

    @classmethod
    def from_json(cls,text):
        data=json.loads(text,object_pairs_hook=_unique_object,parse_constant=_reject_constant)
        return _decode(cls,data,"feature_statistics")


class TrainOnlyFeatureNormalizer:
    def __init__(self,statistics):
        if not isinstance(statistics,FeatureStatistics):raise ValueError("Expected FeatureStatistics")
        self.statistics=statistics

    @classmethod
    def load_verified(cls,path,expected_sha256,dataset,train_ids,validation_ids,*,source,variant):
        """Resolve config statistics with source/schema/split/hash checks, no fit.

        Future Test transformation can use the same frozen training file. This
        loader never computes statistics from the supplied evaluation dataset.
        """
        if file_hash(path)!=expected_sha256:raise ValueError("Normalizer statistics hash mismatch")
        stats=FeatureStatistics.from_json(Path(path).read_text(encoding="utf8"))
        train_path=Path(dataset.path).parent/"train.npz"
        if (stats.source!=source or stats.variant!=variant or stats.feature_columns!=tuple(dataset.feature_columns)
                or Path(stats.source_path).resolve()!=train_path.resolve()
                or file_hash(train_path)!=stats.source_sha256
                or stats.fit_utterance_ids!=tuple(sorted(train_ids))
                or stats.validation_utterance_ids!=tuple(sorted(validation_ids))):
            raise ValueError("Normalizer source, feature order or frozen split differs from config")
        return cls(stats)

    @classmethod
    def fit(cls,dataset,train_ids,validation_ids,*,source,variant,policy=NormalizationPolicy()):
        if dataset.partition!="train" or Path(dataset.path).name!="train.npz":
            raise ValueError("Normalizer fitting is restricted to the official Train archive")
        if policy!=NormalizationPolicy():raise ValueError("Fit requires the frozen primary normalization policy")
        train=tuple(sorted(train_ids));val=tuple(sorted(validation_ids))
        if (not train or not val or len(set(train))!=len(train) or len(set(val))!=len(val)
                or set(train)&set(val) or set(train)|set(val)!=set(dataset.utt_ids)):
            raise ValueError("Frozen Train/Validation partition is incomplete, duplicate or overlapping")
        # Deliberately access only acoustic values/masks, not __getitem__/targets.
        x,mask=dataset._arrays["x"],dataset._arrays["mask"]
        columns=tuple(dataset.feature_columns)
        if (x.ndim!=3 or x.dtype.kind!="f" or mask.dtype!=np.bool_ or mask.shape!=x.shape[:2]
                or len(columns)!=x.shape[-1]):raise ValueError("Acoustic feature/mask schema mismatch")
        rows={uid:i for i,uid in enumerate(dataset.utt_ids)}
        if len(rows)!=len(dataset.utt_ids):raise ValueError("Duplicate utterance in fit source")
        count=0;mean=np.zeros(x.shape[-1],dtype=np.float64);m2=np.zeros_like(mean)
        minimum=np.full_like(mean,np.inf);maximum=np.full_like(mean,-np.inf)
        for uid in train:
            row=rows[uid]
            observed=x[row][mask[row]].astype(np.float64)
            if not len(observed) or not np.isfinite(observed).all():
                raise ValueError("Missing/nonfinite valid acoustic values in Development Train: "+uid)
            size=len(observed);local_mean=observed.mean(0);local_m2=((observed-local_mean)**2).sum(0)
            delta=local_mean-mean;total=count+size
            m2+=local_m2+delta*delta*(count*size/total)
            mean+=delta*(size/total);count=total
            minimum=np.minimum(minimum,observed.min(0));maximum=np.maximum(maximum,observed.max(0))
        std=np.sqrt(np.maximum(m2/count,0.))
        scale=np.where(std<=policy.epsilon,policy.small_variance_scale,std)
        stats=FeatureStatistics(source,variant,str(Path(dataset.path).resolve()),file_hash(dataset.path),columns,train,val,count,
            tuple(mean.tolist()),tuple(std.tolist()),tuple(scale.tolist()),tuple(minimum.tolist()),tuple(maximum.tolist()))
        return cls(stats)

    def transform_batch(self,batch,*,policy=NormalizationPolicy()):
        x=batch["inputs"]["audio_features"]
        valid=batch["inputs"]["phone_valid_mask"]
        padding=batch["inputs"]["padding_mask"]
        if (not isinstance(policy,NormalizationPolicy) or tuple(batch["feature_columns"])!=self.statistics.feature_columns
                or x.ndim!=3 or not x.is_floating_point() or x.shape[-1]!=len(self.statistics.mean)
                or valid.dtype!=torch.bool or padding.dtype!=torch.bool or valid.shape!=x.shape[:2]
                or not torch.equal(valid,~padding) or valid.device!=x.device or padding.device!=x.device):
            raise ValueError("Feature order, shapes, dtype/device or mask convention differs from frozen preprocessing")
        if not torch.isfinite(x[valid]).all():raise ValueError("Nonfinite valid acoustic input")
        safe=x.masked_fill(~valid.unsqueeze(-1),0.)
        if policy.mode=="raw":
            processed=safe
        else:
            # Near-constant GOP floor channels can have std~2e-7. Casting their
            # means to float32 BEFORE subtraction destroys meaningful centering
            # precision. Compute the same z-score in float64, then restore dtype.
            mean=x.new_tensor(self.statistics.mean,dtype=torch.float64)
            scale=x.new_tensor(self.statistics.scale,dtype=torch.float64)
            processed=((safe.to(torch.float64)-mean)/scale).to(x.dtype).masked_fill(~valid.unsqueeze(-1),0.)
        if not torch.isfinite(processed).all():raise ValueError("Nonfinite processed acoustic input")
        result=dict(batch);result["inputs"]=dict(batch["inputs"])
        result["inputs"]["audio_features"]=processed
        return result
