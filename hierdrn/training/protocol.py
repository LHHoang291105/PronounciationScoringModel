"""C2-L1's frozen controlled experiment settings; no optimizer or training loop."""
from dataclasses import asdict, dataclass, field
import hashlib
import json
import math
import csv
from pathlib import Path

from hierdrn.config import (HierDRNRuntimeConfig, StressFusionConfig, _Validated,
                            _decode, _unique_object, _reject_constant, _require)
from hierdrn.training.losses import LossConfig

C2G_TRAIN_HASH="a3e7b436e7dfc127dfe56391fb81a2ba4c221cc285ade4332ec9ae466d24bcef"
C2G_VALIDATION_HASH="e60ca6519cb0679605716d9f8e321f9de423f6e0be5d8cd4eb565179eb104fa0"


def load_frozen_split(directory):
    """Read the existing C2-G CSVs; never generate or optimize a new split."""
    directory=Path(directory);result={}
    for name,filename,expected,count in (("train","train_utt_ids.csv",C2G_TRAIN_HASH,2000),
                                         ("validation","validation_utt_ids.csv",C2G_VALIDATION_HASH,500)):
        path=directory/filename
        if hashlib.sha256(path.read_bytes()).hexdigest()!=expected:raise ValueError("Frozen split hash mismatch: "+filename)
        with path.open(newline="",encoding="utf8") as stream:ids=tuple(row["utt_id"] for row in csv.DictReader(stream))
        if len(ids)!=count or len(set(ids))!=count:raise ValueError("Frozen split identity/count mismatch")
        result[name]=ids
    if set(result["train"])&set(result["validation"]):raise ValueError("Train/Validation overlap")
    return result


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def check_hash(value):
    _require(type(value) is str and len(value) == 64 and all(c in "0123456789abcdef" for c in value), "Expected SHA-256")


@dataclass(frozen=True)
class NormalizationPolicy(_Validated):
    mode: str = "per_feature_zscore"
    epsilon: float = 1e-8
    variance_ddof: int = 0
    small_variance_scale: float = 1.0
    arithmetic: str = "float64_then_restore_input_dtype"

    def _validate(self):
        _require(self.mode in ("per_feature_zscore", "raw"), "Unsupported acoustic preprocessing")
        _require(self.epsilon == 1e-8 and self.variance_ddof == 0 and self.small_variance_scale == 1.,
                 "Frozen normalization uses population variance, epsilon1e-8 and replacement scale1")
        _require(self.arithmetic=="float64_then_restore_input_dtype","Frozen arithmetic precision differs")


@dataclass(frozen=True)
class TrainingPolicy(_Validated):
    optimizer: str = "adam"
    learning_rate: float = 1e-3
    betas: tuple[float, float] = (0.9, 0.999)
    optimizer_epsilon: float = 1e-8
    weight_decay: float = 0.0
    batch_size: int = 25
    max_epochs: int = 50
    scheduler: str = "none"
    early_stopping: bool = False
    gradient_clip_norm: float = 1.0
    selection_metric: str = "validation_word_stress_pcc"
    tie_tolerance: float = 1e-12
    tie_break: str = "earlier_epoch"
    undefined_pcc: str = "ineligible_no_fallback"
    deterministic_algorithms: bool = True
    num_workers: int = 0
    batch_order: str = "numpy_seed_sequence_seed_epoch_independent_rng"

    def _validate(self):
        expected = dict(optimizer="adam", learning_rate=.001, betas=(.9,.999), optimizer_epsilon=1e-8,
            weight_decay=0.,batch_size=25,max_epochs=50,scheduler="none",early_stopping=False,
            gradient_clip_norm=1.,selection_metric="validation_word_stress_pcc",tie_tolerance=1e-12,
            tie_break="earlier_epoch",undefined_pcc="ineligible_no_fallback",deterministic_algorithms=True,
            num_workers=0,batch_order="numpy_seed_sequence_seed_epoch_independent_rng")
        _require(asdict(self) == expected, "Training policy is frozen; preregister changes separately")


@dataclass(frozen=True)
class FeatureBlock(_Validated):
    source: str
    variant: str
    dimension: int
    stats_path: str
    stats_sha256: str

    def _validate(self):
        _require(self.source in ("gopt_original", "kaldi_ours"), "Unsupported GOP source")
        expected = {"V0_GOP84":84,"V6_GOP_F0_Energy_Duration":93}
        _require(self.variant in expected and self.dimension == expected[self.variant], "Feature schema mismatch")
        _require(bool(self.stats_path.strip()), "Missing train-only statistics")
        check_hash(self.stats_sha256)


@dataclass(frozen=True)
class StressCondition(_Validated):
    name: str
    stress: StressFusionConfig

    def _validate(self):
        choices = {"E0":(False,"none","linear"),"E1":(True,"multi_only","linear"),
                   "E2":(True,"all_nucleus_tagged","linear"),"E3":(True,"multi_only","mlp"),
                   "E4":(True,"all_nucleus_tagged","mlp")}
        _require(self.name in choices, "Unknown primary condition")
        _require(self.stress == StressFusionConfig(*choices[self.name]), "Condition does not match frozen stress policy")


def primary_conditions():
    return tuple(StressCondition(name, StressFusionConfig(*args)) for name,args in (
        ("E0",(False,"none","linear")),("E1",(True,"multi_only","linear")),
        ("E2",(True,"all_nucleus_tagged","linear")),("E3",(True,"multi_only","mlp")),
        ("E4",(True,"all_nucleus_tagged","mlp"))))


@dataclass(frozen=True)
class ControlledTrainingProtocol(_Validated):
    train_split_sha256: str
    validation_split_sha256: str
    phone_vocabulary: tuple[str, ...]
    phone_vocabulary_sha256: str
    feature_blocks: tuple[FeatureBlock, ...]
    schema_version: int = 1
    model_name: str = "HierDRN-inspired controlled baseline"
    primary_source: str = "gopt_original"
    primary_variant: str = "V0_GOP84"
    base_model: HierDRNRuntimeConfig = field(default_factory=lambda: HierDRNRuntimeConfig(84,43))
    primary_loss: LossConfig = field(default_factory=lambda: LossConfig(1.,1.,1.))
    secondary_loss: LossConfig = field(default_factory=lambda: LossConfig(1.,0.,1.))
    normalization: NormalizationPolicy = field(default_factory=NormalizationPolicy)
    training: TrainingPolicy = field(default_factory=TrainingPolicy)
    conditions: tuple[StressCondition, ...] = field(default_factory=primary_conditions)
    seeds: tuple[int, ...] = (42,43,44)
    word_readout: str = "mean_of_phone_predictions_v1"
    word_score_divisor: float = 5.0
    phone_score_divisor: float = 1.0
    fit_utterances: int = 2000
    validation_utterances: int = 500

    def _validate(self):
        _require(self.schema_version == 1 and self.model_name == "HierDRN-inspired controlled baseline", "Unregistered baseline")
        for value in (self.train_split_sha256,self.validation_split_sha256,self.phone_vocabulary_sha256):check_hash(value)
        _require(self.train_split_sha256==C2G_TRAIN_HASH and self.validation_split_sha256==C2G_VALIDATION_HASH,"Do not change the C2-G split")
        _require(self.phone_vocabulary_sha256 == canonical_hash(self.phone_vocabulary), "Vocabulary hash mismatch")
        _require(len(self.phone_vocabulary)==43 and len(set(self.phone_vocabulary))==43 and
                 self.phone_vocabulary[:4]==("<PAD>","<UNUSED_RAW_0>","<UNUSED_RAW_1>","<UNUSED_RAW_2>"), "Vocabulary43 contract mismatch")
        _require(self.primary_source=="gopt_original" and self.primary_variant=="V0_GOP84", "Primary input is frozen")
        _require(self.base_model==HierDRNRuntimeConfig(84,43), "Do not change the approved backbone")
        _require(self.primary_loss==LossConfig(1.,1.,1.) and self.secondary_loss==LossConfig(1.,0.,1.), "Objective is frozen")
        _require(self.normalization.mode=="per_feature_zscore", "Primary input must use train-only per-feature z-score")
        _require(self.seeds==(42,43,44) and tuple(c.name for c in self.conditions)==("E0","E1","E2","E3","E4"), "Frozen seeds/conditions differ")
        _require(self.word_readout=="mean_of_phone_predictions_v1" and self.word_score_divisor==5 and self.phone_score_divisor==1,
                 "Readout/label scaling is frozen")
        _require(self.fit_utterances==2000 and self.validation_utterances==500, "Frozen split counts differ")
        blocks = {(b.source,b.variant) for b in self.feature_blocks}
        _require(len(blocks)==len(self.feature_blocks)==4 and blocks=={
            (source,variant) for source in ("gopt_original","kaldi_ours") for variant in ("V0_GOP84","V6_GOP_F0_Energy_Duration")},
            "Four independently fitted input blocks are required")

    def to_json(self):
        return json.dumps(asdict(self),sort_keys=True,indent=2,allow_nan=False)

    @classmethod
    def from_json(cls,text):
        _require(type(text) is str,"Expected JSON text")
        data=json.loads(text,object_pairs_hook=_unique_object,parse_constant=_reject_constant)
        return _decode(cls,data,"controlled_protocol")


def is_better_checkpoint(candidate_pcc, epoch, best_pcc=None, best_epoch=None):
    """Frozen PCC-only selection. Undefined values are ineligible, never MAE fallback."""
    if type(epoch) is not int or not 1 <= epoch <= 50:
        raise ValueError("Checkpoint epoch must be1..50")
    if candidate_pcc is None:
        return False
    if type(candidate_pcc) not in (float,int):
        raise ValueError("PCC must be numeric or None")
    if not math.isfinite(candidate_pcc):
        return False
    if not -1 <= candidate_pcc <= 1:
        raise ValueError("PCC outside[-1,1]")
    if best_pcc is None:
        return True
    if (type(best_pcc) not in (float,int) or not math.isfinite(best_pcc) or not -1 <= best_pcc <= 1
            or type(best_epoch) is not int or not 1 <= best_epoch <= 50):
        raise ValueError("Invalid incumbent checkpoint")
    return candidate_pcc > best_pcc + 1e-12 or (abs(candidate_pcc-best_pcc)<=1e-12 and epoch<best_epoch)
