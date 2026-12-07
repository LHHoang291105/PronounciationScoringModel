"""Strict, dependency-free contracts and baseline-compatible runtime settings.

This module defines contracts, not feature extraction or model behavior.
Input adapters will keep raw waveforms separate from extracted features, convert
phone IDs/one-hot to the requested representation, and align features to phone
positions before HierDRN. Scoring targets never form part of model input.

Implementation assumptions: batch-first tensors, right padding with zero,
True=padding, shifted phone IDs reserving 0, and explicit frame-to-phone reduction.
SingleSyllableScore retains the paper's T/I/R names because their complete target
mapping has not been verified. Capability flags describe caller-supplied metadata,
not verified dataset availability. No dataset preset fabricates missing labels.

All fields are required, including optional fields whose value may be None.
Configurations are immutable; JSON uses arrays for tuples. PUR's paper formula
and inference protocol remain uncertain: enabling it requires explicit decoding
and an explicit inference bypass assumption. Nothing executes PUR here.
"""

from __future__ import annotations

import json
import math
import types
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import get_args, get_origin, get_type_hints


class ConfigError(ValueError):
    """Invalid or incompatible configuration."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ConfigError(message)


def _choice(value: str, choices: tuple[str, ...], name: str) -> None:
    _require(value in choices, f"{name} must be one of {choices}; got {value!r}")


def _positive(value: int | float, name: str) -> None:
    _require(value > 0, f"{name} must be positive")


def _check_type(value: object, annotation: object, path: str) -> None:
    origin = get_origin(annotation)
    if origin is types.UnionType:
        for member in get_args(annotation):
            try:
                _check_type(value, member, path)
                return
            except ConfigError:
                pass
        raise ConfigError(f"{path} has an invalid type")
    if origin is tuple:
        _require(type(value) is tuple, f"{path} must be a tuple")
        args = get_args(annotation)
        if len(args) == 2 and args[1] is Ellipsis:
            for index, item in enumerate(value):
                _check_type(item, args[0], f"{path}[{index}]")
        else:
            _require(len(value) == len(args), f"{path} has an invalid length")
            for index, (item, kind) in enumerate(zip(value, args)):
                _check_type(item, kind, f"{path}[{index}]")
    elif is_dataclass(annotation):
        _require(type(value) is annotation, f"{path} must be {annotation.__name__}")
        hints = get_type_hints(annotation)
        for field in fields(annotation):
            _check_type(getattr(value, field.name), hints[field.name], f"{path}.{field.name}")
    elif annotation is float:
        _require(type(value) in (int, float), f"{path} must be a number, not bool")
        try:
            finite = math.isfinite(value)
        except OverflowError:
            finite = False
        _require(finite, f"{path} must be finite")
    else:
        _require(type(value) is annotation, f"{path} must be {annotation.__name__}")


class _Validated:
    def __post_init__(self) -> None:
        hints = get_type_hints(type(self))
        for field in fields(self):
            _check_type(getattr(self, field.name), hints[field.name], field.name)
        self._validate()


@dataclass(frozen=True)
class FeatureConfig(_Validated):
    kind: str
    extractor_id: str
    dimension: int
    time_axis: str
    sample_rate_hz: int | None

    def _validate(self) -> None:
        _choice(self.kind, ("gop", "mfcc", "custom"), "feature.kind")
        _require(bool(self.extractor_id.strip()), "extractor_id must not be empty")
        _positive(self.dimension, "feature.dimension")
        _choice(self.time_axis, ("phone", "frame"), "feature.time_axis")
        if self.sample_rate_hz is not None:
            _positive(self.sample_rate_hz, "sample_rate_hz")


@dataclass(frozen=True)
class InputConfig(_Validated):
    source: str
    features: FeatureConfig
    phone_representation: str
    phone_vocab_size: int
    alignment: str
    frame_reduction: str
    word_alignment: str
    padding_side: str
    padding_value: float
    phone_padding_id: int
    mask_true_is_padding: bool
    max_length: int
    truncation: str

    def _validate(self) -> None:
        _choice(self.source, ("raw_audio", "extracted_features"), "input.source")
        _choice(self.phone_representation, ("ids", "one_hot"), "phone_representation")
        _require(self.phone_vocab_size > 1, "phone_vocab_size must include padding and a phone")
        _choice(self.alignment, ("prealigned_phone", "provided_spans", "forced_alignment"), "alignment")
        _choice(self.frame_reduction, ("none", "mean", "max"), "frame_reduction")
        _choice(self.word_alignment, ("word_ids", "word_spans"), "word_alignment")
        _choice(self.padding_side, ("right",), "padding_side")
        _require(self.padding_value == 0, "Only zero feature padding is supported")
        _require(self.phone_padding_id == 0, "phone_padding_id must be 0")
        _require(self.mask_true_is_padding, "mask convention must be True=padding")
        _positive(self.max_length, "max_length")
        _choice(self.truncation, ("error", "truncate"), "truncation")
        if self.source == "raw_audio":
            _require(self.features.sample_rate_hz is not None, "raw_audio requires sample_rate_hz")
            _require(self.features.time_axis == "frame", "raw_audio extraction must declare frame features")
        if self.features.time_axis == "phone":
            _require(self.alignment == "prealigned_phone", "phone features require prealigned_phone")
            _require(self.frame_reduction == "none", "phone features require frame_reduction=none")
        else:
            _require(self.alignment != "prealigned_phone", "frame features require an alignment strategy")
            _require(self.frame_reduction != "none", "frame features require explicit reduction")


@dataclass(frozen=True)
class ScoreHeadConfig(_Validated):
    name: str
    target_min: float
    target_max: float

    def _validate(self) -> None:
        _require(bool(self.name.strip()), "score head name must not be empty")
        _require(self.target_min < self.target_max, "target_min must be less than target_max")


@dataclass(frozen=True)
class DatasetConfig(_Validated):
    name: str
    word_heads: tuple[ScoreHeadConfig, ...]
    normalized_score_range: tuple[float, float]
    unit_types: tuple[str, ...]
    standardness_labels: tuple[int, ...]
    has_unit_sequences: bool
    has_unit_standardness: bool

    def _validate(self) -> None:
        _choice(self.name, ("speechocean762", "single_syllable_score"), "dataset.name")
        names = tuple(head.name for head in self.word_heads)
        expected = (("accuracy", "stress", "total") if self.name == "speechocean762"
                    else ("score_T", "score_I", "score_R"))
        _require(len(names) == len(expected) and set(names) == set(expected),
                 f"{self.name} word heads must contain exactly {expected}; order is explicit")
        lo, hi = self.normalized_score_range
        _require(lo < hi, "normalized_score_range must be increasing")
        if self.name == "speechocean762":
            _require(not self.has_unit_sequences and not self.has_unit_standardness,
                     "SpeechOcean762 does not provide the Mandarin unit labels needed by PUR")
            _require(self.unit_types == () and self.standardness_labels == (),
                     "SpeechOcean762 must not declare Mandarin unit types or standardness labels")
        else:
            _require(self.unit_types == ("initial", "rhyme", "tone"),
                     "SingleSyllableScore unit order must be initial, rhyme, tone")
            _require(self.standardness_labels == (0, 1, 2),
                     "SingleSyllableScore standardness labels must be (0, 1, 2)")


@dataclass(frozen=True)
class RecurrentConfig(_Validated):
    kind: str
    hidden_size_per_direction: int
    num_layers: int
    dropout: float

    @property
    def native_output_dim(self) -> int:
        return self.hidden_size_per_direction * (2 if self.kind == "bilstm" else 1)

    def _validate(self) -> None:
        _choice(self.kind, ("lstm", "bilstm", "gru"), "recurrent.kind")
        _positive(self.hidden_size_per_direction, "hidden_size_per_direction")
        _positive(self.num_layers, "recurrent.num_layers")
        _require(0 <= self.dropout < 1, "recurrent.dropout must be in [0, 1)")
        _require(self.num_layers > 1 or self.dropout == 0,
                 "single-layer recurrent dropout must be 0 (inter-layer dropout)")


@dataclass(frozen=True)
class CGAConfig(_Validated):
    enabled: bool
    convolution_enabled: bool
    transformer_enabled: bool
    gating_enabled: bool
    cross_attention_enabled: bool
    kernel_size: int
    convolution_depth: int
    expansion: int
    transformer_layers: int

    def _validate(self) -> None:
        _require(self.kernel_size > 0 and self.kernel_size % 2 == 1,
                 "kernel_size must be a positive odd integer for length-preserving padding")
        _positive(self.convolution_depth, "convolution_depth")
        _positive(self.expansion, "expansion")
        _positive(self.transformer_layers, "cga.transformer_layers")
        branches = (self.convolution_enabled, self.transformer_enabled,
                    self.gating_enabled, self.cross_attention_enabled)
        if self.enabled:
            _require(self.convolution_enabled or self.transformer_enabled,
                     "enabled CGA requires convolution or Transformer")
        else:
            _require(not any(branches), "disabled CGA must explicitly disable all its branches")


@dataclass(frozen=True)
class ModelConfig(_Validated):
    dimension: int
    attention_heads: int
    feedforward_dimension: int
    dropout: float
    input_transformer_layers: int
    input_fusion: str
    positional_encoding: str
    recurrent: RecurrentConfig
    unit_cga: CGAConfig
    word_cga: CGAConfig
    unit_prediction_enabled: bool
    standardness_enabled: bool

    def _validate(self) -> None:
        _positive(self.dimension, "model.dimension")
        _positive(self.attention_heads, "attention_heads")
        _require(self.dimension % self.attention_heads == 0,
                 "model.dimension must be divisible by attention_heads")
        _positive(self.feedforward_dimension, "feedforward_dimension")
        _positive(self.input_transformer_layers, "input_transformer_layers")
        _require(0 <= self.dropout < 1, "model.dropout must be in [0, 1)")
        _choice(self.input_fusion, ("add", "concat_projection"), "input_fusion")
        _choice(self.positional_encoding, ("none", "sinusoidal", "learned"), "positional_encoding")


@dataclass(frozen=True)
class PURConfig(_Validated):
    enabled: bool
    alpha: float
    epsilon: float
    decoding: str
    inference: str

    def _validate(self) -> None:
        _positive(self.alpha, "pur.alpha")
        _positive(self.epsilon, "pur.epsilon")
        _choice(self.decoding, ("unresolved", "discrete_tokens"), "pur.decoding")
        _choice(self.inference, ("unresolved", "without_pur"), "pur.inference")
        if self.enabled:
            _require(self.decoding != "unresolved", "enabled PUR requires explicit decoding")
            _require(self.inference != "unresolved", "enabled PUR requires an explicit inference assumption")


@dataclass(frozen=True)
class TrainingConfig(_Validated):
    optimizer: str
    learning_rate: float
    batch_size: int
    epochs: int
    seed: int
    word_loss_weight: float
    standardness_loss_weight: float

    def _validate(self) -> None:
        _choice(self.optimizer, ("adam", "adamw"), "optimizer")
        _positive(self.learning_rate, "learning_rate")
        _positive(self.batch_size, "batch_size")
        _positive(self.epochs, "epochs")
        _require(0 <= self.seed < 2**32, "seed must be in [0, 2**32)")
        _require(self.word_loss_weight >= 0 and self.standardness_loss_weight >= 0,
                 "loss weights must be non-negative")
        _require(self.word_loss_weight + self.standardness_loss_weight > 0,
                 "at least one loss weight must be positive")


@dataclass(frozen=True)
class DataLoaderConfig(_Validated):
    """NPZ loading settings, separate from the architecture schema.

    Source is explicit to avoid silently substituting official GOP for local GOP.
    Speaker prefix grouping is an explicit SpeechOcean762 ID-format assumption.
    No learned feature normalization is performed by this loader.
    """

    variant_dir: str
    source: str
    batch_size: int = 25
    validation_fraction: float = 0.2
    seed: int = 42
    num_workers: int = 0
    raw_phone_vocab_size: int = 42
    speaker_prefix_length: int = 5
    normalize_word_scores: bool = True
    expected_dimension: int | None = None
    stress_mode: str = "none"
    stress_sidecar_root: str | None = None

    @property
    def gop_source(self) -> str:
        return "gopt_original" if self.source == "gopt_reference" else self.source

    @property
    def variant(self) -> str:
        return Path(self.variant_dir).name

    @classmethod
    def from_roots(cls, experiments_root: str, *, gop_source="kaldi_ours",
                   variant="V0_GOP84", stress_mode="all_nucleus_tagged", **settings):
        """C2-F preset; old explicit-path callers retain stress_mode=none."""
        _require(type(experiments_root) is str and bool(experiments_root.strip()),
                 "experiments_root must be a nonempty string")
        _choice(gop_source, ("kaldi_ours", "gopt_original"), "gop_source")
        _choice(variant, ("V0_GOP84", "V6_GOP_F0_Energy_Duration"), "variant")
        root = Path(experiments_root)
        family = "Kaldi_Ours_Variants" if gop_source == "kaldi_ours" else "Original_Gop_Variants"
        return cls(variant_dir=str(root / family / variant), source=gop_source,
                   stress_mode=stress_mode,
                   stress_sidecar_root=None if stress_mode == "none" else str(root / "Wang2023_StressLPR"),
                   **settings)

    def to_json(self) -> str:
        return json.dumps(asdict(self), allow_nan=False, indent=2)

    @classmethod
    def from_json(cls, text: str):
        return _decode(cls, json.loads(text, object_pairs_hook=_unique_object,
                                      parse_constant=_reject_constant), "data")

    def _validate(self) -> None:
        _require(bool(self.variant_dir.strip()), "variant_dir must not be empty")
        _choice(self.source, ("kaldi_ours", "gopt_original", "gopt_reference"), "data.source")
        _choice(self.stress_mode, ("none", "multi_only", "all_nucleus_tagged"), "stress_mode")
        if self.stress_sidecar_root is not None:
            _require(bool(self.stress_sidecar_root.strip()), "stress_sidecar_root must not be empty")
        _require(self.stress_mode == "none" or self.stress_sidecar_root is not None,
                 "Enabled Stress-LPR requires stress_sidecar_root")
        _positive(self.batch_size, "data.batch_size")
        _require(0 < self.validation_fraction < 1, "validation_fraction must be in (0, 1)")
        _require(0 <= self.seed < 2**32, "data.seed must be in [0, 2**32)")
        _require(self.num_workers >= 0, "num_workers must be non-negative")
        _positive(self.raw_phone_vocab_size, "raw_phone_vocab_size")
        _positive(self.speaker_prefix_length, "speaker_prefix_length")
        if self.expected_dimension is not None:
            _positive(self.expected_dimension, "expected_dimension")


def _decode(annotation: object, value: object, path: str) -> object:
    if is_dataclass(annotation):
        _require(type(value) is dict, f"{path} must be an object")
        # C2-L1/L2A JSON/checkpoints predate this one optional runtime switch.
        # Every original field remains mandatory; never rewrite the frozen JSON.
        if annotation is globals().get("HierDRNRuntimeConfig") and "architecture_variant" not in value:
            value={**value,"architecture_variant":"baseline"}
        if annotation is globals().get("HierDRNRuntimeConfig") and "reference" not in value:
            value={**value,"reference":asdict(ReferenceStressFusionConfig())}
        names = {field.name for field in fields(annotation)}
        unknown = set(value) - names
        missing = names - set(value)
        _require(not unknown, f"{path}: unsupported fields {sorted(unknown, key=str)}")
        _require(not missing, f"{path}: missing fields {sorted(missing)}")
        hints = get_type_hints(annotation)
        return annotation(**{key: _decode(hints[key], item, f"{path}.{key}")
                             for key, item in value.items()})
    if get_origin(annotation) is tuple:
        _require(type(value) is list, f"{path} must be a JSON array")
        args = get_args(annotation)
        if len(args) == 2 and args[1] is Ellipsis:
            return tuple(_decode(args[0], item, f"{path}[{i}]") for i, item in enumerate(value))
        _require(len(value) == len(args), f"{path} has an invalid length")
        return tuple(_decode(kind, item, f"{path}[{i}]")
                     for i, (kind, item) in enumerate(zip(args, value)))
    _check_type(value, annotation, path)
    return value


def _unique_object(pairs: list[tuple[str, object]]) -> dict:
    result = {}
    for key, value in pairs:
        _require(key not in result, f"duplicate JSON field: {key}")
        result[key] = value
    return result


def _reject_constant(value: str) -> None:
    raise ConfigError(f"non-finite JSON constant: {value}")


@dataclass(frozen=True)
class ExperimentConfig(_Validated):
    schema_version: int
    name: str
    dataset: DatasetConfig
    input: InputConfig
    model: ModelConfig
    pur: PURConfig
    training: TrainingConfig

    def _validate(self) -> None:
        _require(self.schema_version == 1, "Only schema_version=1 is supported")
        _require(bool(self.name.strip()), "experiment name must not be empty")
        if self.model.unit_prediction_enabled:
            _require(self.dataset.has_unit_sequences, "unit prediction requires unit sequence labels")
        if self.model.standardness_enabled:
            _require(self.dataset.has_unit_standardness, "standardness head requires standardness labels")
        if self.training.standardness_loss_weight > 0:
            _require(self.model.standardness_enabled, "standardness loss requires an enabled head")
        if self.pur.enabled:
            _require(self.dataset.name == "single_syllable_score", "PUR is unavailable for SpeechOcean762")
            _require(self.dataset.has_unit_sequences and self.dataset.has_unit_standardness,
                     "PUR requires unit sequences and standardness labels")
            _require(self.model.unit_prediction_enabled and self.model.standardness_enabled,
                     "PUR requires both unit prediction and standardness heads")

    @classmethod
    def from_dict(cls, data: dict) -> ExperimentConfig:
        """Read a JSON-shaped dictionary; reject unknown and missing fields."""
        return _decode(cls, data, "config")

    @classmethod
    def from_json(cls, text: str) -> ExperimentConfig:
        """Read JSON text without accessing the filesystem."""
        _require(type(text) is str, "JSON input must be a string")
        try:
            data = json.loads(text, object_pairs_hook=_unique_object, parse_constant=_reject_constant)
        except (json.JSONDecodeError, RecursionError) as error:
            raise ConfigError(f"Invalid JSON: {error}") from error
        return cls.from_dict(data)

    def to_dict(self) -> dict:
        """Return independent JSON-compatible containers, including arrays."""
        return json.loads(json.dumps(asdict(self), allow_nan=False))

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, sort_keys=True, allow_nan=False)


@dataclass(frozen=True)
class StressLPRConfig(_Validated):
    """Feature-use policy only; never changes detector input or normalization.

    Standalone until HierDRN integration is approved; existing experiment JSON
    remains unchanged. No default mode implies a validation-based preference.
    """
    mode: str

    def _validate(self) -> None:
        _choice(self.mode, ("multi_only", "all_nucleus_tagged"), "stress_lpr.mode")

    @classmethod
    def from_json(cls, text: str) -> StressLPRConfig:
        _require(type(text) is str, "JSON input must be a string")
        try:
            data = json.loads(text, object_pairs_hook=_unique_object, parse_constant=_reject_constant)
        except (json.JSONDecodeError, RecursionError) as error:
            raise ConfigError(f"Invalid JSON: {error}") from error
        return _decode(cls, data, "stress_lpr")

    def to_json(self) -> str:
        return json.dumps(asdict(self), sort_keys=True, allow_nan=False)


@dataclass(frozen=True)
class StressLPRAdapterConfig(_Validated):
    """Independent projection settings; existing model/experiment schema unchanged.

    Mode names identify the incoming DataLoader feature policy. The adapter has
    no word/nucleus-count inputs and never re-infers or changes that policy.
    mode=none or enabled=False produces an exactly zero branch.
    """

    hidden_dim: int
    enabled: bool
    mode: str
    bias: bool = True
    adapter_type: str = "linear"
    mlp_hidden_dim: int = 32

    def _validate(self) -> None:
        _positive(self.hidden_dim, "stress_adapter.hidden_dim")
        _choice(self.mode, ("none", "multi_only", "all_nucleus_tagged"), "stress_adapter.mode")
        _choice(self.adapter_type, ("linear", "mlp"), "stress_adapter.adapter_type")
        _positive(self.mlp_hidden_dim, "stress_adapter.mlp_hidden_dim")

    @classmethod
    def from_json(cls, text: str) -> StressLPRAdapterConfig:
        _require(type(text) is str, "JSON input must be a string")
        try:
            data = json.loads(text, object_pairs_hook=_unique_object, parse_constant=_reject_constant)
        except (json.JSONDecodeError, RecursionError) as error:
            raise ConfigError(f"Invalid JSON: {error}") from error
        if type(data) is dict:
            # Explicit C2-H JSON migration: only the two new optional fields default.
            data.setdefault("adapter_type", "linear")
            data.setdefault("mlp_hidden_dim", 32)
        return _decode(cls, data, "stress_adapter")

    def to_json(self) -> str:
        return json.dumps(asdict(self), sort_keys=True, allow_nan=False)


@dataclass(frozen=True)
class StressFusionConfig(_Validated):
    """C2-I policy reused for C2-K. Scale 0.1 is an untuned fixed assumption.

    mlp_hidden_dim is the internal MLP width, never the encoder output width.
    Default-off creates no adapter parameters and preserves legacy state keys.
    """

    enabled: bool = False
    stress_mode: str = "none"
    adapter_type: str = "linear"
    mlp_hidden_dim: int = 32
    scale: float = 0.1
    fusion: str = "early_add"

    @property
    def active(self) -> bool:
        return self.enabled and self.stress_mode != "none"

    def _validate(self):
        _choice(self.stress_mode, ("none", "multi_only", "all_nucleus_tagged"), "stress_mode")
        _choice(self.adapter_type, ("linear", "mlp"), "adapter_type")
        _positive(self.mlp_hidden_dim, "mlp_hidden_dim")
        _require(self.scale >= 0, "stress scale must be non-negative")
        _choice(self.fusion, ("early_add",), "fusion")

    @classmethod
    def from_dict(cls, data):
        _require(type(data) is dict, "stress configuration must be an object")
        unknown = set(data) - {f.name for f in fields(cls)}
        _require(not unknown, f"Unsupported stress fields: {sorted(unknown, key=str)}")
        return cls(**data)


@dataclass(frozen=True)
class ReferenceStressFusionConfig(_Validated):
    """Prospective reference-only branch; no detector or quality-score inputs.

    All explicit reference vowels are used, independently of LPR eligibility.
    Fixed scale0.1 is an implementation assumption, not Validation-selected.
    """
    enabled: bool = False
    scale: float = 0.1

    def _validate(self):
        _require(self.scale>=0,"Reference scale must be nonnegative")


@dataclass(frozen=True)
class HierDRNRuntimeConfig(_Validated):
    """Executable baseline and one-at-a-time preregistered architecture switches.

    Baseline serialization retains the C2-L2A schema. Architecture + active
    Stress-LPR combinations are rejected until a separate C2-L4 authorization.
    """

    gop_dim: int
    phone_vocab_size: int
    hidden_dim: int = 128
    num_heads: int = 4
    ffn_dim: int = 256
    num_layers: int = 2
    dropout: float = 0.1
    conv_expansion: int = 2
    conv_depth: int = 3
    cga_tf_layers: int = 3
    bound_scores: bool = True
    stress: StressFusionConfig = field(default_factory=StressFusionConfig)
    architecture_variant: str = "baseline"
    reference: ReferenceStressFusionConfig = field(default_factory=ReferenceStressFusionConfig)

    def _validate(self):
        _require(self.architecture_variant in ("baseline","A1_BiLSTM","A2_GRU","A3_CNN_K5",
            "A4_NO_LSTM","A4_NO_CNN","A4_NO_GATED_ATTENTION"), "Unsupported architecture variant")
        _require(self.architecture_variant=="baseline" or (not self.stress.active and not self.reference.enabled),
                 "Architecture ablations require stress/reference branches disabled; combined studies are not enabled")
        _require(self.architecture_variant!="A1_BiLSTM" or self.hidden_dim%2==0,
                 "BiLSTM requires an even hidden dimension")
        for name in ("gop_dim", "hidden_dim", "num_heads", "ffn_dim", "num_layers",
                     "conv_expansion", "conv_depth", "cga_tf_layers"):
            _positive(getattr(self, name), name)
        _require(self.phone_vocab_size > 1, "Vocabulary must include padding and a phone")
        _require(self.hidden_dim % self.num_heads == 0, "hidden_dim must be divisible by num_heads")
        _require(0 <= self.dropout < 1, "dropout must be in [0,1)")

    def to_json(self):
        data=asdict(self)
        if self.architecture_variant=="baseline":data.pop("architecture_variant")
        if self.reference==ReferenceStressFusionConfig():data.pop("reference")
        return json.dumps(data, indent=2, sort_keys=True, allow_nan=False)

    @classmethod
    def from_json(cls, text):
        _require(type(text) is str, "JSON input must be a string")
        try:
            data = json.loads(text, object_pairs_hook=_unique_object, parse_constant=_reject_constant)
        except (json.JSONDecodeError, RecursionError) as error:
            raise ConfigError(f"Invalid JSON: {error}") from error
        return _decode(cls, data, "hierdrn_runtime")
