"""Unified V2 configuration contracts only; no model, I/O or training imports.

Preset mode owns the feature branch choices. Custom mode owns its checkboxes.
Requested options are retained for previews; fingerprints use effective choices.
Fixed settings describe the proposed experiment, not verified data availability.
The V1 runtime/factory/checkpoint contracts are deliberately not modified here.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from datetime import datetime
import hashlib
import json
from pathlib import PurePosixPath, PureWindowsPath
import re
from types import MappingProxyType, UnionType
from typing import get_args, get_origin, get_type_hints
import unicodedata

from hierdrn.config import ConfigError


def _require(condition, message):
    if not condition:
        raise ConfigError(message)


def _typed(value, annotation, path):
    if get_origin(annotation) is UnionType:
        for member in get_args(annotation):
            try:
                _typed(value, member, path)
                return
            except ConfigError:
                pass
        raise ConfigError(f"{path}: incompatible type")
    _require(type(value) is annotation, f"{path}: expected {annotation.__name__}")


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        _require(key not in result, f"Duplicate JSON field: {key}")
        result[key] = value
    return result


def _reject_constant(value):
    raise ConfigError(f"Nonfinite JSON constant: {value}")


def _canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False)


def _fingerprint(value):
    return hashlib.sha256(_canonical(value).encode("utf8")).hexdigest()


class _Schema:
    """Strict complete JSON; dataclass defaults are for direct Python callers."""

    def __post_init__(self):
        hints = get_type_hints(type(self))
        for item in fields(self):
            _typed(getattr(self, item.name), hints[item.name], item.name)
        self._validate()

    def _validate(self):
        pass

    def to_dict(self):
        return {item.name: (value.to_dict() if isinstance(value, _Schema) else value)
                for item in fields(self) for value in (getattr(self, item.name),)}

    def to_json(self):
        return json.dumps(self.to_dict(), ensure_ascii=False, sort_keys=True,
                          indent=2, allow_nan=False)

    @classmethod
    def from_dict(cls, data):
        _require(type(data) is dict, f"{cls.__name__}: expected JSON object")
        expected = {item.name for item in fields(cls)}
        _require(set(data) == expected,
                 f"{cls.__name__}: missing={sorted(expected - set(data))}; "
                 f"unsupported={sorted(set(data) - expected, key=str)}")
        hints = get_type_hints(cls)
        decoded = {}
        for name, value in data.items():
            kind = hints[name]
            if isinstance(kind, type) and issubclass(kind, _Schema):
                decoded[name] = kind.from_dict(value)
            else:
                _typed(value, kind, name)
                decoded[name] = value
        return cls(**decoded)

    @classmethod
    def from_json(cls, text):
        _require(type(text) is str, "Configuration JSON must be a string")
        try:
            data = json.loads(text, object_pairs_hook=_unique_object,
                              parse_constant=_reject_constant)
        except (json.JSONDecodeError, RecursionError) as error:
            raise ConfigError(f"Invalid configuration JSON: {error}") from error
        return cls.from_dict(data)


@dataclass(frozen=True)
class FeatureOptions(_Schema):
    use_stress_lpr: bool = True
    stress_mode: str = "multi_only"
    adapter_type: str = "mlp"
    use_reference_stress: bool = True

    def _validate(self):
        _require(self.stress_mode in ("none", "multi_only", "all_nucleus_tagged"),
                 "Unsupported Stress-LPR mode")
        _require(self.adapter_type in ("linear", "mlp"), "Unsupported adapter type")
        _require(not self.use_stress_lpr or self.stress_mode != "none",
                 "Enabled Stress-LPR requires a nucleus mode")

    def resolve(self):
        key = (self.stress_mode if self.use_stress_lpr else "none",
               self.adapter_type if self.use_stress_lpr else None,
               self.use_reference_stress)
        return next(spec for spec in FEATURE_PRESETS.values() if spec.branch_key == key)


# Explicit research registry. Entries contain effective, not UI, settings.
_FEATURE_ROWS = (
    ("BASE", "none", None, False, "E0"),
    ("REF_ONLY", "none", None, True, "R0_REF_ONLY"),
    ("LINEAR_MULTI", "multi_only", "linear", False, "E1"),
    ("LINEAR_MULTI_REF", "multi_only", "linear", True, "R1_REF_LPR_MULTI"),
    ("MLP_MULTI", "multi_only", "mlp", False, "E3"),
    ("MLP_MULTI_REF", "multi_only", "mlp", True, None),
    ("LINEAR_ALL", "all_nucleus_tagged", "linear", False, "E2"),
    ("LINEAR_ALL_REF", "all_nucleus_tagged", "linear", True, None),
    ("MLP_ALL", "all_nucleus_tagged", "mlp", False, "E4"),
    ("MLP_ALL_REF", "all_nucleus_tagged", "mlp", True, None),
)


@dataclass(frozen=True)
class FeatureSpec(_Schema):
    condition: str
    stress_mode: str
    adapter_type: str | None
    reference_enabled: bool

    def _validate(self):
        _require(any((self.condition, *self.branch_key) == row[:4]
                     for row in _FEATURE_ROWS), "Feature condition and branches disagree")

    @property
    def branch_key(self):
        return self.stress_mode, self.adapter_type, self.reference_enabled

    @property
    def lpr_enabled(self):
        return self.stress_mode != "none"


FEATURE_PRESETS = MappingProxyType({row[0]: FeatureSpec(*row[:4]) for row in _FEATURE_ROWS})
LEGACY_CONDITIONS = MappingProxyType({row[0]: row[4] for row in _FEATURE_ROWS})
SEEDS = (42, 43, 44)
RECURRENT_TYPES = ("lstm", "bilstm", "gru", "none")

# These constants are not user tuning options in V2. No data is opened/verified.
FIXED_SETTINGS = MappingProxyType(dict(
    contract="hierdrn_unified_v2_step1", data_source="gopt_original",
    feature_variant="V0_GOP84", gop_dim=84, phone_vocab_size=43,
    hidden_dim=128, ffn_dim=256, num_heads=4, input_transformer_layers=2,
    dropout=0.1, conv_expansion=2, conv_depth=3, cga_tf_layers=3,
    stress_scale=0.1, reference_scale=0.1, mlp_hidden_dim=32,
    reference_eligibility="all_explicit_reference_vowels_independent_of_lpr",
    gate_scope="three_unit_and_three_word_feature_gates",
    word_aggregation="mean_of_phone_predictions_v1", bound_scores=True,
    word_divisor=5.0, phone_divisor=1.0,
    normalization="development_train_only_per_feature_zscore",
    normalization_epsilon=1e-8, normalization_ddof=0,
    normalization_small_variance_scale=1.0,
    normalization_arithmetic="float64_then_restore_input_dtype",
    train_utterances=2000, validation_utterances=500,
    optimizer="adam", learning_rate=0.001, adam_beta1=0.9, adam_beta2=0.999,
    optimizer_epsilon=1e-8, weight_decay=0.0, batch_size=25, max_epochs=50,
    word_loss_weight=1.0, phone_loss_weight=1.0, phone_error_scale=1.0,
    gradient_clip_norm=1.0, scheduler="none", early_stopping=False, amp=False,
    deterministic_algorithms=True, num_workers=0,
    batch_order="numpy_seed_sequence_seed_epoch_independent_rng",
    selection_metric="validation_word_stress_pcc", tie_tolerance=1e-12,
    tie_break="earlier_epoch", undefined_pcc="ineligible_no_fallback",
    official_test_for_selection=False,
))


@dataclass(frozen=True)
class ArchitectureOptions(_Schema):
    recurrent_type: str = "lstm"
    use_cnn: bool = True
    cnn_kernel_size: int = 3
    use_gated_attention: bool = True  # Six feature gates; not all attention.
    cnn_operator: str = "conv1d"

    def to_dict(self):
        result = super().to_dict()
        if self.cnn_operator == 'conv1d': result.pop('cnn_operator')
        return result

    @classmethod
    def from_dict(cls, data):
        # Only this optional extension may be absent in pre-extension V2 JSON.
        if type(data) is dict: data = {'cnn_operator': 'conv1d', **data}
        return super().from_dict(data)

    def _validate(self):
        _require(self.recurrent_type in RECURRENT_TYPES, "Unsupported recurrent type")
        _require(self.cnn_kernel_size in (3, 5), "CNN kernel must be 3 or 5")
        _require(self.cnn_operator in ('conv1d', 'conv2d_time_feature'), "Unsupported CNN operator")

    def resolve(self):
        return ArchitectureSpec(self.recurrent_type, self.use_cnn,
                                self.cnn_kernel_size if self.use_cnn else None,
                                self.use_gated_attention,
                                self.cnn_operator if self.use_cnn else 'conv1d')


@dataclass(frozen=True)
class ArchitectureSpec(_Schema):
    recurrent_type: str
    use_cnn: bool
    cnn_kernel_size: int | None
    use_gated_attention: bool
    cnn_operator: str = 'conv1d'

    def to_dict(self):
        result = super().to_dict()
        if self.cnn_operator == 'conv1d': result.pop('cnn_operator')
        return result

    @classmethod
    def from_dict(cls, data):
        if type(data) is dict: data = {'cnn_operator': 'conv1d', **data}
        return super().from_dict(data)

    def _validate(self):
        _require(self.recurrent_type in RECURRENT_TYPES, "Unsupported recurrent type")
        _require(self.cnn_operator in ('conv1d', 'conv2d_time_feature'), "Unsupported CNN operator")
        _require(self.use_cnn or self.cnn_operator == 'conv1d', "Disabled CNN must use canonical inactive operator")
        _require((self.use_cnn and type(self.cnn_kernel_size) is int
                  and self.cnn_kernel_size in (3, 5))
                 or (not self.use_cnn and self.cnn_kernel_size is None),
                 "Effective CNN/kernel settings disagree")

    @property
    def output_dim(self):
        return FIXED_SETTINGS["hidden_dim"]

    @property
    def recurrent_hidden_per_direction(self):
        if self.recurrent_type == "none":
            return None
        return self.output_dim // 2 if self.recurrent_type == "bilstm" else self.output_dim

    @property
    def tag(self):
        kernel = self.cnn_kernel_size if self.use_cnn else "none"
        return (f"{self.recurrent_type}_k{kernel}_cnn{int(self.use_cnn)}"
                f"_gates{int(self.use_gated_attention)}"
                + ('_conv2d_tf' if self.cnn_operator == 'conv2d_time_feature' else ''))


_ABLATION_ROWS = (
    ("NO_RECURRENT", "none", True, 3, True),
    ("CNN_K5", "lstm", True, 5, True),
    ("NO_CNN", "lstm", False, None, True),
    ("NO_FEATURE_GATES", "lstm", True, 3, False),
)
ABLATION_ARCHITECTURES = MappingProxyType({
    row[0]: ArchitectureSpec(*row[1:]) for row in _ABLATION_ROWS
})


_FORBIDDEN = frozenset('<>:"/\\|?*')
_RESERVED = frozenset(("CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$")
                      + tuple(f"{prefix}{n}" for prefix in ("COM", "LPT")
                              for n in "123456789¹²³"))


def _component(name, *, run_name=False):
    _require(type(name) is str and bool(name), "Output name must be a nonempty string")
    _require(name not in (".", "..") and name == name.strip()
             and not name.endswith((".", " ")), "Invalid output name spacing or traversal")
    _require(not any(c in _FORBIDDEN or unicodedata.category(c).startswith("C")
                     for c in name), "Output name contains unsupported characters")
    _require(name.split(".", 1)[0].rstrip(" .").upper() not in _RESERVED,
             "Reserved Windows output name")
    _require(not run_name or len(name) <= 60, "RUN_NAME must have at most 60 characters")


def _root(value):
    """Lexical path checks only; mounting, symlinks and permissions are runtime work."""
    _require(type(value) is str and value == value.strip() and bool(value),
             "Output root must be a nonempty absolute path")
    if re.match(r"^[A-Za-z]:", value):
        path = PureWindowsPath(value)
        _require(path.is_absolute(), "Drive-relative output paths are unsupported")
        raw_parts = re.split(r"[/\\]", value[2:])
        parts = path.parts[1:]
    else:
        _require(value.startswith("/") and not value.startswith("//")
                 and "\\" not in value, "Expected an absolute POSIX or drive-qualified Windows root")
        path = PurePosixPath(value)
        raw_parts = value.split("/")
        parts = path.parts[1:]
    _require(".." not in raw_parts, "Output root cannot contain parent traversal")
    for part in parts:
        _component(part)
    return path


@dataclass(frozen=True)
class OutputPolicy(_Schema):
    run_name: str = "hierdrn_unified_v2"
    output_root: str = "/content/drive/MyDrive/HierDRN_Unified_V2/outputs"
    save_to_drive: bool = True
    export_zip: bool = True
    local_root: str = "/content/hierdrn_unified_v2/outputs"

    def _validate(self):
        _component(self.run_name, run_name=True)
        _root(self.output_root)
        _root(self.local_root)

    @property
    def effective_root(self):
        return _root(self.output_root if self.save_to_drive else self.local_root).as_posix()


@dataclass(frozen=True)
class UnifiedExperimentConfig(_Schema):
    schema_version: int = 2
    config_mode: str = "preset"
    feature_preset: str = "MLP_MULTI_REF"
    features: FeatureOptions = field(default_factory=FeatureOptions)
    architecture: ArchitectureOptions = field(default_factory=ArchitectureOptions)
    seed: int = 42
    output: OutputPolicy = field(default_factory=OutputPolicy)
    run_training: bool = False

    def _validate(self):
        _require(self.schema_version == 2, "Expected Unified V2 schema")
        _require(self.config_mode in ("preset", "custom"), "Expected preset or custom mode")
        _require(self.feature_preset in FEATURE_PRESETS, "Unknown feature preset")
        _require(self.seed in SEEDS, "Seed must be integer 42, 43 or 44")

    def resolve(self):
        feature = (FEATURE_PRESETS[self.feature_preset] if self.config_mode == "preset"
                   else self.features.resolve())
        return ResolvedExperiment(feature, self.architecture.resolve(), self.seed,
                                  self.output, self.run_training)

    def preview(self):
        ignored = []
        if self.config_mode == "preset":
            ignored.extend("features." + item.name for item in fields(self.features))
        else:
            ignored.append("feature_preset")
            if not self.features.use_stress_lpr:
                ignored.extend(("features.stress_mode", "features.adapter_type"))
        if not self.architecture.use_cnn:
            ignored.append("architecture.cnn_kernel_size")
            ignored.append("architecture.cnn_operator")
        ignored.append("output.local_root" if self.output.save_to_drive else "output.output_root")
        resolved = self.resolve()
        return dict(requested=self.to_dict(), effective=resolved.effective_dict(),
                    fixed_settings=dict(FIXED_SETTINGS), ignored_options=ignored,
                    study_status=resolved.study_status,
                    model_fingerprint=resolved.model_fingerprint,
                    run_fingerprint=resolved.run_fingerprint,
                    runtime_fingerprint=resolved.runtime_fingerprint,
                    validation_scope="configuration_only_not_model_or_data_readiness")


@dataclass(frozen=True)
class ResolvedExperiment(_Schema):
    feature: FeatureSpec
    architecture: ArchitectureSpec
    seed: int
    output: OutputPolicy
    run_training: bool

    def _validate(self):
        _require(self.seed in SEEDS, "Seed must be integer 42, 43 or 44")

    def effective_dict(self):
        """Drop inactive output roots as well as inactive branch/kernel choices."""
        return dict(schema_version=2, feature=self.feature.to_dict(),
                    architecture=self.architecture.to_dict(), seed=self.seed,
                    output=dict(run_name=self.output.run_name,
                                root=self.output.effective_root,
                                save_to_drive=self.output.save_to_drive,
                                export_zip=self.output.export_zip),
                    run_training=self.run_training)

    @property
    def ablation_name(self):
        if self.architecture.cnn_operator != 'conv1d': return None
        if self.feature.condition == "BASE":
            return next((name for name, spec in ABLATION_ARCHITECTURES.items()
                         if self.architecture == spec), None)
        return None

    @property
    def study_status(self):
        a = self.architecture
        if a.cnn_operator != 'conv1d': return 'EXPLORATORY'
        if (a.recurrent_type in ("lstm", "bilstm", "gru") and a.use_cnn
                and a.cnn_kernel_size == 3 and a.use_gated_attention):
            return "REGISTERED_MAIN"
        return "REGISTERED_ABLATION" if self.ablation_name else "EXPLORATORY"

    @property
    def model_fingerprint(self):
        # Does not replace the future run contract with source/data/split hashes.
        return _fingerprint(dict(fixed_settings=dict(FIXED_SETTINGS),
                                 feature=self.feature.to_dict(),
                                 architecture=self.architecture.to_dict()))

    @property
    def run_fingerprint(self):
        return _fingerprint(dict(model=self.model_fingerprint, seed=self.seed))

    @property
    def runtime_fingerprint(self):
        return _fingerprint(dict(run=self.run_fingerprint, root=self.output.effective_root,
                                 run_name=self.output.run_name,
                                 save_to_drive=self.output.save_to_drive))

    def output_layout(self, attempt_id):
        """Describe paths; never create directories or claim an attempt is unique on disk."""
        _require(type(attempt_id) is str
                 and re.fullmatch(r"\d{8}T\d{6}Z_[0-9a-f]{8,32}", attempt_id) is not None,
                 "Attempt ID must be UTC timestamp plus 8-32 lowercase hex characters")
        try:
            datetime.strptime(attempt_id.split("_", 1)[0], "%Y%m%dT%H%M%SZ")
        except ValueError as error:
            raise ConfigError("Invalid attempt UTC timestamp") from error
        root = _root(self.output.effective_root)
        group = root / self.output.run_name
        selection = group / self.feature.condition / self.architecture.tag / f"seed{self.seed}"
        attempt = selection / "attempts" / attempt_id
        zip_path = (selection / "exports" /
                    f"{self.output.run_name}_seed{self.seed}_{attempt_id}.zip"
                    if self.output.export_zip else None)
        return dict(group_dir=group.as_posix(), selection_dir=selection.as_posix(),
                    attempt_dir=attempt.as_posix(),
                    latest_snapshot_path=(selection / "latest_snapshot.json").as_posix(),
                    zip_path=None if zip_path is None else zip_path.as_posix(),
                    save_to_drive=self.output.save_to_drive)


def registered_runs(*, include_ablations=True, output=None):
    """90 main + optional 12 ablation config records; no execution or matrix files."""
    _require(type(include_ablations) is bool, "include_ablations must be bool")
    if output is None:
        output = OutputPolicy()
    _require(type(output) is OutputPolicy, "Expected OutputPolicy")
    runs = []
    for feature in FEATURE_PRESETS.values():
        for recurrent in ("lstm", "bilstm", "gru"):
            arch = ArchitectureOptions(recurrent_type=recurrent).resolve()
            runs.extend(ResolvedExperiment(feature, arch, seed, output, False) for seed in SEEDS)
    if include_ablations:
        for arch in ABLATION_ARCHITECTURES.values():
            runs.extend(ResolvedExperiment(FEATURE_PRESETS["BASE"], arch, seed, output, False)
                        for seed in SEEDS)
    return tuple(runs)
