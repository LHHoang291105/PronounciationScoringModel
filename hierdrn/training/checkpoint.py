"""Strict checkpoint bridge with semantic contract, not just tensor shapes.

Preflight serialization uses BytesIO only: no trained checkpoint file is created.
No optimizer is instantiated or updated by this module. No vocabulary remapping.
"""
import json

import torch
from hierdrn.config import HierDRNRuntimeConfig
from hierdrn.training.losses import LossConfig


def _canonical(contract):
    if type(contract) is not dict:
        raise ValueError("Checkpoint contract must be a JSON object")
    required = {"phone_vocabulary", "feature_preprocessing", "feature_columns", "head_names",
                "word_aggregation", "score_normalization", "split_hashes", "loss", "seed"}
    if not required <= set(contract):
        raise ValueError(f"Checkpoint contract missing {sorted(required - set(contract))}")
    result = json.loads(json.dumps(contract, sort_keys=True, allow_nan=False))
    for name in ("phone_vocabulary", "feature_columns"):
        values = result[name]
        if (type(values) is not list or not values or not all(type(v) is str and v for v in values)
                or len(set(values)) != len(values)):
            raise ValueError(f"{name} must be a unique string list")
    if (result["phone_vocabulary"][0] != "<PAD>" or result["head_names"] != ["accuracy", "stress", "total"]
            or result["word_aggregation"] != "mean_of_phone_predictions_v1"
            or result["score_normalization"] != {"word_divisor": 5., "phone_divisor": 1.}):
        raise ValueError("Unsupported checkpoint label or aggregation contract")
    if type(result["feature_preprocessing"]) is not dict or not result["feature_preprocessing"]:
        raise ValueError("Explicit feature preprocessing provenance is required")
    if type(result["seed"]) is not int or not 0 <= result["seed"] < 2 ** 32:
        raise ValueError("Invalid checkpoint seed")
    hashes = result["split_hashes"]
    if (type(hashes) is not dict or set(hashes) != {"train", "validation"}
            or not all(type(h) is str and len(h) == 64 and all(c in "0123456789abcdef" for c in h) for h in hashes.values())):
        raise ValueError("Frozen Train/Validation SHA-256 values are required")
    if type(result["loss"]) is not dict:
        raise ValueError("Explicit loss configuration is required")
    LossConfig(**result["loss"])
    return result


def _validate_model(model, config):
    from hierdrn.experiments.unified_config import UnifiedExperimentConfig, ResolvedExperiment
    if type(config) in (UnifiedExperimentConfig, ResolvedExperiment):
        from hierdrn.models.experiment_factory import resolve_unified_config, validate_unified_structure
        resolved = resolve_unified_config(config)
        validate_unified_structure(model, resolved)
        return resolved
    if not isinstance(config, HierDRNRuntimeConfig):
        raise ValueError("Expected HierDRNRuntimeConfig")
    from hierdrn.models.experiment_factory import validate_structure
    validate_structure(model,config)
    encoder = model.input_encoder
    pairs = [(model.gop_dim, config.gop_dim), (model.phone_vocab_size, config.phone_vocab_size),
             (model.hidden_dim, config.hidden_dim), (encoder.stress_config, config.stress),
             (len(encoder.transformer_encoder.layers), config.num_layers),
             (encoder.transformer_encoder.layers[0].self_attn.num_heads, config.num_heads),
             (encoder.transformer_encoder.layers[0].linear1.out_features, config.ffn_dim),
             (encoder.dropout.p, config.dropout), (model.word_level.bound_scores, config.bound_scores),
             (len(model.phoneme_unit_cga.global_encoder.layers), config.cga_tf_layers),
             (len(model.word_level.cga_encoder.layers), config.cga_tf_layers)]
    if any(a != b for a, b in pairs):
        raise ValueError("Model and checkpoint runtime configuration differ")


def _validate_unified_contract(contract, config):
    """V2 semantic metadata; actual data/hash verification remains the runtime's job."""
    from hierdrn.experiments.unified_config import FIXED_SETTINGS
    f = FIXED_SETTINGS
    expected = dict(seed=config.seed, condition=config.feature.condition,
        architecture_variant='unified_v2', stress_mode=config.feature.stress_mode,
        adapter_type=config.feature.adapter_type, reference_enabled=config.feature.reference_enabled,
        unified_model_fingerprint=config.model_fingerprint,
        source=f['data_source'], variant=f['feature_variant'])
    if any(key not in contract or type(contract[key]) is not type(value)
           or contract[key] != value for key, value in expected.items()):
        raise ValueError('Unified checkpoint selection/model/source metadata differs')
    columns = [f'{kind}_{i:02d}' for kind in ('LPP', 'LPR') for i in range(42)]
    if (contract['feature_columns'] != columns or len(contract['phone_vocabulary']) != 43
            or contract['loss'] != dict(word_weight=1., phone_weight=1., phone_error_scale=1.)):
        raise ValueError('Unified checkpoint feature/loss contract differs')
    preprocessing = contract['feature_preprocessing']
    digest = preprocessing.get('statistics_sha256')
    if (preprocessing.get('name') != 'per_feature_zscore'
            or preprocessing.get('arithmetic') != f['normalization_arithmetic']
            or type(digest) is not str or len(digest) != 64
            or any(c not in '0123456789abcdef' for c in digest)):
        raise ValueError('Unified checkpoint requires explicit frozen normalization statistics')


def unified_checkpoint_contract(base_contract, config):
    """Attach V2 selection metadata to a caller-verified data/split contract.

    Does not infer labels, verify files or rewrite the original contract object.
    """
    from hierdrn.models.experiment_factory import resolve_unified_config
    config = resolve_unified_config(config)
    contract = _canonical(base_contract)
    contract.update(seed=config.seed, condition=config.feature.condition,
        architecture_variant='unified_v2', stress_mode=config.feature.stress_mode,
        adapter_type=config.feature.adapter_type,
        reference_enabled=config.feature.reference_enabled,
        unified_model_fingerprint=config.model_fingerprint)
    # V1 reference descriptions must not mislabel an off branch in a V2 control.
    contract.pop('reference_stress', None)
    contract.pop('initialization', None)
    _validate_unified_contract(contract, config)
    return contract


def save_checkpoint(destination, model, config, contract):
    """Serialize to a file-like object or explicit path; not called on disk here."""
    unified = _validate_model(model, config)
    contract = _canonical(contract)
    if unified is not None:
        _validate_unified_contract(contract, unified)
    elif len(contract["phone_vocabulary"]) != config.phone_vocab_size or len(contract["feature_columns"]) != config.gop_dim:
        raise ValueError("Checkpoint vocabulary/feature dimensions disagree with model")
    state = {key: tensor.detach().cpu().clone() for key, tensor in model.state_dict().items()}
    if not all(torch.isfinite(tensor).all() for tensor in state.values()):
        raise ValueError("Nonfinite checkpoint weights")
    if unified is None:
        payload = dict(schema_version=1, runtime_json=config.to_json(), contract=contract, model_state_dict=state)
    else:
        from hierdrn.models.experiment_factory import unified_model_spec
        payload = dict(schema_version=2, model_spec=unified_model_spec(unified),
                       contract=contract, model_state_dict=state)
    torch.save(payload, destination)


def load_checkpoint(source, model, expected_config, expected_contract):
    """Validate semantics, all names/shapes/dtypes/values, then strict-load."""
    unified = _validate_model(model, expected_config)
    contract = _canonical(expected_contract)
    if unified is not None:
        _validate_unified_contract(contract, unified)
    elif len(contract["phone_vocabulary"]) != expected_config.phone_vocab_size or len(contract["feature_columns"]) != expected_config.gop_dim:
        raise ValueError("Checkpoint contract dimensions disagree with model")
    payload = torch.load(source, map_location="cpu", weights_only=True)
    if unified is None:
        if (type(payload) is not dict or set(payload) != {"schema_version", "runtime_json", "contract", "model_state_dict"}
                or type(payload["schema_version"]) is not int or payload["schema_version"] != 1):
            raise ValueError("Unsupported checkpoint schema")
        actual = HierDRNRuntimeConfig.from_json(payload["runtime_json"])
        if actual != expected_config or _canonical(payload["contract"]) != contract:
            raise ValueError("Checkpoint config/vocabulary/preprocessing/split/loss contract differs")
    else:
        from hierdrn.models.experiment_factory import unified_model_spec
        if (type(payload) is not dict or set(payload) != {'schema_version', 'model_spec', 'contract', 'model_state_dict'}
                or type(payload['schema_version']) is not int or payload['schema_version'] != 2):
            raise ValueError('Unsupported Unified V2 checkpoint schema')
        same_spec = (json.dumps(payload['model_spec'], sort_keys=True, allow_nan=False)
                     == json.dumps(unified_model_spec(unified), sort_keys=True, allow_nan=False))
        actual_contract = _canonical(payload['contract'])
        _validate_unified_contract(actual_contract, unified)
        if not same_spec or actual_contract != contract:
            raise ValueError('Unified checkpoint model/data/selection contract differs')
    state = payload["model_state_dict"]
    expected = model.state_dict()
    if not isinstance(state, dict) or set(state) != set(expected):
        raise ValueError("Checkpoint tensor names differ")
    for key, tensor in state.items():
        if (not isinstance(tensor, torch.Tensor) or tensor.shape != expected[key].shape
                or tensor.dtype != expected[key].dtype or not torch.isfinite(tensor).all()):
            raise ValueError(f"Checkpoint tensor mismatch: {key}")
    model.load_state_dict(state, strict=True)
    return payload["contract"]
