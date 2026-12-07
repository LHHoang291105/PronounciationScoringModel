"""Reuse the audited C2-I checkpoint warm-start guard; no generic relaxed loading."""
from hierdrn.config import StressFusionConfig


def load_baseline_weights(module, state_dict, adapter_prefix):
    """Only freshly initialized adapter keys may be absent; reject other drift.

    This is an explicit baseline warm-start, not strict loading of a trained
    stress checkpoint. Validate all names/shapes before mutating model tensors.
    """
    expected = module.state_dict()
    missing, unexpected = set(expected)-set(state_dict), set(state_dict)-set(expected)
    allowed = {k for k in expected if k.startswith(adapter_prefix)}
    if missing-allowed or unexpected:
        raise RuntimeError(f"Baseline checkpoint mismatch: missing={sorted(missing-allowed)}, unexpected={sorted(unexpected)}")
    if missing and (set(state_dict) & allowed):
        raise RuntimeError("Partial stress adapter checkpoint; use a full checkpoint or a baseline without stress keys")
    for key in set(expected) & set(state_dict):
        if getattr(state_dict[key], "shape", None) != expected[key].shape:
            raise RuntimeError(f"Baseline checkpoint shape mismatch: {key}")
    return module.load_state_dict(state_dict, strict=not bool(missing))
