"""C2-J experimental centering only; no production feature extraction changes.

The input records come directly from prepare_sentence(include_single_nucleus=True).
Both policies retain the same prediction words. multi_reference changes ONLY
the mean-estimation participants (words with >=2 measured nuclei), not the raw
features or predicted population. Missing reference mean is undefined, never
replaced with all-nucleus/word/global means or an uncentered inference input.
"""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CenteredPilot:
    status: str
    mean: np.ndarray | None
    features: np.ndarray | None
    lengths: np.ndarray
    prediction_word_ids: tuple
    reference_word_ids: tuple
    reference_nuclei: int


def center_records(records, policy):
    if policy not in ("all_nucleus", "multi_reference"):
        raise ValueError("Unsupported experimental centering policy")
    ids, arrays = [], []
    for record in records:
        wid = record["word_id"]
        if type(wid) is not int or wid < 0 or wid in ids:
            raise ValueError("Word IDs must be unique nonnegative integers")
        raw = np.asarray(record["raw"])
        if raw.ndim != 2 or raw.shape[1] != 6 or not 1 <= len(raw) <= 17 or not np.isfinite(raw).all():
            raise ValueError("Expected finite raw word array [1..17,6]")
        ids.append(wid); arrays.append(raw)
    lengths = np.array([len(raw) for raw in arrays], dtype=np.int64)
    reference = [i for i, raw in enumerate(arrays) if policy == "all_nucleus" or len(raw) >= 2]
    if not arrays or not reference:
        return CenteredPilot("undefined_no_measured_words" if not arrays else "undefined_no_multi_reference",
                             None, None, lengths, tuple(ids), (), 0)
    mean = np.concatenate([arrays[i] for i in reference]).mean(axis=0, dtype=np.float64)
    features = np.zeros((len(arrays), 17, 6), dtype=np.float32)
    for i, raw in enumerate(arrays):
        features[i, :len(raw)] = raw-mean
    return CenteredPilot("ok", mean, features, lengths, tuple(ids),
                         tuple(ids[i] for i in reference), int(lengths[reference].sum()))


def paired_delta_records(frame, baseline, alternative, factor):
    """Pair nuclei by explicit IDs, never row order. Keep unavailable pairs visible."""
    import pandas as pd
    keys = ["utt_id", "word_id", "phone_index"]
    if frame.duplicated(["variant", *keys]).any():
        raise ValueError("Duplicate/ambiguous nucleus identity")
    left = frame[frame.variant == baseline].copy()
    right = frame[frame.variant == alternative].copy()
    merged = left.merge(right, on=keys, how="outer", suffixes=("_base", "_alt"), indicator=True, validate="one_to_one")
    rows = []
    for _, row in merged.iterrows():
        base_ok = row.get("inference_status_base") == "ok"
        alt_ok = row.get("inference_status_alt") == "ok"
        predicted = row["_merge"] == "both" and base_ok and alt_ok
        lpr = predicted and row.get("lpr_valid_base") == True and row.get("lpr_valid_alt") == True
        result = {k: row[k] for k in keys}
        result.update(factor=factor, baseline=baseline, alternative=alternative,
                      nucleus_group=row.get("nucleus_group_base", row.get("nucleus_group_alt")),
                      matched_identity=row["_merge"] == "both", probability_comparable=bool(predicted),
                      lpr_comparable=bool(lpr),
                      unavailable_reason=None if predicted else f"{row.get('inference_status_base')}/{row.get('inference_status_alt')}")
        for c in range(3):
            result[f"delta_p{c}"] = float(row[f"p{c}_alt"]-row[f"p{c}_base"]) if predicted else None
        result["probability_max_abs_delta"] = max(abs(result[f"delta_p{c}"]) for c in range(3)) if predicted else None
        result["class_changed"] = bool(int(row["predicted_class_base"]) != int(row["predicted_class_alt"])) if predicted else None
        for d in (1, 2):
            result[f"delta_lpr{d}"] = float(row[f"lpr{d}_alt"]-row[f"lpr{d}_base"]) if lpr else None
        for feature in ("f0_max_hz", "f0_mean_hz", "nonzero_pitch_frame_count", "intensity_max_db", "intensity_mean_db", "duration_seconds"):
            a, b = row.get(f"raw_{feature}_base"), row.get(f"raw_{feature}_alt")
            result[f"delta_raw_{feature}"] = float(b-a) if pd.notna(a) and pd.notna(b) else None
            a, b = row.get(f"centered_{feature}_base"), row.get(f"centered_{feature}_alt")
            result[f"delta_centered_{feature}"] = float(b-a) if pd.notna(a) and pd.notna(b) else None
        rows.append(result)
    return pd.DataFrame(rows)


def complete_case_pairs(frame, pairs):
    """Restrict all contrasts to the same four-cell nucleus intersection."""
    keys = ["utt_id", "word_id", "phone_index"]
    if frame.duplicated(["variant", *keys]).any():
        raise ValueError("Duplicate/ambiguous nucleus identity")
    expected = frame.variant.nunique()
    counts = frame[frame.inference_status == "ok"].groupby(keys).variant.nunique()
    shared = counts[counts == expected].reset_index()[keys]
    return pairs.merge(shared, on=keys, how="inner", validate="many_to_one")
