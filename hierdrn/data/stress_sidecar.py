"""Read-only C2-E sidecar join, keyed by split/utterance/word/phone position.

The saved phone-aligned layout is accepted only after checking every phone ID,
word ID and valid bit against the selected GOP file. Row order is irrelevant.
Manifest hashes bind the selected source and sidecar to the audited export.
No inference, target-derived features, pooling, or normalization occurs here.
"""
import hashlib
import json
from pathlib import Path, PureWindowsPath

import numpy as np
import torch

BOOL_FIELDS = ("detector_valid", "stress_lpr_available", "stress_lpr_valid",
               "nucleus_mask", "single_nucleus_flag", "position_contrast_valid")
INT_FIELDS = ("reference_class", "nucleus_count", "competitor_class_ids")
FLOAT_FIELDS = ("raw_stress_lpr", "stress_lpr")
METADATA_FIELDS = BOOL_FIELDS + INT_FIELDS + ("raw_stress_lpr",)
VOWELS = frozenset("AA AE AH AO AW AY EH ER EY IH IY OW OY UH UW".split())


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def source_key(path):
    """Normalize historical Windows provenance without treating it as a POSIX path."""
    path=str(path)
    return (str(PureWindowsPath(path)) if PureWindowsPath(path).drive else str(Path(path).resolve())).casefold()


class StressSidecar:
    def __init__(self, root, partition, mode, base_path, base_arrays, check, *, source_path_aliases=None):
        self.check = check
        root = Path(root)
        self.path = root / "variants" / mode / f"{partition}.npz"
        manifest_path = root / "inference" / "run_01" / "run_manifest.json"
        check(self.path.is_file() and manifest_path.is_file(), "Missing sidecar or run manifest")
        manifest = json.loads(manifest_path.read_text(encoding="utf8"))
        expected = manifest.get("variants", {}).get(f"{partition}/{mode}", {}).get("output_sha256")
        check(expected is not None and sha256(self.path) == expected, "Sidecar hash mismatch")
        # Historical manifests contain repeated Windows separators; Path resolves them.
        sources = {source_key(p): h
                   for p, h in manifest.get("source_hashes", {}).items()}
        original=str(Path(base_path).resolve())
        if source_path_aliases is not None:
            check(type(source_path_aliases) is dict and original in source_path_aliases,
                  "Missing explicit verified GOP path alias")
            original=source_path_aliases[original]
            check(type(original) is str,"Invalid original source path")
        expected = sources.get(source_key(original))
        check(expected is not None and sha256(base_path) == expected, "GOP source hash mismatch")
        required = ("utt_ids", "phone_id", "word_id", "mask", "padding_mask", "word_token_ids",
                    "word_target_valid", "word_scores_raw", "head_names", "feature_columns",
                    *BOOL_FIELDS, *INT_FIELDS, *FLOAT_FIELDS)
        with np.load(self.path, allow_pickle=False) as z:
            check(set(required) <= set(z.files), "Missing sidecar keys")
            a = {k: z[k] for k in required}
        ids = a["utt_ids"]
        check(ids.ndim == 1 and ids.dtype.kind == "U", "Invalid sidecar utterance IDs")
        check(len(set(ids.tolist())) == len(ids), "Duplicate sidecar utterance ID")
        check(set(ids.tolist()) == set(base_arrays["utt_ids"].tolist()),
              "Sidecar split/utterance set mismatch")
        self.rows = {uid: i for i, uid in enumerate(ids.tolist())}
        order = np.array([self.rows[uid] for uid in base_arrays["utt_ids"].tolist()])
        shape = base_arrays["mask"].shape
        for k in ("mask", "padding_mask", *BOOL_FIELDS):
            check(a[k].shape == shape and a[k].dtype == np.bool_, f"Invalid sidecar mask {k}")
        for k in ("phone_id", "word_id", *INT_FIELDS):
            size = (*shape, 2) if k == "competitor_class_ids" else shape
            check(a[k].shape == size and a[k].dtype.kind in "iu", f"Invalid sidecar IDs {k}")
        for k in FLOAT_FIELDS:
            check(a[k].shape == (*shape, 2) and a[k].dtype == np.float32,
                  f"Invalid sidecar LPR {k}")
            check(np.isfinite(a[k]).all(), f"Nonfinite sidecar {k}")
        for k in ("mask", "phone_id", "word_id"):
            check(np.array_equal(a[k][order], base_arrays[k]), f"Sidecar phone/word alignment mismatch: {k}")
        m = a["mask"]
        check(np.array_equal(a["padding_mask"], ~m), "Sidecar padding mask mismatch")
        vocab_path = root / "metadata" / "phone_vocab.txt"
        check(vocab_path.is_file(), "Missing canonical phone vocabulary")
        pairs = [line.split() for line in vocab_path.read_text(encoding="utf8").splitlines() if line.strip()]
        check(all(len(p) == 2 for p in pairs), "Malformed phone vocabulary")
        vocab = {int(idx): phone for phone, idx in pairs}
        check(len(vocab) == len(pairs) and len({p[0] for p in pairs}) == len(pairs),
              "Duplicate phone vocabulary entries")
        # Phase C2-E uses this canonical raw-ID map, not the model's +1 IDs.
        canonical = {i + 3: p for i, p in enumerate(
            "AA AE AH AO AW AY B CH D DH EH ER EY F G HH IH IY JH K L M N NG OW OY P R S SH T TH UH UW V W Y Z ZH".split())}
        check(vocab == canonical, "Canonical raw phone vocabulary mismatch")
        check(set(a["phone_id"][m].tolist()) <= set(vocab), "Unknown sidecar raw phone ID")
        nuclei = np.isin(a["phone_id"], [i for i, p in vocab.items() if p in VOWELS]) & m
        check(np.array_equal(nuclei, a["nucleus_mask"]), "Nucleus/phoneme mismatch")
        ref = a["reference_class"]
        check(((ref >= -1) & (ref <= 2)).all() and (ref[~nuclei] == -1).all(), "Invalid reference classes")
        known = ref >= 0
        detector = a["detector_valid"]
        check(not (detector & ~nuclei).any(), "Detector availability on a non-nucleus")
        available = known & detector
        check(np.array_equal(available, a["stress_lpr_available"]), "LPR availability mismatch")
        competitors = np.array([[1, 2], [0, 2], [0, 1]], dtype=np.int64)[np.maximum(ref, 0)]
        competitors[~known] = -1
        check(np.array_equal(competitors, a["competitor_class_ids"]), "LPR competitor order mismatch")
        check((a["nucleus_count"] >= 0).all() and (a["nucleus_count"][~m] == 0).all(), "Invalid nucleus counts")
        check(np.array_equal(a["single_nucleus_flag"], (a["nucleus_count"] == 1) & m), "Single flag mismatch")
        check(not (a["position_contrast_valid"] & ~m).any(), "Position contrast on padding")
        used = available & (a["nucleus_count"] >= 2) if mode == "multi_only" else available
        check(np.array_equal(used, a["stress_lpr_valid"]), "Stress mode/feature mask mismatch")
        check((a["raw_stress_lpr"][~available] == 0).all(), "Unavailable raw LPR must be neutral")
        check(np.array_equal(a["stress_lpr"], np.where(used[..., None], a["raw_stress_lpr"], 0)),
              "Stress mode/gated values mismatch")
        words = a["word_token_ids"]
        check(words.ndim == 2 and words.shape[0] == shape[0] and words.dtype.kind in "iu", "Invalid word token IDs")
        check(a["word_target_valid"].shape == words.shape and a["word_target_valid"].dtype == np.bool_,
              "Invalid word target mask")
        check(np.array_equal(a["word_target_valid"], words >= 0) and (words[words < 0] == -1).all(),
              "Word target padding mismatch")
        check(a["word_scores_raw"].shape == (*words.shape, 3)
              and a["word_scores_raw"].dtype == np.float32
              and np.isfinite(a["word_scores_raw"]).all(), "Invalid sidecar word targets")
        check(a["head_names"].tolist() == ["accuracy", "stress", "total"], "Sidecar target head order mismatch")
        check(a["feature_columns"].tolist() == ["stress_lpr_reference_vs_competitor_1",
                                                "stress_lpr_reference_vs_competitor_2"], "Sidecar LPR column order mismatch")
        self.arrays = a
        for value in a.values():
            value.flags.writeable = False

    def sample(self, uid, word_ids, raw_targets):
        """Recheck per-word semantics before exposing features; targets only verify identity."""
        a, check = self.arrays, self.check
        row = self.rows[uid]
        valid_targets = a["word_target_valid"][row]
        tokens = a["word_token_ids"][row, valid_targets].tolist()
        check(len(set(tokens)) == len(tokens) and set(tokens) == set(word_ids),
              f"Dropped/duplicate word targets: {uid}")
        target_rows = {w: i for i, w in enumerate(tokens)}
        saved_targets = a["word_scores_raw"][row, valid_targets]
        for wid, target in zip(word_ids, raw_targets):
            check(np.array_equal(saved_targets[target_rows[wid]], target), f"Word target mismatch: {uid}/{wid}")
            phones = (a["word_id"][row] == wid) & a["mask"][row]
            nuclei = phones & a["nucleus_mask"][row]
            n = int(nuclei.sum())
            check((a["nucleus_count"][row, phones] == n).all(), f"Nucleus count mismatch: {uid}/{wid}")
            expected = (n >= 2 and (a["reference_class"][row, nuclei] >= 0).all()
                        and (a["reference_class"][row, nuclei] == 1).sum() == 1
                        and a["detector_valid"][row, nuclei].all())
            check((a["position_contrast_valid"][row, phones] == expected).all(),
                  f"Position contrast mismatch: {uid}/{wid}")
        meta = {k: torch.from_numpy(a[k][row].copy()) for k in METADATA_FIELDS}
        return torch.from_numpy(a["stress_lpr"][row].copy()), meta
