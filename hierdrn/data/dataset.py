"""Prepared NPZ -> CPU tensors -> unique word targets for HierDRN.

Storage mask True=valid is inverted at the adapter boundary. Valid raw phone IDs
are shifted by +1; 0 is reserved for model padding. Features remain unchanged at
valid positions (no automatic GOPT constants or fitted scaler). Paper section 4.1
normalizes SpeechOcean762 scores to [0,2]: word labels are divided by the fixed 5,
not rescaled using observed extrema; phone accuracy is already on [0,2].

Each collated target row belongs to one (utterance ID, original word ID).
phone_to_word indexes these flat rows, with -1 at padding. Mean pooling is an
explicit implementation assumption; this module implements neither loss nor PCC.
Timing metadata is not loaded as a model feature and may contain padding NaNs.

C2-F: optional read-only sidecars supply inputs.stress_lpr [B,L,2], with
stress metadata in batch.stress. inputs.phone_valid_mask=True means a real phone;
inputs.padding_mask=True means padding. targets.word_target_valid indexes the
flat unique-word targets and is independent of stress.stress_lpr_valid.
alignment.word_id retains original per-phone IDs, while phone_to_word indexes
the flattened target rows. No LPR pooling/concatenation or model integration.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset

from hierdrn.config import DataLoaderConfig
from hierdrn.data.stress_sidecar import StressSidecar, METADATA_FIELDS

HEAD_NAMES = ("accuracy", "stress", "total")
SCORE_KEYS = ("word_accuracy", "word_stress", "word_total")


class DataError(ValueError):
    """Prepared data does not satisfy the adapter contract."""


def _check(condition, message):
    if not condition:
        raise DataError(message)


class SpeechOceanNPZDataset(Dataset):
    """Read existing NPZ data; check structure once and sample contents on access.

    Initializing does not repeat the prior complete feature/alignment audit.
    Dimensions and feature names come from the file, rather than a hardcoded 84.
    """

    def __init__(self, variant_dir, partition, *, raw_phone_vocab_size=42,
                 normalize_word_scores=True, expected_dimension=None,
                 stress_mode="none", stress_sidecar_root=None, source_path_aliases=None):
        _check(partition in ("train", "validation", "test"), "partition must be train, validation or test")
        _check(type(raw_phone_vocab_size) is int and raw_phone_vocab_size > 0,
               "raw_phone_vocab_size must be a positive integer")
        _check(type(normalize_word_scores) is bool, "normalize_word_scores must be bool")
        if expected_dimension is not None:
            _check(type(expected_dimension) is int and expected_dimension > 0,
                   "expected_dimension must be a positive integer")
        self.path = Path(variant_dir) / f"{partition}.npz"
        _check(self.path.is_file(), f"Missing source NPZ: {self.path}")
        _check(stress_mode in ("none", "multi_only", "all_nucleus_tagged"), "Invalid stress mode")
        _check(stress_mode == "none" or stress_sidecar_root is not None, "Missing stress sidecar root")
        self.stress_mode = stress_mode
        self.partition = partition
        self.raw_phone_vocab_size = raw_phone_vocab_size
        self.phone_vocab_size = raw_phone_vocab_size + 1
        self.normalize_word_scores = normalize_word_scores
        required = ("x", "feature_columns", "mask", "utt_ids", "phone_id", "word_id",
                    "phone_accuracy", *SCORE_KEYS)
        with np.load(self.path, allow_pickle=False) as archive:
            _check(not (set(required) - set(archive.files)),
                   f"Missing NPZ keys: {sorted(set(required) - set(archive.files))}")
            self._arrays = {key: archive[key] for key in required}
        a = self._arrays
        _check(a["x"].ndim == 3 and a["x"].dtype == np.float32, "x must be float32 [N,L,F]")
        n, length, self.feature_dimension = a["x"].shape
        _check(n > 0 and length > 0 and self.feature_dimension > 0, "x dimensions must be positive")
        if expected_dimension is not None:
            _check(self.feature_dimension == expected_dimension, "Feature dimension differs from config")
        _check(a["mask"].dtype == np.bool_, "mask must be boolean True=valid")
        for key in ("mask", "phone_id", "word_id", "phone_accuracy", *SCORE_KEYS):
            _check(a[key].shape == (n, length), f"Invalid shape for {key}")
        for key in ("phone_id", "word_id"):
            _check(a[key].dtype.kind in "iu", f"{key} must be integer")
        for key in ("phone_accuracy", *SCORE_KEYS):
            _check(a[key].dtype.kind == "f", f"{key} must be floating point")
        _check(a["utt_ids"].shape == (n,) and a["utt_ids"].dtype.kind == "U",
               "utt_ids must be a Unicode [N] array")
        self.utt_ids = tuple(a["utt_ids"].tolist())
        _check(all(u.strip() for u in self.utt_ids) and len(set(self.utt_ids)) == n,
               "utterance IDs must be nonempty and unique")
        _check(a["feature_columns"].shape == (self.feature_dimension,)
               and a["feature_columns"].dtype.kind == "U", "Invalid feature_columns")
        self.feature_columns = tuple(a["feature_columns"].tolist())
        _check(len(set(self.feature_columns)) == self.feature_dimension
               and all(c.strip() for c in self.feature_columns), "Feature names must be nonempty and unique")
        for value in a.values():
            value.flags.writeable = False
        self.sidecar = (None if stress_mode == "none" else
                        StressSidecar(stress_sidecar_root, partition, stress_mode, self.path, a, _check,
                                      source_path_aliases=source_path_aliases))

    def __len__(self):
        return len(self.utt_ids)

    def __getitem__(self, index):
        a = self._arrays
        valid = a["mask"][index]
        n = int(valid.sum())
        _check(n > 0 and valid[:n].all() and not valid[n:].any(),
               "Samples require nonempty, right-padded valid prefixes")
        features = a["x"][index]
        raw_phones = a["phone_id"][index]
        ids = a["word_id"][index]
        _check(np.isfinite(features[valid]).all(), "Non-finite valid features")
        _check(((raw_phones[valid] >= 0) & (raw_phones[valid] < self.raw_phone_vocab_size)).all(),
               "Raw phone ID outside configured vocabulary")
        _check((ids[valid] >= 0).all() and (raw_phones[~valid] == -1).all()
               and (ids[~valid] == -1).all(), "Invalid phone/word padding IDs")
        phone_accuracy = a["phone_accuracy"][index]
        _check(np.isfinite(phone_accuracy[valid]).all()
               and ((phone_accuracy[valid] >= 0) & (phone_accuracy[valid] <= 2)).all(),
               "phone_accuracy must be finite in [0,2]")
        scores = np.stack([a[key][index] for key in SCORE_KEYS], axis=-1)
        _check(np.isfinite(scores[valid]).all() and ((scores[valid] >= 0) & (scores[valid] <= 10)).all(),
               "Word targets must be finite in [0,10]")
        _check((scores[~valid] == -1).all() and (phone_accuracy[~valid] == -1).all(),
               "Padded scoring targets must use -1")
        # One target per word; equal scores do not imply equal word identities.
        word_ids, targets = [], []
        phone_to_word = np.full(valid.shape, -1, dtype=np.int64)
        seen = set()
        for pos in range(n):
            wid = int(ids[pos])
            if pos == 0 or wid != int(ids[pos - 1]):
                _check(wid not in seen, "A word ID reappears in non-contiguous phone segments")
                seen.add(wid)
                word_ids.append(wid)
                targets.append(scores[pos].copy())
            else:
                _check(np.array_equal(scores[pos], targets[-1]), "Inconsistent repeated word targets")
            phone_to_word[pos] = len(word_ids) - 1
        raw_targets = np.stack(targets).astype(np.float32)
        sample = {
            "utt_id": self.utt_ids[index],
            "stress_mode": self.stress_mode,
            "inputs": {
                "audio_features": torch.from_numpy(np.where(valid[:, None], features, 0).copy()),
                "phone_ids": torch.from_numpy(np.where(valid, raw_phones.astype(np.int64) + 1, 0)),
                "padding_mask": torch.from_numpy((~valid).copy()),
                "phone_valid_mask": torch.from_numpy(valid.copy()),
            },
            "targets": {
                "word_scores": torch.from_numpy(raw_targets / 5 if self.normalize_word_scores else raw_targets.copy()),
                "word_scores_raw": torch.from_numpy(raw_targets.copy()),
                "phone_accuracy": torch.from_numpy(np.where(valid, phone_accuracy, 0).astype(np.float32)),
                "word_target_valid": torch.ones(len(word_ids), dtype=torch.bool),
            },
            "phone_to_word": torch.from_numpy(phone_to_word),
            "word_ids": torch.tensor(word_ids, dtype=torch.long),
            "word_id": torch.from_numpy(ids.astype(np.int64).copy()),
            "head_names": HEAD_NAMES,
            "feature_columns": self.feature_columns,
            "word_score_range": (0.0, 2.0) if self.normalize_word_scores else (0.0, 10.0),
        }
        if self.sidecar is not None:
            lpr, meta = self.sidecar.sample(self.utt_ids[index], word_ids, raw_targets)
            sample["inputs"]["stress_lpr"] = lpr
            sample["stress"] = meta
        return sample


def collate_phone_words(samples):
    """Batch phone sequences and flatten unique word targets across utterances."""
    _check(bool(samples), "Cannot collate an empty batch")
    utt_ids = tuple(s["utt_id"] for s in samples)
    _check(len(set(utt_ids)) == len(utt_ids), "Duplicate utterance in batch")
    first = samples[0]
    for sample in samples:
        for key in ("head_names", "feature_columns", "word_score_range", "stress_mode"):
            _check(sample[key] == first[key], f"Incompatible batch {key}")
    length = max(s["inputs"]["phone_ids"].numel() for s in samples)
    dimension = len(first["feature_columns"])
    batch_size = len(samples)
    features = torch.zeros(batch_size, length, dimension, dtype=torch.float32)
    phones = torch.zeros(batch_size, length, dtype=torch.long)
    mask = torch.ones(batch_size, length, dtype=torch.bool)
    phone_scores = torch.zeros(batch_size, length, dtype=torch.float32)
    to_word = torch.full((batch_size, length), -1, dtype=torch.long)
    word_id = torch.full((batch_size, length), -1, dtype=torch.long)
    keys, batch_indices, original_word_ids, targets, raw_targets = [], [], [], [], []
    offset = 0
    for b, sample in enumerate(samples):
        size = sample["inputs"]["phone_ids"].numel()
        features[b, :size] = sample["inputs"]["audio_features"]
        phones[b, :size] = sample["inputs"]["phone_ids"]
        mask[b, :size] = sample["inputs"]["padding_mask"]
        phone_scores[b, :size] = sample["targets"]["phone_accuracy"]
        word_id[b, :size] = sample["word_id"]
        local = sample["phone_to_word"]
        to_word[b, :size] = torch.where(local >= 0, local + offset, -1)
        count = len(sample["word_ids"])
        keys.extend((sample["utt_id"], int(w)) for w in sample["word_ids"])
        batch_indices.extend([b] * count)
        original_word_ids.append(sample["word_ids"])
        targets.append(sample["targets"]["word_scores"])
        raw_targets.append(sample["targets"]["word_scores_raw"])
        offset += count
    batch = {
        "inputs": {"audio_features": features, "phone_ids": phones, "padding_mask": mask,
                   "phone_valid_mask": ~mask},
        "targets": {"word_scores": torch.cat(targets), "word_scores_raw": torch.cat(raw_targets),
                    "phone_accuracy": phone_scores,
                    "word_target_valid": torch.cat([s["targets"]["word_target_valid"] for s in samples])},
        "alignment": {"phone_to_word": to_word,
                      "word_id": word_id,
                      "word_batch_index": torch.tensor(batch_indices, dtype=torch.long),
                      "word_ids": torch.cat(original_word_ids), "word_keys": tuple(keys)},
        "utt_ids": utt_ids, "lengths": (~mask).sum(1),
        "head_names": first["head_names"], "feature_columns": first["feature_columns"],
        "word_score_range": first["word_score_range"],
        "stress_mode": first["stress_mode"],
    }
    if first["stress_mode"] != "none":
        batch["inputs"]["stress_lpr"] = torch.zeros(batch_size, length, 2, dtype=torch.float32)
        batch["stress"] = {}
        for key in METADATA_FIELDS:
            example = first["stress"][key]
            shape = (batch_size, length, *example.shape[1:])
            fill = -1 if key in ("reference_class", "competitor_class_ids") else 0
            batch["stress"][key] = torch.full(shape, fill, dtype=example.dtype)
        for b, sample in enumerate(samples):
            size = sample["inputs"]["phone_ids"].numel()
            batch["inputs"]["stress_lpr"][b, :size] = sample["inputs"]["stress_lpr"]
            for key in METADATA_FIELDS:
                batch["stress"][key][b, :size] = sample["stress"][key]
    reference_keys=("reference_stress_ids","reference_stress_mask")
    if any(any(k in s["inputs"] for k in reference_keys) for s in samples):
        _check(all(all(k in s["inputs"] for k in reference_keys) for s in samples),"Mixed/incomplete reference input batches")
        batch["inputs"]["reference_stress_ids"]=torch.zeros(batch_size,length,dtype=torch.long)
        batch["inputs"]["reference_stress_mask"]=torch.zeros(batch_size,length,dtype=torch.bool)
        for b,sample in enumerate(samples):
            size=sample["inputs"]["phone_ids"].numel()
            ids,available=(sample["inputs"][k] for k in reference_keys)
            _check(ids.shape==available.shape==(size,) and ids.dtype==torch.long and available.dtype==torch.bool,
                   "Malformed reference stress input")
            batch["inputs"]["reference_stress_ids"][b,:size]=ids
            batch["inputs"]["reference_stress_mask"][b,:size]=available
    return batch


def pool_phone_predictions(predictions, batch):
    """Mean phone predictions into exactly the flat word-target row order.

    This grouping utility is shared by future loss/evaluation code. Padded values
    are selected out before arithmetic (even padding NaNs cannot contaminate it).
    """
    mapping = batch["alignment"]["phone_to_word"].to(predictions.device)
    _check(predictions.ndim == 3 and predictions.shape[:2] == mapping.shape,
           "Expected predictions [B,L,K] matching batch phones")
    _check(predictions.is_floating_point(), "Predictions must be floating point")
    mask = batch["inputs"]["padding_mask"].to(predictions.device)
    _check(torch.equal(mapping >= 0, ~mask), "Word mapping and phone mask disagree")
    count = len(batch["alignment"]["word_keys"])
    selected = mapping[~mask]
    _check(count > 0 and bool(((selected >= 0) & (selected < count)).all()), "Invalid word mapping")
    totals = predictions.new_zeros((count, predictions.shape[-1]))
    totals.index_add_(0, selected, predictions[~mask])
    counts = torch.bincount(selected, minlength=count).to(predictions.dtype)
    _check(bool((counts > 0).all()), "Word target without corresponding phones")
    return totals / counts[:, None]


def split_training_dataset(dataset, *, validation_fraction=0.2, seed=42, speaker_prefix_length=5):
    """Split only Train by speaker prefix; sorted IDs make it order-independent.

    Prefix length 5 assumes the prepared SpeechOcean762 nine-digit utterance IDs.
    Custom ID conventions must explicitly specify a compatible prefix length.
    No targets or Test samples are inspected to select the split.
    """
    _check(dataset.partition == "train", "Validation can only be split from Train")
    _check(type(validation_fraction) in (int, float) and 0 < validation_fraction < 1,
           "validation_fraction must be in (0,1)")
    _check(type(seed) is int and 0 <= seed < 2**32, "Invalid split seed")
    _check(type(speaker_prefix_length) is int and speaker_prefix_length > 0, "Invalid speaker prefix length")
    _check(all(u.isdigit() and len(u) > speaker_prefix_length for u in dataset.utt_ids),
           "Speaker prefix splitting requires numeric utterance IDs longer than the prefix")
    groups = sorted({u[:speaker_prefix_length] for u in dataset.utt_ids})
    _check(len(groups) >= 2, "At least two speakers are required for a disjoint validation split")
    size = min(len(groups) - 1, max(1, int(np.ceil(len(groups) * validation_fraction))))
    order = np.random.default_rng(seed).permutation(len(groups))
    validation_groups = {groups[int(i)] for i in order[:size]}
    train, validation = [], []
    for i, utt in enumerate(dataset.utt_ids):
        (validation if utt[:speaker_prefix_length] in validation_groups else train).append(i)
    return Subset(dataset, train), Subset(dataset, validation)


@dataclass(frozen=True)
class DataLoaders:
    train: DataLoader
    validation: DataLoader
    test: DataLoader
    feature_dimension: int
    phone_vocab_size: int
    source: str
    variant_dir: str
    train_speakers: tuple[str, ...]
    validation_speakers: tuple[str, ...]


def build_dataloaders(config: DataLoaderConfig):
    """Open the explicit variant, verify provenance, split Train, keep Test whole."""
    _check(isinstance(config, DataLoaderConfig), "Expected DataLoaderConfig")
    variant = Path(config.variant_dir)
    _check(variant.is_dir() and (variant.parent / "manifest.json").is_file(), "Missing variant directory/manifest")
    manifest = json.loads((variant.parent / "manifest.json").read_text(encoding="utf-8"))
    source = manifest.get("source_gop", "").lower()
    if config.source == "kaldi_ours":
        _check("self-extracted" in source, "Manifest does not identify our self-extracted GOP")
    else:
        _check("official author-published" in source, "Manifest does not identify official GOPT GOP")
    args = dict(raw_phone_vocab_size=config.raw_phone_vocab_size,
                normalize_word_scores=config.normalize_word_scores,
                expected_dimension=config.expected_dimension,
                stress_mode=config.stress_mode, stress_sidecar_root=config.stress_sidecar_root)
    train_data = SpeechOceanNPZDataset(variant, "train", **args)
    test_data = SpeechOceanNPZDataset(variant, "test", **args)
    _check(train_data.feature_columns == test_data.feature_columns, "Train/Test feature schemas differ")
    _check(not (set(train_data.utt_ids) & set(test_data.utt_ids)), "Train/Test utterances overlap")
    prefix = config.speaker_prefix_length
    _check(not ({u[:prefix] for u in train_data.utt_ids} & {u[:prefix] for u in test_data.utt_ids}),
           "Train/Test speaker prefixes overlap")
    train, validation = split_training_dataset(train_data, validation_fraction=config.validation_fraction,
                                              seed=config.seed, speaker_prefix_length=prefix)
    common = dict(batch_size=config.batch_size, num_workers=config.num_workers,
                  collate_fn=collate_phone_words, drop_last=False, pin_memory=False)
    return DataLoaders(
        train=DataLoader(train, shuffle=True, generator=torch.Generator().manual_seed(config.seed), **common),
        validation=DataLoader(validation, shuffle=False, **common),
        test=DataLoader(test_data, shuffle=False, **common),
        feature_dimension=train_data.feature_dimension, phone_vocab_size=train_data.phone_vocab_size,
        source=config.source, variant_dir=str(variant.resolve()),
        train_speakers=tuple(sorted({train_data.utt_ids[i][:prefix] for i in train.indices})),
        validation_speakers=tuple(sorted({train_data.utt_ids[i][:prefix] for i in validation.indices})),
    )
