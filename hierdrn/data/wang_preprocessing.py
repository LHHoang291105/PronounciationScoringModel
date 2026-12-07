"""Praat measurements matching Wang; segmentation/selection are adaptations.

No reference stress classes or quality targets enter these functions. Syllable
proxies are built from PURE phones. Neither method is Azure-equivalent.
Original Wang sequence unit: one retained word; centering unit: all retained
syllables in its sentence, BEFORE word padding. The default now includes
single-nucleus words for CLASS-based ratios (an adaptation outside Wang's
training selection). Legacy exclusion is explicit and reproducible. Neither
policy filters reference class 0, missing primary, or multiple primary.
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from hierdrn.data.reference_stress import PHONES, VOWELS

FEATURE_NAMES = ("f0_max_hz", "f0_mean_hz", "nonzero_pitch_frame_count",
                 "intensity_max_db", "intensity_mean_db", "duration_seconds")
PRAAT_OPTIONS = dict(pitch_floor=75.0, pitch_ceiling=600.0, pitch_time_step=None,
                     intensity_minimum_pitch=100.0, intensity_time_step=None,
                     intensity_subtract_mean=True)
# A conservative, explicit English onset whitelist; no stress-dependent rule.
# Maximal-onset principle is only an approximation without morphology/dialect.
ONSETS = {tuple([p]) for p in PHONES - VOWELS - {"NG"}}
ONSETS |= {tuple(s.split()) for s in (
    "P L", "P R", "B L", "B R", "T R", "D R", "K L", "K R", "G L", "G R",
    "F L", "F R", "TH R", "SH R", "S L", "S M", "S N", "S P", "S T", "S K",
    "S W", "T W", "K W", "S K W", "S P L", "S P R", "S T R", "S K R")}


@dataclass(frozen=True)
class Phone:
    index: int
    word_id: int
    symbol: str
    start: float
    end: float


@dataclass(frozen=True)
class Window:
    word_id: int
    nucleus_phone_index: int
    phone_indices: tuple
    start: float
    end: float
    flags: tuple


@dataclass(frozen=True)
class Tracks:
    pitch_times: np.ndarray
    f0: np.ndarray
    intensity_times: np.ndarray
    intensity: np.ndarray
    duration: float
    metadata: dict


def praat_tracks(wav_path):
    import parselmouth
    sound = parselmouth.Sound(str(Path(wav_path)))
    if sound.n_channels != 1 or sound.sampling_frequency != 16000:
        raise ValueError("Expected SpeechOcean mono 16 kHz WAV")
    pitch = sound.to_pitch(time_step=None, pitch_floor=75.0, pitch_ceiling=600.0)
    intensity = sound.to_intensity(minimum_pitch=100.0, time_step=None, subtract_mean=True)
    return Tracks(pitch.xs(), pitch.selected_array["frequency"].copy(),
                  intensity.xs(), intensity.values[0].copy(), sound.duration,
                  dict(parselmouth_version=parselmouth.__version__,
                       praat_version=parselmouth.PRAAT_VERSION,
                       pitch_dx=pitch.dx, pitch_x1=pitch.x1,
                       intensity_dx=intensity.dx, intensity_x1=intensity.x1,
                       options=PRAAT_OPTIONS))


def phones_from_metadata(metadata, vocabulary):
    """Read only alignment arrays; arbitrary extra targets are never accessed."""
    required = ("phone_id", "word_id", "mask", "start_s", "end_s")
    a = {k: np.asarray(metadata[k]) for k in required}
    mask = a["mask"]
    if mask.ndim != 1 or mask.dtype != np.bool_ or not mask.any():
        raise ValueError("mask must be nonempty bool [L], True=valid")
    if any(v.shape != mask.shape for v in a.values()):
        raise ValueError("Alignment array shapes differ")
    n = int(mask.sum())
    if not mask[:n].all() or mask[n:].any():
        raise ValueError("Expected right padding")
    if any(a[k].dtype.kind not in "iu" for k in ("phone_id", "word_id")):
        raise ValueError("Phone and word IDs must be integers")
    if any((a[k][~mask] != -1).any() for k in ("phone_id", "word_id")):
        raise ValueError("Invalid padding IDs")
    result, seen, previous = [], set(), None
    for i in range(n):
        symbol = vocabulary.get(int(a["phone_id"][i]))
        wid = int(a["word_id"][i]); st = float(a["start_s"][i]); en = float(a["end_s"][i])
        if symbol not in PHONES or wid < 0 or not np.isfinite([st, en]).all() or not 0 <= st < en:
            raise ValueError(f"Invalid phone/alignment at {i}")
        if previous is not None and st < previous.end - 1e-6:
            raise ValueError("Overlapping/nonmonotonic phone intervals")
        if previous is None or wid != previous.word_id:
            if wid in seen:
                raise ValueError("Noncontiguous word ID")
            seen.add(wid)
        previous = Phone(i, wid, symbol, st, en); result.append(previous)
    return tuple(result)


def syllable_windows(phones, method):
    if method not in ("nucleus_window", "phoneme_maximal_onset"):
        raise ValueError("Unsupported boundary method")
    if not phones or len({p.word_id for p in phones}) != 1:
        raise ValueError("Expected a single nonempty word")
    nuclei = [i for i, p in enumerate(phones) if p.symbol in VOWELS]
    starts = [0]
    for left, right in zip(nuclei, nuclei[1:]):
        consonants = phones[left + 1:right]
        onset_len = max((k for k in range(1, len(consonants) + 1)
                         if tuple(p.symbol for p in consonants[-k:]) in ONSETS), default=0)
        starts.append(right - onset_len)
    windows = []
    for s, ni in enumerate(nuclei):
        lo, hi = (ni, ni + 1) if method == "nucleus_window" else (
            starts[s], starts[s + 1] if s + 1 < len(starts) else len(phones))
        group = phones[lo:hi]
        flags = ["approximate_boundaries", "nucleus_is_not_verified_syllable"]
        if any(b.start - a.end > .030001 for a, b in zip(group, group[1:])):
            flags.append("internal_alignment_gap")
        if any(b == a + 1 for a, b in zip(nuclei, nuclei[1:])):
            flags.append("adjacent_vowels_hiatus_or_diphthong_uncertain")
        windows.append(Window(phones[0].word_id, phones[ni].index,
                              tuple(p.index for p in group), group[0].start, group[-1].end,
                              tuple(flags)))
    return tuple(windows)


def measure_6d(tracks, window):
    if not 0 <= window.start < window.end <= tracks.duration + 1e-6:
        raise ValueError("Window outside waveform; no silent clipping")
    f0 = tracks.f0[(tracks.pitch_times >= window.start) & (tracks.pitch_times <= window.end)]
    if not np.isfinite(f0).all() or (f0 < 0).any():
        raise ValueError("Invalid F0 track")
    voiced = f0[f0 != 0]
    flags = list(window.flags)
    if not len(voiced):
        voiced = np.array([0.0])  # Exact Wang fallback: count is 1, NOT 0.
        flags.append("missing_f0_wang_fallback_count_1")
    if (voiced >= 599.9).any():
        flags.append("praat_f0_near_ceiling_600hz")
    intensity = tracks.intensity[(tracks.intensity_times >= window.start)
                                & (tracks.intensity_times <= window.end)]
    if not len(intensity) or not np.isfinite(intensity).all():
        raise ValueError("No finite intensity frames in window")
    features = np.array([voiced.max(), voiced.mean(), len(voiced), intensity.max(),
                         intensity.mean(), window.end - window.start], dtype=np.float64)
    if not np.isfinite(features).all():
        raise ValueError("Nonfinite 6D feature")
    return features, tuple(flags)


def prepare_sentence(phones, tracks, method, *, include_single_nucleus=True):
    """Return word sequences [W,17,6], lengths, mean and window provenance.

    Include 1..17 nuclei by default; zero nuclei cannot form a detector sequence.
    Changing inclusion also changes sentence mean for OTHER words, so callers
    must record the policy. No skipped word is removed from HierDRN data.
    Missing F0 retains the original Wang fallback and a separate quality flag.
    """
    if type(include_single_nucleus) is not bool:
        raise ValueError("include_single_nucleus must be bool")
    by_word = {}
    for p in phones:
        by_word.setdefault(p.word_id, []).append(p)
    records, skipped = [], []
    for wid, ps in by_word.items():
        windows = syllable_windows(ps, method)
        if not 1 <= len(windows) <= 17 or (len(windows) == 1 and not include_single_nucleus):
            skipped.append(dict(word_id=wid, reason="no_nucleus" if not windows else
                                "single_nucleus_outside_training_selection" if len(windows) == 1 else "exceeds_17"))
            continue
        try:
            measured = [measure_6d(tracks, w) for w in windows]
        except ValueError as error:
            skipped.append(dict(word_id=wid, reason=str(error)))
            continue
        flags = [m[1] for m in measured]
        if len(windows) == 1:
            flags = [(*f, "single_nucleus_outside_author_training_selection",
                      "no_within_word_position_contrast") for f in flags]
        records.append(dict(word_id=wid, windows=windows,
                            raw=np.stack([m[0] for m in measured]), flags=flags))
    if not records:
        return dict(features=np.zeros((0, 17, 6), dtype=np.float32), lengths=np.zeros(0, dtype=np.int64),
                    mean=None, records=[], skipped=skipped, include_single_nucleus=include_single_nucleus)
    unpadded = np.concatenate([r["raw"] for r in records])
    mean = unpadded.mean(axis=0)
    if len(unpadded) == 1:
        # Sentence with ONE nucleus total loses acoustic variation by centering.
        records[0]["flags"] = [(*records[0]["flags"][0], "sentence_single_nucleus_centered_to_zero")]
    features = np.zeros((len(records), 17, 6), dtype=np.float32)
    for i, record in enumerate(records):
        features[i, :len(record["windows"])] = record["raw"] - mean
    lengths = np.array([len(r["windows"]) for r in records], dtype=np.int64)
    return dict(features=features, lengths=lengths, mean=mean, records=records, skipped=skipped,
                include_single_nucleus=include_single_nucleus)
