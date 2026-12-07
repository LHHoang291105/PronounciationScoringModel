"""Read-only reference-stress mapping; neither observed stress nor Stress-GOP.

Inputs use RAW NPZ phone IDs (before the adapter's +1), original zero-based
word IDs, and storage masks with True=valid. Output reference_stress_mask is
True ONLY for explicitly stress-marked vowels; it is NOT a padding mask.
Consult each word's reference_valid/contrast_valid separately: a True phoneme
mask does not make its entire word eligible for a primary-position contrast.
IDs: 0 PAD, 1 consonant/not applicable/unresolved, 2 unstressed, 3 primary,
4 secondary. Unmarked vowels use unresolved ID 1 and a False stress mask,
with an explicit word flag; never interpret ID 1 as an unstressed vowel.

Vowels are nucleus proxies, not verified syllable segmentation. Reference
validity and eligibility for a single-primary competitor contrast are separate.
No scores, acoustics, fitted statistics, model, or output files are required.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
import re

import numpy as np

VOWELS = frozenset("AA AE AH AO AW AY EH ER EY IH IY OW OY UH UW".split())
PHONES = VOWELS | frozenset("B CH D DH F G HH JH K L M N NG P R S SH T TH V W Y Z ZH".split())
_TOKEN = re.compile(r"([A-Z]+)([012]?)\Z")


@dataclass(frozen=True)
class AlignmentIssue:
    code: str
    utterance_id: str
    word_id: int | None
    phone_index: int | None
    message: str


@dataclass(frozen=True)
class WordStressStatus:
    word_id: int
    text: str
    # Offsets refer to the source transcription, not certified alignment bounds.
    phone_start: int
    phone_end: int
    marked_vowel_count: int
    unmarked_vowel_count: int
    primary_count: int
    secondary_count: int
    unknown_phone: bool
    alignment_valid: bool

    @property
    def single_vowel(self) -> bool:
        return self.marked_vowel_count + self.unmarked_vowel_count == 1

    @property
    def multiple_vowels_missing_primary(self) -> bool:
        return self.marked_vowel_count + self.unmarked_vowel_count > 1 and self.primary_count == 0

    @property
    def multiple_primary(self) -> bool:
        return self.primary_count > 1

    @property
    def has_secondary(self) -> bool:
        return self.secondary_count > 0

    @property
    def no_marked_vowel(self) -> bool:
        return self.marked_vowel_count == 0

    @property
    def has_unmarked_vowel(self) -> bool:
        return self.unmarked_vowel_count > 0

    @property
    def reference_valid(self) -> bool:
        """Reliable reference classes exist; not a claim of correct learner stress."""
        return (self.alignment_valid and not self.unknown_phone
                and not self.has_unmarked_vowel and not self.no_marked_vowel)

    @property
    def contrast_valid(self) -> bool:
        """Eligible ONLY for a primary-position contrast (secondary is preserved)."""
        return self.reference_valid and self.marked_vowel_count >= 2 and self.primary_count == 1


@dataclass(frozen=True)
class ReferenceStressMapping:
    utterance_id: str
    reference_stress_ids: np.ndarray
    reference_stress_mask: np.ndarray
    words: tuple[WordStressStatus, ...]
    issues: tuple[AlignmentIssue, ...]

    @property
    def alignment_valid(self) -> bool:
        return not self.issues


class ReferenceAlignmentError(ValueError):
    """Strict alignment failure; .result retains fail-closed diagnostics."""

    def __init__(self, result: ReferenceStressMapping):
        self.result = result
        first = result.issues[0]
        super().__init__(f"{first.utterance_id}: {first.code} at word={first.word_id}, "
                         f"phone={first.phone_index}: {first.message} "
                         f"({len(result.issues)} alignment issue(s))")


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _check_vocab(phone_vocab):
    _require(isinstance(phone_vocab, Mapping) and bool(phone_vocab), "phone_vocab must be a nonempty mapping")
    _require(all(isinstance(k, str) and k for k in phone_vocab), "Invalid vocabulary symbol")
    _require(all(type(v) is int and v >= 0 for v in phone_vocab.values()), "Vocabulary IDs must be nonnegative Python integers")
    _require(len(set(phone_vocab.values())) == len(phone_vocab), "Vocabulary IDs must be unique")


def map_reference_stress(utterance_id, reference_words, phone_ids, word_ids,
                         valid_mask, phone_vocab, *, strict=True):
    """Map one utterance without reading Word Stress or any other scoring target.

    Only word['phones'] and optional word['text'] are inspected. Structural
    errors always raise ValueError. Unknowns/sequence mismatches raise
    ReferenceAlignmentError by default. strict=False returns diagnostic results;
    affected words are entirely masked out (ID 1), never partially trusted.
    A phone-count mismatch invalidates the entire utterance: no shifting,
    truncation, fuzzy matching, dictionary replacement, or silent dropping.
    """
    _check_vocab(phone_vocab)
    _require(type(strict) is bool, "strict must be bool")
    _require(isinstance(utterance_id, str) and bool(utterance_id.strip()), "Invalid utterance ID")
    _require(isinstance(reference_words, Sequence) and not isinstance(reference_words, (str, bytes))
             and bool(reference_words), "reference_words must be a nonempty sequence")
    for a, name in ((phone_ids, "phone_ids"), (word_ids, "word_ids"), (valid_mask, "valid_mask")):
        _require(isinstance(a, np.ndarray) and a.ndim == 1, f"{name} must be a 1D numpy array")
    _require(phone_ids.dtype.kind in "iu" and word_ids.dtype.kind in "iu", "IDs must be integer arrays")
    _require(valid_mask.dtype == np.bool_, "valid_mask must be bool True=valid")
    _require(phone_ids.shape == word_ids.shape == valid_mask.shape, "Array shapes differ")
    n = int(valid_mask.sum())
    _require(n > 0 and valid_mask[:n].all() and not valid_mask[n:].any(), "Mask must be nonempty and right padded")
    _require((phone_ids[~valid_mask] == -1).all() and (word_ids[~valid_mask] == -1).all(), "Padding IDs must be -1")

    ids = np.where(valid_mask, 1, 0).astype(np.int64)
    stress_mask = np.zeros(valid_mask.shape, dtype=bool)
    issues, refs, descriptions = [], [], []
    bad_words, unknown_words = set(), set()

    def issue(code, wi, pi, message):
        issues.append(AlignmentIssue(code, utterance_id, wi, pi, message))
        if wi is not None:
            bad_words.add(wi)

    for wi, word in enumerate(reference_words):
        _require(isinstance(word, Mapping), f"word {wi} must be a mapping")
        phones = word.get("phones")
        _require(isinstance(phones, (list, tuple)) and len(phones) > 0, f"word {wi} requires nonempty phones")
        _require(all(isinstance(p, str) and p for p in phones), f"word {wi} has invalid phone tokens")
        text = word.get("text", "")
        _require(isinstance(text, str), f"word {wi} text must be a string")
        start, marked, unmarked, primary, secondary = len(refs), 0, 0, 0, 0
        for token in phones:
            pi = len(refs)
            match = _TOKEN.fullmatch(token)
            base, digit = match.groups() if match else (token, "")
            known = base in PHONES and base in phone_vocab and (not digit or base in VOWELS)
            if not known:
                unknown_words.add(wi)
                issue("unknown_reference_phone", wi, pi, repr(token))
            if base in VOWELS and known:
                if digit:
                    marked += 1
                    primary += digit == "1"
                    secondary += digit == "2"
                else:
                    unmarked += 1
            refs.append((wi, base, digit, known))
        descriptions.append((wi, text, start, len(refs), marked, unmarked, primary, secondary))

    length_valid = len(refs) == n
    if not length_valid:
        issue("phone_count_mismatch", None, None, f"reference={len(refs)}, NPZ={n}")
        bad_words.update(range(len(reference_words)))
    else:
        vocab_ids = set(phone_vocab.values())
        for pi, (wi, base, digit, known) in enumerate(refs):
            if int(word_ids[pi]) != wi:
                issue("word_id_mismatch", wi, pi, f"expected={wi}, actual={int(word_ids[pi])}")
                if 0 <= int(word_ids[pi]) < len(reference_words):
                    bad_words.add(int(word_ids[pi]))
            if int(phone_ids[pi]) not in vocab_ids:
                unknown_words.add(wi)
                issue("unknown_npz_phone", wi, pi, str(int(phone_ids[pi])))
            elif known and int(phone_ids[pi]) != phone_vocab[base]:
                issue("phone_order_mismatch", wi, pi, f"expected={base}:{phone_vocab[base]}, actual={int(phone_ids[pi])}")
        for pi, (wi, base, digit, known) in enumerate(refs):
            if wi not in bad_words and known and base in VOWELS and digit:
                ids[pi] = 2 + int(digit)
                stress_mask[pi] = True

    words = tuple(WordStressStatus(*desc, desc[0] in unknown_words, desc[0] not in bad_words)
                  for desc in descriptions)
    ids.flags.writeable = False
    stress_mask.flags.writeable = False
    result = ReferenceStressMapping(utterance_id, ids, stress_mask, words, tuple(issues))
    if strict and issues:
        raise ReferenceAlignmentError(result)
    return result


def map_npz_reference_stress(npz_path, scores, phone_vocab, *, strict=True):
    """Read only four metadata arrays; return mappings keyed by utterance ID.

    scores is the original utterance-keyed mapping. Scores need not include
    quality labels: each record needs only 'words' with 'phones'. Paths and
    vocabulary are explicit; no implicit old-NPY/new-NPZ ID conversion occurs.
    """
    _check_vocab(phone_vocab)
    _require(isinstance(scores, Mapping), "scores must be an utterance-keyed mapping")
    with np.load(Path(npz_path), allow_pickle=False) as archive:
        keys = ("utt_ids", "phone_id", "word_id", "mask")
        _require(set(keys) <= set(archive.files), "NPZ is missing alignment metadata")
        a = {key: archive[key] for key in keys}
    utts = a["utt_ids"]
    _require(utts.ndim == 1 and utts.dtype.kind == "U" and len(utts) > 0, "utt_ids must be nonempty Unicode [N]")
    _require(len(set(utts.tolist())) == len(utts), "Duplicate utterance IDs")
    _require(a["phone_id"].ndim == 2 and a["phone_id"].shape[0] == len(utts), "phone_id must be [N,L]")
    _require(a["word_id"].shape == a["mask"].shape == a["phone_id"].shape, "NPZ metadata shapes differ")
    result = {}
    for i, u in enumerate(utts.tolist()):
        _require(u in scores, f"Missing source utterance: {u}")
        record = scores[u]
        _require(isinstance(record, Mapping) and "words" in record, f"Missing source words: {u}")
        result[u] = map_reference_stress(u, record["words"], a["phone_id"][i],
                                       a["word_id"][i], a["mask"][i], phone_vocab, strict=strict)
    return result
