"""Recover real expert phone-quality annotations; never invent recognition labels.

These are English phone quality classes, not Mandarin initial/rhyme/tone labels.
An inserted [phone] is recorded separately and consumes no reference position.
"""
from dataclasses import dataclass
import re


class PURTargetError(ValueError):
    pass


@dataclass(frozen=True)
class ExpertPhoneQuality:
    reference_phones: tuple[str, ...]
    rater_classes: tuple[tuple[int, ...], ...]
    insertions: tuple[tuple[tuple[int, str], ...], ...]

    @property
    def probabilities(self):
        n=len(self.rater_classes)
        return tuple(tuple(sum(row[i]==c for row in self.rater_classes)/n for c in range(3))
                     for i in range(len(self.reference_phones)))

    @property
    def means(self):
        return tuple(p[1]+2*p[2] for p in self.probabilities)


def parse_expert_phone_quality(word):
    if type(word) is not dict or type(word.get('ref-phones')) is not str:
        raise PURTargetError('Missing reference phones')
    reference=tuple(word['ref-phones'].split())
    if not reference or any(re.fullmatch(r'[A-Z]+[012]?',p) is None for p in reference):
        raise PURTargetError('Invalid/unknown reference symbols')
    raters=word.get('phones')
    if type(raters) is not list or len(raters)!=5:
        raise PURTargetError('Expected five original expert annotations')
    classes=[];insertions=[]
    for annotation in raters:
        if type(annotation) is not str or not annotation.strip():raise PURTargetError('Missing expert annotation')
        phones=[];scores=[];added=[]
        for token in annotation.split():
            match=re.fullmatch(r'(?:([A-Z]+[012]?)|\{([A-Z]+[012]?)\}|\(([A-Z]+[012]?)\)|\[([A-Z]+[012]?)\])',token)
            if match is None:raise PURTargetError('Unsupported annotation token: '+token)
            normal,accent,wrong,inserted=match.groups()
            if inserted is not None:
                added.append((len(phones),inserted));continue
            phones.append(normal or accent or wrong)
            scores.append(2 if normal is not None else 1 if accent is not None else 0)
        if tuple(phones)!=reference:raise PURTargetError('Expert/reference phone order or count differs')
        classes.append(tuple(scores));insertions.append(tuple(added))
    return ExpertPhoneQuality(reference,tuple(classes),tuple(insertions))
