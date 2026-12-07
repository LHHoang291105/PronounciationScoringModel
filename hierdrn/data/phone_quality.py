"""Real five-rater class targets, separate from model inputs and PUR.

Quality symbols are documented by the source dataset. Inserted phones do not
consume reference positions. No rounding of averaged phone-accuracy labels.
"""
import json
import re
from pathlib import Path
import torch
from torch.utils.data import Dataset
from .dataset import collate_phone_words


def parse_quality(word):
    reference = word.get('ref-phones', '').split()
    raters = word.get('phones')
    if not reference or type(raters) is not list or len(raters) != 5:
        raise ValueError('Expected reference phones and five expert annotations')
    rows = []
    for annotation in raters:
        phones, scores = [], []
        if type(annotation) is not str or not annotation.strip():
            raise ValueError('Missing expert annotation')
        for token in annotation.split():
            match = re.fullmatch(r'(?:([A-Z]+[012]?)|\{([A-Z]+[012]?)\}|\(([A-Z]+[012]?)\)|\[([A-Z]+[012]?)\])', token)
            if match is None:
                raise ValueError('Unknown annotation: ' + token)
            normal, accent, wrong, inserted = match.groups()
            if inserted is not None:
                continue
            phones.append(normal or accent or wrong)
            scores.append(2 if normal is not None else 1 if accent is not None else 0)
        if phones != reference:
            raise ValueError('Expert/reference phone order differs')
        rows.append(scores)
    probabilities = [[sum(r[i] == c for r in rows) / 5 for c in range(3)] for i in range(len(reference))]
    return dict(phones=reference, probabilities=probabilities)


class PhoneQualityDataset(Dataset):
    def __init__(self, base, annotations, vocabulary):
        self.base, self.vocabulary = base, tuple(vocabulary)
        self.annotations = json.loads(Path(annotations).read_text(encoding='utf8'))
        if set(self.annotations['utterances']) != set(base.utt_ids):
            raise ValueError('Quality label coverage differs from original Train2500')

    def __len__(self):
        return len(self.base)

    def __getattr__(self, name):
        return getattr(self.base, name)

    def __getitem__(self, index):
        sample = self.base[index]
        words = self.annotations['utterances'][sample['utt_id']]
        if len(words) != len(sample['word_ids']):
            raise ValueError('Quality word count differs')
        valid = sample['inputs']['phone_valid_mask']
        quality = torch.zeros((*valid.shape, 3), dtype=torch.float32)
        for wid, word in zip(sample['word_ids'].tolist(), words):
            positions = sample['word_id'] == wid
            expected = [re.sub(r'[012]$', '', p) for p in word['phones']]
            actual = [self.vocabulary[p] for p in sample['inputs']['phone_ids'][positions].tolist()]
            q = torch.tensor(word['probabilities'], dtype=torch.float32)
            if (expected != actual or q.shape != (len(expected), 3) or
                not torch.isfinite(q).all() or (q < 0).any() or (q > 1).any() or
                not torch.allclose(q.sum(-1), torch.ones(len(expected)), atol=1e-6, rtol=0)):
                raise ValueError('Quality labels/phone alignment differ')
            if not torch.allclose(q[:, 1] + 2*q[:, 2], sample['targets']['phone_accuracy'][positions], atol=1e-6, rtol=0):
                raise ValueError('Expert mean differs from original phone label')
            quality[positions] = q
        result = dict(sample)
        result['targets'] = dict(sample['targets'], phone_quality_distribution=quality,
            phone_quality_valid=valid.clone())
        return result


def collate_quality(samples):
    batch = collate_phone_words(samples)
    shape = batch['inputs']['phone_valid_mask'].shape
    q = torch.zeros((*shape, 3), dtype=torch.float32)
    valid = torch.zeros(shape, dtype=torch.bool)
    for i, sample in enumerate(samples):
        n = len(sample['inputs']['phone_valid_mask'])
        q[i, :n] = sample['targets']['phone_quality_distribution']
        valid[i, :n] = sample['targets']['phone_quality_valid']
    batch['targets'].update(phone_quality_distribution=q, phone_quality_valid=valid)
    return batch
