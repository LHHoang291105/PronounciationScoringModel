"""Load the frozen three-part validation study, with optional aligned stress.

Features are raw; training must use this package's Train2240 statistics.
This reader does not select checkpoints or authorize Test-based model selection.
"""
import hashlib
import csv
import json
from pathlib import Path

import numpy as np

from .dataset import SpeechOceanNPZDataset
from .phone_quality import PhoneQualityDataset
from .reference_inputs import ReferenceStressDataset

SCHEMA = 'speechocean762_train2240_val260_test2500_v1'
STRATIFIED_SCHEMA = 'speechocean762_train2240_val260_test2500_stress_stratified_v2'


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def verify_package(root):
    root = Path(root).resolve()
    manifest = json.loads((root / 'data_manifest.json').read_text(encoding='utf8'))
    if manifest['schema'] not in (SCHEMA, STRATIFIED_SCHEMA):
        raise ValueError('Unexpected validation package schema')
    for name, expected in manifest['files'].items():
        path = (root / name).resolve()
        if not path.is_relative_to(root) or path.stat().st_size != expected['bytes'] or digest(path) != expected['sha256']:
            raise ValueError('Dataset file differs: ' + name)
    stats = json.loads((root / 'statistics.json').read_text())
    if stats['fit_partition'] != 'train2240' or stats['source_train_sha256'] != digest(root / 'data/train.npz'):
        raise ValueError('Normalization is not bound to Train2240')
    populations = {}
    for part, count in (('train', 2240), ('validation', 260), ('test', 2500)):
        with np.load(root / 'data' / (part + '.npz'), allow_pickle=False) as z:
            ids = z['utt_ids'].tolist()
            columns = z['feature_columns'].tolist()
        with (root / 'splits' / (part + '_utt_ids.csv')).open(encoding='utf8', newline='') as f:
            frozen = [row['utt_id'] for row in csv.DictReader(f)]
        if len(ids) != count or len(set(ids)) != count or sorted(ids) != sorted(frozen):
            raise ValueError('Partition differs from frozen IDs: ' + part)
        if columns != stats['feature_columns']:
            raise ValueError('Normalization feature order differs')
        populations[part] = set(ids)
    if stats['fit_utterance_ids'] != sorted(populations['train']):
        raise ValueError('Normalization fit includes a different utterance population')
    if stats['split_manifest_sha256'] != digest(root / 'splits/split_manifest.json'):
        raise ValueError('Normalization belongs to a different split')
    with (root / 'utterances.csv').open(encoding='utf8', newline='') as f:
        rows = list(csv.DictReader(f))
    speakers = {}
    for part, expected in (('train', 112), ('validation', 13), ('test', 125)):
        selected = [r for r in rows if r['partition'] == part]
        speakers[part] = {r['speaker_id'] for r in selected}
        if (len(selected) != len(populations[part]) or {r['utt_id'] for r in selected} != populations[part]
                or len(speakers[part]) != expected):
            raise ValueError('Speaker metadata differs: ' + part)
    for a, b in (('train', 'validation'), ('train', 'test'), ('validation', 'test')):
        if populations[a] & populations[b] or speakers[a] & speakers[b]:
            raise ValueError('Speaker/utterance leakage')
    return manifest


def load_partition(root, partition, *, stress_mode='none', use_reference_stress=False, verify=True):
    if partition not in ('train', 'validation', 'test'):
        raise ValueError('Choose train, validation or test')
    root = Path(root).resolve()
    if verify:
        verify_package(root)
    sidecars = root / 'sidecars'
    provenance = json.loads((sidecars / 'inference/run_01/run_manifest.json').read_text(encoding='utf8'))
    aliases = {str((root / 'data' / (partition + '.npz')).resolve()): provenance['source_gop_paths'][partition]}
    base = SpeechOceanNPZDataset(root / 'data', partition, expected_dimension=84,
        stress_mode=stress_mode, stress_sidecar_root=sidecars if stress_mode != 'none' else None,
        source_path_aliases=aliases)
    if use_reference_stress:
        base = ReferenceStressDataset(base, sidecars, source_path_aliases=aliases)
    vocabulary = json.loads((root / 'vocabulary.json').read_text())
    return PhoneQualityDataset(base, root / ('quality_' + partition + '.json'), vocabulary)
