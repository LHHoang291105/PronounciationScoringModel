"""Portable verified E0 bundle loading. Frozen files are never rewritten.

The only relocated value is an in-memory statistics source_path overlay; all
numeric statistics, protocol settings and original-byte hashes remain intact.
"""
from dataclasses import dataclass, replace, asdict
import json
import os
from pathlib import Path, PurePosixPath
import shutil

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from hierdrn.config import HierDRNRuntimeConfig
from hierdrn.data.dataset import SpeechOceanNPZDataset, collate_phone_words
from hierdrn.data.normalization import FeatureStatistics, TrainOnlyFeatureNormalizer, file_hash
from hierdrn.training.protocol import ControlledTrainingProtocol, canonical_hash, load_frozen_split


def safe_relative(root, relative):
    """Manifest paths are POSIX relative names, not unchecked OS filenames."""
    name=PurePosixPath(relative)
    if (not relative or name.is_absolute() or ".." in name.parts or "\\" in relative
            or ":" in relative or name.as_posix()!=relative):
        raise ValueError("Unsafe or noncanonical package path: "+str(relative))
    root=Path(root).resolve();path=root.joinpath(*name.parts).resolve()
    if not path.is_relative_to(root):raise ValueError("Package path escapes root")
    return path


def atomic_json(path,data):
    atomic_bytes(path,json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False).encode("utf8"))


def atomic_bytes(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+".partial")
    with temp.open("wb") as stream:
        stream.write(data);stream.flush();os.fsync(stream.fileno())
    os.replace(temp,path)


def verified_copy(source,destination):
    source,destination=Path(source),Path(destination)
    destination.parent.mkdir(parents=True,exist_ok=True)
    temp=destination.with_name(destination.name+".partial")
    shutil.copyfile(source,temp)
    expected=file_hash(source)
    if file_hash(temp)!=expected:raise IOError("Copy hash mismatch: "+str(destination))
    os.replace(temp,destination)
    if file_hash(destination)!=expected:raise IOError("Published copy hash mismatch")
    return expected


def verify_staged(root):
    root=Path(root).resolve();records={}
    for name,kind in (("code_archive.json","code"),("data_archive.json","data")):
        manifest=json.loads((root/"manifests"/name).read_text(encoding="utf8"))
        if manifest.get("kind")!=kind or manifest.get("schema_version")!=1:
            raise ValueError("Archive manifest schema differs")
        for relative,expected in manifest["files"].items():
            if relative in records:raise ValueError("Conflicting code/data manifest member")
            path=safe_relative(root,relative)
            if not path.is_file() or file_hash(path)!=expected["sha256"] or path.stat().st_size!=expected["bytes"]:
                raise ValueError("Staged file missing/changed: "+relative)
            records[relative]=expected["sha256"]
    return records


@dataclass
class E0Bundle:
    root: Path
    protocol: ControlledTrainingProtocol
    dataset: SpeechOceanNPZDataset
    normalizer: TrainOnlyFeatureNormalizer
    split: dict
    roles: dict
    hashes: dict
    frozen_statistics: FeatureStatistics
    runtime_mapping: dict

    def loader(self,partition,*,epoch=1,batch_size=None):
        if partition not in ("train","validation"):raise ValueError("Only Development Train/Validation loaders exist")
        ids=self.split[partition]
        if partition=="train":
            if type(epoch) is not int or not 1<=epoch<=50:raise ValueError("Epoch must be1..50")
            order=np.random.default_rng(np.random.SeedSequence([getattr(self,"seed",42),epoch])).permutation(len(ids))
            ids=tuple(ids[int(i)] for i in order)
        rows={u:i for i,u in enumerate(self.dataset.utt_ids)}
        generator=torch.Generator(device="cpu").manual_seed(getattr(self,"seed",42))
        return DataLoader(Subset(self.dataset,[rows[u] for u in ids]),
            batch_size=self.protocol.training.batch_size if batch_size is None else batch_size,
            shuffle=False,drop_last=False,num_workers=0,collate_fn=collate_phone_words,generator=generator)

    def prepare(self,batch,device):
        processed=self.normalizer.transform_batch(batch,policy=self.protocol.normalization)
        def move(value):
            if isinstance(value,torch.Tensor):return value.to(device)
            if isinstance(value,dict):return {k:move(v) for k,v in value.items()}
            if isinstance(value,tuple):return tuple(move(v) for v in value)
            if isinstance(value,list):return [move(v) for v in value]
            return value
        return move(processed)

    @property
    def model_config(self):
        # Explicit single-run scope; never consume the other protocol conditions/seeds.
        return self.protocol.base_model

    def checkpoint_contract(self):
        return dict(phone_vocabulary=list(self.protocol.phone_vocabulary),
            feature_columns=list(self.dataset.feature_columns),
            feature_preprocessing=dict(name=self.protocol.normalization.mode,
                statistics_sha256=self.roles["statistics"]["sha256"],
                arithmetic=self.protocol.normalization.arithmetic),
            head_names=["accuracy","stress","total"],word_aggregation=self.protocol.word_readout,
            score_normalization=dict(word_divisor=5.,phone_divisor=1.),
            split_hashes=dict(train=self.protocol.train_split_sha256,validation=self.protocol.validation_split_sha256),
            loss=asdict(self.protocol.primary_loss),seed=42,condition="E0",source="gopt_original",variant="V0_GOP84",
            frozen_protocol_sha256=self.roles["protocol"]["sha256"],training_npz_sha256=self.roles["training_npz"]["sha256"])


def load_e0_bundle(root):
    root=Path(root).resolve();hashes=verify_staged(root)
    mapping=json.loads((root/"runtime/path_mapping.json").read_text(encoding="utf8"))
    if mapping.get("schema_version")!=1 or mapping.get("condition")!="E0" or mapping.get("seed")!=42:
        raise ValueError("This package is restricted to E0 seed42")
    roles=mapping["files"]
    expected_roles={"protocol","statistics","training_npz","source_manifest","train_ids","validation_ids","split_manifest","vocabulary"}
    if set(roles)!=expected_roles:raise ValueError("Unexpected runtime mapping roles")
    paths={}
    for role,record in roles.items():
        path=safe_relative(root,record["relative_path"])
        if hashes.get(record["relative_path"])!=record["sha256"] or file_hash(path)!=record["sha256"]:
            raise ValueError("Mapped role hash mismatch: "+role)
        paths[role]=path
    protocol=ControlledTrainingProtocol.from_json(paths["protocol"].read_text(encoding="utf8"))
    block=next(b for b in protocol.feature_blocks if (b.source,b.variant)==("gopt_original","V0_GOP84"))
    if (protocol.primary_source!="gopt_original" or protocol.primary_variant!="V0_GOP84"
            or protocol.base_model.gop_dim!=84 or protocol.base_model.phone_vocab_size!=43
            or protocol.base_model.stress.active or block.stats_sha256!=roles["statistics"]["sha256"]
            or block.stats_path!=roles["statistics"]["original_path"]):
        raise ValueError("Frozen E0 input/model contract differs")
    vocabulary=json.loads(paths["vocabulary"].read_text(encoding="utf8"))
    if tuple(vocabulary["tokens"])!=protocol.phone_vocabulary or vocabulary["sha256"]!=protocol.phone_vocabulary_sha256:
        raise ValueError("Vocabulary43 mismatch")
    split=load_frozen_split(paths["train_ids"].parent)
    dataset=SpeechOceanNPZDataset(paths["training_npz"].parent,"train",expected_dimension=84,stress_mode="none")
    if len(dataset)!=2500 or set(dataset.utt_ids)!=set(split["train"])|set(split["validation"]):
        raise ValueError("Official Train2500 coverage mismatch")
    source=json.loads(paths["source_manifest"].read_text(encoding="utf8"))
    if "official author-published" not in source.get("source_gop","").lower():raise ValueError("Not original GOPT source")
    statistics=FeatureStatistics.from_json(paths["statistics"].read_text(encoding="utf8"))
    if (statistics.source!="gopt_original" or statistics.variant!="V0_GOP84"
            or statistics.source_path!=roles["training_npz"]["original_path"]
            or statistics.source_sha256!=roles["training_npz"]["sha256"]
            or statistics.feature_columns!=dataset.feature_columns
            or statistics.fit_utterance_ids!=tuple(sorted(split["train"]))
            or statistics.validation_utterance_ids!=tuple(sorted(split["validation"]))
            or statistics.valid_phone_count!=37617):
        raise ValueError("Frozen normalizer provenance/schema/population differs")
    relocated=replace(statistics,source_path=str(paths["training_npz"].resolve()))
    if any(getattr(statistics,k)!=getattr(relocated,k) for k in asdict(statistics) if k!="source_path"):
        raise ValueError("Runtime mapping changed numeric statistics")
    overlay=dict(original_source_path=statistics.source_path,mapped_source_path=relocated.source_path,
        original_protocol_sha256=roles["protocol"]["sha256"],original_statistics_sha256=roles["statistics"]["sha256"],
        changed_fields=["statistics.source_path_in_memory_only"],numeric_fields_changed=[])
    return E0Bundle(root,protocol,dataset,TrainOnlyFeatureNormalizer(relocated),split,roles,hashes,statistics,overlay)


def audit_counts(bundle):
    cached=getattr(bundle,"_count_audit_cache",None)
    if cached is not None:return cached
    result={};all_keys={}
    for partition,ids in bundle.split.items():
        words=phones=0;stress5=stress10=0;keys=[]
        lookup={u:i for i,u in enumerate(bundle.dataset.utt_ids)}
        for uid in ids:
            sample=bundle.dataset[lookup[uid]]
            phones+=int(sample["inputs"]["phone_valid_mask"].sum());words+=len(sample["word_ids"])
            for i,wid in enumerate(sample["word_ids"]):
                keys.append((uid,int(wid)));score=float(sample["targets"]["word_scores_raw"][i,1])
                stress5+=int(score==5);stress10+=int(score==10)
        if len(set(keys))!=len(keys):raise ValueError("Duplicate word target")
        result[partition]=dict(utterances=len(ids),word_records=words,phone_records=phones,
                               stress_score_counts={"5":stress5,"10":stress10},word_keys_sha256=canonical_hash(keys))
        all_keys[partition]=tuple(keys)
    expected={"train":(2000,12662,37617,135,12527),"validation":(500,3187,9459,25,3162)}
    for partition,(n,w,p,s5,s10) in expected.items():
        row=result[partition]
        if (row["utterances"],row["word_records"],row["phone_records"],row["stress_score_counts"]["5"],row["stress_score_counts"]["10"])!=(n,w,p,s5,s10):
            raise ValueError("Frozen count/distribution mismatch: "+partition)
    bundle._count_audit_cache=(result,all_keys)
    return result,all_keys
