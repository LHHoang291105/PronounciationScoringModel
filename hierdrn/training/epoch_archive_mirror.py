"""Verified local mirror of durable epoch ZIPs; never replace conflicting bytes."""
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import uuid
import torch
from . import validation13_runtime as runtime
from .github_store import digest

MIRROR=Path('/content/hierdrn_bilstm_stress_weight_epoch_backup')


def mirror_path(root,mirror=MIRROR):
    identity=hashlib.sha256(str(Path(root).resolve()).encode()).hexdigest()[:20]
    return Path(mirror)/identity


def copy_verified(source,destination,expected):
    source,destination=Path(source),Path(destination)
    if digest(source)!=expected:raise ValueError('Epoch source hash differs')
    if destination.exists():
        if digest(destination)!=expected:raise ValueError('Existing archive differs; preserved')
        return
    destination.parent.mkdir(parents=True,exist_ok=True)
    temporary=destination.with_name(destination.name+'.'+uuid.uuid4().hex+'.partial')
    with source.open('rb') as src,temporary.open('xb') as dst:
        shutil.copyfileobj(src,dst);dst.flush();os.fsync(dst.fileno())
    if digest(temporary)!=expected:raise IOError('Copied ZIP hash differs')
    if destination.exists():raise FileExistsError('Archive appeared concurrently; preserved')
    os.replace(temporary,destination)


def restore_entries(root,entries,mirror=MIRROR):
    root=Path(root).resolve()
    for entry in entries:
        name=entry['path']
        if not re.fullmatch(r'epochs/epoch_0(?:0[1-9]|[1-4][0-9]|50)\.zip',name):raise ValueError('Unexpected ZIP path')
        target=root/name;backup=mirror_path(root,mirror)/name
        if not target.exists() and backup.exists():copy_verified(backup,target,entry['sha256'])
        if not target.exists():raise FileNotFoundError('Missing exact epoch ZIP; no restart: '+str(target))
        if digest(target)!=entry['sha256']:raise ValueError('Corrupt epoch ZIP; preserved: '+str(target))


def restore_index(root):
    path=Path(root)/'epoch_index.json'
    if path.exists():restore_entries(root,json.loads(path.read_text())['epochs'])


def export_mirrored(root,*args,**kwargs):
    entry=runtime.export_epoch(root,*args,**kwargs)
    copy_verified(Path(root)/entry['path'],mirror_path(root)/entry['path'],entry['sha256'])
    return entry


def restore_mirrored(root,*args,**kwargs):
    payload=torch.load(Path(root)/'resume.pt',map_location='cpu',weights_only=True)
    restore_entries(root,payload['state']['entries'])
    del payload
    return runtime.restore_snapshot(root,*args,**kwargs)
