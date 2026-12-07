"""Append-only epoch archives and Adam/RNG snapshots in private GitHub Releases.

epoch_N.zip uploads first; resume_N.pt commits that epoch last. Existing assets
are verified, never overwritten. Recovery downloads only the latest resume file
and all required individual epoch archives. No Drive or network calls on import.
"""
import hashlib
import json
from pathlib import Path
import re
import shutil
import tempfile
import zipfile

import torch
from old_gop_baseline.artifacts import claim
from .github_store import digest,encoded,ensure_private,safe_name
from .validation13_store import result_target,validate_run
from .epoch_archive_mirror import copy_verified
from . import validation13_runtime as runtime

REPO='LHHoang291105/PronuciationAIResult'
COMPLETED=('contract.json','complete.json','selection_lock.json','history.json','epoch_index.json',
    'test_result.json','test_metrics.json','test_word_predictions.csv','test_phone_predictions.csv')


class GitHubEpochResume:
    def __init__(self,client,bundle,key):
        self.client,self.bundle=client,bundle
        self.tag=safe_name('checkpoint-lprsum11gh-'+key+'-'+bundle.case['case_id'])

    def release(self,create=False):
        release=self.client.api('GET',f'repos/{REPO}/releases/tags/{self.tag}',missing_ok=True)
        if release is None and create:
            ensure_private(self.client,REPO)
            release=self.client.api('POST',f'repos/{REPO}/releases',dict(tag_name=self.tag,
                target_commitish=result_target(self.client,self.tag),name='Epoch recovery '+self.bundle.case['case_id'],
                body='Append-only epoch ZIPs + model/Adam/RNG snapshots. Source '+self.bundle.source['git_commit'],
                draft=False,prerelease=True,make_latest='false'))
        if release is not None and (release.get('tag_name')!=self.tag or release.get('draft')):
            raise ValueError('Unexpected checkpoint release identity/state')
        return release

    def assets(self,release):
        result={};page=1
        while True:
            rows=self.client.api('GET',f'repos/{REPO}/releases/{release["id"]}/assets?per_page=100&page={page}')
            for asset in rows:
                if asset['name'] in result:raise ValueError('Duplicate recovery asset names')
                if not re.fullmatch(r'(?:epoch_0(?:0[1-9]|[1-4][0-9]|50)\.zip|resume_0(?:0[1-9]|[1-4][0-9]|50)\.pt|completed_state\.zip)',asset['name']):
                    raise ValueError('Unknown recovery asset; preserved')
                result[asset['name']]=asset
            if len(rows)<100:return result
            page+=1

    @staticmethod
    def valid_asset(asset):
        return (asset.get('state','uploaded')=='uploaded' and
            re.fullmatch(r'sha256:[0-9a-f]{64}',asset.get('digest','')) is not None)

    def put(self,release,assets,path):
        path=Path(path);asset=assets.get(path.name)
        expected=digest(path)
        if asset is None:
            asset=self.client.upload(REPO,release,path);assets[path.name]=asset
        if (not self.valid_asset(asset) or asset['digest']!='sha256:'+expected or asset['size']!=path.stat().st_size):
            raise ValueError('Recovery asset differs/incomplete; local and remote files preserved: '+path.name)
        return asset

    def snapshot(self,path):
        payload=torch.load(path,map_location='cpu',weights_only=True)
        if not all(k in payload for k in ('fingerprint','state','model','optimizer','rng')):
            raise ValueError('Incomplete model/Adam/RNG snapshot')
        state=payload['state'];n=state.get('completed_epochs')
        if (payload['fingerprint']!=self.bundle.fingerprint or state.get('fingerprint')!=self.bundle.fingerprint
            or type(n) is not int or not 1<=n<=50 or len(state.get('entries',[]))!=n):
            raise ValueError('Recovery source/config/epoch differs')
        for i,entry in enumerate(state['entries'],1):
            if entry['epoch']!=i or entry['path']!=f'epochs/epoch_{i:03d}.zip':
                raise ValueError('Unexpected recovery epoch identity/path')
        return payload

    def sync(self,root,bundle,state):
        if bundle.fingerprint!=self.bundle.fingerprint:raise ValueError('Recovery bundle changed')
        root=Path(root)
        payload=self.snapshot(root/'resume.pt')
        if payload['state']!=state:raise ValueError('Durable snapshot and epoch state differ')
        release=self.release(create=True);assets=self.assets(release)
        for entry in state['entries']:
            path=root/entry['path']
            if path.stat().st_size!=entry['bytes'] or digest(path)!=entry['sha256']:
                raise ValueError('Local epoch archive differs before backup')
            self.put(release,assets,path)
        n=state['completed_epochs']
        with tempfile.TemporaryDirectory(prefix='hierdrn_epoch_sync_') as tmp:
            snapshot=Path(tmp)/f'resume_{n:03d}.pt'
            copy_verified(root/'resume.pt',snapshot,digest(root/'resume.pt'))
            self.put(release,assets,snapshot)  # Commit marker, only after all ZIPs exist.
        print(f'GitHub checkpoint verified: epoch {n}/50 | {release["html_url"]}',flush=True)

    def restore(self,root):
        root=Path(root);release=self.release()
        if release is None:return None
        assets=self.assets(release)
        committed=[int(name[7:10]) for name,a in assets.items()
            if re.fullmatch(r'resume_\d{3}\.pt',name) and self.valid_asset(a)]
        latest=max(committed,default=0)
        local=root/'resume.pt'
        if local.exists():
            payload=self.snapshot(local);n=payload['state']['completed_epochs']
            if latest>n:raise RuntimeError('GitHub checkpoint is newer; preserve local files and restore in a fresh Colab runtime')
            if latest==n and (assets[f'resume_{n:03d}.pt']['digest']!='sha256:'+digest(local)):
                raise ValueError('Local/GitHub snapshot bytes differ; preserved')
            state=payload['state']
        else:
            if not latest:
                if assets:raise RuntimeError('No committed GitHub epoch; incomplete assets preserved, refusing automatic epoch1 restart')
                return None
            root.mkdir(parents=True,exist_ok=True)
            asset=assets[f'resume_{latest:03d}.pt']
            with tempfile.TemporaryDirectory(prefix='hierdrn_epoch_restore_') as tmp:
                source=self.client.download(asset,Path(tmp)/asset['name'],asset['digest'][7:],asset['size'])
                payload=self.snapshot(source);state=payload['state']
                if state['completed_epochs']!=latest:raise ValueError('Remote epoch filename/state differ')
                claim(root/'contract.json',self.bundle.contract())
                copy_verified(source,local,asset['digest'][7:])
        for entry in state['entries']:
            path=root/entry['path'];asset=assets.get(path.name)
            if path.exists():
                if digest(path)!=entry['sha256'] or path.stat().st_size!=entry['bytes']:
                    raise ValueError('Existing local epoch differs; preserved')
            elif asset is not None and self.valid_asset(asset) and asset['digest']=='sha256:'+entry['sha256'] and asset['size']==entry['bytes']:
                self.client.download(asset,path,entry['sha256'],entry['bytes'])
            else:raise FileNotFoundError('Exact recovery epoch archive missing: '+entry['path'])
        runtime.persist_history(root,state)
        if 'completed_state.zip' in assets:
            if state['completed_epochs']!=50:raise ValueError('Completed receipt without epoch50')
            self.restore_completed(root,assets['completed_state.zip'])
        print('Recovered local progress from GitHub after epoch',state['completed_epochs'],flush=True)
        return state

    def save_completed(self,root):
        root=Path(root);result,paths=validate_run(root,self.bundle)
        release=self.release(create=True);assets=self.assets(release)
        last=assets.get('resume_050.pt')
        if not last or not self.valid_asset(last) or last['digest']!='sha256:'+digest(root/'resume.pt'):
            raise ValueError('Epoch50 snapshot must be committed before the Test receipt')
        with tempfile.TemporaryDirectory(prefix='hierdrn_complete_sync_') as tmp:
            path=Path(tmp)/'completed_state.zip'
            hashes={name:digest(paths[name]) for name in COMPLETED}
            with zipfile.ZipFile(path,'w',zipfile.ZIP_DEFLATED) as z:
                for name in COMPLETED:
                    info=zipfile.ZipInfo(name,(1980,1,1,0,0,0));info.compress_type=zipfile.ZIP_DEFLATED
                    z.writestr(info,paths[name].read_bytes())
                info=zipfile.ZipInfo('manifest.json',(1980,1,1,0,0,0));info.compress_type=zipfile.ZIP_DEFLATED
                z.writestr(info,encoded(dict(fingerprint=self.bundle.fingerprint,files=hashes)))
            self.put(release,assets,path)
        return result

    def restore_completed(self,root,asset):
        if not self.valid_asset(asset):raise ValueError('Incomplete completed-state asset')
        with tempfile.TemporaryDirectory(prefix='hierdrn_complete_restore_') as tmp:
            path=self.client.download(asset,Path(tmp)/asset['name'],asset['digest'][7:],asset['size'])
            with zipfile.ZipFile(path) as z:
                if len(z.namelist())!=len(COMPLETED)+1 or set(z.namelist())!=set(COMPLETED)|{'manifest.json'}:
                    raise ValueError('Unexpected completed-state archive members')
                manifest=json.loads(z.read('manifest.json'))
                if manifest['fingerprint']!=self.bundle.fingerprint or set(manifest['files'])!=set(COMPLETED):
                    raise ValueError('Completed state belongs to another source/config')
                payload={name:z.read(name) for name in COMPLETED}
                if any(hashlib.sha256(value).hexdigest()!=manifest['files'][name] for name,value in payload.items()):
                    raise ValueError('Completed-state member hash differs')
                complete=json.loads(payload['complete.json'])
                if complete['fingerprint']!=self.bundle.fingerprint or complete['completed_epochs']!=50:
                    raise ValueError('Completed receipt identity differs')
                for name,value in payload.items():
                    target=Path(root)/name
                    if target.exists() and target.read_bytes()!=value:raise ValueError('Local completed output differs; preserved: '+name)
                    target.write_bytes(value)
        validate_run(root,self.bundle)
