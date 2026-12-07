"""New posterior-input runs; reuse the verified training/evaluation protocol.

All50 Val exports and exact optimizer/RNG resume; Test only at minimum Val mean
Word MSE. Original model/runtime files and all old source tags remain unchanged.
"""
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import shutil
import statistics
import tempfile
import zipfile

import numpy as np
import torch
from torch.utils.data import DataLoader,Subset
from old_gop_baseline.artifacts import atomic_json,claim
from hierdrn.data.phone_quality import collate_quality
from hierdrn.data.validation_package import load_partition
from hierdrn.experiments.stress_posterior import STUDY,NAME,BACKBONES
from hierdrn.models.stress_posterior import StressPosteriorModel,LPP_COLUMNS,LPR_COLUMNS
from .reviewed_runtime import source_identity
from .validation13_runtime import ValidationBundle,train_run
from .validation13_store import validate_run,metric_values,result_target,compact_published_run
from .github_store import ensure_private,publish_assets,encoded,digest

RESULT_REPO='LHHoang291105/PronuciationAIResult'


def audit_feature_masks(data):
    """Report real eligibility without modifying any feature, split, or target."""
    root=Path(data);result={}
    for partition in ('train','validation','test'):
        with np.load(root/'sidecars'/'variants'/'multi_only'/f'{partition}.npz',allow_pickle=False) as z:
            multi={k:z[k] for k in ('utt_ids','mask','word_id','nucleus_mask','nucleus_count',
                'stress_lpr_available','stress_lpr_valid')}
        with np.load(root/'sidecars'/'variants'/'all_nucleus_tagged'/f'{partition}.npz',allow_pickle=False) as z:
            ids=z['utt_ids'];valid=z['stress_lpr_valid']
        lookup={str(uid):i for i,uid in enumerate(ids)}
        order=np.array([lookup[str(uid)] for uid in multi['utt_ids']])
        valid=valid[order]
        available=multi['stress_lpr_available'];phone=multi['mask'];count=multi['nucleus_count']
        if (not np.array_equal(valid,available) or not np.array_equal(multi['stress_lpr_valid'],available & (count>=2))
            or (valid & ~phone).any()):raise ValueError('Unexpected sidecar mask policy')
        singles=phone & multi['nucleus_mask'] & (count==1)
        scores=json.loads((root/'labels'/f'scores_{partition}.json').read_text())
        low=low_available=0
        for i,uid in enumerate(multi['utt_ids']):
            for wid in np.unique(multi['word_id'][i,singles[i]]):
                if scores[str(uid)]['words'][int(wid)]['stress']<10:
                    low+=1;low_available+=int(bool((singles[i] & (multi['word_id'][i]==wid) & valid[i]).any()))
        result[partition]=dict(utterances=len(ids),available_nuclei=int(available.sum()),
            used_multi_only=int(multi['stress_lpr_valid'].sum()),used_all_nucleus_tagged=int(valid.sum()),
            single_nucleus_words=int(singles.sum()),single_nucleus_with_wang=int((singles & available).sum()),
            single_nucleus_used_multi_only=int((singles & multi['stress_lpr_valid']).sum()),
            single_nucleus_used_all=int((singles & valid).sum()),
            low_stress_single_nucleus_words=low,low_stress_single_nucleus_with_wang=low_available)
    return result


class PosteriorBundle(ValidationBundle):
    def __init__(self,repo,data,case):
        if case.get('posterior_features') not in ('lpr','lpp_lpr') or case.get('sidecar_mode') not in ('multi_only','all_nucleus_tagged'):
            raise ValueError('Posterior case representation/mode required')
        super().__init__(repo,data,case,dataset_profile='stress_stratified_v2')
        self.config=replace(self.config,stress_mode=case['sidecar_mode'])
        self.source_spec['source_files']+=['notebooks/'+NAME,'scripts/build_stress_posterior_notebook.py']
        self.source=source_identity(self.repo,self.source_spec)
    def contract(self):
        return dict(super().contract(),study=STUDY,
            stress_input_features=self.case['posterior_features'],
            stress_input_columns=list(LPP_COLUMNS+LPR_COLUMNS if self.case['posterior_features']=='lpp_lpr' else LPR_COLUMNS),
            stress_lpp_origin='normalized_log_posteriors_reconstructed_from_full_two_LPRs_and_reference_class',
            stress_lpp_new_acoustic_information=False,stress_scale=.1,reference_scale=.1,
            initialization='fresh_seeded_core; new_LPP_MLP_columns_zero; same_random_LPR_columns; no_trained_warm_start')
    def model(self):return StressPosteriorModel(self.config,self.case['posterior_features'])
    def loader(self,partition,epoch=1,batch_size=25):
        if partition not in ('train','validation','test'):raise ValueError('Unknown partition')
        if partition=='test' and self._selection is None:raise RuntimeError('Test locked before all50 Val epochs select a checkpoint')
        if partition not in self._datasets:
            self._datasets[partition]=load_partition(self.root,partition,stress_mode=self.config.stress_mode,
                use_reference_stress=self.config.use_reference_stress,verify=False)
        dataset=self._datasets[partition]
        if partition=='train':
            order=np.random.default_rng(np.random.SeedSequence([self.config.seed,epoch])).permutation(len(dataset))
            dataset=Subset(dataset,order.tolist())
        return DataLoader(dataset,batch_size=batch_size,shuffle=False,num_workers=0,collate_fn=collate_quality,
            generator=torch.Generator().manual_seed(self.config.seed))


def identity(bundle,key):return 'val13post-'+key+'-'+bundle.case['case_id']


def recover(client,bundle,key):
    name=identity(bundle,key);release=client.api('GET',f'repos/{RESULT_REPO}/releases/tags/run-{name}',missing_ok=True)
    if release is None or release.get('draft'):return None
    assets={a['name']:a for a in release['assets']}
    if set(assets)!={'run.json','run_bundle.zip'}:raise ValueError('Remote posterior assets differ')
    asset=assets['run.json'];sha=asset.get('digest','')
    if not sha.startswith('sha256:'):raise ValueError('Remote metadata hash unavailable')
    with tempfile.TemporaryDirectory() as tmp:
        path=client.download(asset,Path(tmp)/'run.json',sha[7:],asset['size']);result=json.loads(path.read_text())
    if (result.get('study')!=STUDY or result.get('fingerprint')!=bundle.fingerprint or result.get('case')!=bundle.case
        or result.get('batch_key')!=key or result.get('source_commit')!=bundle.source['git_commit']
        or result.get('status')!='COMPLETE' or result.get('completed_epochs')!=50
        or assets['run_bundle.zip'].get('digest')!='sha256:'+result['bundle_sha256']
        or assets['run_bundle.zip']['size']!=result['bundle_bytes']):raise ValueError('Published posterior run identity differs')
    return dict(result,release_url=release['html_url'])


def publish(client,root,bundle,key,uploads):
    result,paths=validate_run(root,bundle)
    name=identity(bundle,key);out=Path(uploads)/name;out.mkdir(parents=True,exist_ok=True)
    archive=out/'run_bundle.zip';partial=archive.with_suffix('.zip.partial')
    with zipfile.ZipFile(partial,'w',zipfile.ZIP_DEFLATED) as z:
        for member,path in sorted(paths.items()):
            info=zipfile.ZipInfo(member,(1980,1,1,0,0,0))
            info.compress_type=zipfile.ZIP_STORED if member.startswith('epochs/') else zipfile.ZIP_DEFLATED
            with z.open(info,'w',force_zip64=True) as dest,path.open('rb') as src:shutil.copyfileobj(src,dest)
    partial.replace(archive)
    metadata=dict(result,study=STUDY,run_id=name,batch_key=key,
        stress_input_features=bundle.case['posterior_features'],sidecar_mode=bundle.config.stress_mode,
        stress_input_columns=bundle.contract()['stress_input_columns'],
        bundle_sha256=digest(archive),bundle_bytes=archive.stat().st_size,
        artifact_hashes={n:digest(p) for n,p in paths.items()})
    meta=out/'run.json';meta.write_bytes(encoded(metadata));tag='run-'+name
    return publish_assets(client,repo=RESULT_REPO,tag=tag,target_commit=result_target(client,tag),
        title='Stress posterior '+bundle.case['case_id'],
        body='Fresh training, unchanged V2 split. Explicit3Stress-LPP plus2LPR (or LPR control) with reference stress embedding. LPP reconstructed from complete ratios; no new acoustic information. Best minimum Val Word MSE; all50 Val checkpoints, Test selected checkpoint only.',
        assets=[archive,meta],index_path='experiments/validation13/stress_lpp/runs/'+name+'.json',metadata=metadata)


def summarize(plan,state):
    groups={}
    for representation in plan['representations']:
        for mode in plan['modes']:
            for backbone in BACKBONES:
                rows=[]
                for case in plan['cases']:
                    if (case['posterior_features'],case['sidecar_mode'],case['backbone'])!=(representation,mode,backbone):continue
                    saved=state['cases'].get(case['case_id'],{});row=dict(seed=case['seed'],status=saved.get('status','PENDING'))
                    if 'result' in saved:
                        r=saved['result'];row.update(epoch=r['selected_epoch'],validation=metric_values(r['validation']),
                            test=metric_values(r['test']),release_url=r.get('release_url'))
                    rows.append(row)
                complete=len(rows)==3 and all('test' in r for r in rows)
                group=dict(status='COMPLETE' if complete else 'INCOMPLETE',per_seed=rows)
                if complete:
                    group['mean_sample_std']={p:{k:dict(mean=statistics.mean(r[p][k] for r in rows),
                        std=statistics.stdev(r[p][k] for r in rows),n=3,ddof=1)
                        for k in rows[0][p] if all(r[p][k] is not None for r in rows)} for p in ('validation','test')}
                groups[representation+'/'+mode+'/'+backbone]=group
    return dict(study=STUDY,selection=plan['selection'],dataset_profile=plan['dataset_profile'],
        batch_key=state['batch_key'],source_commit=state['source_commit'],groups=groups,
        test_used_for_selection=False,prior_test_exploration_disclosed=True)


def run_matrix(repo,data,plan,progress,client,*,save_github=True,keep_full_runs_on_drive=False,continue_on_error=True):
    if client is None:raise ValueError('GitHub read access required independently of upload mode')
    ensure_private(client,RESULT_REPO)
    first=PosteriorBundle(repo,data,plan['cases'][0]);first.verify(strict=True)
    key=hashlib.sha256(encoded(dict(plan=plan,source=first.source,dataset=first.contract()['dataset_manifest_sha256']))).hexdigest()[:16]
    root=Path(progress).resolve()/('posterior-'+key);root.mkdir(parents=True,exist_ok=True)
    claim(root/'plan.json',dict(plan=plan,source=first.source,dataset=first.contract()['dataset_manifest_sha256']))
    path=root/'batch_manifest.json';state=json.loads(path.read_text()) if path.exists() else dict(study=STUDY,
        batch_key=key,source_commit=first.source['git_commit'],cases={},status='RUNNING')
    if (state.get('study')!=STUDY or state.get('batch_key')!=key
        or state.get('source_commit')!=first.source['git_commit']):raise ValueError('Progress belongs to another study/source')
    state['status']='RUNNING';atomic_json(path,state)
    for i,case in enumerate(plan['cases'],1):
        bundle=first if i==1 else PosteriorBundle(repo,data,case);name=case['case_id'];case_root=root/'runs'/name
        try:
            previous=state['cases'].get(name,{})
            if previous.get('status')=='PUBLISHED' and previous['result']['fingerprint']==bundle.fingerprint:
                print(f'[{i}/{plan["total_runs"]}] SKIP published {name}',flush=True);continue
            remote=recover(client,bundle,key)
            if remote:
                state['cases'][name]=dict(status='PUBLISHED',result=remote);atomic_json(path,state)
                print(f'[{i}/{plan["total_runs"]}] RECOVER GitHub {name}',flush=True);continue
            if not (case_root/'complete.json').exists() and not (case_root/'resume.pt').exists():
                if any((case_root/n).exists() for n in ('progress.json','epoch_index.json','history.json','storage.json')) or any((case_root/'epochs').glob('*.zip')):
                    raise RuntimeError('Resume data missing; refusing silent epoch1 restart: '+str(case_root))
            print(f'[{i}/{plan["total_runs"]}] START/RESUME {name}',flush=True)
            state['cases'][name]=dict(previous,status='RUNNING',output=str(case_root));atomic_json(path,state)
            result=train_run(bundle,case_root,user_requested=True)
            state['cases'][name]=dict(status='COMPLETE',result=result,output=str(case_root));atomic_json(path,state)
            if save_github:
                result=publish(client,case_root,bundle,key,Path('/content/hierdrn_stress_posterior_uploads'))
                state['cases'][name]=dict(status='PUBLISHED',result=result,output=str(case_root));atomic_json(path,state)
                if not keep_full_runs_on_drive:
                    try:compact_published_run(case_root,result)
                    except Exception as error:print('Published; local compaction deferred:',type(error).__name__,str(error),flush=True)
        except KeyboardInterrupt:
            state['status']='INTERRUPTED';atomic_json(path,state);raise
        except Exception as error:
            state['cases'].setdefault(name,{}).update(error=type(error).__name__+': '+str(error),status='ERROR')
            atomic_json(path,state);print(name,type(error).__name__,str(error),flush=True)
            if not continue_on_error:raise
    state['trained_runs']=sum('result' in v for v in state['cases'].values())
    state['published_runs']=sum(v.get('status')=='PUBLISHED' for v in state['cases'].values())
    state['status']='COMPLETE' if state['trained_runs']==plan['total_runs'] and (not save_github or state['published_runs']==plan['total_runs']) else 'INCOMPLETE'
    atomic_json(path,state);report=summarize(plan,state);atomic_json(root/'summary.json',report)
    if save_github:
        version=hashlib.sha256(encoded(dict(report=report,state=state))).hexdigest()[:16];tag='val13post-summary-'+version
        result=publish_assets(client,repo=RESULT_REPO,tag=tag,target_commit=result_target(client,tag),
            title='Stress LPP/LPR batch summary',body='Best Val Word MSE; all metrics at that checkpoint; all3seeds, sampleSD ddof1. Prior Test exploration disclosed.',
            assets=[path,root/'summary.json'],index_path='experiments/validation13/stress_lpp/summaries/'+version+'.json',metadata=report)
        print('Summary GitHub:',result['release_url'],flush=True)
    print('STATUS:',state['status'],'Trained:',state['trained_runs'],'Published:',state['published_runs'],flush=True)
    print('Progress:',path,'Summary:',root/'summary.json',flush=True)
    return state,report
