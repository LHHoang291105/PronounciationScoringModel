"""BiLSTM with pure GOP versus GOP+LPR; neither input includes embeddings.

All50 Val exports and exact optimizer/RNG resume; Test only at minimum Val mean
Word MSE. Model architecture and old pinned source tags remain unchanged.
"""
import csv
import hashlib
import json
from pathlib import Path
import shutil
import statistics
import tempfile
import zipfile
import torch

from old_gop_baseline.artifacts import atomic_json,claim
from hierdrn.experiments.pure_inputs_plan import STUDY,NAME,BUILDER,make_plan,validate_case,config_for_case
from .stress_posterior import PosteriorBundle as SidecarLoader
from .validation13_runtime import ValidationBundle as ParentBundle
from .weighted_stress_loss import training_step, evaluate_weighted
from .epoch_archive_mirror import export_mirrored, restore_mirrored, restore_index
from .reviewed_runtime import source_identity
from .validation13_runtime import train_run
from .validation13_store import validate_run,metric_values,result_target
from .github_store import ensure_private,publish_assets,encoded,digest

RESULT_REPO='LHHoang291105/PronuciationAIResult'

def verify_declared_model(model,case):
    validate_case(case)
    encoder=model.input_encoder
    if encoder.phone_emb is not None or encoder.reference_embedding is not None:
        raise ValueError('Embedding found in a no-embedding study')
    active=case['input_mode']=='gop_lpr'
    if (encoder.stress_adapter is not None)!=active or encoder.stress_config.scale!=case['stress_scale']:
        raise ValueError('Actual LPR adapter/scale differs from declared input')
    if any(isinstance(m,torch.nn.Embedding) for m in model.modules()):
        raise ValueError('Unexpected lookup embedding in pure-input model')
    return dict(input_mode=case['input_mode'],use_phone_embedding=False,use_reference_stress=False,
        lpr_adapter=active,stress_scale=encoder.stress_config.scale,
        parameter_count=sum(p.numel() for p in model.parameters()))


class PosteriorBundle(ParentBundle):
    def __init__(self,repo,data,case):
        validate_case(case)
        super().__init__(repo,data,case,dataset_profile='stress_stratified_v2')
        self.config=config_for_case(case)
        self.source_spec['source_files'] += ['notebooks/'+NAME,
            BUILDER]
        self.source=source_identity(self.repo,self.source_spec)
    loader=SidecarLoader.loader

    def model(self):
        model=super().model()
        verify_declared_model(model,self.case)
        return model

    def contract(self):
        return dict(super().contract(),study=STUDY,stress_loss_weight=self.case['stress_loss_weight'],
            training_loss='ClassCE + (AccuracyMSE + StressMSE + TotalMSE)/3',
            stress_scale=self.config.stress_scale,reference_scale=0.,use_reference_stress=False,use_phone_embedding=False,
            input_mode=self.case['input_mode'],input_features=['GOP84']+(['Wang2LPR_All_MLP_scale1'] if self.case['input_mode']=='gop_lpr' else []),
            stress_input_columns=['stress_lpr_reference_vs_competitor_1','stress_lpr_reference_vs_competitor_2'] if self.case['input_mode']=='gop_lpr' else [],
            phone_ids_usage='alignment_and_export_metadata_only; no_embedding_or_forward_numeric_use',
            word_loss_denominator=3,checkpoint_selection='minimum_validation_mean_word_mse',
            selection_loss='unweighted (AccuracyMSE + StressMSE + TotalMSE)/3',
            initialization='fresh_seeded_registered_BiLSTM; no_trained_warm_start',
            cnn_padding_policy='mask_input_and_intermediate_convolutions_v1',
            optimizer_policy=dict(name='Adam',lr=.001,betas=[.9,.999],eps=1e-8,
                weight_decay=0.,gradient_clip_norm=1.,schedule='constant',warmup_steps=0))



def identity(bundle,key):return 'val13pureinputs-'+key+'-'+bundle.case['case_id']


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
    restore_index(root)
    result,paths=validate_run(root,bundle)
    name=identity(bundle,key);out=Path(uploads)/name;out.mkdir(parents=True,exist_ok=True)
    archive=out/'run_bundle.zip';partial=archive.with_suffix('.zip.partial')
    with zipfile.ZipFile(partial,'w',zipfile.ZIP_DEFLATED) as z:
        for member,path in sorted(paths.items()):
            info=zipfile.ZipInfo(member,(1980,1,1,0,0,0))
            info.compress_type=zipfile.ZIP_STORED if member.startswith('epochs/') else zipfile.ZIP_DEFLATED
            with z.open(info,'w',force_zip64=True) as dest,path.open('rb') as src:shutil.copyfileobj(src,dest)
    partial.replace(archive)
    metadata=dict(result,study=STUDY,run_id=name,batch_key=key,stress_scale=bundle.config.stress_scale,reference_scale=0.,use_reference_stress=False,use_phone_embedding=False,input_mode=bundle.case['input_mode'],
        stress_loss_weight=bundle.case['stress_loss_weight'],
        stress_input_features='lpr' if bundle.case['input_mode']=='gop_lpr' else 'none',sidecar_mode=bundle.config.stress_mode,
        stress_input_columns=bundle.contract()['stress_input_columns'],
        bundle_sha256=digest(archive),bundle_bytes=archive.stat().st_size,
        artifact_hashes={n:digest(p) for n,p in paths.items()})
    meta=out/'run.json';meta.write_bytes(encoded(metadata));tag='run-'+name
    return publish_assets(client,repo=RESULT_REPO,tag=tag,target_commit=result_target(client,tag),
        title='BiLSTM pure inputs '+bundle.case['case_id'],
        body='Fresh BiLSTM: declared pure GOP or GOP+LPR scale1. No phone embedding or reference-stress embedding. ClassCE+(A+S+T)/3. Fixed V2 split; minimum Val Word MSE. Full50 archives; Test at selected checkpoint only.',
        assets=[archive,meta],index_path='experiments/validation13/pure_inputs/runs/'+name+'.json',metadata=metadata)


def summarize(plan,state):
    groups={}
    for mode in plan['input_modes']:
        rows=[]
        for case in plan['cases']:
            if case['input_mode']!=mode:continue
            saved=state['cases'].get(case['case_id'],{})
            row=dict(seed=case['seed'],status=saved.get('status','PENDING'))
            if 'result' in saved:
                r=saved['result'];row.update(epoch=r['selected_epoch'],
                    validation=metric_values(r['validation']),test=metric_values(r['test']),
                    release_url=r.get('release_url'))
                for partition in ('validation','test'):
                    row[partition]['weighted_word_loss_0_to_2']=r[partition]['weighted_word_loss_0_to_2']
            rows.append(row)
        complete=len(rows)==len(plan['seeds']) and all('test' in r for r in rows)
        group=dict(status='COMPLETE' if complete else 'INCOMPLETE',per_seed=rows)
        if complete:
            group['mean_sample_std']={p:{k:dict(mean=statistics.mean(r[p][k] for r in rows),
                std=statistics.stdev(r[p][k] for r in rows),n=len(rows),ddof=1)
                for k in rows[0][p] if all(r[p][k] is not None for r in rows)}
                for p in ('validation','test')}
        groups['BiLSTM/'+mode+'/no_embeddings']=group
    return dict(study=STUDY,declared_inputs=plan['declared_inputs'],use_phone_embedding=False,use_reference_stress=False,reference_scale=0.,
        selection=plan['selection'],dataset_profile=plan['dataset_profile'],
        batch_key=state['batch_key'],source_commit=state['source_commit'],groups=groups,
        test_used_for_selection=False,prior_test_exploration_disclosed=True)


def save_summary_csv(root,report):
    root=Path(root);rows=[];aggregate=[]
    for name,group in report['groups'].items():
        for row in group['per_seed']:
            if 'test' not in row:continue
            for partition in ('validation','test'):
                rows.append(dict(group=name,seed=row['seed'],epoch=row['epoch'],partition=partition,
                    release_url=row.get('release_url',''),**row[partition]))
        for partition,metrics in group.get('mean_sample_std',{}).items():
            for metric,value in metrics.items():aggregate.append(dict(group=name,partition=partition,metric=metric,**value))
    paths=[]
    for filename,records in (('summary_per_seed.csv',rows),('summary_mean_sample_sd.csv',aggregate)):
        if not records:continue
        path=root/filename
        with path.open('w',encoding='utf-8-sig',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)
        paths.append(path)
    return paths


def run_matrix(repo,data,plan,progress,client,*,save_github=True,keep_full_runs_on_drive=True,continue_on_error=False):
    expected=make_plan(seeds=tuple(plan['seeds']),input_modes=tuple(plan['input_modes']))
    if plan!=expected:raise ValueError('Plan differs from the controlled pure-input study')
    if keep_full_runs_on_drive is not True:raise ValueError('Keep all50 epoch archives on Drive in this study')
    if client is None:raise ValueError('GitHub read access required independently of upload mode')
    ensure_private(client,RESULT_REPO)
    print('DECLARED INPUTS:',plan['declared_inputs'],'| Phone embedding=OFF | Reference Stress embedding=OFF',flush=True)
    first=PosteriorBundle(repo,data,plan['cases'][0]);first.verify(strict=True)
    key=hashlib.sha256(encoded(dict(plan=plan,source=first.source,dataset=first.contract()['dataset_manifest_sha256']))).hexdigest()[:16]
    root=Path(progress).resolve()/('pureinputs-'+key);root.mkdir(parents=True,exist_ok=True)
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
            restore_index(case_root)
            result=train_run(bundle,case_root,user_requested=True,training_step=training_step,
                evaluator=evaluate_weighted,epoch_exporter=export_mirrored,snapshot_restorer=restore_mirrored)
            state['cases'][name]=dict(status='COMPLETE',result=result,output=str(case_root));atomic_json(path,state)
            if save_github:
                result=publish(client,case_root,bundle,key,Path('/content/hierdrn_pure_inputs_uploads'))
                state['cases'][name]=dict(status='PUBLISHED',result=result,output=str(case_root));atomic_json(path,state)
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
    csv_paths=save_summary_csv(root,report)
    if save_github:
        version=hashlib.sha256(encoded(dict(report=report,state=state))).hexdigest()[:16];tag='val13pureinputs-summary-'+version
        result=publish_assets(client,repo=RESULT_REPO,tag=tag,target_commit=result_target(client,tag),
            title='BiLSTM pure GOP versus GOP+LPR: five seeds each',body='Best Val Word MSE; all metrics at that checkpoint; all5seeds, sampleSD ddof1. Prior Test exploration disclosed.',
            assets=[path,root/'summary.json',*csv_paths],index_path='experiments/validation13/pure_inputs/summaries/'+version+'.json',metadata=report)
        print('Summary GitHub:',result['release_url'],flush=True)
    print('STATUS:',state['status'],'Trained:',state['trained_runs'],'Published:',state['published_runs'],flush=True)
    print('Progress:',path,'Summary:',root/'summary.json',flush=True)
    return state,report
