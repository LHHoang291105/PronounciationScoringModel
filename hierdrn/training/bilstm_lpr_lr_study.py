"""Private, immutable storage for the LR-only three-seed experiment."""
import csv
import hashlib
import io
import json
from pathlib import Path
import shutil
import statistics
import tempfile
import zipfile

from old_gop_baseline.artifacts import atomic_json,canonical,claim
from hierdrn.experiments.bilstm_lpr_lr_plan import STUDY,NAME,BUILDER,SELECTION,make_plan,lr_at,schedule_state,best_entry
from .stress_posterior import PosteriorBundle as ParentBundle
from .reviewed_runtime import source_identity
from .github_store import ensure_private,publish_assets,encoded,digest
from .validation13_store import result_target,metric_values
from .bilstm_lpr_lr_runtime import train_run,locks_for

RESULT_REPO='LHHoang291105/PronuciationAIResult'
PREFIX='experiments/validation13/bilstm_lpr_lr/'


class PosteriorBundle(ParentBundle):
    def __init__(self,repo,data,case):
        if case not in make_plan()['cases']:
            raise ValueError('Keep the fixed BiLSTM LPR All Class/Word1/1 three-seed cases')
        super().__init__(repo,data,case)
        self.source_spec['source_files']+=['notebooks/'+NAME,BUILDER]
        self.source=source_identity(self.repo,self.source_spec)
    def contract(self):
        return dict(super().contract(),study=STUDY,checkpoint_selection=SELECTION,
            training_loss='ClassCE+(AccuracyMSE+StressMSE+TotalMSE)/3',
            lr_experiment=make_plan(),word_readout='mean_of_phone_predictions_v1',
            secondary_checkpoint='fixed_epoch50',initialization='fresh_seed; no trained warm start',
            resume='latest durable model/Adam/RNG plus analytic LR update/epoch position')


def _counts(path,identity,expected):
    seen=set();keys=set();count=0
    with path.open(encoding='utf-8',newline='') as f:
        for row in csv.DictReader(f):
            key=(row['utt_id'],row[identity])
            if key in keys:raise ValueError('Duplicate exported prediction')
            seen.add(row['utt_id']);keys.add(key);count+=1
    if len(seen)!=expected['utterances'] or count!=expected['words' if identity=='word_id' else 'phones']:
        raise ValueError('Incomplete exported prediction population')


def validate_run(root,bundle):
    root=Path(root)
    result=json.loads((root/'complete.json').read_text())
    entries=json.loads((root/'epoch_index.json').read_text())['epochs']
    locks=json.loads((root/'selection_locks.json').read_text())
    if (canonical(json.loads((root/'contract.json').read_text()))!=bundle.fingerprint
        or result['fingerprint']!=bundle.fingerprint or result['status']!='COMPLETE'
        or result['completed_epochs']!=50 or locks!=locks_for(bundle,entries)
        or result['selection']!=SELECTION or result['test_used_for_selection'] is not False
        or result['source_commit']!=bundle.source['git_commit']):
        raise ValueError('Completed LR protocol identity differs')
    best=best_entry(entries)
    if result['selected_epoch']!=best['epoch'] or result['validation']!=best['validation']:
        raise ValueError('Primary checkpoint is not best Val Stress PCC')
    paths={n:root/n for n in ('contract.json','complete.json','selection_locks.json','history.json','epoch_index.json')}
    history=[dict(epoch=e['epoch'],training=e['training'],validation=e['validation']) for e in entries]
    if json.loads(paths['history.json'].read_text())!=history:raise ValueError('History differs')
    steps=0;expected_batches=(bundle.expected['counts']['train']['utterances']+24)//25
    for e in entries:
        epoch=e['epoch'];name=f'epochs/epoch_{epoch:03d}.zip';path=root/name
        training=e['training'];steps_before=steps;steps+=training['batch_count']
        train_eval=training['train_evaluation'];counts=bundle.expected['counts']['train']
        if any(train_eval.get(k)!=counts[v] for k,v in
               (('n_utterances','utterances'),('n_words','words'),('n_phones','phones'))):
            raise ValueError('Incomplete Train evaluation population')
        if (e['path']!=name or digest(path)!=e['sha256'] or path.stat().st_size!=e['bytes']
            or training['batch_count']!=expected_batches
            or abs(training['lr_first']-lr_at(steps_before+1,epoch))>1e-14
            or abs(training['lr_last']-lr_at(steps,epoch))>1e-14):
            raise ValueError('Epoch archive/LR/population differs')
        with zipfile.ZipFile(path) as z:
            manifest=json.loads(z.read('manifest.json'))
            expected={'model.pt','training_metrics.json','validation_metrics.json',
                      'validation_word_predictions.csv','validation_phone_predictions.csv'}
            if (set(z.namelist())!=expected|{'manifest.json'} or set(manifest['files'])!=expected
                or manifest['epoch']!=epoch or manifest['partition']!='validation'):
                raise ValueError('Unexpected epoch archive members')
            for member,sha in manifest['files'].items():
                if hashlib.sha256(z.read(member)).hexdigest()!=sha:raise ValueError('Epoch member hash differs')
            if (json.loads(z.read('validation_metrics.json'))!=e['validation']
                or json.loads(z.read('training_metrics.json'))!=training):raise ValueError('Epoch metrics differ')
            for member,identity in (('validation_word_predictions.csv','word_id'),('validation_phone_predictions.csv','phone_index')):
                rows=list(csv.DictReader(io.StringIO(z.read(member).decode('utf-8'))))
                counts=bundle.expected['counts']['validation']
                if (len(rows)!=counts['words' if identity=='word_id' else 'phones']
                    or len({r['utt_id'] for r in rows})!=counts['utterances']
                    or len({(r['utt_id'],r[identity]) for r in rows})!=len(rows)):
                    raise ValueError('Incomplete Validation CSV population')
        paths[name]=path
    if steps!=result['optimizer_steps'] or result['lr_schedule']!=schedule_state(steps,50):
        raise ValueError('Optimizer update count/final LR position differs')
    if set(result['checkpoints'])!=set(locks):raise ValueError('Expected both declared checkpoint readouts')
    unique=set()
    for label,lock in locks.items():
        row=result['checkpoints'][label];epoch=lock['selected_epoch'];entry=entries[epoch-1]
        out=f'test/epoch_{epoch:03d}';dest=root/out
        if row['epoch']!=epoch or row['output']!=out or row['validation']!=entry['validation']:
            raise ValueError('Checkpoint readout differs')
        receipt=json.loads((dest/'receipt.json').read_text())
        if (receipt['identity']!={k:v for k,v in lock.items() if k!='criterion'}
            or receipt['metrics']!=row['test'] or row['test']['checkpoint_epoch']!=epoch
            or row['test']['test_used_for_selection'] is not False
            or json.loads((dest/'metrics.json').read_text())!=row['test']):
            raise ValueError('Test receipt differs from locked checkpoint')
        if set(receipt['files'])!={'metrics.json','word_predictions.csv','phone_predictions.csv'}:
            raise ValueError('Unexpected Test export members')
        for n,sha in receipt['files'].items():
            if digest(dest/n)!=sha:raise ValueError('Test member hash differs')
            paths[out+'/'+n]=dest/n
        paths[out+'/receipt.json']=dest/'receipt.json'
        _counts(dest/'word_predictions.csv','word_id',bundle.expected['counts']['test'])
        _counts(dest/'phone_predictions.csv','phone_index',bundle.expected['counts']['test'])
        unique.add(epoch)
    if (result['test_evaluations']!=len(unique)
        or result['test']!=result['checkpoints']['best_val_stress_pcc']['test']):
        raise ValueError('Primary Test result/evaluation count differs')
    return result,paths


def identity(bundle,key):return 'val13lrlpr-'+key+'-'+bundle.case['case_id']


def recover(client,bundle,key):
    release=client.api('GET',f'repos/{RESULT_REPO}/releases/tags/run-{identity(bundle,key)}',missing_ok=True)
    if release is None or release.get('draft'):return None
    assets={a['name']:a for a in release['assets']}
    if set(assets)!={'run.json','run_bundle.zip'}:raise ValueError('Unexpected remote assets')
    asset=assets['run.json'];sha=asset.get('digest','')
    if not sha.startswith('sha256:'):raise ValueError('Remote run.json digest unavailable')
    with tempfile.TemporaryDirectory() as tmp:
        path=client.download(asset,Path(tmp)/'run.json',sha[7:],asset['size']);result=json.loads(path.read_text())
    if (result.get('study')!=STUDY or result.get('fingerprint')!=bundle.fingerprint
        or result.get('source_commit')!=bundle.source['git_commit'] or result.get('case')!=bundle.case
        or result.get('batch_key')!=key or result.get('status')!='COMPLETE' or result.get('completed_epochs')!=50
        or result.get('selection')!=SELECTION or result.get('test_used_for_selection') is not False
        or assets['run_bundle.zip'].get('digest')!='sha256:'+result['bundle_sha256']
        or assets['run_bundle.zip']['size']!=result['bundle_bytes']):
        raise ValueError('Published run belongs to another experiment/source')
    return dict(result,release_url=release['html_url'])


def publish(client,root,bundle,key,uploads):
    result,paths=validate_run(root,bundle)
    name=identity(bundle,key);dest=Path(uploads)/name;dest.mkdir(parents=True,exist_ok=True)
    archive=dest/'run_bundle.zip';partial=archive.with_suffix('.zip.partial')
    with zipfile.ZipFile(partial,'w',zipfile.ZIP_DEFLATED) as z:
        for member,path in sorted(paths.items()):
            info=zipfile.ZipInfo(member,(1980,1,1,0,0,0))
            info.compress_type=zipfile.ZIP_STORED if member.startswith('epochs/') else zipfile.ZIP_DEFLATED
            with z.open(info,'w',force_zip64=True) as dst,path.open('rb') as src:shutil.copyfileobj(src,dst)
    partial.replace(archive)
    metadata=dict(result,study=STUDY,run_id=name,batch_key=key,
        bundle_sha256=digest(archive),bundle_bytes=archive.stat().st_size,
        artifact_hashes={n:digest(p) for n,p in paths.items()})
    meta=dest/'run.json';meta.write_bytes(encoded(metadata));tag='run-'+name
    return publish_assets(client,repo=RESULT_REPO,tag=tag,target_commit=result_target(client,tag),
        title='BiLSTM LPR LR warmup/decay '+bundle.case['case_id'],
        body='Fresh Class/Word1/1, CNN padding corrected; LR-only ablation. All50 Val exports; primary best Val Stress PCC and fixed epoch50, whole checkpoints. No Test selection.',
        assets=[archive,meta],index_path=PREFIX+'runs/'+name+'.json',metadata=metadata)


def summarize(plan,state):
    groups={}
    for label in ('best_val_stress_pcc','epoch50'):
        rows=[]
        for case in plan['cases']:
            saved=state['cases'].get(case['case_id'],{});row=dict(seed=case['seed'],status=saved.get('status','PENDING'))
            if 'result' in saved:
                r=saved['result'];point=r['checkpoints'][label]
                row.update(epoch=point['epoch'],validation=metric_values(point['validation']),test=metric_values(point['test']),release_url=r.get('release_url'))
            rows.append(row)
        group=dict(status='COMPLETE' if len(rows)==3 and all('test' in r for r in rows) else 'INCOMPLETE',per_seed=rows)
        if group['status']=='COMPLETE':
            group['mean_sample_std']={p:{k:dict(mean=statistics.mean(r[p][k] for r in rows),
                std=statistics.stdev(r[p][k] for r in rows),n=3,ddof=1)
                for k in rows[0][p] if all(r[p][k] is not None for r in rows)} for p in ('validation','test')}
        groups[label]=group
    return dict(study=STUDY,groups=groups,selection=SELECTION,batch_key=state['batch_key'],
        source_commit=state['source_commit'],test_used_for_selection=False,prior_test_exploration_disclosed=True)


def save_summary_csv(path,report):
    rows=[]
    for label,group in report['groups'].items():
        for row in group['per_seed']:
            if 'test' not in row:continue
            for partition in ('validation','test'):
                rows.append(dict(checkpoint=label,seed=row['seed'],epoch=row['epoch'],partition=partition,**row[partition]))
    if rows:
        with Path(path).open('w',encoding='utf-8-sig',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def run_matrix(repo,data,plan,progress,client,*,save_github=True,continue_on_error=False):
    if plan!=make_plan():raise ValueError('Plan changed; preserve the fixed LR-only experiment')
    if client is None:raise ValueError('GitHub read access required for exact recovery')
    ensure_private(client,RESULT_REPO)
    first=PosteriorBundle(repo,data,plan['cases'][0]);first.verify(strict=True)
    key=hashlib.sha256(encoded(dict(plan=plan,source=first.source,dataset=first.contract()['dataset_manifest_sha256']))).hexdigest()[:16]
    root=Path(progress).resolve()/('lpr-lr-'+key);root.mkdir(parents=True,exist_ok=True)
    claim(root/'plan.json',dict(plan=plan,source=first.source,dataset=first.contract()['dataset_manifest_sha256']))
    path=root/'batch_manifest.json';state=json.loads(path.read_text()) if path.exists() else dict(study=STUDY,batch_key=key,source_commit=first.source['git_commit'],cases={})
    if (state.get('study'),state.get('batch_key'),state.get('source_commit'))!=(STUDY,key,first.source['git_commit']):
        raise ValueError('Progress belongs to another source/study')
    state['status']='RUNNING';atomic_json(path,state)
    for i,case in enumerate(plan['cases'],1):
        bundle=first if i==1 else PosteriorBundle(repo,data,case);name=case['case_id'];run=root/'runs'/name
        try:
            remote=recover(client,bundle,key)
            if remote:
                state['cases'][name]=dict(status='PUBLISHED',result=remote);atomic_json(path,state)
                print(f'[{i}/3] RECOVER GitHub {name}',flush=True);continue
            print(f'[{i}/3] START/RESUME {name}',flush=True)
            state['cases'][name]=dict(status='RUNNING',output=str(run));atomic_json(path,state)
            train_run(bundle,run,user_requested=True)
            result,_=validate_run(run,bundle)
            state['cases'][name]=dict(status='COMPLETE',result=result,output=str(run));atomic_json(path,state)
            if save_github:
                result=publish(client,run,bundle,key,Path('/content/hierdrn_bilstm_lpr_lr_uploads'))
                state['cases'][name]=dict(status='PUBLISHED',result=result,output=str(run));atomic_json(path,state)
        except KeyboardInterrupt:
            state['status']='INTERRUPTED';atomic_json(path,state);raise
        except Exception as error:
            state['cases'].setdefault(name,{}).update(status='ERROR',error=type(error).__name__+': '+str(error))
            atomic_json(path,state);print(name,type(error).__name__,str(error),flush=True)
            if not continue_on_error:raise
    state['trained_runs']=sum('result' in v for v in state['cases'].values())
    state['published_runs']=sum(v.get('status')=='PUBLISHED' for v in state['cases'].values())
    state['status']='COMPLETE' if state['trained_runs']==3 and (not save_github or state['published_runs']==3) else 'INCOMPLETE'
    atomic_json(path,state);report=summarize(plan,state);atomic_json(root/'summary.json',report)
    save_summary_csv(root/'summary_per_seed.csv',report)
    if save_github:
        version=hashlib.sha256(encoded(dict(state=state,report=report))).hexdigest()[:16];tag='val13lrlpr-summary-'+version
        assets=[path,root/'summary.json']
        if (root/'summary_per_seed.csv').exists():assets.append(root/'summary_per_seed.csv')
        result=publish_assets(client,repo=RESULT_REPO,tag=tag,target_commit=result_target(client,tag),
            title='BiLSTM LPR LR three-seed summary',body='Best Val Stress PCC and fixed epoch50, all metrics from whole checkpoints; mean/sampleSD all3seeds. No Test-driven selection.',
            assets=assets,index_path=PREFIX+'summaries/'+version+'.json',metadata=report)
        print('Summary GitHub:',result['release_url'],flush=True)
    print('STATUS:',state['status'],'| Progress:',path,'| Summary:',root/'summary.json',flush=True)
    return state,report
