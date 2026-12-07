"""Immutable private storage and recovery for validation-selected runs."""
import csv
import hashlib
import io
import json
from pathlib import Path
import re
import shutil
import statistics
import tempfile
import zipfile

from old_gop_baseline.artifacts import canonical, atomic_json, claim
from hierdrn.experiments.validation13_plan import STUDY, RESULT_REPOSITORY, best_entry
from .github_store import (REPOSITORY, ensure_private, publish_assets, digest, encoded, safe_name)
from .validation13_runtime import ValidationBundle, train_run, selection_lock


def result_target(client,tag):
    """Releases live in the results repo; source SHA remains explicit metadata."""
    existing=client.api('GET',f'repos/{RESULT_REPOSITORY}/releases/tags/{tag}',missing_ok=True)
    if existing is not None:return existing['target_commitish']
    return client.api('GET',f'repos/{RESULT_REPOSITORY}/git/ref/heads/main')['object']['sha']


def validate_run(root,bundle):
    root=Path(root)
    contract=json.loads((root/'contract.json').read_text())
    result=json.loads((root/'complete.json').read_text())
    entries=json.loads((root/'epoch_index.json').read_text())['epochs']
    lock=json.loads((root/'selection_lock.json').read_text())
    if (canonical(contract)!=bundle.fingerprint or result['fingerprint']!=bundle.fingerprint or
            result['status']!='COMPLETE' or result['completed_epochs']!=50 or len(entries)!=50 or
            result['test_evaluations']!=1 or result['test_used_for_selection'] is not False or
            lock!=selection_lock(bundle,entries)):
        raise ValueError('Completed validation protocol differs')
    selected=best_entry(entries)
    if (result['selected_epoch']!=selected['epoch'] or result['validation']!=selected['validation'] or
            result['test']['checkpoint_epoch']!=selected['epoch'] or
            result['test']['test_used_for_selection'] is not False):
        raise ValueError('Test checkpoint does not match validation selection')
    paths={name:root/name for name in ('contract.json','complete.json','selection_lock.json',
        'history.json','epoch_index.json','test_result.json','test_metrics.json',
        'test_word_predictions.csv','test_phone_predictions.csv')}
    history=json.loads(paths['history.json'].read_text())
    if history!=[dict(epoch=e['epoch'],training_batch_mean=e['training'],validation=e['validation']) for e in entries]:
        raise ValueError('History differs from epoch index')
    for entry in entries:
        name=f'epochs/epoch_{entry["epoch"]:03d}.zip';path=root/name
        if entry['path']!=name or digest(path)!=entry['sha256'] or path.stat().st_size!=entry['bytes']:
            raise ValueError('Saved epoch archive differs')
        with zipfile.ZipFile(path) as z:
            manifest=json.loads(z.read('manifest.json'))
            if manifest['partition']!='validation' or manifest['epoch']!=entry['epoch']:
                raise ValueError('Epoch partition/identity differs')
            expected={'model.pt','training_metrics.json','validation_metrics.json',
                'validation_word_predictions.csv','validation_phone_predictions.csv'}
            if set(z.namelist())!=expected|{'manifest.json'} or set(manifest['files'])!=expected:
                raise ValueError('Unexpected epoch archive members')
            for member,sha in manifest['files'].items():
                if hashlib.sha256(z.read(member)).hexdigest()!=sha:raise ValueError('Epoch member hash differs')
            if json.loads(z.read('validation_metrics.json'))!=entry['validation']:
                raise ValueError('Validation metrics differ')
            for member,key,identity in (('validation_word_predictions.csv','words','word_id'),
                                       ('validation_phone_predictions.csv','phones','phone_index')):
                rows=list(csv.DictReader(io.StringIO(z.read(member).decode('utf8'))))
                expected_counts=bundle.expected['counts']['validation']
                if (len(rows)!=expected_counts[key] or len({r['utt_id'] for r in rows})!=expected_counts['utterances'] or
                        len({(r['utt_id'],r[identity]) for r in rows})!=len(rows)):
                    raise ValueError('Incomplete exported validation population')
        paths[name]=path
    saved=json.loads(paths['test_result.json'].read_text())
    if saved['selection_lock']!=lock or saved['metrics']!=result['test'] or json.loads(paths['test_metrics.json'].read_text())!=result['test']:
        raise ValueError('Test receipt differs')
    for name,sha in saved['files'].items():
        if digest(root/name)!=sha:raise ValueError('Test output hash differs')
    for name,key,identity in (('test_word_predictions.csv','words','word_id'),('test_phone_predictions.csv','phones','phone_index')):
        with paths[name].open(encoding='utf8',newline='') as f:rows=list(csv.DictReader(f))
        expected=bundle.expected['counts']['test']
        if (len(rows)!=expected[key] or len({r['utt_id'] for r in rows})!=expected['utterances'] or
                len({(r['utt_id'],r[identity]) for r in rows})!=len(rows)):
            raise ValueError('Incomplete exported Test population')
    return result,paths


def publish_run(client,root,bundle,batch_key,output):
    result,paths=validate_run(root,bundle)
    run_id=safe_name('val13-'+batch_key+'-'+bundle.case['case_id'])
    output=Path(output)/run_id;output.mkdir(parents=True,exist_ok=True)
    archive=output/'run_bundle.zip';temporary=archive.with_suffix('.zip.partial')
    with zipfile.ZipFile(temporary,'w',zipfile.ZIP_DEFLATED) as z:
        for name,path in sorted(paths.items()):
            info=zipfile.ZipInfo(name,date_time=(1980,1,1,0,0,0))
            info.compress_type=zipfile.ZIP_STORED if name.startswith('epochs/') else zipfile.ZIP_DEFLATED
            with z.open(info,'w',force_zip64=True) as target,path.open('rb') as source:shutil.copyfileobj(source,target)
    temporary.replace(archive)
    metadata=dict(result,run_id=run_id,batch_key=batch_key,bundle_sha256=digest(archive),bundle_bytes=archive.stat().st_size,
        artifact_hashes={name:digest(path) for name,path in paths.items()})
    meta=output/'run.json';meta.write_bytes(encoded(metadata))
    return publish_assets(client,repo=RESULT_REPOSITORY,tag='run-'+run_id,
        target_commit=result_target(client,'run-'+run_id),title='Val13 '+bundle.case['case_id'],
        body='Train2240/Validation260/Test2500; 13 disjoint validation speakers. All50 validation checkpoints and predictions. Test only at checkpoint selected by minimum Validation Word MSE. No Test-based selection.',
        assets=[archive,meta],index_path='experiments/validation13/runs/'+run_id+'.json',metadata=metadata)


def recover_remote(client,bundle,batch_key):
    run_id=safe_name('val13-'+batch_key+'-'+bundle.case['case_id'])
    release=client.api('GET',f'repos/{RESULT_REPOSITORY}/releases/tags/run-{run_id}',missing_ok=True)
    if release is None or release.get('draft'):return None
    assets={a['name']:a for a in release['assets']}
    if set(assets)!={'run.json','run_bundle.zip'}:raise ValueError('Remote run asset set differs')
    asset=assets['run.json'];sha=asset.get('digest','')
    if not sha.startswith('sha256:'):raise ValueError('Remote metadata digest unavailable')
    with tempfile.TemporaryDirectory() as directory:
        meta=client.download(asset,Path(directory)/'run.json',sha[7:],asset['size'])
        result=json.loads(meta.read_text())
    if (result['fingerprint']!=bundle.fingerprint or result['source_commit']!=bundle.source['git_commit'] or result['batch_key']!=batch_key or result['status']!='COMPLETE' or
            assets['run_bundle.zip'].get('digest')!='sha256:'+result['bundle_sha256'] or
            assets['run_bundle.zip']['size']!=result['bundle_bytes']):
        raise ValueError('Remote completed run differs')
    return dict(result,release_url=release['html_url'])


def metric_values(metrics):
    values=dict(word_mean_mse_0_to_2=metrics['word_loss_0_to_2'],
        class_ce=metrics['classification']['cross_entropy'],phone_pcc=metrics['phone']['pcc'],
        phone_mse_0_to_2=metrics['phone']['mse_0_to_2'],total_loss=metrics['total_loss'])
    for name in ('accuracy','stress','total'):
        for key in ('pcc','mse_0_to_2','mse_0_to_10'):
            values[name+'_'+key]=metrics['word'][name][key]
    return values


def compact_published_run(root,result):
    """Release redundant generated weights only after GitHub verified the full bundle."""
    root=Path(root).resolve()
    asset=result.get('github_assets',{}).get('run_bundle.zip',{})
    if (result.get('status')!='COMPLETE' or not re.fullmatch('[0-9a-f]{64}',str(result.get('bundle_sha256',''))) or
            asset.get('sha256')!=result['bundle_sha256']):
        raise ValueError('Compaction requires a verified published full run bundle')
    archives={name:sha for name,sha in result['artifact_hashes'].items() if name.startswith('epochs/')}
    if len(archives)!=50:raise ValueError('Compaction requires all50 archived epochs')
    paths=[]
    for name,sha in archives.items():
        path=root/name
        if not re.fullmatch(r'epochs/epoch_0(?:[0-4][0-9]|50)\.zip',name) or not path.resolve().is_relative_to(root):
            raise ValueError('Unexpected generated archive path')
        if digest(path)!=sha:raise ValueError('Archive changed before compaction')
        paths.append(path)
    resume=root/'resume.pt'
    if resume.exists():
        if not resume.resolve().is_relative_to(root):raise ValueError('Resume path escapes run directory')
        paths.append(resume)
    for path in paths:path.unlink()
    atomic_json(root/'storage.json',dict(full_epoch_archives='verified_GitHub_run_bundle',
        release_url=result['release_url'],bundle_sha256=result['bundle_sha256'],
        local_full_weights_removed_after_publication=True,metadata_and_csv_retained=True))


def summarize(plan,state):
    groups={}
    for feature in plan['features']:
        for backbone in plan['backbones']:
            rows=[]
            for case in plan['cases']:
                if case['features']!=feature or case['backbone']!=backbone:continue
                saved=state['cases'].get(case['case_id'],{});result=saved.get('result')
                row=dict(seed=case['seed'],status=saved.get('status','PENDING'))
                if result:
                    row.update(selected_epoch=result['selected_epoch'],
                        validation=metric_values(result['validation']),test=metric_values(result['test']),
                        release_url=result.get('release_url'))
                rows.append(row)
            complete=all('test' in r for r in rows) and len(rows)==len(plan['seeds'])
            group=dict(status='COMPLETE' if complete else 'INCOMPLETE',per_seed=rows,requested_seeds=plan['seeds'])
            if complete:
                group['mean_sample_std']={part:{key:dict(mean=statistics.mean([r[part][key] for r in rows]),
                    std=statistics.stdev([r[part][key] for r in rows]) if len(rows)>1 else None,n=len(rows),ddof=1)
                    for key in rows[0][part] if all(r[part][key] is not None for r in rows)}
                    for part in ('validation','test')}
            groups[feature+'/'+backbone]=group
    return dict(study=STUDY,selection=plan['selection'],dataset_profile=plan.get('dataset_profile','original13'),model_comparison_criterion='mean selected Validation Word MSE across all requested seeds',
        test_used_for_selection=False,prior_test_exploration_disclosed=True,
        source_commit=state['source_commit'],batch_key=state['batch_key'],groups=groups)


def run_matrix(repo,data,plan,progress,*,client=None,user_requested=False,continue_on_error=True,keep_full_runs_on_drive=False):
    if user_requested is not True:raise RuntimeError('Run notebook training cell explicitly')
    if client is not None:ensure_private(client,RESULT_REPOSITORY)
    def make_bundle(case):
        if plan.get('dataset_profile')=='stress_stratified_v2':
            return ValidationBundle(repo,data,case,dataset_profile='stress_stratified_v2')
        return ValidationBundle(repo,data,case)
    first=make_bundle(plan['cases'][0]);first.verify(strict=True)
    batch_key=hashlib.sha256(encoded(dict(plan=plan,source=first.source,
        dataset=first.contract()['dataset_manifest_sha256']))).hexdigest()[:16]
    root=Path(progress).resolve()/('validation13-'+batch_key);root.mkdir(parents=True,exist_ok=True)
    claim(root/'plan.json',dict(plan=plan,source=first.source,dataset=first.contract()['dataset_manifest_sha256']))
    path=root/'batch_manifest.json'
    state=json.loads(path.read_text()) if path.exists() else dict(study=STUDY,batch_key=batch_key,
        source_commit=first.source['git_commit'],status='RUNNING',cases={},manifest_path=str(path))
    atomic_json(path,state)
    for index,case in enumerate(plan['cases'],1):
        key=case['case_id'];bundle=make_bundle(case)
        try:
            previous=state['cases'].get(key,{})
            if previous.get('status')=='PUBLISHED' and previous['result']['fingerprint']==bundle.fingerprint:
                print(f'[{index}/{plan["total_runs"]}] SKIP published {key}',flush=True);continue
            remote=recover_remote(client,bundle,batch_key) if client is not None else None
            if remote:
                state['cases'][key]=dict(status='PUBLISHED',result=remote,recovered_from_github=True)
                atomic_json(path,state)
                print(f'[{index}/{plan["total_runs"]}] RECOVER GitHub {key}',flush=True);continue
            print(f'[{index}/{plan["total_runs"]}] START/RESUME {key}',flush=True)
            case_root=root/'runs'/key
            state['cases'][key]=dict(status='RUNNING',output=str(case_root));atomic_json(path,state)
            result=train_run(bundle,case_root,user_requested=True)
            state['cases'][key]=dict(status='COMPLETE_PENDING_UPLOAD' if client else 'COMPLETE',result=result,output=str(case_root))
            atomic_json(path,state)
            if client:
                result=publish_run(client,case_root,bundle,batch_key,Path('/content/hierdrn_validation13_uploads'))
                state['cases'][key].update(status='PUBLISHED',result=result)
                atomic_json(path,state)
                if not keep_full_runs_on_drive:
                    try:compact_published_run(case_root,result)
                    except Exception as error:
                        print('Published; could not release redundant Drive weights:',type(error).__name__,str(error),flush=True)
        except KeyboardInterrupt:
            state['status']='INTERRUPTED';atomic_json(path,state);raise
        except Exception as error:
            record=state['cases'].setdefault(key,{})
            record.update(status='COMPLETE_PENDING_UPLOAD' if 'result' in record else 'INCOMPLETE',error_type=type(error).__name__,error=str(error))
            atomic_json(path,state)
            print(key,type(error).__name__,str(error),flush=True)
            if not continue_on_error:raise
    state['trained_runs']=sum('result' in v for v in state['cases'].values())
    state['published_runs']=sum(v.get('status')=='PUBLISHED' for v in state['cases'].values())
    state['status']='COMPLETE' if state['trained_runs']==plan['total_runs'] and (client is None or state['published_runs']==plan['total_runs']) else 'INCOMPLETE'
    atomic_json(path,state)
    report=summarize(plan,state);report_path=root/'summary.json';atomic_json(report_path,report)
    if client:
        version=hashlib.sha256(encoded(dict(report=report,manifest=state))).hexdigest()[:16]
        published=publish_assets(client,repo=RESULT_REPOSITORY,tag='validation13-summary-'+version,
            target_commit=result_target(client,'validation13-summary-'+version),title='Val13 four backbone study summary',
            body='All requested seeds; mean and sample standard deviation ddof1. Checkpoints selected using Validation Word MSE, never Test. Prior Test exploration disclosed.',
            assets=[report_path,path],index_path='experiments/validation13/summaries/'+version+'.json',metadata=report)
        print('Summary GitHub:',published['release_url'],flush=True)
    print('Progress:',path,'Summary:',report_path,flush=True)
    return state,report
