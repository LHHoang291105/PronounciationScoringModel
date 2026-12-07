"""Sequential GOP matrix with durable queue, publication retries and isolation."""
import gc
import json
from pathlib import Path
import shutil
import time
import torch

from old_gop_baseline.artifacts import atomic_json,canonical,sha256
from hierdrn.experiments.gop_batch_plan import make_plan
from .gop_backbone_runtime import GOPBackboneBundle
from .official_epoch_runtime import EpochTestBundle
from .reviewed_runtime import source_identity,require_colab_cuda
from . import reviewed_runtime,official_runtime,official_epoch_runtime
from .epoch_catalog import build_epoch_catalog,publish_epoch_catalog
from .github_store import ensure_private,publish_run
from .official_store import publish_run as publish_official_run

EXTRA_SOURCES=(
    'src/hierdrn/experiments/gop_batch_plan.py','src/hierdrn/training/gop_batch_runtime.py',
    'src/hierdrn/training/epoch_catalog.py','scripts/build_gop_batch_notebook.py',
    'notebooks/HierDRN_GOP_Class_NoClass_AllBackbones_Batch.ipynb')


class BatchValBundle(GOPBackboneBundle):
    def __init__(self,*args,batch_id,**kwargs):
        self.batch_id=batch_id;super().__init__(*args,**kwargs)
        self.expected['source_files']=list(dict.fromkeys(self.expected['source_files']+list(EXTRA_SOURCES)))
        self.source=source_identity(self.repo,self.expected)

    def contract(self):
        result=super().contract()
        result.update(automatic_matrix=True,batch_id=self.batch_id,fresh_weights_per_case=True)
        return result


class BatchTestBundle(EpochTestBundle):
    def __init__(self,*args,batch_id,**kwargs):
        self.batch_id=batch_id;super().__init__(*args,**kwargs)
        self.expected['source_files']=list(dict.fromkeys(self.expected['source_files']+list(EXTRA_SOURCES)+[
            'src/hierdrn/training/official_batch_report.py','scripts/build_official_four_backbones_notebook.py',
            'notebooks/HierDRN_GOP_Train2500_Test2500_FourBackbones_ThreeSeeds.ipynb']))
        self.source=source_identity(self.repo,self.expected)

    def contract(self):
        result=super().contract()
        result.update(automatic_matrix=True,batch_id=self.batch_id,fresh_weights_per_case=True)
        return result


def make_bundle(repo,data,plan,case):
    if plan.get('schema')=='official_gru_dca_plan_v1':
        from .official_dca_runtime import OfficialDCABundle
        return OfficialDCABundle(repo,data,stress_data=Path(data)/'stress_sidecars',batch_id=plan['plan_id'],
            seed=case['seed'],run_name=case['run_name'],word_loss_weight=case['word_loss_weight'],
            class_loss_weight=case['class_loss_weight'])
    if plan.get('schema')=='official_gru_weight_decay_plan_v1':
        from .official_weight_decay_runtime import OfficialWeightDecayBundle
        return OfficialWeightDecayBundle(repo,data,stress_data=Path(data)/'stress_sidecars',batch_id=plan['plan_id'],
            optimizer_variant=case['optimizer_variant'],seed=case['seed'],run_name=case['run_name'],
            word_loss_weight=case['word_loss_weight'],class_loss_weight=case['class_loss_weight'])
    if plan.get('schema')=='official_gru_cnn_plan_v1':
        from .official_cnn_runtime import OfficialCNNBundle
        return OfficialCNNBundle(repo,data,stress_data=Path(data)/'stress_sidecars',batch_id=plan['plan_id'],
            cnn_variant=case['cnn_variant'],seed=case['seed'],run_name=case['run_name'],
            word_loss_weight=case['word_loss_weight'],class_loss_weight=case['class_loss_weight'])
    if plan.get('schema')=='official_gop_stress_plan_v1':
        from .official_stress_runtime import OfficialStressBundle
        return OfficialStressBundle(repo,data,case['backbone'],stress_data=Path(data)/'stress_sidecars',
            batch_id=plan['plan_id'],seed=case['seed'],run_name=case['run_name'],
            word_loss_weight=case['word_loss_weight'],class_loss_weight=case['class_loss_weight'],
            stress_mode=plan['stress_mode'],adapter_type=plan['adapter_type'],use_reference_stress=plan['use_reference_stress'])
    if plan.get('schema')=='gop_stress_batch_plan_v1':
        from .stress_batch_runtime import StressBatchBundle
        return StressBatchBundle(repo,data,case['backbone'],seed=case['seed'],run_name=case['run_name'],
            word_loss_weight=case['word_loss_weight'],class_loss_weight=case['class_loss_weight'],batch_id=plan['plan_id'],
            stress_mode=plan['stress_mode'],adapter_type=plan['adapter_type'],use_reference_stress=plan['use_reference_stress'])
    if plan.get('schema')=='gop_phone_mse_plan_v1':
        from .phone_mse_runtime import PhoneMSEBundle
        return PhoneMSEBundle(repo,data,case['backbone'],seed=case['seed'],run_name=case['run_name'],
            word_loss_weight=case['word_loss_weight'],class_loss_weight=case['class_loss_weight'],batch_id=plan['plan_id'])
    cls=BatchValBundle if plan['protocol']=='train2000_val500' else BatchTestBundle
    return cls(repo,data,case['backbone'],seed=case['seed'],run_name=case['run_name'],
        word_loss_weight=case['word_loss_weight'],class_loss_weight=case['class_loss_weight'],batch_id=plan['plan_id'])


def _copy_top(source,destination):
    """Epoch archives were mirrored by the trainer; keep its small top files too."""
    source,destination=Path(source),Path(destination);destination.mkdir(parents=True,exist_ok=True)
    for p in source.iterdir():
        if not p.is_file() or p.name.endswith('.partial') or p.suffix not in ('.json','.csv','.pt'):continue
        target=destination/p.name
        if p.resolve()==target.resolve():continue
        if target.exists() and sha256(target)==sha256(p):continue
        temporary=target.with_name(target.name+'.partial');shutil.copyfile(p,temporary)
        if sha256(temporary)!=sha256(p):raise IOError('Durable artifact copy differs')
        temporary.replace(target)


def _recover_completed(bundle,run_root,protocol):
    attempts=Path(run_root)/bundle.config.run_name/f'seed{bundle.config.seed}'/'attempts'
    if not attempts.exists():return None
    for directory in sorted(attempts.iterdir(),reverse=True):
        top=directory/'snapshots/final' if protocol=='train2000_val500' else directory
        if not (top/'run_manifest.json').is_file() or not (top/'contract.json').is_file():continue
        state=json.loads((top/'run_manifest.json').read_text(encoding='utf8'))
        contract=json.loads((top/'contract.json').read_text(encoding='utf8'))
        if state['status']!='COMPLETE' or state['completed_epochs']!=50 or canonical(contract)!=bundle.fingerprint:continue
        _copy_top(top,directory)
        index_name='epoch_exports.json' if protocol=='train2000_val500' else 'epoch_index.json'
        index=json.loads((directory/index_name).read_text(encoding='utf8'))
        if [r['epoch'] for r in index['epochs']]!=list(range(1,51)):raise ValueError('Completed case lacks50epochs')
        for r in index['epochs']:
            path=directory/r['path']
            if not path.is_file() or path.stat().st_size!=r['bytes']:raise ValueError('Completed case archive missing')
        return dict(state,output=str(directory),local_path=str(directory),recovered_after_runtime_restart=True)
    return None


def _catalog_and_summary(source,protocol):
    source=Path(source)
    if protocol=='train2000_val500':
        # A queue retry may move artifacts to Drive. Keep the immutable catalog
        # for each source location instead of overwriting an older export.
        location_id=canonical(str(source.resolve()))[:12]
        catalog,path=build_epoch_catalog(source,source/'batch_catalog'/location_id)
    else:catalog=json.loads((source/'epoch_catalog.json').read_text(encoding='utf8'));path=source/'epoch_catalog.json'
    entries=catalog['epochs']
    if protocol=='train2000_val500':
        best=min(entries,key=lambda e:e['validation_loss_recomputed']['word_mse_0_to_2'])
    else:best=min(entries,key=lambda e:e['metrics']['word_loss_0_to_2'])
    word_loss=(best['validation_loss_recomputed']['word_mse_0_to_2'] if protocol=='train2000_val500'
               else best['metrics']['word_loss_0_to_2'])
    return dict(catalog_path=str(path),minimum_word_mse_epoch=best['epoch'],minimum_word_mse_0_to_2=word_loss,
        selection_criterion='minimum_Validation_mean_Word_MSE' if protocol=='train2000_val500' else 'minimum_Test_mean_Word_MSE_exploratory',
        selected_checkpoint=best['location'],
        metrics_at_minimum_word_mse=best['metrics'],selections={
            k:{field:v.get(field) for field in ('status','epoch','value')} for k,v in catalog['selections'].items()})


def _publish(client,source,upload_root,protocol):
    if protocol=='train2000_val500':
        contract=json.loads((Path(source)/'contract.json').read_text(encoding='utf8'))
        study={'gop_phone_mse_v1':'gop_phone_mse','gop_stress_backbones_v1':'gop_stress'}.get(contract.get('study'),'gop')
        run=publish_run(client,source,upload_root,study=study)
        cat=publish_epoch_catalog(client,source,Path(upload_root)/'catalogs',run_publication=run)
        return dict(run_release_url=run['release_url'],run_index_url=run['index_url'],
            catalog_release_url=cat['release_url'],catalog_index_url=cat['index_url'],
            catalog_file=str(Path(upload_root)/'catalogs'/run['run_id']/'epoch_catalog.json'),
            run_id=run['run_id'],run_bundle=run['github_assets']['run_bundle.zip'])
    run=publish_official_run(client,source,upload_root)
    return dict(run_release_url=run['release_url'],run_index_url=run['index_url'],
        run_id=run['run_id'],run_bundle=run['github_assets']['run_bundle.zip'])


def _cleanup_local(result,upload_root,run_root,publication):
    """Delete only owned Colab attempts after verified remote publication."""
    if not publication.get('run_bundle',{}).get('sha256'):raise ValueError('Verified remote bundle required')
    roots=[Path('/content/hierdrn_word_class_attempts'),Path('/content/hierdrn_official_eachtest_attempts'),
           Path(run_root),Path(upload_root)]
    if any(not p.resolve().is_relative_to(Path('/content')) for p in roots):
        raise ValueError('Only owned /content paths may be cleaned')
    candidates=[Path(result['local_path']),Path(result['output']),Path(upload_root)]
    for p in dict.fromkeys(candidates):
        p=p.resolve()
        if p.is_relative_to(Path('/content/drive')):continue
        if not any(p!=r.resolve() and p.is_relative_to(r.resolve()) for r in roots[:-1]) and p!=roots[-1].resolve():
            raise ValueError('Cleanup target outside owned run directories')
        if p.exists():shutil.rmtree(p)


def _finish_publication(client,source,uploads,protocol,progress,key,record,run_root,clean,persist):
    record['publication']=_publish(client,source,uploads,protocol)
    receipt_dir=progress/key;receipt_dir.mkdir(exist_ok=True)
    catalog_source=Path(record['publication'].get('catalog_file',Path(source)/'epoch_catalog.json'))
    shutil.copyfile(catalog_source,receipt_dir/'epoch_catalog.json')
    catalog=json.loads(catalog_source.read_text(encoding='utf8'))
    selected=next((e for e in catalog.get('epochs',[]) if e['epoch']==record['summary']['minimum_word_mse_epoch']),None)
    if selected is not None:
        location=dict(selected['location'])
        remote=record['publication']['run_bundle']
        if remote.get('download_url'):
            location.update(bundle_download_url=remote['download_url'],bundle_sha256=remote['sha256'])
        record['summary']['selected_checkpoint']=location
    record['publication'].pop('catalog_file',None)
    record['summary']['catalog_path']=str(receipt_dir/'epoch_catalog.json')
    record['status']='COMPLETE';record.pop('error',None);record.pop('error_type',None);persist()
    if clean:
        try:_cleanup_local(record['result'],uploads,run_root,record['publication'])
        except Exception as error:
            # Verified remote publication is complete even if local cleanup fails.
            record['cleanup_error']=type(error).__name__+': '+str(error)[:300];persist()


def run_matrix(repo,data,plan,progress_root,run_root,*,user_requested=False,client=None,
               save_runs_to_drive=False,continue_on_error=True,clean_local_after_upload=True,retry_uploads_at_end=True):
    """Only the outer queue continues. An incomplete model run restarts fresh."""
    if not user_requested:raise RuntimeError('Explicit batch start required')
    require_colab_cuda()
    # Reject a modified/custom case list before any training.
    first=plan['cases'][0]
    if plan.get('schema')=='official_gru_dca_plan_v1':
        from hierdrn.experiments.official_dca_plan import make_plan as dca_plan
        expected=dca_plan(batch_name=plan['batch_name'],seeds=plan['seeds'],
            word_weight=first['word_loss_weight'],class_weight=first['class_loss_weight'])
    elif plan.get('schema')=='official_gru_weight_decay_plan_v1':
        from hierdrn.experiments.official_weight_decay_plan import make_plan as decay_plan
        expected=decay_plan(batch_name=plan['batch_name'],seeds=plan['seeds'],weight_decays=plan['weight_decays'],
            word_weight=first['word_loss_weight'],class_weight=first['class_loss_weight'])
    elif plan.get('schema')=='official_gru_cnn_plan_v1':
        from hierdrn.experiments.official_cnn_plan import make_plan as cnn_plan
        expected=cnn_plan(batch_name=plan['batch_name'],seeds=plan['seeds'],cnn_variants=plan['cnn_variants'],
            word_weight=first['word_loss_weight'],class_weight=first['class_loss_weight'])
    elif plan.get('schema')=='official_gop_stress_plan_v1':
        from hierdrn.experiments.official_stress_plan import make_plan as official_stress_plan
        expected=official_stress_plan(batch_name=plan['batch_name'],word_weight=first['word_loss_weight'],
            class_weight=first['class_loss_weight'],stress_mode=plan['stress_mode'],
            adapter_type=plan['adapter_type'],use_reference_stress=plan['use_reference_stress'],
            backbones=plan['backbones'],seeds=plan['seeds'])
    elif plan.get('schema')=='gop_stress_batch_plan_v1':
        from hierdrn.experiments.stress_batch_plan import make_plan as stress_plan
        expected=stress_plan(batch_name=plan['batch_name'],protocol=plan['protocol'],seeds=plan['seeds'],
            backbones=plan['backbones'],word_weight=first['word_loss_weight'],class_weight=first['class_loss_weight'],
            stress_mode=plan['stress_mode'],adapter_type=plan['adapter_type'],use_reference_stress=plan['use_reference_stress'])
    elif plan.get('schema')=='gop_phone_mse_plan_v1':
        from hierdrn.experiments.phone_mse_plan import make_plan as mse_plan
        expected=mse_plan(batch_name=plan['batch_name'],protocol=plan['protocol'],seeds=plan['seeds'],
            backbones=plan['backbones'],word_weight=first['word_loss_weight'],phone_mse_weight=first['class_loss_weight'])
    else:
        expected=make_plan(batch_name=plan['batch_name'],protocol=plan['protocol'],seeds=plan['seeds'],
            backbones=plan['backbones'],word_weight=first['word_loss_weight'],class_on_weight=first['class_loss_weight'],
            variants=plan['variants'])
    if plan!=expected:raise ValueError('Batch plan differs from registered matrix')
    progress=Path(progress_root)/plan['batch_name']/(plan['protocol']+'-'+plan['plan_id'])
    progress.mkdir(parents=True,exist_ok=True);state_file=progress/'batch_manifest.json'
    run_root=Path(run_root)/plan['plan_id']
    if not run_root.is_absolute():raise ValueError('Absolute run output root required')
    if save_runs_to_drive:
        if not Path('/content/drive').is_mount() or not run_root.resolve().is_relative_to(Path('/content/drive/MyDrive')):
            raise ValueError('Mounted Drive run root required')
    if client is not None:ensure_private(client)
    preflight=make_bundle(repo,data,plan,first);preflight.verify(strict=True)
    source_commit=preflight.source['git_commit'];del preflight;gc.collect()
    state=json.loads(state_file.read_text(encoding='utf8')) if state_file.exists() else dict(
        schema='gop_batch_state_v1',plan=plan,source_commit=source_commit,status='PENDING',cases={},created_at=time.time())
    if state['plan']!=plan:raise ValueError('Batch state belongs to another plan')
    if state.get('source_commit')!=source_commit:
        raise ValueError('Batch source changed; choose a new BATCH_NAME to preserve the existing results')
    def persist():
        state['updated_at']=time.time()
        state['trained_runs']=sum(r.get('training_complete',False) for r in state['cases'].values())
        state['published_runs']=sum(bool(r.get('publication')) for r in state['cases'].values())
        atomic_json(state_file,state)
    state['status']='RUNNING';persist()
    for number,case in enumerate(plan['cases'],1):
        key=case['case_id'];record=state['cases'].setdefault(key,dict(case=case,status='PENDING'))
        bundle=None
        try:
            bundle=make_bundle(repo,data,plan,case);bundle.verify(strict=True)
            identity=dict(fingerprint=bundle.fingerprint,source=bundle.source['git_commit'])
            if record.get('identity') not in (None,identity):raise ValueError('Saved case source/config differs')
            record['identity']=identity
            if record.get('status')=='COMPLETE' and (client is None or record.get('publication')):
                print(f'[{number}/{len(plan["cases"])}] SKIP completed {key}',flush=True);continue
            print(f'[{number}/{len(plan["cases"])}] START {key}',flush=True)
            if record.get('training_complete'):
                result=record['result']
            else:
                result=_recover_completed(bundle,run_root,plan['protocol'])
            if result is None:
                record.update(status='RUNNING',training_complete=False);persist()
                base=reviewed_runtime if plan['protocol']=='train2000_val500' else official_runtime
                record['cpu_smoke']=base.cpu_smoke(bundle)
                receipt=base.gpu_smoke(bundle,user_requested=True)
                trainer=reviewed_runtime if plan['protocol']=='train2000_val500' else official_epoch_runtime
                options=dict(user_requested=True,save_to_drive=save_runs_to_drive,export_zip=False)
                if plan['protocol']=='train2000_val500':options['export_all_epochs']=True
                result=trainer.train(bundle,run_root,receipt,**options)
            if result['status']!='COMPLETE' or result['completed_epochs']!=50:raise RuntimeError('Case did not complete50epochs')
            source=Path(result['output']);local=Path(result['local_path'])
            if local.exists():_copy_top(local,source)
            if canonical(json.loads((source/'contract.json').read_text(encoding='utf8')))!=bundle.fingerprint:
                raise ValueError('Saved artifacts belong to another case/config/source')
            record.update(training_complete=True,result=result,artifact_source=str(source),status='TRAINED');persist()
            record['summary']=_catalog_and_summary(source,plan['protocol']);persist()
            if client is not None:
                uploads=Path('/content/hierdrn_gop_batch_uploads')/plan['plan_id']/key
                try:
                    _finish_publication(client,source,uploads,plan['protocol'],progress,key,record,
                        run_root,clean_local_after_upload,persist)
                except Exception as error:
                    # Preserve a failed upload on the same durable volume as
                    # the queue, so a fresh Colab runtime need not retrain it.
                    pending=progress/'pending_uploads'/key/result['attempt']
                    if source.resolve()!=pending.resolve():
                        shutil.copytree(source,pending,dirs_exist_ok=True)
                    result=dict(result,output=str(pending),local_path=str(pending))
                    record.update(result=result,artifact_source=str(pending))
                    record.update(status='UPLOAD_PENDING',error_type=type(error).__name__,error=str(error)[:800]);persist()
                    print(f'UPLOAD_PENDING {key}: saved results retained; next cases continue',flush=True)
                    continue
            else:record['status']='COMPLETE';persist()
            print(f'[{number}/{len(plan["cases"])}] COMPLETE {key}',flush=True)
        except (KeyboardInterrupt,SystemExit):
            record['status']='INTERRUPTED';state['status']='INTERRUPTED';persist();raise
        except Exception as error:
            record.update(status='FAILED',error_type=type(error).__name__,error=str(error)[:800]);persist()
            print(f'FAILED {key}: {type(error).__name__}: {str(error)[:200]}',flush=True)
            if not continue_on_error:raise
        finally:
            del bundle;gc.collect();torch.cuda.empty_cache()
    if client is not None and retry_uploads_at_end:
        # One bounded retry pass after all training; never retrain for upload.
        for case in plan['cases']:
            key=case['case_id'];record=state['cases'].get(key,{})
            if record.get('status')!='UPLOAD_PENDING':continue
            try:
                print('RETRY UPLOAD '+key,flush=True)
                uploads=Path('/content/hierdrn_gop_batch_uploads')/plan['plan_id']/key
                _finish_publication(client,Path(record['artifact_source']),uploads,plan['protocol'],
                    progress,key,record,run_root,clean_local_after_upload,persist)
            except (KeyboardInterrupt,SystemExit):
                state['status']='INTERRUPTED';persist();raise
            except Exception as error:
                record.update(error_type=type(error).__name__,error=str(error)[:800]);persist()
    statuses=[state['cases'].get(c['case_id'],{}).get('status') for c in plan['cases']]
    state['status']='COMPLETE' if all(s=='COMPLETE' for s in statuses) else 'NEEDS_ATTENTION'
    persist()
    print(f'Batch {state["status"]}: trained {state["trained_runs"]}/{len(plan["cases"])}, published {state["published_runs"]}',flush=True)
    return dict(state,manifest_path=str(state_file))
