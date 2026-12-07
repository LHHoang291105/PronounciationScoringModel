"""Colab-only pilot training for the isolated English PUR experiment.

No training occurs at import. The original controlled training runner is intact.
Pilot completion is labeled PILOT_COMPLETE, never a completed50epoch baseline.
"""
from dataclasses import asdict
from datetime import datetime,timezone
import gc
import hashlib
import io
import json
from pathlib import Path
import uuid
import zipfile
import numpy as np
import torch
from torch.utils.data import DataLoader,Subset
from hierdrn.data.pur_dataset import PURDataset,collate_pur
from hierdrn.models.pur_integration import EnglishPURConfig,EnglishPURModel,EnglishPURLoss
from hierdrn.models.experiment_factory import make_unified_model
from hierdrn.experiments.unified_config import UnifiedExperimentConfig,ArchitectureOptions,OutputPolicy
from hierdrn.training.colab_runtime import load_e0_bundle,verify_staged,atomic_json,atomic_bytes,verified_copy,audit_counts
from hierdrn.training.experiment_runtime import verify_sidecars,executing_source_hashes,claim_unified_selection
from hierdrn.training.colab_e0 import require_colab_gpu,seed_fresh,model_hash,predictions_csv,write_csv,unified_metric_report
from hierdrn.training.protocol import canonical_hash,is_better_checkpoint
from hierdrn.evaluation.metrics import WordMetricAccumulator,PhoneMetricAccumulator


SELECTED_IDS=('001350350','029810158','032080019','000700065','001450063','001450109','000480033','014350127')


def validate_pur_environment():
    import sys
    if sys.version_info<(3,10) or int(torch.__version__.split('.')[0])<2:raise RuntimeError('Python>=3.10 and PyTorch>=2.5 required')
    if tuple(int(v) for v in torch.__version__.split('+')[0].split('.')[:2])<(2,5):raise RuntimeError('PyTorch>=2.5 required')
    return dict(python=sys.version,torch=torch.__version__,numpy=np.__version__,automatic_install=False)


class PURPilotBundle:
    def __init__(self,root,config,*,lock_selection=True,experiment=None):
        if type(config) is not EnglishPURConfig:raise ValueError('Expected EnglishPURConfig')
        self.experiment=None
        if experiment is not None:
            if type(experiment) is not UnifiedExperimentConfig:raise ValueError('Expected UnifiedExperimentConfig')
            effective=experiment.resolve()
            if effective.seed!=config.seed or experiment.architecture.cnn_operator!=config.cnn_operator:
                raise ValueError('PUR/unified seed or requested CNN operator differs')
            self.experiment=experiment
            from .experiment_runtime import load_unified_bundle
            base=load_unified_bundle(root,experiment,lock_selection=False)
        else:base=load_e0_bundle(root)
        self.root=Path(root).resolve();self.base=base;self.config=config
        self.hashes={**verify_staged(self.root),**verify_sidecars(self.root)}
        self.hashes.update(executing_source_hashes())
        document=json.loads((self.root/'pur/annotations.json').read_text(encoding='utf8'))
        if (document['training_npz_sha256']!=self.base.roles['training_npz']['sha256']
                or document['schema_version']!=1):raise ValueError('Annotation source/schema differs')
        self.dataset=PURDataset(self.base.dataset,document,self.base.protocol.phone_vocabulary)
        self.split=self.base.split;self.protocol=self.base.protocol
        self.fingerprint=canonical_hash(dict(hashes=self.hashes,pur_config=asdict(config)))
        if self.experiment is not None:
            self.fingerprint=canonical_hash(dict(bundle=self.fingerprint,model=self.experiment.resolve().run_fingerprint))
        self.lock_selection=lock_selection
        if lock_selection:claim_unified_selection(self.root/'runtime/pur_pilot',dict(kind='english_pur_pilot',fingerprint=self.fingerprint))

    def verify(self):
        hashes={**verify_staged(self.root),**verify_sidecars(self.root),**executing_source_hashes()}
        if hashes!=self.hashes:raise RuntimeError('Pilot source/data changed')
        if self.lock_selection:
            lock=json.loads((self.root/'runtime/pur_pilot/selected_unified_run.json').read_text(encoding='utf8'))
            if lock!=dict(kind='english_pur_pilot',fingerprint=self.fingerprint):raise RuntimeError('Pilot selector changed')
        return hashes

    def execution_is_staged(self):
        package=Path(__file__).resolve().parents[1]
        return all((package/name.removeprefix('executing/src/hierdrn/')).resolve()==(self.root/name.removeprefix('executing/')).resolve()
            and self.hashes.get(name.removeprefix('executing/'))==sha for name,sha in executing_source_hashes().items())

    def loader(self,partition,*,epoch=1,batch_size=25):
        if partition not in ('train','validation'):raise ValueError('Only Development Train/Validation')
        ids=self.split[partition]
        if type(epoch) is not int or not 1<=epoch<=50:raise ValueError('Epoch1..50')
        if partition=='train':
            order=np.random.default_rng(np.random.SeedSequence([self.config.seed,epoch])).permutation(len(ids))
            ids=tuple(ids[int(i)] for i in order)
        rows={uid:i for i,uid in enumerate(self.dataset.utt_ids)}
        return DataLoader(Subset(self.dataset,[rows[uid] for uid in ids]),batch_size=batch_size,
            num_workers=0,drop_last=False,shuffle=False,collate_fn=collate_pur,
            generator=torch.Generator(device='cpu').manual_seed(self.config.seed))

    def prepare(self,batch,device):return self.base.prepare(batch,device)

    def make_model(self):
        cfg=self.experiment or UnifiedExperimentConfig(feature_preset='BASE',seed=self.config.seed,
            architecture=ArchitectureOptions(cnn_operator=self.config.cnn_operator))
        backbone,_=make_unified_model(cfg)
        return EnglishPURModel(backbone,self.base.protocol.phone_vocabulary,self.config)

    def loss(self):return EnglishPURLoss(self.protocol.primary_loss,self.config)

    def contract(self):
        inputs=self.base.checkpoint_contract();inputs.update(seed=self.config.seed,condition='BASE')
        result=dict(kind='english_pur_pilot_v1',config=asdict(self.config),bundle_fingerprint=self.fingerprint,
            input_contract=inputs,quality_source='five_experts_phone_annotations',
            recognition_supervision='unanimous_correct_only',reward='bounded_english_v1_accuracy_total',
            actual_learner_recognition_validated=False)
        if self.experiment is not None:
            effective=self.experiment.resolve()
            inputs['condition']=effective.feature.condition
            result['unified_model']=dict(feature=effective.feature.to_dict(),architecture=effective.architecture.to_dict(),
                model_fingerprint=effective.model_fingerprint,study_status='EXPLORATORY_PUR' if self.config.enabled else effective.study_status)
        return result

    def mode_tag(self):
        mode=('PUR_ON' if self.config.enabled else 'PUR_OFF')+'_'+self.config.cnn_operator
        if self.experiment is not None:
            resolved=self.experiment.resolve()
            mode=('PUR_ON' if self.config.enabled else 'PUR_OFF')+'_'+resolved.feature.condition+'_'+resolved.architecture.tag
        return mode


def save_pur_checkpoint(destination,model,bundle):
    state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    if not all(torch.isfinite(v).all() for v in state.values()):raise ValueError('Nonfinite checkpoint')
    torch.save(dict(schema_version='english_pur_pilot_v1',contract=bundle.contract(),state_dict=state),destination)


def load_pur_checkpoint(source,model,bundle):
    payload=torch.load(source,map_location='cpu',weights_only=True)
    if (type(payload) is not dict or set(payload)!={'schema_version','contract','state_dict'}
            or payload['schema_version']!='english_pur_pilot_v1'
            or canonical_hash(payload['contract'])!=canonical_hash(bundle.contract())):raise ValueError('PUR checkpoint contract differs')
    state=payload['state_dict'];expected=model.state_dict()
    if set(state)!=set(expected):raise ValueError('PUR checkpoint names differ')
    if any(not isinstance(v,torch.Tensor) or v.shape!=expected[k].shape or v.dtype!=expected[k].dtype
           or not torch.isfinite(v).all() for k,v in state.items()):raise ValueError('PUR checkpoint tensors differ')
    model.load_state_dict(state,strict=True)


@torch.no_grad()
def evaluate_pur(model,bundle,*,max_batches=None):
    was=model.training;model.eval();before=model_hash(model);seen=set();words=WordMetricAccumulator();phones=PhoneMetricAccumulator()
    correct=count=qcount=0;mae=majority_mae=0.;rows=[]
    try:
        for i,raw in enumerate(bundle.loader('validation')):
            if max_batches is not None and i>=max_batches:break
            current=set(raw['utt_ids'])
            if current&seen or current-set(bundle.split['validation']):raise RuntimeError('Validation identities differ')
            seen.update(current);batch=bundle.prepare(raw,next(model.parameters()).device);out=model.forward_batch(batch)
            words.add(out,batch);phones.add(out,batch)
            if model.config.enabled:
                trusted=batch['targets']['pur_recognition_valid'];valid=batch['inputs']['phone_valid_mask']
                p=out['pur']['heads'];q=p['standardness_expected'];target=batch['targets']['phone_accuracy']
                correct+=int((p['prediction_ids'][trusted]==batch['targets']['pur_recognition_ids'][trusted]).sum())
                count+=int(trusted.sum());qcount+=int(valid.sum())
                mae+=float((q[valid]-target[valid]).abs().sum());majority_mae+=float((2-target[valid]).abs().sum())
                for b,uid in enumerate(batch['utt_ids']):
                    for pos in torch.where(valid[b])[0].tolist():
                        rows.append(dict(utt_id=uid,phone_position=pos,predicted_symbol=model.decoder_vocabulary[int(p['prediction_ids'][b,pos])],
                            reference_symbol=model.phone_vocabulary[int(batch['inputs']['phone_ids'][b,pos])],
                            expert_quality=float(target[b,pos]),predicted_quality=float(q[b,pos]),
                            trusted_correct_target=bool(trusted[b,pos])))
    finally:model.train(was)
    if model_hash(model)!=before:raise RuntimeError('Evaluation changed weights')
    metrics=unified_metric_report(dict(word=words.compute(),phone=phones.compute()))
    if max_batches is None and (seen!=set(bundle.split['validation']) or metrics['word']['word_records']!=3187 or metrics['phone']['n_phones']!=9459):
        raise RuntimeError('Incomplete Validation population')
    metrics['pur_diagnostics']=dict(canonical_agreement_on_unanimous_correct=None if count==0 else correct/count,
        trusted_correct_phones=count,quality_mae=None if not qcount else mae/qcount,
        always_quality2_mae=None if not qcount else majority_mae/qcount,
        actual_learner_error_recognition_validated=False,posterior_calibration_verified=False)
    return metrics,words.records,phones.records,rows


@torch.no_grad()
def selected_predictions(model,bundle):
    rows={uid:i for i,uid in enumerate(bundle.dataset.utt_ids)}
    if set(SELECTED_IDS)-set(bundle.split['train']):raise RuntimeError('Selected samples outside DevTrain')
    batch=bundle.prepare(collate_pur([bundle.dataset[rows[uid]] for uid in SELECTED_IDS]),next(model.parameters()).device)
    was=model.training;model.eval()
    try:out=model.forward_batch(batch)
    finally:model.train(was)
    records=[]
    for i,(uid,wid) in enumerate(batch['alignment']['word_keys']):
        b=batch['utt_ids'].index(uid);positions=batch['alignment']['phone_to_word'][b]==i
        row=dict(utt_id=uid,word_id=wid,reference=' '.join(model.phone_vocabulary[p] for p in batch['inputs']['phone_ids'][b][positions].tolist()))
        if model.config.enabled:
            p=out['pur']['heads'];row.update(prediction=' '.join(model.decoder_vocabulary[v] for v in p['prediction_ids'][b][positions].tolist()),
                quality_expected=float(p['standardness_expected'][b][positions].mean()),
                distance_to_reference=int(out['pur']['word_edit_distance'][i]),reward=float(out['pur']['bounded_reward'][i]))
        else:row.update(prediction='',quality_expected=None,distance_to_reference=None,reward=None)
        records.append(row)
    return records


def _gpu_step(model,optimizer,bundle,raw):
    require_colab_gpu()
    if not next(model.parameters()).is_cuda:raise RuntimeError('No CPU optimizer updates')
    batch=bundle.prepare(raw,'cuda');model.train();optimizer.zero_grad(set_to_none=True)
    result=bundle.loss()(model.forward_batch(batch),batch);result['loss'].backward()
    for name,parameter in model.named_parameters():
        if parameter.grad is not None and not torch.isfinite(parameter.grad).all():raise RuntimeError('Nonfinite gradient: '+name)
    if model.config.enabled:
        for name in ('prediction_linear','prediction_decoder','class_linear'):
            if name!='class_linear' and result['pur_recognition_count']==0:continue
            grads=[p.grad for p in getattr(model.pur_heads,name).parameters() if p.grad is not None]
            if not grads or not all(torch.isfinite(g).all() for g in grads):raise RuntimeError('Missing PUR gradient:'+name)
    torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
    optimizer.step()
    return {k:float(v.detach()) if isinstance(v,torch.Tensor) else v for k,v in result.items() if k in (
        'loss','word_loss','phone_loss','word_records','phone_label_count','pur_quality_loss','pur_decoder_loss','pur_quality_count','pur_recognition_count')}


def pur_gpu_smoke(bundle):
    require_colab_gpu();validate_pur_environment();bundle.verify()
    if not bundle.execution_is_staged():raise RuntimeError('Use verified staged PUR source')
    seed_fresh(bundle.config.seed);model=bundle.make_model().float().cuda()
    optimizer=torch.optim.Adam(model.parameters(),lr=.001);before=model_hash(model)
    try:
        row=_gpu_step(model,optimizer,bundle,next(iter(bundle.loader('train'))))
        if model_hash(model)==before:raise RuntimeError('Smoke did not update weights')
        memory=io.BytesIO();save_pur_checkpoint(memory,model,bundle);memory.seek(0)
        replica=bundle.make_model().float().cuda();load_pur_checkpoint(memory,replica,bundle)
        if model_hash(replica)!=model_hash(model):raise RuntimeError('GPU checkpoint roundtrip failed')
        del replica,memory
        return dict(status='PASS',bundle_fingerprint=bundle.fingerprint,disposable_model_discarded=True,optimizer_steps=1,step=row)
    finally:
        del model,optimizer;gc.collect();torch.cuda.empty_cache()


def export_snapshot(local,destination,tag,*,export_zip=False):
    local,destination=Path(local),Path(destination)
    if type(tag) is not str or not tag or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in tag):
        raise ValueError('Unsafe snapshot tag')
    snapshot=destination/'snapshots'/tag;snapshot.mkdir(parents=True,exist_ok=False)
    files={}
    for source in sorted(local.iterdir()):
        if source.is_symlink():raise ValueError('No artifact symlinks')
        if source.is_file() and not source.name.endswith('.partial'):
            files[source.name]=verified_copy(source,snapshot/source.name)
    manifest=dict(files=files,status=json.loads((local/'run_manifest.json').read_text(encoding='utf8'))['status'])
    atomic_json(snapshot/'snapshot_manifest.json',manifest)
    archive=None
    if export_zip:
        archive=destination/(destination.parent.name+'_'+destination.name+'_'+tag+'.zip')
        with archive.open('xb') as stream:
            with zipfile.ZipFile(stream,'w',zipfile.ZIP_DEFLATED) as z:
                for p in sorted(snapshot.iterdir()):z.write(p,p.name)
        with zipfile.ZipFile(archive) as z:
            if z.testzip() is not None:raise IOError('ZIP CRC differs')
            expected={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in snapshot.iterdir()}
            if set(z.namelist())!=set(expected) or any(hashlib.sha256(z.read(n)).hexdigest()!=h for n,h in expected.items()):raise IOError('ZIP hashes differ')
    atomic_json(destination/'latest_snapshot.json',dict(relative_path='snapshots/'+tag,**manifest))
    return dict(snapshot=str(snapshot),zip_path=None if archive is None else str(archive))


def run_pur_pilot(bundle,output_root,run_name,smoke_receipt,*,user_requested=False,save_to_drive=True,export_zip=True):
    require_colab_gpu();validate_pur_environment()
    if user_requested is not True:raise RuntimeError('Explicit RUN_TRAINING=True required')
    bundle.verify()
    if not bundle.execution_is_staged():raise RuntimeError('Use staged PUR source')
    if not smoke_receipt or smoke_receipt.get('status')!='PASS' or smoke_receipt.get('bundle_fingerprint')!=bundle.fingerprint:
        raise RuntimeError('Run matching disposable GPU smoke first')
    policy=OutputPolicy(run_name=run_name,save_to_drive=save_to_drive,output_root=str(output_root),local_root=str(output_root),export_zip=export_zip)
    destination_root=Path(policy.effective_root)
    if save_to_drive:
        from .unified_outputs import require_drive_mount
        if not destination_root.resolve().is_relative_to(require_drive_mount()):raise ValueError('Output must be inside mounted Drive')
    mode=bundle.mode_tag()
    selection=destination_root/run_name/mode/f'seed{bundle.config.seed}'
    if not selection.resolve().is_relative_to(destination_root.resolve()):raise ValueError('Output namespace escapes root')
    claim_unified_selection(bundle.root/'runtime/pur_output',dict(fingerprint=bundle.fingerprint,output=str(selection.resolve())))
    selection.mkdir(parents=True,exist_ok=True)
    probe=selection/('.probe_'+uuid.uuid4().hex);probe.write_bytes(b'');probe.unlink()
    attempt=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_'+uuid.uuid4().hex[:8]
    local=bundle.root/'pilot_runs'/attempt;local.mkdir(parents=True,exist_ok=False)
    destination=selection/attempt
    seed_fresh(bundle.config.seed);model=bundle.make_model().float().cuda();optimizer=torch.optim.Adam(model.parameters(),lr=.001)
    state=dict(status='INCOMPLETE',completed_epochs=0,planned_epochs=bundle.config.max_epochs,attempt_id=attempt,
        mode=mode,config=asdict(bundle.config),contract=bundle.contract(),gpu=torch.cuda.get_device_name(0),
        trained_decoder_recognition_validated=False,optimizer_steps=0,resume_supported=False,backbone_initialization='fresh')
    atomic_json(local/'run_manifest.json',state);history=[];best_pcc=best_epoch=None
    before=selected_predictions(model,bundle);write_csv(local/'selected_before.csv',before,list(before[0]))
    export_snapshot(local,destination,'start')
    torch.cuda.reset_peak_memory_stats()
    import time
    started=time.perf_counter()
    try:
        for epoch in range(1,bundle.config.max_epochs+1):
            seen=set();steps=[]
            for raw in bundle.loader('train',epoch=epoch):
                current=set(raw['utt_ids'])
                if current&seen or current-set(bundle.split['train']):raise RuntimeError('Training IDs repeated/outside split')
                seen.update(current);steps.append(_gpu_step(model,optimizer,bundle,raw));state['optimizer_steps']+=1
            if seen!=set(bundle.split['train']) or sum(s['word_records'] for s in steps)!=12662 or sum(s['phone_label_count'] for s in steps)!=37617:
                raise RuntimeError('Incomplete Train population')
            metrics,records,phone_records,pur_records=evaluate_pur(model,bundle)
            score=metrics['word']['heads']['stress']['pcc']
            row=dict(epoch=epoch,train_loss_batch_mean=sum(s['loss'] for s in steps)/len(steps),
                validation_word_stress_pcc=score,pur_quality_mae=metrics['pur_diagnostics']['quality_mae'],
                trusted_correct_agreement=metrics['pur_diagnostics']['canonical_agreement_on_unanimous_correct'])
            history.append(row)
            if is_better_checkpoint(score,epoch,best_pcc,best_epoch):
                best_pcc,best_epoch=score,epoch
                memory=io.BytesIO();save_pur_checkpoint(memory,model,bundle)
                atomic_bytes(local/'best_model.pt',memory.getvalue())
                predictions_csv(local/'validation_words_best.csv',records)
                write_csv(local/'validation_phones_best.csv',phone_records,list(phone_records[0]))
                if pur_records:write_csv(local/'validation_pur_best.csv',pur_records,list(pur_records[0]))
                atomic_json(local/'final_metrics.json',dict(**metrics,best_epoch=epoch,selection='validation_word_stress_pcc'))
                atomic_json(local/'best_checkpoint_metadata.json',dict(epoch=epoch,pcc=score,
                    checkpoint_sha256=hashlib.sha256((local/'best_model.pt').read_bytes()).hexdigest()))
            state.update(completed_epochs=epoch,elapsed_seconds=time.perf_counter()-started,
                peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(),peak_gpu_reserved_bytes=torch.cuda.max_memory_reserved())
            atomic_json(local/'run_manifest.json',state);write_csv(local/'history.csv',history,list(history[0]))
            export_snapshot(local,destination,f'epoch_{epoch:03d}')
            print(json.dumps(row),flush=True)
        if best_epoch is not None:
            load_pur_checkpoint(local/'best_model.pt',model,bundle)
            after=selected_predictions(model,bundle);write_csv(local/'selected_after_best.csv',after,list(after[0]))
        state['status']='PILOT_COMPLETE' if best_epoch is not None else 'PILOT_INVALID'
        atomic_json(local/'run_manifest.json',state)
        result=export_snapshot(local,destination,'final',export_zip=export_zip)
        return dict(**result,status=state['status'],local_path=str(local),output=str(destination),best_epoch=best_epoch)
    except BaseException as error:
        state.update(status='INCOMPLETE',error=str(error));atomic_json(local/'run_manifest.json',state)
        try:export_snapshot(local,destination,'interrupted_'+uuid.uuid4().hex[:8],export_zip=export_zip)
        except Exception:pass
        raise
    finally:
        del model,optimizer;gc.collect();torch.cuda.empty_cache()
