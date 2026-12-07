"""Train/Val each epoch; Test once at a locked validation-selected checkpoint.

Resume restores the last durable epoch, optimizer and all RNG states. Model-only
epoch exports remain separate from the single latest resume transaction.
"""
from copy import deepcopy
import hashlib
import io
import json
import os
from pathlib import Path
import random
import subprocess
import time
import zipfile

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from old_gop_baseline.artifacts import atomic_json, canonical, claim, sha256
from hierdrn.data.validation_package import load_partition, verify_package
from hierdrn.data.phone_quality import collate_quality
from hierdrn.experiments.validation13_plan import STUDY, config_for, best_entry
from .epoch_exports import phone_quality_records, csv_bytes
from .official_protocol import regression
from .phone_display import phone_score_metrics_from_records
from .reviewed_runtime import (source_identity, move, configure_environment, fresh_gpu,
    make_optimizer, require_colab_cuda, step, model_hash, save_checkpoint, load_checkpoint)
from .word_class_loss import WordClassLoss


class ValidationBundle:
    def __init__(self, repo, data, case, *, dataset_profile='original13'):
        self.repo, self.root = Path(repo).resolve(), Path(data).resolve()
        self.case, self.config = dict(case), config_for(case)
        self.expected = verify_package(self.root)
        self.dataset_profile=dataset_profile
        if dataset_profile not in ('original13','stress_stratified_v2'):raise ValueError('Unknown dataset profile')
        data_config='configs/validation13_stress_stratified/data_bundle.json' if dataset_profile=='stress_stratified_v2' else 'configs/validation13/data_bundle.json'
        committed = json.loads((self.repo/data_config).read_text())
        if sha256(self.root/'data_manifest.json') != committed['data_manifest_sha256']:
            raise ValueError('Dataset differs from source-pinned validation package')
        tracked=subprocess.run(['git','-c','safe.directory='+self.repo.as_posix(),'-C',str(self.repo),
            'ls-files','src/hierdrn','src/old_gop_baseline'],capture_output=True,text=True,check=True).stdout.splitlines()
        source_files = sorted(p for p in tracked if p.endswith('.py'))
        source_files += [data_config,
            'notebooks/HierDRN_Train2240_Val260_Test2500_FourBackbones_ThreeSeeds.ipynb',
            'scripts/build_validation13_notebook.py']
        if dataset_profile=='stress_stratified_v2':
            source_files += ['notebooks/HierDRN_Train2240_Val260_Test2500_StressStratified_FourBackbones_ThreeSeeds.ipynb',
                'scripts/build_validation13_stratified_notebook.py']
        self.source_spec = dict(source_files=source_files)
        self.source = source_identity(self.repo,self.source_spec)
        self.statistics = json.loads((self.root/'statistics.json').read_text())
        self.vocabulary = json.loads((self.root/'vocabulary.json').read_text())
        self._datasets, self._selection = {}, None

    def contract(self):
        return dict(schema=STUDY, case=self.case, config=self.config.to_dict(), source=self.source,
            dataset_profile=self.dataset_profile,
            dataset_manifest_sha256=sha256(self.root/'data_manifest.json'),
            split_manifest_sha256=self.statistics['split_manifest_sha256'],
            normalization='Train2240_only_float64_zscore', train_utterances=2240,
            validation_utterances=260, test_utterances=2500, split_seed=42,
            checkpoint_selection='minimum_validation_mean_word_mse', tie_break='earliest_epoch',
            test_used_for_selection=False, test_used_for_training=False,
            prior_test_exploration_disclosed=True, phone_supervision='soft_target_ce',
            phone_regression=False, resume='latest_completed_epoch_with_optimizer_and_rng_v1')

    @property
    def fingerprint(self):
        return canonical(self.contract())

    def verify(self, strict=False):
        verify_package(self.root)
        if source_identity(self.repo,self.source_spec,strict) != self.source:
            raise ValueError('Source/commit changed')

    def model(self):
        from hierdrn.models.reviewed_model import make_reviewed_model
        return make_reviewed_model(self.config)[0]

    def loader(self, partition, epoch=1, batch_size=25):
        if partition not in ('train','validation','test'):
            raise ValueError('Unknown partition')
        if partition == 'test' and self._selection is None:
            raise RuntimeError('Test is locked until all50 validation epochs select a checkpoint')
        if partition not in self._datasets:
            stress = self.case['features'] == 'gop_stress'
            self._datasets[partition] = load_partition(self.root,partition,
                stress_mode='multi_only' if stress else 'none',use_reference_stress=stress,verify=False)
        data = self._datasets[partition]
        if partition == 'train':
            order = np.random.default_rng(np.random.SeedSequence([self.config.seed,epoch])).permutation(len(data))
            data = Subset(data,order.tolist())
        return DataLoader(data,batch_size=batch_size,shuffle=False,num_workers=0,collate_fn=collate_quality,
            generator=torch.Generator().manual_seed(self.config.seed))

    def prepare(self, batch, device='cpu'):
        x=batch['inputs']['audio_features'];valid=batch['inputs']['phone_valid_mask']
        if list(batch['feature_columns']) != self.statistics['feature_columns']:
            raise ValueError('Normalization feature order differs')
        mean=x.new_tensor(self.statistics['mean'],dtype=torch.float64)
        scale=x.new_tensor(self.statistics['scale'],dtype=torch.float64)
        normalized=((x.double()-mean)/scale).to(x.dtype).masked_fill(~valid[...,None],0)
        if not torch.isfinite(normalized).all():
            raise ValueError('Nonfinite normalized features')
        result=dict(batch,inputs=dict(batch['inputs'],audio_features=normalized))
        return move(result,device)

    def unlock_test(self, lock, entries):
        if len(entries)!=50 or lock != selection_lock(self,entries):
            raise ValueError('Test requires the fixed checkpoint selected using all50 Val epochs')
        self._selection = dict(lock)


def selection_lock(bundle, entries):
    best=best_entry(entries)
    return dict(schema=STUDY, fingerprint=bundle.fingerprint, criterion='minimum_validation_mean_word_mse',
        completed_epochs=len(entries), selected_epoch=best['epoch'],
        validation=best['validation'], epoch_archive_sha256=best['sha256'],
        model_state_hash=best['model_state_hash'], test_used_for_selection=False)


@torch.no_grad()
def evaluate(model,bundle,partition,epoch):
    if partition not in ('validation','test'):
        raise ValueError('Only Val/Test may use this evaluator')
    if partition=='test' and (bundle._selection is None or epoch!=bundle._selection['selected_epoch']
            or model_hash(model)!=bundle._selection['model_state_hash']):
        raise RuntimeError('Test model is not the locked validation-selected checkpoint')
    was=model.training;before=model_hash(model);words=[];phones=[];seen=set();keys=set()
    devices=sorted({p.device.index for p in model.parameters() if p.is_cuda})
    try:
        with torch.random.fork_rng(devices=devices):
            model.eval()
            for raw in bundle.loader(partition):
                if seen.intersection(raw['utt_ids']):raise ValueError('Repeated evaluation utterance')
                seen.update(raw['utt_ids']);batch=bundle.prepare(raw,next(model.parameters()).device)
                out=model.forward_batch(batch);loss=WordClassLoss(bundle.config)(out,batch)
                phones.extend(phone_quality_records(out,batch,bundle.vocabulary))
                pred=loss['word_predictions'].cpu();truth=raw['targets']['word_scores_raw']
                for i,(uid,wid) in enumerate(raw['alignment']['word_keys']):
                    if (uid,wid) in keys:raise ValueError('Repeated evaluation word')
                    keys.add((uid,wid));row=dict(utt_id=uid,word_id=int(wid))
                    for h,name in enumerate(('accuracy','stress','total')):
                        row[name+'_prediction']=float(pred[i,h])*5
                        row[name+'_target']=float(truth[i,h])
                    words.append(row)
    finally:
        model.train(was)
    expected=bundle.expected['counts'][partition]
    if (len(seen),len(words),len(phones)) != (expected['utterances'],expected['words'],expected['phones']):
        raise ValueError('Incomplete '+partition+' population')
    if model_hash(model)!=before:raise RuntimeError('Evaluation changed model weights')
    ce=float(np.mean([r['phone_class_cross_entropy'] for r in phones]))
    agreement=float(np.mean([r['target_probability_'+str(r['predicted_class'])] for r in phones]))
    metrics=dict(partition=partition,checkpoint_epoch=epoch,n_utterances=len(seen),n_words=len(words),
        n_phones=len(phones),official_test=partition=='test',test_used_for_selection=False,
        word={h:regression([r[h+'_prediction'] for r in words],[r[h+'_target'] for r in words])
              for h in ('accuracy','stress','total')},
        classification=dict(n_phones=len(phones),cross_entropy=ce,expert_agreement_at_argmax=agreement),
        phone=phone_score_metrics_from_records(phones,class_head_enabled=True))
    metrics['word_loss_0_to_2']=sum(m['mse_0_to_2'] for m in metrics['word'].values())/3
    metrics['total_loss']=bundle.config.word_loss_weight*metrics['word_loss_0_to_2']+bundle.config.class_loss_weight*ce
    return metrics,words,phones


def log_metrics(label,metrics):
    print(label+' | '+' | '.join(f'{h} PCC={metrics["word"][h]["pcc"]} '
        f'MSE0-2={metrics["word"][h]["mse_0_to_2"]:.6f} MSE0-10={metrics["word"][h]["mse_0_to_10"]:.6f}'
        for h in ('accuracy','stress','total'))+
        f' | WordMSE={metrics["word_loss_0_to_2"]:.6f} | Phone PCC={metrics["phone"]["pcc"]}'
        f' MSE0-2={metrics["phone"]["mse_0_to_2"]} | Class CE={metrics["classification"]["cross_entropy"]:.6f}'
        f' | Total={metrics["total_loss"]:.6f}',flush=True)


def atomic_torch(path,payload):
    path=Path(path);temporary=path.with_suffix(path.suffix+'.partial')
    torch.save(payload,temporary);os.replace(temporary,path)


def rng_state():
    n=np.random.get_state()
    return dict(python=random.getstate(),numpy=dict(kind=n[0],keys=n[1].tolist(),pos=n[2],
        has_gauss=n[3],cached_gaussian=n[4]),torch=torch.get_rng_state(),
        cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])


def restore_rng(state):
    random.setstate(state['python']);n=state['numpy']
    np.random.set_state((n['kind'],np.array(n['keys'],dtype=np.uint32),n['pos'],n['has_gauss'],n['cached_gaussian']))
    torch.set_rng_state(state['torch'])
    if state['cuda']:torch.cuda.set_rng_state_all(state['cuda'])


def export_epoch(root,epoch,model,bundle,training,metrics,words,phones):
    root=Path(root);path=root/'epochs'/f'epoch_{epoch:03d}.zip';path.parent.mkdir(parents=True,exist_ok=True)
    memory=io.BytesIO();save_checkpoint(memory,model,bundle)
    payloads={'model.pt':memory.getvalue(),'training_metrics.json':json.dumps(training,allow_nan=False).encode(),
        'validation_metrics.json':json.dumps(metrics,allow_nan=False).encode(),
        'validation_word_predictions.csv':csv_bytes(words),'validation_phone_predictions.csv':csv_bytes(phones)}
    manifest=dict(schema=STUDY,epoch=epoch,partition='validation',
        files={k:hashlib.sha256(v).hexdigest() for k,v in payloads.items()})
    partial=path.with_suffix('.zip.partial')
    with zipfile.ZipFile(partial,'w',zipfile.ZIP_DEFLATED) as z:
        for name,value in payloads.items():z.writestr(name,value)
        z.writestr('manifest.json',json.dumps(manifest,allow_nan=False))
    with zipfile.ZipFile(partial) as z:
        if z.testzip() is not None:raise IOError('Epoch export CRC differs')
    os.replace(partial,path)
    return dict(epoch=epoch,path='epochs/'+path.name,sha256=sha256(path),bytes=path.stat().st_size,
        model_state_hash=model_hash(model),validation=metrics,training=training)


def load_epoch_model(root,entry,model,bundle):
    path=Path(root)/entry['path']
    if sha256(path)!=entry['sha256']:raise ValueError('Selected checkpoint archive changed')
    with zipfile.ZipFile(path) as z:
        load_checkpoint(io.BytesIO(z.read('model.pt')),model,bundle)
    if model_hash(model)!=entry['model_state_hash']:raise ValueError('Selected checkpoint weights changed')


def resume_snapshot(root,model,optimizer,bundle,state):
    atomic_torch(Path(root)/'resume.pt',dict(fingerprint=bundle.fingerprint,state=deepcopy(state),
        model=move(model.state_dict(),'cpu'),optimizer=move(optimizer.state_dict(),'cpu'),rng=rng_state()))


def restore_snapshot(root,model,optimizer,bundle,environment):
    payload=torch.load(Path(root)/'resume.pt',map_location='cpu',weights_only=True)
    if payload['fingerprint']!=bundle.fingerprint or payload['state']['environment']!=environment:
        raise ValueError('Resume source/config/data/environment differs; preserve run and use original environment')
    state=payload['state']
    if [e['epoch'] for e in state['entries']]!=list(range(1,state['completed_epochs']+1)):
        raise ValueError('Resume epoch sequence differs')
    for entry in state['entries']:
        path=Path(root)/entry['path']
        if sha256(path)!=entry['sha256']:raise ValueError('Saved epoch missing/corrupt')
    model.load_state_dict(payload['model'],strict=True);optimizer.load_state_dict(payload['optimizer'])
    restore_rng(payload['rng'])
    return state


def persist_history(root,state):
    root=Path(root)
    atomic_json(root/'progress.json',{k:v for k,v in state.items() if k!='entries'})
    atomic_json(root/'epoch_index.json',dict(schema=STUDY,partition='validation',epochs=state['entries']))
    atomic_json(root/'history.json',[dict(epoch=e['epoch'],training_batch_mean=e['training'],validation=e['validation']) for e in state['entries']])


def train_run(bundle,root,*,user_requested=False,training_step=None,evaluator=None,
              epoch_exporter=None,snapshot_restorer=None,checkpoint_callback=None):
    training_step = step if training_step is None else training_step
    evaluator = evaluate if evaluator is None else evaluator
    epoch_exporter = export_epoch if epoch_exporter is None else epoch_exporter
    snapshot_restorer = restore_snapshot if snapshot_restorer is None else snapshot_restorer
    if user_requested is not True:raise RuntimeError('Notebook execution must request training explicitly')
    require_colab_cuda();bundle.verify(strict=True)
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    claim(root/'contract.json',bundle.contract())
    if (root/'complete.json').exists():
        result=json.loads((root/'complete.json').read_text())
        if result['fingerprint']!=bundle.fingerprint:raise ValueError('Completed run differs')
        return result
    environment=dict(configure_environment(),gpu_name=torch.cuda.get_device_name())
    model=fresh_gpu(bundle);optimizer=make_optimizer(model,bundle)
    state=dict(status='RUNNING',fingerprint=bundle.fingerprint,completed_epochs=0,entries=[],
        optimizer_steps=0,training_seconds=0.,validation_seconds=0.,environment=environment,
        gpu=torch.cuda.get_device_name(),test_evaluations=0,resume_supported=True)
    try:
        if (root/'resume.pt').exists():
            state=snapshot_restorer(root,model,optimizer,bundle,environment)
            print('RESUME',bundle.case['case_id'],'after epoch',state['completed_epochs'],flush=True)
        persist_history(root,state)
        if checkpoint_callback is not None and state['completed_epochs']:
            checkpoint_callback(root,bundle,state)
        for epoch in range(state['completed_epochs']+1,51):
            started=time.perf_counter();losses=[]
            for raw in bundle.loader('train',epoch=epoch):
                losses.append(training_step(model,optimizer,bundle,raw));state['optimizer_steps']+=1
            state['training_seconds']+=time.perf_counter()-started
            training={k:sum(r[k] for r in losses)/len(losses) for k in losses[0]}
            started=time.perf_counter();metrics,words,phones=evaluator(model,bundle,'validation',epoch)
            state['validation_seconds']+=time.perf_counter()-started
            entry=epoch_exporter(root,epoch,model,bundle,training,metrics,words,phones)
            state['entries'].append(entry);state['completed_epochs']=epoch
            resume_snapshot(root,model,optimizer,bundle,state)
            persist_history(root,state)
            if checkpoint_callback is not None:checkpoint_callback(root,bundle,state)
            print(f'Epoch {epoch}/50 Train WordMSE={training["word_loss"]:.6f} CE={training["class_loss"]:.6f} Total={training["loss"]:.6f}',flush=True)
            if 'weighted_word_loss' in training:
                print('Train heads A/S/T:',*[f'{training[k]:.6f}' for k in
                    ('accuracy_loss','stress_loss','total_score_loss')],
                    '| weighted Word:',f'{training["weighted_word_loss"]:.6f}',flush=True)
                print('Validation weighted Word:',metrics['weighted_word_loss_0_to_2'],flush=True)
            log_metrics('Validation',metrics)
        lock=selection_lock(bundle,state['entries']);claim(root/'selection_lock.json',lock)
        best=best_entry(state['entries']);load_epoch_model(root,best,model,bundle)
        bundle.unlock_test(lock,state['entries'])
        if (root/'test_result.json').exists():
            saved=json.loads((root/'test_result.json').read_text())
            if saved['selection_lock']!=lock:raise ValueError('Saved Test evaluation belongs to another checkpoint')
            for name,expected in saved['files'].items():
                if sha256(root/name)!=expected:raise ValueError('Saved Test export differs')
            test=saved['metrics']
        else:
            test,words,phones=evaluator(model,bundle,'test',best['epoch'])
            (root/'test_word_predictions.csv').write_bytes(csv_bytes(words))
            (root/'test_phone_predictions.csv').write_bytes(csv_bytes(phones))
            atomic_json(root/'test_metrics.json',test)
            atomic_json(root/'test_result.json',dict(selection_lock=lock,metrics=test,
                files={n:sha256(root/n) for n in ('test_word_predictions.csv','test_phone_predictions.csv','test_metrics.json')}))
        result=dict(schema=STUDY,status='COMPLETE',fingerprint=bundle.fingerprint,case=bundle.case,
            dataset_profile=getattr(bundle,'dataset_profile','original13'),
            source_commit=bundle.source['git_commit'],completed_epochs=50,selected_epoch=best['epoch'],
            selection='minimum_validation_mean_word_mse',validation=best['validation'],test=test,
            test_evaluations=1,test_used_for_selection=False,optimizer_steps=state['optimizer_steps'],
            training_seconds=state['training_seconds'],validation_seconds=state['validation_seconds'],
            environment=environment,gpu=state['gpu'],resume_supported=True)
        atomic_json(root/'complete.json',result)
        state.update(status='COMPLETE',test_evaluations=1)
        atomic_json(root/'progress.json',{k:v for k,v in state.items() if k!='entries'})
        log_metrics('TEST selected epoch '+str(best['epoch']),test)
        return result
    except BaseException as error:
        atomic_json(root/'interrupted.json',dict(exception_type=type(error).__name__,
            resume_from='resume.pt; latest durable completed epoch',in_memory_epoch=state['completed_epochs']))
        raise
    finally:
        del model,optimizer
        torch.cuda.empty_cache()
