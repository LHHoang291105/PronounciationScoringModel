"""Reuse the model/evaluator/exporters; isolate LR and two declared readouts."""
from copy import deepcopy
import json
from pathlib import Path
import time

import torch
from old_gop_baseline.artifacts import atomic_json, claim
from hierdrn.experiments.bilstm_lpr_lr_plan import STUDY,SELECTION,lr_at,schedule_state,best_entry
from . import validation13_runtime as base
from .epoch_archive_mirror import export_mirrored,restore_entries
from .github_store import digest
from .reviewed_runtime import move,model_hash
from .word_class_loss import WordClassLoss


def locks_for(bundle,entries):
    if len(entries)!=50:
        raise ValueError('Both Test readouts require all50 Val epochs')
    best=best_entry(entries)
    return {name:dict(schema=STUDY,fingerprint=bundle.fingerprint,completed_epochs=50,
        criterion=SELECTION if name=='best_val_stress_pcc' else 'fixed_epoch50',
        selected_epoch=e['epoch'],model_state_hash=e['model_state_hash'],
        epoch_archive_sha256=e['sha256'],test_used_for_selection=False)
        for name,e in (('best_val_stress_pcc',best),('epoch50',entries[-1]))}


def train_step(model,optimizer,bundle,raw,*,epoch,step):
    base.require_colab_cuda()
    if next(model.parameters()).device.type!='cuda':
        raise RuntimeError('No CPU optimizer updates')
    rate=lr_at(step,epoch)
    for group in optimizer.param_groups:group['lr']=rate
    model.train();optimizer.zero_grad(set_to_none=True)
    batch=bundle.prepare(raw,'cuda')
    result=WordClassLoss(bundle.config)(model.forward_batch(batch),batch)
    result['loss'].backward()
    grads=[p.grad for p in model.parameters() if p.grad is not None]
    if not grads or not all(torch.isfinite(g).all() for g in grads):
        raise RuntimeError('Nonfinite gradients')
    norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
    if not torch.isfinite(norm):raise RuntimeError('Nonfinite total gradient norm')
    optimizer.step()
    return dict(loss=float(result['loss'].detach()),word_loss=float(result['word_loss'].detach()),
                class_loss=float(result['class_loss'].detach()),lr=rate,gradient_norm=float(norm))


class TrainEvaluationView:
    """Adapt the existing audited global evaluator to Train, without changing it."""
    def __init__(self,bundle,epoch):
        self.bundle,self.epoch=bundle,epoch
        self.expected=dict(counts=dict(validation=bundle.expected['counts']['train']))
        self.config,self.vocabulary=bundle.config,bundle.vocabulary
    def loader(self,partition):
        if partition!='validation':raise ValueError('Train evaluation only')
        return self.bundle.loader('train',epoch=self.epoch)
    def prepare(self,*args):return self.bundle.prepare(*args)


def evaluate_train(model,bundle,epoch):
    metrics,_,_=base.evaluate(model,TrainEvaluationView(bundle,epoch),'validation',epoch)
    metrics.update(partition='train',official_test=False,test_used_for_selection=False)
    return metrics


def save_resume(root,model,optimizer,bundle,state):
    base.atomic_torch(Path(root)/'resume.pt',dict(schema=STUDY,fingerprint=bundle.fingerprint,
        state=deepcopy(state),schedule=schedule_state(state['optimizer_steps'],state['completed_epochs']),
        model=move(model.state_dict(),'cpu'),optimizer=move(optimizer.state_dict(),'cpu'),rng=base.rng_state()))


def restore_resume(root,model,optimizer,bundle,environment):
    payload=torch.load(Path(root)/'resume.pt',map_location='cpu',weights_only=True)
    state=payload['state']
    if (payload.get('schema')!=STUDY or payload['fingerprint']!=bundle.fingerprint
        or state['environment']!=environment or state['completed_epochs']!=len(state['entries'])
        or [e['epoch'] for e in state['entries']]!=list(range(1,state['completed_epochs']+1))
        or payload['schedule']!=schedule_state(state['optimizer_steps'],state['completed_epochs'])
        or (state['completed_epochs'] and state['optimizer_steps']!=sum(e['training']['batch_count'] for e in state['entries']))):
        raise ValueError('Resume source/environment/LR position differs; preserve files')
    restore_entries(root,state['entries'])
    model.load_state_dict(payload['model'],strict=True);optimizer.load_state_dict(payload['optimizer'])
    expected=payload['schedule']['last_used_lr']
    if expected is None:expected=.001
    if any(abs(g['lr']-expected)>1e-14 for g in optimizer.param_groups):
        raise ValueError('Restored Adam LR differs from durable schedule')
    base.restore_rng(payload['rng'])
    return state


def persist(root,state):
    root=Path(root)
    atomic_json(root/'progress.json',{k:v for k,v in state.items() if k!='entries'})
    atomic_json(root/'epoch_index.json',dict(schema=STUDY,epochs=state['entries']))
    atomic_json(root/'history.json',[dict(epoch=e['epoch'],training=e['training'],validation=e['validation']) for e in state['entries']])


def test_checkpoint(root,model,bundle,entry,lock,evaluator):
    root=Path(root);epoch=entry['epoch'];dest=root/'test'/f'epoch_{epoch:03d}';dest.mkdir(parents=True,exist_ok=True)
    receipt=dest/'receipt.json'
    identity={k:v for k,v in lock.items() if k!='criterion'}
    if receipt.exists():
        saved=json.loads(receipt.read_text())
        if saved['identity']!=identity or any(digest(dest/n)!=sha for n,sha in saved['files'].items()):
            raise ValueError('Saved Test readout differs; preserve files')
        return saved['metrics']
    base.load_epoch_model(root,entry,model,bundle)
    bundle._selection=dict(lock)
    metrics,words,phones=evaluator(model,bundle,'test',epoch)
    if model_hash(model)!=entry['model_state_hash'] or metrics['checkpoint_epoch']!=epoch:
        raise ValueError('Test did not use exact locked checkpoint')
    (dest/'word_predictions.csv').write_bytes(base.csv_bytes(words))
    (dest/'phone_predictions.csv').write_bytes(base.csv_bytes(phones))
    atomic_json(dest/'metrics.json',metrics)
    atomic_json(receipt,dict(identity=identity,metrics=metrics,
        files={n:digest(dest/n) for n in ('word_predictions.csv','phone_predictions.csv','metrics.json')}))
    return metrics


def train_run(bundle,root,*,user_requested=False,training_step=None,evaluator=None,
              train_evaluator=None,exporter=None):
    if user_requested is not True:raise RuntimeError('Run the Colab training cell explicitly')
    base.require_colab_cuda();bundle.verify(strict=True)
    training_step=training_step or train_step;evaluator=evaluator or base.evaluate
    train_evaluator=train_evaluator or evaluate_train;exporter=exporter or export_mirrored
    root=Path(root);root.mkdir(parents=True,exist_ok=True);claim(root/'contract.json',bundle.contract())
    if (root/'complete.json').exists():
        result=json.loads((root/'complete.json').read_text())
        if result['fingerprint']!=bundle.fingerprint:raise ValueError('Completed run source differs')
        return result
    has_resume=(root/'resume.pt').exists()
    if not has_resume and (any((root/n).exists() for n in ('progress.json','history.json','epoch_index.json')) or any((root/'epochs').glob('*.zip'))):
        raise RuntimeError('Missing resume checkpoint; refusing automatic restart from epoch1')
    environment=dict(base.configure_environment(),gpu_name=torch.cuda.get_device_name())
    model=base.fresh_gpu(bundle);optimizer=base.make_optimizer(model,bundle)
    state=dict(status='RUNNING',fingerprint=bundle.fingerprint,completed_epochs=0,optimizer_steps=0,
        entries=[],environment=environment,training_seconds=0.,evaluation_seconds=0.,resume_supported=True)
    try:
        if has_resume:
            state=restore_resume(root,model,optimizer,bundle,environment)
            print('RESUME after epoch',state['completed_epochs'],'| LR position',schedule_state(state['optimizer_steps'],state['completed_epochs']),flush=True)
        else:save_resume(root,model,optimizer,bundle,state)
        persist(root,state)
        for epoch in range(state['completed_epochs']+1,51):
            started=time.perf_counter();rows=[]
            for raw in bundle.loader('train',epoch=epoch):
                step=state['optimizer_steps']+1
                row=training_step(model,optimizer,bundle,raw,epoch=epoch,step=step)
                if abs(row['lr']-lr_at(step,epoch))>1e-14:raise ValueError('Applied LR differs from declared schedule')
                rows.append(row);state['optimizer_steps']=step
            if not rows:raise ValueError('Empty Train epoch')
            training={k:sum(r[k] for r in rows)/len(rows) for k in ('loss','word_loss','class_loss')}
            training.update(batch_count=len(rows),lr_first=rows[0]['lr'],lr_last=rows[-1]['lr'],
                gradient_norm_mean=sum(r['gradient_norm'] for r in rows)/len(rows),
                gradient_norm_max=max(r['gradient_norm'] for r in rows))
            state['training_seconds']+=time.perf_counter()-started;started=time.perf_counter()
            training['train_evaluation']=train_evaluator(model,bundle,epoch)
            metrics,words,phones=evaluator(model,bundle,'validation',epoch)
            state['evaluation_seconds']+=time.perf_counter()-started
            entry=exporter(root,epoch,model,bundle,training,metrics,words,phones)
            state['entries'].append(entry);state['completed_epochs']=epoch
            save_resume(root,model,optimizer,bundle,state);persist(root,state)
            print(f'Epoch {epoch}/50 | LR {training["lr_first"]:.9g} -> {training["lr_last"]:.9g} | Train loss={training["loss"]:.6f} | GradNormMax={training["gradient_norm_max"]:.6g}',flush=True)
            base.log_metrics('Train eval',training['train_evaluation']);base.log_metrics('Validation',metrics)
        locks=locks_for(bundle,state['entries']);claim(root/'selection_locks.json',locks)
        selections={}
        for label,lock in locks.items():
            entry=state['entries'][lock['selected_epoch']-1]
            test=test_checkpoint(root,model,bundle,entry,lock,evaluator)
            selections[label]=dict(epoch=entry['epoch'],validation=entry['validation'],test=test,
                output=f'test/epoch_{entry["epoch"]:03d}')
            base.log_metrics('TEST '+label+' epoch '+str(entry['epoch']),test)
        primary=selections['best_val_stress_pcc']
        result=dict(schema=STUDY,status='COMPLETE',fingerprint=bundle.fingerprint,case=bundle.case,
            source_commit=bundle.source['git_commit'],dataset_profile='stress_stratified_v2',
            completed_epochs=50,selected_epoch=primary['epoch'],selection=SELECTION,
            validation=primary['validation'],test=primary['test'],checkpoints=selections,
            test_evaluations=len({v['epoch'] for v in selections.values()}),test_used_for_selection=False,
            optimizer_steps=state['optimizer_steps'],lr_schedule=schedule_state(state['optimizer_steps'],50),
            environment=environment,gpu=environment['gpu_name'],training_seconds=state['training_seconds'],
            evaluation_seconds=state['evaluation_seconds'],resume_supported=True)
        atomic_json(root/'complete.json',result);state['status']='COMPLETE';persist(root,state)
        return result
    except BaseException as error:
        atomic_json(root/'interrupted.json',dict(exception_type=type(error).__name__,
            resume_from='latest durable completed epoch with Adam/RNG/LR position',
            in_memory_epoch=state['completed_epochs']))
        raise
    finally:
        del model,optimizer
        torch.cuda.empty_cache()
