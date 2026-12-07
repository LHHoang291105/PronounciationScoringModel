"""Official Train2500 then one final-epoch Test2500 evaluation on Colab GPU."""
from datetime import datetime, timezone
import io
import json
from pathlib import Path
import shutil
import time
import uuid
import zipfile
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from old_gop_baseline.artifacts import atomic_json, canonical, claim, verify_data, sha256
from hierdrn.data.dataset import SpeechOceanNPZDataset
from hierdrn.data.phone_quality import PhoneQualityDataset, collate_quality
from hierdrn.experiments.gop_backbones import gop_backbone_config
from hierdrn.training.epoch_exports import phone_quality_records, csv_bytes
from hierdrn.training.official_protocol import STUDY, check_populations, regression
from hierdrn.training.reviewed_runtime import (
    configure_environment, move, source_identity, fresh_gpu, step, save_checkpoint,
    load_checkpoint, model_hash, require_colab_cuda,make_optimizer)
from hierdrn.training.word_class_loss import WordClassLoss


class OfficialBundle:
    def __init__(self, repo, data, backbone='BASELINE_LSTM', *, seed=42, run_name='',
                 word_loss_weight=1., class_loss_weight=1.):
        self.repo, self.root = Path(repo).resolve(), Path(data).resolve()
        self.backbone_id = backbone
        self.config = gop_backbone_config(backbone,seed=seed,epochs=50,run_name=run_name,
            word_loss_weight=word_loss_weight,class_loss_weight=class_loss_weight)
        self.expected = json.loads((self.repo/'configs/official_train_test/data_bundle.json').read_text())
        self.hashes = verify_data(self.root,self.expected)
        if sha256(self.root/'data_manifest.json') != self.expected['data_manifest_sha256']:
            raise ValueError('Official data manifest differs')
        original = json.loads((self.repo/'configs/reviewed/data_bundle.json').read_text())
        self.expected = dict(self.expected,source_files=list(dict.fromkeys(original['source_files']+[
            'src/hierdrn/training/official_runtime.py','src/hierdrn/training/official_protocol.py',
            'src/hierdrn/training/official_store.py','src/hierdrn/training/phone_display.py',
            'src/hierdrn/experiments/gop_backbones.py','scripts/build_official2500_package.py',
            'scripts/build_official2500_notebook.py','notebooks/HierDRN_Official_Train2500_Test2500.ipynb',
            'configs/official_train_test/data_bundle.json'])))
        self.source = source_identity(self.repo,self.expected)
        self.vocabulary = json.loads((self.root/'vocabulary.json').read_text())
        self.statistics = json.loads((self.root/'statistics.json').read_text())
        base = SpeechOceanNPZDataset(self.root/'data','train',expected_dimension=84)
        self.dataset = PhoneQualityDataset(base,self.root/'quality_train.json',self.vocabulary)
        if (len(self.dataset) != 2500 or len(self.vocabulary) != 43 or
                self.statistics['fit_partition'] != 'official_train' or
                self.statistics['fit_utterance_ids'] != sorted(base.utt_ids) or
                self.statistics['source_train_sha256'] != self.hashes['data/train.npz'] or
                tuple(self.statistics['feature_columns']) != base.feature_columns):
            raise ValueError('Official Train normalization or population differs')
        self._test_dataset = None

    def contract(self):
        return dict(schema=STUDY,study=STUDY,config=self.config.to_dict(),source=self.source,
            backbone=self.backbone_id,data_hashes=self.hashes,normalization='official_Train2500_only_float64_zscore',
            official_test=True,train_utterances=2500,test_utterances=2500,validation_utterances=0,
            checkpoint_selection='fixed_final_epoch_50_before_any_Test_evaluation',
            test_used_for_selection=False,phone_regression=False,pur=False,resume_supported=False)

    @property
    def fingerprint(self): return canonical(self.contract())

    def verify(self, strict=False):
        if verify_data(self.root,self.expected) != self.hashes:
            raise ValueError('Official input changed')
        if source_identity(self.repo,self.expected,strict) != self.source:
            raise ValueError('Source changed; use a fresh runtime')

    def model(self):
        from hierdrn.models.reviewed_model import make_reviewed_model
        return make_reviewed_model(self.config)[0]

    def loader(self, partition, epoch=1, batch_size=25, *, completed_epochs=0):
        if partition == 'train':
            data = self.dataset
            order = np.random.default_rng(np.random.SeedSequence([self.config.seed,epoch])).permutation(len(data))
            data = Subset(data,order.tolist())
        elif partition == 'test':
            if completed_epochs != 50 or epoch != 50:
                raise RuntimeError('Official Test is available only after all 50 training epochs')
            if self._test_dataset is None:
                base = SpeechOceanNPZDataset(self.root/'data','test',expected_dimension=84)
                check_populations(self.dataset.utt_ids,base.utt_ids)
                self._test_dataset = PhoneQualityDataset(base,self.root/'quality_test.json',self.vocabulary)
            data = self._test_dataset
        else: raise ValueError('Only official train/test are supported; no development Validation')
        return DataLoader(data,batch_size=batch_size,shuffle=False,num_workers=0,collate_fn=collate_quality,
            generator=torch.Generator().manual_seed(self.config.seed))

    def prepare(self, batch, device='cpu'):
        x=batch['inputs']['audio_features'];valid=batch['inputs']['phone_valid_mask']
        mean=x.new_tensor(self.statistics['mean'],dtype=torch.float64)
        scale=x.new_tensor(self.statistics['scale'],dtype=torch.float64)
        if tuple(batch['feature_columns']) != tuple(self.statistics['feature_columns']):
            raise ValueError('Feature order differs')
        normalized=((x.to(torch.float64)-mean)/scale).to(x.dtype).masked_fill(~valid[...,None],0)
        if not torch.isfinite(normalized).all(): raise ValueError('Nonfinite normalized features')
        result=dict(batch);result['inputs']=dict(batch['inputs'],audio_features=normalized)
        return move(result,device)


def cpu_smoke(bundle):
    """A Train-only forward/backward and checkpoint roundtrip; no optimizer."""
    bundle.verify(strict=True)
    raw=next(iter(bundle.loader('train',batch_size=2)));batch=bundle.prepare(raw)
    model=bundle.model().eval();before=model_hash(model)
    outputs=model.forward_batch(batch);loss=WordClassLoss(bundle.config)(outputs,batch)
    loss['loss'].backward()
    if not any(p.grad is not None for p in model.parameters()) or any(
        not torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None):
        raise RuntimeError('Invalid gradients')
    if model_hash(model)!=before: raise RuntimeError('CPU smoke changed weights')
    memory=io.BytesIO();save_checkpoint(memory,model,bundle);memory.seek(0)
    clone=bundle.model();load_checkpoint(memory,clone,bundle)
    if model_hash(clone)!=before: raise RuntimeError('Checkpoint roundtrip differs')
    rows=phone_quality_records(outputs,batch,bundle.vocabulary)
    return dict(status='PASS',partition='train_only',optimizer_updates=0,phone_rows=len(rows),
                fingerprint=bundle.fingerprint,parameters=sum(p.numel() for p in model.parameters()))


def gpu_smoke(bundle, *, user_requested=False):
    if not user_requested: raise RuntimeError('Explicit GPU smoke required')
    bundle.verify(strict=True);model=fresh_gpu(bundle);before=model_hash(model)
    optimizer=make_optimizer(model,bundle)
    losses=step(model,optimizer,bundle,next(iter(bundle.loader('train'))))
    if model_hash(model)==before:raise RuntimeError('Disposable GPU update had no effect')
    receipt=dict(status='PASS',fingerprint=bundle.fingerprint,partition='train_only',losses=losses)
    if hasattr(optimizer,'hierdrn_optimizer_record'):receipt['optimizer']=optimizer.hierdrn_optimizer_record
    del model,optimizer;torch.cuda.empty_cache()
    return receipt


@torch.no_grad()
def evaluate_final_test(model,bundle,completed_epochs):
    return evaluate_test(model,bundle,completed_epochs,epoch=50)


@torch.no_grad()
def evaluate_test(model,bundle,completed_epochs,*,epoch):
    """Evaluation preserves training mode, weights and random number streams."""
    was=model.training
    devices=sorted({p.device.index for p in model.parameters() if p.is_cuda})
    try:
        with torch.random.fork_rng(devices=devices):
            return _evaluate_test(model,bundle,completed_epochs,epoch=epoch)
    finally:
        model.train(was)


def _evaluate_test(model,bundle,completed_epochs,*,epoch):
    before=model_hash(model);model.eval();words=[];phones=[];seen=set();keys=set()
    ce_sum=agreement=0.;class_count=0
    for raw in bundle.loader('test',epoch=epoch,completed_epochs=completed_epochs):
        if seen.intersection(raw['utt_ids']):raise ValueError('Repeated Test utterance')
        seen.update(raw['utt_ids']);batch=bundle.prepare(raw,next(model.parameters()).device)
        out=model.forward_batch(batch);loss=WordClassLoss(bundle.config)(out,batch)
        phones.extend(phone_quality_records(out,batch,bundle.vocabulary))
        prediction=loss['word_predictions'].cpu();truth=raw['targets']['word_scores']
        for i,(uid,wid) in enumerate(raw['alignment']['word_keys']):
            if (uid,wid) in keys:raise ValueError('Repeated Test word')
            keys.add((uid,wid));row=dict(utt_id=uid,word_id=int(wid))
            for h,name in enumerate(('accuracy','stress','total')):
                row[name+'_prediction']=float(prediction[i,h])*5;row[name+'_target']=float(truth[i,h])*5
            words.append(row)
        count=loss['class_count']
        if count:
            ce_sum+=float(loss['class_loss'])*count
            valid=batch['targets']['phone_quality_valid'];q=batch['targets']['phone_quality_distribution'][valid]
            classes=out['phone_quality_logits'][valid].argmax(-1)
            agreement+=float(q.gather(-1,classes[:,None]).sum());class_count+=count
    expected=bundle.expected['counts']['test']
    if len(seen)!=expected['utterances'] or len(words)!=expected['words'] or len(phones)!=expected['phones']:
        raise ValueError('Incomplete official Test output')
    if bundle.config.use_class_head and class_count!=expected['phones']:raise ValueError('Incomplete Class Test population')
    if model_hash(model)!=before:raise RuntimeError('Test evaluation changed checkpoint weights')
    each_epoch=getattr(bundle,'test_each_epoch',False)
    metrics=dict(word={n:regression([r[n+'_prediction'] for r in words],[r[n+'_target'] for r in words])
        for n in ('accuracy','stress','total')},classification=dict(n_phones=class_count,
        cross_entropy=ce_sum/class_count if class_count else None,
        expert_agreement_at_argmax=agreement/class_count if class_count else None),
        n_utterances=len(seen),n_words=len(words),n_phones=len(phones),official_test=True,
        checkpoint_epoch=epoch,checkpoint_selection='per_metric_Test_catalog' if each_epoch else 'fixed_before_Test',
        test_used_for_selection=each_epoch)
    metrics['word_loss_0_to_2']=sum(m['mse_0_to_2'] for m in metrics['word'].values())/3
    from .phone_display import phone_score_metrics_from_records
    metrics['phone']=phone_score_metrics_from_records(phones,class_head_enabled=bundle.config.use_class_head)
    metrics['total_loss']=bundle.config.word_loss_weight*metrics['word_loss_0_to_2']+bundle.config.class_loss_weight*(metrics['classification']['cross_entropy'] or 0.)
    return metrics,words,phones


def train(bundle, output_root, receipt, *, user_requested=False, save_to_drive=True, export_zip=True):
    if not user_requested or receipt.get('status')!='PASS' or receipt.get('fingerprint')!=bundle.fingerprint:
        raise RuntimeError('Explicit training and matching GPU smoke PASS required')
    bundle.verify(strict=True);require_colab_cuda()
    output_root=Path(output_root)
    if not output_root.is_absolute():raise ValueError('Absolute output required')
    if save_to_drive and (not Path('/content/drive').is_mount() or not output_root.resolve().is_relative_to(Path('/content/drive/MyDrive'))):
        raise RuntimeError('Mounted MyDrive output required')
    selection=output_root/bundle.config.run_name/f'seed{bundle.config.seed}'
    claim(selection/'selection.json',dict(fingerprint=bundle.fingerprint))
    attempt=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_'+uuid.uuid4().hex[:8]
    local=Path('/content/hierdrn_official_attempts')/attempt;local.mkdir(parents=True,exist_ok=False)
    destination=selection/'attempts'/attempt;(local/'epochs').mkdir();(destination/'epochs').mkdir(parents=True)
    atomic_json(local/'contract.json',bundle.contract())
    shutil.copyfile(local/'contract.json',destination/'contract.json')
    model=fresh_gpu(bundle);optimizer=torch.optim.Adam(model.parameters(),lr=.001,weight_decay=0.)
    torch.cuda.reset_peak_memory_stats();history=[];epoch_index=[];started=time.perf_counter()
    training_finished_seconds=None
    state=dict(study=STUDY,status='INCOMPLETE',attempt=attempt,completed_epochs=0,planned_epochs=50,
        local_path=str(local),output=str(destination),selected_epoch=50,selection='fixed_final_epoch',
        official_test=True,test_evaluations=0,optimizer_steps=0,resume_supported=False,gpu=torch.cuda.get_device_name(),
        environment=configure_environment())
    def persist():
        elapsed=time.perf_counter()-started
        state['elapsed_seconds']=elapsed
        state['training_seconds']=elapsed if training_finished_seconds is None else training_finished_seconds
        state['peak_gpu_allocated_bytes']=torch.cuda.max_memory_allocated()
        for root in (local,destination):
            atomic_json(root/'run_manifest.json',state);atomic_json(root/'history.json',history)
            atomic_json(root/'epoch_index.json',dict(schema=STUDY,checkpoint_selection='fixed_epoch_50',
                test_used_for_selection=False,epochs=epoch_index))
    persist()
    try:
        for epoch in range(1,51):
            losses=[]
            for raw in bundle.loader('train',epoch=epoch):
                losses.append(step(model,optimizer,bundle,raw));state['optimizer_steps']+=1
            row=dict(epoch=epoch,partition='official_train',training_batch_mean={
                k:sum(r[k] for r in losses)/len(losses) for k in losses[0]})
            archive=local/'epochs'/f'epoch_{epoch:03d}.zip'
            # No Test labels or Test metrics are read in this loop.
            with io.BytesIO() as memory:
                save_checkpoint(memory,model,bundle);weight_bytes=memory.getvalue()
            payload=json.dumps(row,sort_keys=True,allow_nan=False).encode()
            with zipfile.ZipFile(archive,'x',zipfile.ZIP_DEFLATED) as z:
                z.writestr('model.pt',weight_bytes);z.writestr('training_metrics.json',payload)
            model_sha=__import__('hashlib').sha256(weight_bytes).hexdigest()
            entry=dict(epoch=epoch,path='epochs/'+archive.name,sha256=sha256(archive),bytes=archive.stat().st_size,
                model_member='model.pt',model_sha256=model_sha,training_metrics=row)
            shutil.copyfile(archive,destination/'epochs'/archive.name)
            if sha256(destination/'epochs'/archive.name)!=entry['sha256']:raise IOError('Checkpoint copy differs')
            epoch_index.append(entry);history.append(row);state['completed_epochs']=epoch;persist()
            print(f'Epoch {epoch}/50 Train Word MSE={row["training_batch_mean"]["word_loss"]:.6f}; Test not evaluated',flush=True)
        training_finished_seconds=time.perf_counter()-started
        state.update(status='TRAINING_COMPLETE',test_evaluations=1);persist()
        test_started=time.perf_counter()
        metrics,words,phones=evaluate_final_test(model,bundle,state['completed_epochs'])
        state['test_seconds']=time.perf_counter()-test_started
        for root in (local,destination):
            atomic_json(root/'test_metrics.json',metrics)
            (root/'test_word_predictions.csv').write_bytes(csv_bytes(words))
            (root/'test_phone_predictions.csv').write_bytes(csv_bytes(phones))
        state.update(status='COMPLETE',test_evaluations=1);persist()
        zip_path=None
        if export_zip:
            zip_path=destination/(bundle.config.run_name+'_official_run.zip')
            files={p.relative_to(local).as_posix():p for p in local.rglob('*') if p.is_file()}
            hashes={name:sha256(p) for name,p in files.items()}
            with zipfile.ZipFile(zip_path,'x',zipfile.ZIP_DEFLATED) as z:
                for name,p in sorted(files.items()):
                    if name.startswith('epochs/'):
                        info=zipfile.ZipInfo(name);info.compress_type=zipfile.ZIP_STORED
                        with z.open(info,'w',force_zip64=True) as target,p.open('rb') as source:shutil.copyfileobj(source,target)
                    else:z.write(p,name)
                z.writestr('artifact_manifest.json',json.dumps(dict(files=hashes),sort_keys=True))
        return dict(state,zip_path=str(zip_path) if zip_path else None)
    except BaseException as error:
        state.update(status='INCOMPLETE',exception_type=type(error).__name__);persist();raise
    finally:
        del model,optimizer;torch.cuda.empty_cache()
