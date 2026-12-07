"""Train2500/Test2500 after every epoch; Test selections are exploratory."""
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import shutil
import time
import uuid
import zipfile
import torch

from old_gop_baseline.artifacts import atomic_json, claim, sha256
from .official_runtime import OfficialBundle, evaluate_test
from .reviewed_runtime import (
    source_identity, require_colab_cuda, fresh_gpu, configure_environment, step, save_checkpoint,make_optimizer)
from .epoch_exports import csv_bytes

from .official_epoch_catalog import STUDY, build_catalog
SOURCE_TAG='hierdrn-official2500-eachtest-v1'


class EpochTestBundle(OfficialBundle):
    test_each_epoch=True

    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.expected['source_files'] += [
            'src/hierdrn/training/official_epoch_runtime.py',
            'src/hierdrn/training/official_epoch_catalog.py',
            'notebooks/HierDRN_Official2500_Test_EachEpoch.ipynb']
        self.source=source_identity(self.repo,self.expected)

    def contract(self):
        result=super().contract()
        result.update(schema=STUDY,study=STUDY,test_evaluation='after_every_completed_train_epoch',
            checkpoint_selection='epoch50_primary_plus_per_metric_Test_catalog',
            test_used_for_selection=True,test_used_for_training=False,
            selection_interpretation='Best on inspected Test; not an independent held-out best estimate')
        return result

    def loader(self,partition,epoch=1,batch_size=25,*,completed_epochs=0):
        if type(epoch) is not int or not 1<=epoch<=50:
            raise ValueError('Epoch must be an integer in 1..50')
        if partition=='test':
            if type(completed_epochs) is not int or completed_epochs!=epoch:
                raise RuntimeError('Test requires the matching completed training epoch')
            # Reuse the original Test dataset, order and collation. This mode
            # permits access at earlier epochs after its own completion gate.
            return super().loader('test',epoch=50,batch_size=batch_size,completed_epochs=50)
        return super().loader(partition,epoch=epoch,batch_size=batch_size)


def train(bundle,output_root,receipt,*,user_requested=False,save_to_drive=True,export_zip=True):
    if not user_requested or receipt.get('status')!='PASS' or receipt.get('fingerprint')!=bundle.fingerprint:
        raise RuntimeError('Explicit training and matching GPU smoke PASS required')
    if not bundle.test_each_epoch:raise ValueError('Expected an every-epoch Test bundle')
    bundle.verify(strict=True);require_colab_cuda()
    output_root=Path(output_root)
    if not output_root.is_absolute():raise ValueError('Absolute output required')
    if save_to_drive and (not Path('/content/drive').is_mount() or not output_root.resolve().is_relative_to(Path('/content/drive/MyDrive'))):
        raise RuntimeError('Mounted MyDrive output required')
    selection=output_root/bundle.config.run_name/f'seed{bundle.config.seed}'
    claim(selection/'selection.json',dict(fingerprint=bundle.fingerprint))
    attempt=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_'+uuid.uuid4().hex[:8]
    local=Path('/content/hierdrn_official_eachtest_attempts')/attempt
    local.mkdir(parents=True,exist_ok=False);(local/'epochs').mkdir()
    destination=selection/'attempts'/attempt;(destination/'epochs').mkdir(parents=True)
    for root in (local,destination):atomic_json(root/'contract.json',bundle.contract())
    model=fresh_gpu(bundle);optimizer=make_optimizer(model,bundle)
    torch.cuda.reset_peak_memory_stats();history=[];entries=[];started=time.perf_counter()
    state=dict(study=STUDY,status='INCOMPLETE',attempt=attempt,completed_epochs=0,planned_epochs=50,
        local_path=str(local),output=str(destination),selected_epoch=50,selection='epoch50_primary_and_Test_catalog',
        official_test=True,test_used_for_selection=True,test_used_for_training=False,test_evaluations=0,
        optimizer_steps=0,resume_supported=False,gpu=torch.cuda.get_device_name(),
        environment=configure_environment(),training_seconds=0.,test_seconds=0.)
    if hasattr(bundle,'optimizer_spec'):
        state['optimizer_spec']=bundle.optimizer_spec
        state['optimizer_parameter_groups']=optimizer.hierdrn_optimizer_record['groups']
    def persist():
        state['elapsed_seconds']=time.perf_counter()-started
        state['peak_gpu_allocated_bytes']=torch.cuda.max_memory_allocated()
        catalog=build_catalog(entries)
        for root in (local,destination):
            atomic_json(root/'run_manifest.json',state);atomic_json(root/'history.json',history)
            atomic_json(root/'epoch_index.json',dict(schema=STUDY,test_used_for_selection=True,epochs=entries))
            atomic_json(root/'epoch_catalog.json',catalog)
    persist()
    try:
        for epoch in range(1,51):
            training_started=time.perf_counter();losses=[]
            for raw in bundle.loader('train',epoch=epoch):
                losses.append(step(model,optimizer,bundle,raw));state['optimizer_steps']+=1
            state['training_seconds']+=time.perf_counter()-training_started
            row=dict(epoch=epoch,partition='official_train',training_batch_mean={
                k:sum(r[k] for r in losses)/len(losses) for k in losses[0]})
            if hasattr(bundle,'optimizer_spec'):row['optimizer_spec']=bundle.optimizer_spec
            # Test only follows the completed Train epoch. No backward/Adam
            # operation occurs during evaluation, and RNG state is restored.
            test_started=time.perf_counter()
            metrics,words,phones=evaluate_test(model,bundle,epoch,epoch=epoch)
            state['test_seconds']+=time.perf_counter()-test_started
            with io.BytesIO() as memory:
                save_checkpoint(memory,model,bundle);weights=memory.getvalue()
            payloads={'model.pt':weights,'training_metrics.json':json.dumps(row,allow_nan=False).encode(),
                'test_metrics.json':json.dumps(metrics,allow_nan=False).encode(),
                'test_word_predictions.csv':csv_bytes(words),'test_phone_predictions.csv':csv_bytes(phones)}
            manifest=dict(schema=STUDY,epoch=epoch,partition='official_test',
                files={n:hashlib.sha256(v).hexdigest() for n,v in payloads.items()})
            archive=local/'epochs'/f'epoch_{epoch:03d}.zip'
            with zipfile.ZipFile(archive,'x',zipfile.ZIP_DEFLATED) as z:
                for name,value in payloads.items():z.writestr(name,value)
                z.writestr('manifest.json',json.dumps(manifest,allow_nan=False))
            entry=dict(epoch=epoch,path='epochs/'+archive.name,sha256=sha256(archive),bytes=archive.stat().st_size,
                model_member='model.pt',model_sha256=manifest['files']['model.pt'],
                training_metrics=row,test_metrics=metrics)
            shutil.copyfile(archive,destination/'epochs'/archive.name)
            if sha256(destination/'epochs'/archive.name)!=entry['sha256']:raise IOError('Epoch copy differs')
            entries.append(entry);history.append(dict(row,test=metrics))
            state.update(completed_epochs=epoch,test_evaluations=epoch);persist()
            print(f'Epoch {epoch}/50 | Train WordMSE={row["training_batch_mean"]["word_loss"]:.6f} | '
                + ' | '.join(f'Test {h} PCC={metrics["word"][h]["pcc"]} MSE0-2={metrics["word"][h]["mse_0_to_2"]:.6f} MSE0-10={metrics["word"][h].get("mse_0_to_10")}'
                             for h in ('accuracy','stress','total'))
                + f' | Class CE={metrics["classification"]["cross_entropy"]}'
                + f' | Phone PCC={metrics.get("phone",{}).get("pcc")} MSE0-2={metrics.get("phone",{}).get("mse_0_to_2")}'
                + f' | Train CE={row["training_batch_mean"].get("class_loss")} Total={row["training_batch_mean"]["loss"]}'
                + f' | Test WordMSE={metrics.get("word_loss_0_to_2")} Total={metrics.get("total_loss")}'
                + (f' | AdamW lr={bundle.optimizer_spec["lr"]} WD={bundle.optimizer_spec["weight_decay"]}'
                    if hasattr(bundle,'optimizer_spec') else ''),flush=True)
        for root in (local,destination):
            atomic_json(root/'test_metrics.json',metrics)
            (root/'test_word_predictions.csv').write_bytes(payloads['test_word_predictions.csv'])
            (root/'test_phone_predictions.csv').write_bytes(payloads['test_phone_predictions.csv'])
        state['status']='COMPLETE';persist();zip_path=None
        if export_zip:
            zip_path=destination/(bundle.config.run_name+'_all_test_epochs.zip')
            files={p.relative_to(local).as_posix():p for p in local.rglob('*') if p.is_file()}
            with zipfile.ZipFile(zip_path,'x',zipfile.ZIP_DEFLATED) as z:
                for name,path in sorted(files.items()):
                    info=zipfile.ZipInfo(name);info.compress_type=zipfile.ZIP_STORED if name.startswith('epochs/') else zipfile.ZIP_DEFLATED
                    with z.open(info,'w',force_zip64=True) as target,path.open('rb') as source:shutil.copyfileobj(source,target)
                z.writestr('artifact_manifest.json',json.dumps(dict(files={n:sha256(p) for n,p in files.items()})))
        return dict(state,zip_path=str(zip_path) if zip_path else None)
    except BaseException as error:
        state.update(status='INCOMPLETE',exception_type=type(error).__name__);persist();raise
    finally:
        del model,optimizer;torch.cuda.empty_cache()
