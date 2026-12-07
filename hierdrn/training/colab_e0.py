"""Shared single-run GPU-only Colab runner, retaining the E0 entry point.

Importing this module does not train. Every optimizer path rejects Windows,
CPU and non-Colab execution. Exact resume is deliberately unsupported.
"""
from dataclasses import asdict
from datetime import datetime, timezone
import csv
import gc
import importlib.util
import io
import json
import logging
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import time
import traceback
import uuid

import numpy as np
import torch
from hierdrn.models.hierdrn_model import HierDRNModel
from hierdrn.training.losses import HierDRNSupervisedLoss
from hierdrn.training.checkpoint import save_checkpoint, load_checkpoint
from hierdrn.training.protocol import canonical_hash, is_better_checkpoint
from hierdrn.training.colab_runtime import atomic_json, atomic_bytes, verified_copy, audit_counts, verify_staged
from hierdrn.data.normalization import file_hash
from hierdrn.evaluation.metrics import WordMetricAccumulator, PhoneMetricAccumulator


def require_colab_gpu():
    if os.name=="nt":raise RuntimeError("Training/optimizer updates are disabled on Windows. Use Google Colab GPU.")
    try:colab_present=importlib.util.find_spec("google.colab") is not None
    except ModuleNotFoundError:colab_present=False
    if not colab_present:raise RuntimeError("This runner requires Google Colab; no CPU/local training fallback.")
    if not torch.cuda.is_available():raise RuntimeError("GPU unavailable. Select Runtime > Change runtime type > GPU.")
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG")!=":4096:8":
        raise RuntimeError("Set CUBLAS_WORKSPACE_CONFIG=:4096:8 before CUDA initialization; restart runtime if needed.")
    return torch.device("cuda")


def environment_info():
    device=require_colab_gpu()
    import matplotlib
    info=dict(python=sys.version,python_executable=sys.executable,platform=sys.platform,
        torch=torch.__version__,numpy=np.__version__,matplotlib=matplotlib.__version__,cuda_runtime=torch.version.cuda,
        gpu_name=torch.cuda.get_device_name(device),vram_bytes=torch.cuda.get_device_properties(device).total_memory,
        cudnn_version=torch.backends.cudnn.version(),deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
        cublas_workspace_config=os.environ.get("CUBLAS_WORKSPACE_CONFIG"),amp=False,model_dtype="float32")
    result=subprocess.run(["nvidia-smi"],capture_output=True,text=True,check=False)
    info["nvidia_smi"]=result.stdout if result.returncode==0 else result.stderr
    return info


def validate_environment():
    import re
    versions={"python":tuple(sys.version_info[:2])}
    for name,version in (("torch",torch.__version__),("numpy",np.__version__)):
        match=re.match(r"(\d+)\.(\d+)",version)
        if not match:raise RuntimeError("Cannot parse installed "+name+" version")
        versions[name]=tuple(map(int,match.groups()))
    if versions["python"]<(3,10) or versions["torch"]<(2,5) or versions["numpy"]<(1,24):
        raise RuntimeError("Need Python>=3.10,PyTorch>=2.5,NumPy>=1.24. No automatic environment changes were made.")
    if importlib.util.find_spec("matplotlib") is None:
        raise RuntimeError("Missing matplotlib; follow the separate dependency instructions before starting training.")
    return {k:".".join(map(str,v)) for k,v in versions.items()}


def seed_fresh(seed=42):
    require_colab_gpu()
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    torch.set_default_dtype(torch.float32);torch.set_default_device("cpu")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False


def model_hash(model):
    import hashlib
    digest=hashlib.sha256()
    for name,value in model.state_dict().items():
        digest.update(name.encode());digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def fresh_model(bundle):
    device=require_colab_gpu();seed_fresh(getattr(bundle,"seed",42))
    if hasattr(bundle,"make_model"):return bundle.make_model().float().to(device)
    if bundle.model_config.stress.active or bundle.protocol.primary_loss.phone_weight!=1:
        raise RuntimeError("Only frozen E0 with the primary multitask loss is allowed")
    model=HierDRNModel.from_config(bundle.model_config).float().to(device)
    return model


def make_optimizer(model,bundle):
    require_colab_gpu()
    if not next(model.parameters()).is_cuda:raise RuntimeError("Optimizer requires the disposable/official CUDA model")
    p=bundle.protocol.training
    return torch.optim.Adam(model.parameters(),lr=p.learning_rate,betas=p.betas,eps=p.optimizer_epsilon,weight_decay=p.weight_decay)


def gpu_step(model,optimizer,bundle,raw_batch):
    device=require_colab_gpu()
    if not next(model.parameters()).is_cuda:raise RuntimeError("No CPU optimizer updates")
    batch=bundle.prepare(raw_batch,device);model.train();optimizer.zero_grad(set_to_none=True)
    output=model.forward_batch(batch);result=HierDRNSupervisedLoss(bundle.protocol.primary_loss)(output,batch)
    result["loss"].backward()
    for name in ("input_encoder","phoneme_level","phoneme_unit_cga","word_level","phn_score_head"):
        gradients=[p.grad for p in getattr(model,name).parameters() if p.grad is not None]
        if not gradients or not all(torch.isfinite(g).all() for g in gradients):raise RuntimeError("Missing/nonfinite gradient:"+name)
    for name in ("pred_I","pred_R","pred_T"):
        grad=getattr(model.word_level,name).weight.grad
        if grad is None or not torch.isfinite(grad).all():raise RuntimeError("Invalid word-head gradient:"+name)
    norm=torch.nn.utils.clip_grad_norm_(model.parameters(),bundle.protocol.training.gradient_clip_norm,error_if_nonfinite=True)
    phone_gradient=float(model.phn_score_head.weight.grad.abs().sum())
    word_gradients={name:float(getattr(model.word_level,name).weight.grad.abs().sum()) for name in ("pred_I","pred_R","pred_T")}
    auxiliary_gradients={}
    for name in ("stress_adapter","reference_embedding"):
        branch=getattr(model.input_encoder,name,None)
        if branch is not None:
            gradients=[p.grad for p in branch.parameters() if p.grad is not None]
            if not gradients or not all(torch.isfinite(g).all() for g in gradients):raise RuntimeError("Invalid auxiliary gradient:"+name)
            auxiliary_gradients[name]=sum(float(g.abs().sum()) for g in gradients)
    optimizer.step()  # Reached only after Colab/CUDA/platform guards above.
    return dict(loss=float(result["loss"].detach()),word_loss=float(result["word_loss"].detach()),
        phone_loss=float(result["phone_loss"].detach()),word_records=result["word_records"],
        word_label_count=result["word_label_count"],phone_records=result["phone_label_count"],gradient_norm=float(norm),
        phone_head_gradient_l1=phone_gradient,word_head_gradients_l1=word_gradients,auxiliary_gradients_l1=auxiliary_gradients)


def unified_metric_report(metrics):
    """Add explicit word-MSE scales without changing the legacy metric schema."""
    result=json.loads(json.dumps(metrics,allow_nan=False))
    for row in result['word']['heads'].values():
        mse=None if row['rmse'] is None else row['rmse']**2
        row.update(mse_0_to_10=mse,mse_0_to_2=None if mse is None else mse/25)
    return result


def evaluate(model,bundle,*,max_batches=None,include_phone_records=False):
    device=require_colab_gpu();before=model_hash(model);was_training=model.training
    words,phones=WordMetricAccumulator(),PhoneMetricAccumulator();seen=set()
    try:
        model.eval()
        with torch.no_grad():
            for number,raw in enumerate(bundle.loader("validation")):
                if max_batches is not None and number>=max_batches:break
                current=set(raw["utt_ids"])
                if current&seen or current-set(bundle.split["validation"]):raise RuntimeError("Validation identity mismatch")
                seen.update(current);batch=bundle.prepare(raw,device);out=model.forward_batch(batch)
                words.add(out,batch);phones.add(out,batch)
    finally:model.train(was_training)
    if before!=model_hash(model):raise RuntimeError("Validation changed model weights")
    result=dict(word=words.compute(),phone=phones.compute(),utterances=len(seen))
    if max_batches is None:
        if seen!=set(bundle.split["validation"]) or result["word"]["word_records"]!=3187 or result["phone"]["n_phones"]!=9459:
            raise RuntimeError("Validation must contain500utterances/3187words/9459phones")
        _,expected=audit_counts(bundle)
        actual=tuple((r["utt_id"],r["word_id"]) for r in words.records)
        if actual!=expected["validation"]:raise RuntimeError("Validation word order differs from frozen IDs")
        stress=[r["targets"][1] for r in words.records]
        if stress.count(5.)!=25 or stress.count(10.)!=3162:raise RuntimeError("Validation stress distribution changed")
    values=np.array([r["predictions"] for r in words.records],dtype=float)
    result["prediction_distribution"]={name:dict(min=float(values[:,i].min()),max=float(values[:,i].max()),
        mean=float(values[:,i].mean()),std=float(values[:,i].std()),q05=float(np.quantile(values[:,i],.05)),
        q50=float(np.quantile(values[:,i],.5)),q95=float(np.quantile(values[:,i],.95))) for i,name in enumerate(("accuracy","stress","total"))}
    if include_phone_records:return unified_metric_report(result),words.records,phones.records
    return result,words.records


def run_disposable_smoke(bundle,*,max_updates=2):
    require_colab_gpu();validate_environment()
    if type(max_updates) is not int or not 1<=max_updates<=2:raise ValueError("Disposable smoke permits1or2updates only")
    model=optimizer=replica=memory=None
    try:
        model=fresh_model(bundle);optimizer=make_optimizer(model,bundle);initial=model_hash(model);steps=[]
        initial_ids=bundle.dataset.utt_ids
        for number,raw in enumerate(bundle.loader("train")):
            if number>=max_updates:break
            steps.append(gpu_step(model,optimizer,bundle,raw))
            if steps[-1]["phone_head_gradient_l1"]<=0 or not all(v>0 for v in steps[-1]["word_head_gradients_l1"].values()):
                raise RuntimeError("Disposable smoke head gradients are zero")
        if model_hash(model)==initial:raise RuntimeError("Disposable optimizer did not update weights")
        memory=io.BytesIO();save_checkpoint(memory,model,bundle.model_config,bundle.checkpoint_contract());memory.seek(0)
        replica=HierDRNModel.from_config(bundle.model_config).to("cuda")
        load_checkpoint(memory,replica,bundle.model_config,bundle.checkpoint_contract())
        if model_hash(replica)!=model_hash(model):raise RuntimeError("Smoke checkpoint round-trip failed")
        validation,_=evaluate(model,bundle,max_batches=1)
        if bundle.dataset.utt_ids!=initial_ids:raise RuntimeError("Smoke lost dataset records")
        receipt=dict(status="PASS",optimizer_updates=len(steps),steps=steps,
            validation_utterances_checked=validation["utterances"],checkpoint_storage="BytesIO only",
            validation_weights_unchanged=True,disposable_model_discarded=True,
            bundle_fingerprint=getattr(bundle,"fingerprint",canonical_hash(bundle.hashes)),resume_supported=False)
    finally:
        del model,optimizer,replica,memory;gc.collect();torch.cuda.empty_cache()
    return receipt


def write_csv(path,rows,columns):
    stream=io.StringIO(newline="");writer=csv.DictWriter(stream,fieldnames=columns)
    writer.writeheader();writer.writerows(rows);atomic_bytes(path,stream.getvalue().encode("utf8"))


def predictions_csv(path,records):
    columns=["utt_id","word_id"]+[f"word_{head}_{kind}" for kind in ("prediction","target") for head in ("accuracy","stress","total")]
    rows=[]
    for row in records:
        item=dict(utt_id=row["utt_id"],word_id=row["word_id"])
        for kind,key in (("prediction","predictions"),("target","targets")):
            item.update({f"word_{head}_{kind}":row[key][i] for i,head in enumerate(("accuracy","stress","total"))})
        rows.append(item)
    write_csv(path,rows,columns)


def phone_predictions_csv(path,records):
    columns=['utt_id','phone_position','word_id','phone_id',
             'phone_accuracy_prediction','phone_accuracy_target']
    rows=[dict(utt_id=r['utt_id'],phone_position=r['phone_position'],word_id=r['word_id'],
               phone_id=r['phone_id'],phone_accuracy_prediction=r['prediction'],
               phone_accuracy_target=r['target']) for r in records]
    write_csv(path,rows,columns)


def learning_curves(path,history):
    if not history:return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    epochs=[r["epoch"] for r in history];figure,axes=plt.subplots(1,2,figsize=(11,4))
    for key in ("train_loss","train_word_loss","train_phone_loss"):axes[0].plot(epochs,[r[key] for r in history],label=key)
    axes[0].set(xlabel="Completed epoch",ylabel="Global masked MSE",title="Actual controlled training history");axes[0].legend()
    axes[1].plot(epochs,[np.nan if r["validation_word_stress_pcc"] is None else r["validation_word_stress_pcc"] for r in history],label="Validation Stress PCC")
    axes[1].set(xlabel="Completed epoch",ylabel="Word-token PCC",title="Actual Validation history");axes[1].legend()
    figure.tight_layout();buffer=io.BytesIO();figure.savefig(buffer,format="png",dpi=300);plt.close(figure)
    atomic_bytes(path,buffer.getvalue())


def summary_vi(local):
    local=Path(local);manifest=json.loads((local/"run_manifest.json").read_text(encoding='utf8'))
    metrics=json.loads((local/"final_metrics.json").read_text(encoding='utf8')) if (local/"final_metrics.json").exists() else {}
    best=json.loads((local/"best_checkpoint_metadata.json").read_text(encoding='utf8')) if (local/"best_checkpoint_metadata.json").exists() else {}
    if manifest.get('schema_version')==2:
        rows=['| Nhiệm vụ | PCC | MAE | RMSE | MSE gốc | MSE word0–2 |',
              '|---|---:|---:|---:|---:|---:|']
        def fmt(value):return 'undefined' if value is None else f'{value:.6f}'
        for head,r in metrics.get('word',{}).get('heads',{}).items():
            mse=None if r['rmse'] is None else r['rmse']**2
            rows.append(f"| Word {head} | {fmt(r['pcc'])} | {fmt(r['mae'])} | {fmt(r['rmse'])} | {fmt(mse)} | {fmt(None if mse is None else mse/25)} |")
        phone=metrics.get('phone')
        if phone:
            rows.append(f"| Phone accuracy 0–2 | {fmt(phone['pcc'])} | {fmt(phone['mae'])} | {fmt(phone['rmse'])} | {fmt(phone['mse'])} | — |")
        effective=manifest['effective_configuration']
        text=(f"# {manifest['condition']} seed{manifest['seed']}\n\n"
              f"Tên output: {manifest['output_policy']['run_name']}. Trạng thái: **{manifest['status']}**.\n\n"
              f"Architecture: {effective['architecture']}. Feature policy: {effective['feature']}.\n\n"
              f"GPU: {manifest.get('gpu_name')}. Epoch: {manifest['completed_epochs']}/50; "
              f"best epoch theo Validation Word Stress PCC: {best.get('epoch')}.\n\n"
              +'\n'.join(rows)+'\n\n'
              f"Word tokens: {metrics.get('word',{}).get('word_records')}; phones: {phone.get('n_phones') if phone else None}. "
              "Tất cả metrics chính thuộc cùng checkpoint được chọn theo Stress PCC.\n\n"
              f"Output: {manifest['drive_output']}. Attempt: {manifest['attempt_id']}.\n\n"
              "INCOMPLETE không phải hoàn thành50epochs. Không resume model-only với Adam mới. "
              "Cần đủ seeds và cùng contract để so sánh.\n")
        atomic_bytes(local/'summary_vi.md',text.encode('utf8'))
        return
    text=(f"# {manifest.get('condition','E0')} seed{manifest.get('seed',42)} — kết quả thực tế\n\nTrạng thái: **{manifest['status']}**.\n\n"
        f"GPU: {manifest.get('gpu_name')}. Epoch hoàn thành: {manifest['completed_epochs']}/50. "
        f"Best epoch: {best.get('epoch')}.\n\n"
        f"Validation Word Stress PCC: {metrics.get('word',{}).get('heads',{}).get('stress',{}).get('pcc')}. "
        f"MAE/RMSE: {metrics.get('word',{}).get('heads',{}).get('stress',{}).get('mae')} / "
        f"{metrics.get('word',{}).get('heads',{}).get('stress',{}).get('rmse')}.\n\n"
        f"Unique Validation words: {metrics.get('word',{}).get('word_records')}. "
        "Frozen stress targets: 25 score5,3162 score10. Prediction distributions: final_metrics.json.\n\n"
        f"Thời gian training thực tế: {manifest.get('training_seconds',0):.2f}s. "
        f"Peak GPU allocated bytes: {manifest.get('peak_gpu_memory_bytes')}.\n\n"
        f"Drive output: {manifest.get('drive_output')}. Attempt: {manifest['attempt_id']}.\n\n"
        "Một run đơn lẻ chưa cho phép xếp hạng conditions hoặc chọn best seed. INCOMPLETE không phải hoàn thành50epochs. "
        "Checkpoint model-only không được resume bằng Adam mới; chỉ rerun fresh cùng seed đã chọn.\n")
    atomic_bytes(local/"summary_vi.md",text.encode("utf8"))


def export_attempt(local,output_base,tag):
    """Commit a verified immutable snapshot first, then publish convenience files."""
    local,output_base=Path(local),Path(output_base)
    manifest=json.loads((local/"run_manifest.json").read_text())
    snapshot=output_base/"attempts"/manifest["attempt_id"]/"snapshots"/tag
    files=[p for p in local.iterdir() if p.is_file() and not p.name.endswith(".partial")]
    if (local/"best_checkpoint_metadata.json").exists():
        metadata=json.loads((local/"best_checkpoint_metadata.json").read_text())
        if metadata.get("epoch") is not None and (file_hash(local/"best_model.pt")!=metadata["checkpoint_sha256"]
                or file_hash(local/"validation_predictions_best.csv")!=metadata["predictions_sha256"]):
            raise IOError("Best-checkpoint group inconsistent; retain previous committed Drive snapshot")
    expected={p.name:file_hash(p) for p in files}
    commit=snapshot/"snapshot_manifest.json"
    if commit.exists():
        saved=json.loads(commit.read_text())
        if saved["files"]!=expected:raise FileExistsError("Cannot overwrite a committed attempt snapshot")
    else:
        for source in files:verified_copy(source,snapshot/source.name)
        atomic_json(commit,dict(attempt_id=manifest["attempt_id"],status=manifest["status"],files=expected))
    for name,digest in expected.items():
        if file_hash(snapshot/name)!=digest:raise IOError("Committed snapshot integrity mismatch")
    # A terminated copy can leave root aliases mixed; snapshot_manifest is the
    # recoverable commit and is never overwritten. latest_snapshot is published last.
    for name in sorted(expected,key=lambda n:n=="run_manifest.json"):
        verified_copy(snapshot/name,output_base/name)
    atomic_json(output_base/"latest_snapshot.json",dict(path=str(snapshot),files=expected,attempt_id=manifest["attempt_id"]))
    if any(file_hash(output_base/name)!=digest for name,digest in expected.items()):raise IOError("Final Drive alias integrity mismatch")
    return str(snapshot)


def _publish_attempt(bundle,local,output_base,tag):
    if hasattr(bundle,'publish_attempt'):
        return bundle.publish_attempt(local,output_base,tag)
    return export_attempt(local,output_base,tag)


def run_e0_training(bundle,output_base,smoke_receipt,*,user_requested=False,allow_fresh_retry=False):
    require_colab_gpu();validate_environment()
    verified=bundle.verify() if hasattr(bundle,"verify") else verify_staged(bundle.root)
    if verified!=bundle.hashes:raise RuntimeError("Staged source/data changed after inspection")
    if not user_requested:raise RuntimeError("Official training requires explicit user execution of notebook cell8")
    if hasattr(bundle,'assert_training_ready'):bundle.assert_training_ready(user_requested)
    if (smoke_receipt.get("status")!="PASS" or not smoke_receipt.get("disposable_model_discarded")
            or smoke_receipt.get("bundle_fingerprint")!=getattr(bundle,"fingerprint",canonical_hash(bundle.hashes))):
        raise RuntimeError("Run and discard the GPU disposable smoke before official training")
    output_base=Path(output_base)
    if hasattr(bundle,'prepare_output'):bundle.prepare_output(output_base)
    previous=output_base/"run_manifest.json"
    if previous.exists() and not hasattr(bundle,'publish_attempt'):
        old=json.loads(previous.read_text())
        if old["status"]=="COMPLETE":raise FileExistsError("Completed run exists; preserve it and choose another explicit output folder for a new attempt")
        if not allow_fresh_retry:raise RuntimeError("Existing incomplete attempt: confirm a fresh rerun with the selected seed,never model-only resume")
    counts,keys=audit_counts(bundle)
    condition=getattr(bundle,"condition","E0");seed=getattr(bundle,"seed",42)
    run_name=getattr(bundle,"run_name","E0_seed42")
    attempt=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")+"_"+uuid.uuid4().hex[:8]
    if hasattr(bundle,'create_attempt_workspace'):
        local=bundle.create_attempt_workspace(attempt)
    else:
        local=bundle.root/"runs"/run_name/attempt;local.mkdir(parents=True,exist_ok=False)
    log=logging.getLogger("hierdrn_"+attempt);log.setLevel(logging.INFO);log.propagate=False
    handler=logging.FileHandler(local/"training.log",encoding="utf8");log.addHandler(handler)
    stream=logging.StreamHandler();log.addHandler(stream)
    model=fresh_model(bundle);optimizer=make_optimizer(model,bundle)
    env=environment_info();atomic_json(local/"environment_info.json",env)
    atomic_json(local/"validation_count_audit.json",dict(expected=counts,official_test_opened=False))
    state=dict(status="INCOMPLETE",activity="RUNNING",attempt_id=attempt,condition=condition,seed=seed,
        completed_epochs=0,planned_epochs=50,optimizer_steps=0,training_seconds=0.,gpu_name=env["gpu_name"],
        drive_output=str(output_base),resume_supported=False,fresh_initialization=True,initial_model_sha256=model_hash(model),
        runtime_mapping=bundle.runtime_mapping,frozen_input_hashes=bundle.hashes,
        frozen_protocol_sha256=bundle.roles["protocol"]["sha256"],checkpoint_contract=bundle.checkpoint_contract())
    state.update(architecture_variant=getattr(bundle.model_config,'architecture_variant','unified_v2'),
        model_config=json.loads(bundle.model_config.to_json()),parameter_count=sum(p.numel() for p in model.parameters()),
        initialization_audit=getattr(bundle,"initialization_audit",None))
    if hasattr(bundle,'run_metadata'):state.update(bundle.run_metadata())
    atomic_json(local/"model_configuration.json",dict(model_config=state["model_config"],condition=condition,seed=seed,
        architecture_variant=state["architecture_variant"],initialization_audit=state["initialization_audit"]))
    atomic_json(local/"run_manifest.json",state)
    history=[];best_pcc=best_epoch=None;best_metrics=None;best_records=None;wall_start=time.perf_counter()
    columns=["epoch","train_loss","train_word_loss","train_phone_loss","train_word_records","train_phone_records",
        "validation_word_stress_pcc","validation_word_stress_mae","validation_word_stress_rmse",
        "validation_word_stress_pcc_defined","validation_word_stress_pcc_undefined_reason",
        "validation_word_accuracy_pcc","validation_word_total_pcc","validation_phone_pcc","validation_phone_mse",
        "train_seconds","validation_seconds"]
    write_csv(local/"training_history.csv",history,columns);summary_vi(local)
    try:
        _publish_attempt(bundle,local,output_base,"start")
        torch.cuda.reset_peak_memory_stats()
        for epoch in range(1,bundle.protocol.training.max_epochs+1):
            seen=set();word_keys=set();word_sum=phone_sum=0.;word_labels=phone_labels=word_count=0
            torch.cuda.synchronize();started=time.perf_counter()
            for raw in bundle.loader("train",epoch=epoch):
                ids=set(raw["utt_ids"])
                if ids&seen or ids-set(bundle.split["train"]):raise RuntimeError("Training utterance repeated/outside frozen split")
                seen.update(ids);new=set(raw["alignment"]["word_keys"])
                if new&word_keys:raise RuntimeError("Word counted twice in training epoch")
                word_keys.update(new);result=gpu_step(model,optimizer,bundle,raw)
                word_sum+=result["word_loss"]*result["word_label_count"];word_labels+=result["word_label_count"]
                phone_sum+=result["phone_loss"]*result["phone_records"];phone_labels+=result["phone_records"]
                word_count+=result["word_records"];state["optimizer_steps"]+=1
            torch.cuda.synchronize();train_seconds=time.perf_counter()-started
            if (seen!=set(bundle.split["train"]) or word_keys!=set(keys["train"])
                    or word_count!=12662 or phone_labels!=37617):raise RuntimeError("Incomplete training epoch population")
            validation_start=time.perf_counter()
            if hasattr(bundle,'publish_attempt'):
                metrics,records,phone_records=evaluate(model,bundle,include_phone_records=True)
            else:
                metrics,records=evaluate(model,bundle);phone_records=None
            torch.cuda.synchronize();validation_seconds=time.perf_counter()-validation_start
            stress=metrics["word"]["heads"]["stress"];candidate=stress["pcc"]
            row=dict(epoch=epoch,train_word_loss=word_sum/word_labels,train_phone_loss=phone_sum/phone_labels,
                train_loss=word_sum/word_labels+phone_sum/phone_labels,train_word_records=word_count,train_phone_records=phone_labels,
                validation_word_stress_pcc=candidate,validation_word_stress_mae=stress["mae"],validation_word_stress_rmse=stress["rmse"],
                validation_word_stress_pcc_defined=stress["pcc_defined"],
                validation_word_stress_pcc_undefined_reason=stress["undefined_reason"],
                validation_word_accuracy_pcc=metrics["word"]["heads"]["accuracy"]["pcc"],
                validation_word_total_pcc=metrics["word"]["heads"]["total"]["pcc"],
                validation_phone_pcc=metrics["phone"]["pcc"],validation_phone_mse=metrics["phone"]["mse"],
                train_seconds=train_seconds,validation_seconds=validation_seconds)
            history.append(row)
            if is_better_checkpoint(candidate,epoch,best_pcc,best_epoch):
                temp=local/"best_model.pt.partial"
                save_checkpoint(temp,model,bundle.model_config,bundle.checkpoint_contract());os.replace(temp,local/"best_model.pt")
                predictions_csv(local/"validation_predictions_best.csv",records)
                if phone_records is not None:
                    phone_predictions_csv(local/'validation_phone_predictions_best.csv',phone_records)
                best_pcc,best_epoch,best_metrics,best_records=candidate,epoch,metrics,records
                metadata=dict(epoch=epoch,selection_metric="validation_word_stress_pcc",
                    selection_value=candidate,checkpoint_sha256=file_hash(local/"best_model.pt"),
                    predictions_sha256=file_hash(local/"validation_predictions_best.csv"),contract=bundle.checkpoint_contract())
                if phone_records is not None:
                    metadata['phone_predictions_sha256']=file_hash(local/'validation_phone_predictions_best.csv')
                atomic_json(local/'best_checkpoint_metadata.json',metadata)
                atomic_json(local/"final_metrics.json",dict(**metrics,best_epoch=best_epoch,condition=condition,seed=seed,
                    target_stress_score_counts=counts["validation"]["stress_score_counts"],interpretation="Best eligible Validation checkpoint for this single condition/seed"))
            state.update(completed_epochs=epoch,training_seconds=state["training_seconds"]+train_seconds,
                best_epoch=best_epoch,best_validation_word_stress_pcc=best_pcc,
                peak_gpu_memory_bytes=torch.cuda.max_memory_allocated(),wall_seconds_before_latest_export=time.perf_counter()-wall_start)
            if hasattr(bundle,'publish_attempt'):state['peak_gpu_reserved_bytes']=torch.cuda.max_memory_reserved()
            write_csv(local/"training_history.csv",history,columns);learning_curves(local/"learning_curves.png",history)
            atomic_json(local/"run_manifest.json",state);summary_vi(local)
            log.info("Epoch %d/50 train=%.6f word=%.6f phone=%.6f val_stress_pcc=%s MAE=%s RMSE=%s undefined_reason=%s words=3187",epoch,row["train_loss"],row["train_word_loss"],row["train_phone_loss"],candidate,stress["mae"],stress["rmse"],stress["undefined_reason"])
            handler.flush();_publish_attempt(bundle,local,output_base,f"epoch_{epoch:03d}")
        state.update(status="COMPLETE" if best_epoch is not None else "INVALID",activity="FINISHED")
        if best_epoch is None:
            atomic_json(local/"best_checkpoint_metadata.json",dict(epoch=None,reason="No eligible Validation PCC across50epochs"))
            atomic_json(local/"final_metrics.json",dict(status="INVALID",reason="No eligible checkpoint",completed_epochs=50))
        atomic_json(local/"run_manifest.json",state);summary_vi(local);handler.flush()
        _publish_attempt(bundle,local,output_base,"final")
    except BaseException as error:
        if hasattr(bundle,'publish_attempt') and state['status'] in ('COMPLETE','INVALID'):
            # The final training state is already fixed. A storage/ZIP/pointer
            # failure must not mutate a potentially finalized snapshot's sources.
            # An explicit manual export can retry those same bytes safely.
            raise RuntimeError('All epochs finished but V2 publication failed; preserve local files and retry manual export') from error
        state.update(status="INCOMPLETE",activity="INTERRUPTED",error_type=type(error).__name__,error=str(error))
        log.error("INCOMPLETE; no exact resume available\n%s",traceback.format_exc())
        atomic_json(local/"run_manifest.json",state);summary_vi(local);handler.flush()
        try:_publish_attempt(bundle,local,output_base,"interrupted_"+uuid.uuid4().hex[:8])
        except Exception as export_error:log.error("Export incomplete; recover previous committed Drive snapshot: %s",export_error)
        raise
    finally:
        handler.close();log.removeHandler(handler);log.removeHandler(stream)
        del model,optimizer;gc.collect();torch.cuda.empty_cache()
    return dict(local_path=str(local),output_path=str(output_base),status=state["status"],attempt_id=attempt)


def export_latest(bundle,output_base):
    if hasattr(bundle,'publish_attempt'):
        return export_unified_latest(bundle)
    paths=sorted((bundle.root/"runs"/getattr(bundle,"run_name","E0_seed42")).glob("*/run_manifest.json"))
    if not paths:return dict(status="NO_LOCAL_OFFICIAL_ATTEMPT",message="No official model has been trained in this runtime")
    local=paths[-1].parent;manifest=json.loads(paths[-1].read_text())
    if manifest["status"]=="INCOMPLETE":
        manifest.update(status="INCOMPLETE",activity="NOT_COMPLETED_NO_RESUME")
        atomic_json(paths[-1],manifest);summary_vi(local)
    snapshot=export_attempt(local,output_base,"manual_export_"+uuid.uuid4().hex[:8])
    return dict(status=manifest["status"],snapshot=snapshot,output=str(output_base))


def run_unified_training(bundle,smoke_receipt,*,user_requested=False):
    """V2 entry point. This function still rejects Windows/CPU/non-Colab first."""
    require_colab_gpu()
    from .experiment_runtime import UnifiedBundle
    if type(bundle) is not UnifiedBundle:raise ValueError('Expected UnifiedBundle')
    output=bundle.output_store.locations()['selection']
    return run_e0_training(bundle,output,smoke_receipt,user_requested=user_requested)


def export_unified_latest(bundle):
    from .experiment_runtime import UnifiedBundle
    if type(bundle) is not UnifiedBundle:raise ValueError('Expected UnifiedBundle')
    if bundle.verify()!=bundle.hashes:raise RuntimeError('V2 source/data changed before export')
    local=bundle.output_store.latest_local_workspace()
    if local is None:
        return dict(status='NO_LOCAL_OFFICIAL_ATTEMPT',message='No local attempt exists for this configuration')
    return bundle.output_store.publish(local,'manual_export_'+uuid.uuid4().hex[:8],export_zip=True)
