"""Explicit per-phone outputs and immutable per-epoch archives. No optimization."""
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import shutil
import tempfile
import zipfile

from old_gop_baseline.artifacts import atomic_json, sha256
from .phone_display import DISPLAY_FIELDS, phone_display_fields

PHONE_FIELDS = ('utt_id','word_id','phone_index','phone_index_in_word','phone_id','phone_symbol_base',
    'class_head_enabled','class_target_valid','logit_0','logit_1','logit_2',
    'probability_0','probability_1','probability_2','predicted_class','class_expected_score_0_to_2',
    'target_probability_0','target_probability_1','target_probability_2','phone_accuracy_target_0_to_2',
    'phone_class_cross_entropy') + DISPLAY_FIELDS


def phone_quality_records(outputs, batch, vocabulary):
    """One real phone per row; the scalar is E[quality], not a regression head."""
    import torch
    valid=batch['inputs']['phone_valid_mask'].detach().cpu()
    ids=batch['inputs']['phone_ids'].detach().cpu()
    word_ids=batch['alignment']['word_id'].detach().cpu()
    q=batch['targets']['phone_quality_distribution'].detach().cpu().double()
    qvalid=batch['targets']['phone_quality_valid'].detach().cpu()
    if (q.shape != (*valid.shape,3) or ids.shape != valid.shape or word_ids.shape != valid.shape
            or qvalid.shape != valid.shape or valid.dtype != torch.bool or (qvalid & ~valid).any()):
        raise ValueError('Phone export masks/shapes differ')
    logits=outputs.get('phone_quality_logits')
    if logits is not None:
        logits=logits.detach().cpu().double()
        if logits.shape != q.shape or not torch.isfinite(logits[valid]).all():
            raise ValueError('Invalid exported Class logits')
        # Ignore padding before softmax, including any nonfinite padding sentinels.
        logp=torch.log_softmax(logits[valid],-1); probs=logp.exp()
    targets=batch['targets'].get('phone_accuracy')
    targets=None if targets is None else targets.detach().cpu()
    rows=[]; flat=0
    for b,uid in enumerate(batch['utt_ids']):
        counts={}
        for i in valid[b].nonzero().flatten().tolist():
            pid,wid=int(ids[b,i]),int(word_ids[b,i])
            if not 0<=pid<len(vocabulary) or wid<0:raise ValueError('Bad phone/word ID')
            within=counts.get(wid,0);counts[wid]=within+1
            truth=q[b,i] if bool(qvalid[b,i]) else None
            if truth is not None and (not torch.isfinite(truth).all() or (truth<0).any()
                    or not math.isclose(float(truth.sum()),1,abs_tol=1e-6)):
                raise ValueError('Invalid exported expert targets')
            row=dict.fromkeys(PHONE_FIELDS)
            row.update(utt_id=str(uid),word_id=wid,phone_index=i,phone_index_in_word=within,
                       phone_id=pid,phone_symbol_base=vocabulary[pid],class_head_enabled=logits is not None,
                       class_target_valid=truth is not None)
            if truth is not None:
                for c in range(3):row[f'target_probability_{c}']=float(truth[c])
                row['phone_accuracy_target_0_to_2']=float(targets[b,i]) if targets is not None else float(truth[1]+2*truth[2])
            if logits is not None:
                for c in range(3):
                    row[f'logit_{c}']=float(logits[b,i,c]);row[f'probability_{c}']=float(probs[flat,c])
                row['predicted_class']=int(probs[flat].argmax())
                row['class_expected_score_0_to_2']=float(probs[flat,1]+2*probs[flat,2])
                if truth is not None:row['phone_class_cross_entropy']=float(-(truth*logp[flat]).sum())
            row.update(phone_display_fields(row))
            rows.append(row);flat+=1
    return rows


def csv_bytes(rows, fields=None):
    fields=fields or list(rows[0])
    buffer=io.StringIO(newline='');writer=csv.DictWriter(buffer,fieldnames=fields)
    writer.writeheader();writer.writerows(rows)
    return buffer.getvalue().encode('utf8')


def export_epoch(local, destination, epoch, model, bundle, metrics, words, phones):
    """Write a self-contained ZIP once; copy only the new ZIP to Drive/local output."""
    import torch
    if type(epoch) is not int or not 1<=epoch<=50:raise ValueError('Epoch must be1..50')
    local,destination=Path(local),Path(destination)
    name=f'epochs/epoch_{epoch:03d}.zip';archive=local/name
    archive.parent.mkdir(exist_ok=True)
    if archive.exists():raise FileExistsError('Epoch artifact already exists')
    index_path=local/'epoch_exports.json'
    index=json.loads(index_path.read_text(encoding='utf8')) if index_path.exists() else dict(
        schema='hierdrn_all_epoch_outputs_v1',partition='validation',
        checkpoint_format='model_only_not_optimizer_resume',
        scalar_phone_score='probability_1+2*probability_2; derived_Class_expectation_not_regression',epochs=[])
    if [r['epoch'] for r in index['epochs']] != list(range(1,epoch)):
        raise ValueError('Epoch archive sequence is incomplete')
    payloads={'word_predictions.csv':csv_bytes(words),'phone_predictions.csv':csv_bytes(phones,PHONE_FIELDS),
              'metrics.json':(json.dumps(metrics,sort_keys=True,allow_nan=False)+'\n').encode()}
    with tempfile.TemporaryDirectory(prefix='epoch_',dir=local) as temp:
        temp=Path(temp)
        # CPU copies retain the exact state of THIS epoch, not best-so-far.
        torch.save(dict(contract=bundle.contract(),state_dict={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}),temp/'model.pt')
        hashes={n:hashlib.sha256(v).hexdigest() for n,v in payloads.items()}
        hashes['model.pt']=sha256(temp/'model.pt')
        manifest=dict(schema='hierdrn_epoch_v1',epoch=epoch,partition='validation',
            class_head_enabled=bool(bundle.config.use_class_head),n_words=len(words),n_phones=len(phones),files=hashes)
        payloads['manifest.json']=(json.dumps(manifest,sort_keys=True,allow_nan=False)+'\n').encode()
        partial=archive.with_suffix('.zip.partial')
        with zipfile.ZipFile(partial,'w',zipfile.ZIP_DEFLATED) as z:
            z.write(temp/'model.pt','model.pt')
            for n,v in payloads.items():z.writestr(n,v)
        with zipfile.ZipFile(partial) as z:
            if z.testzip() is not None:raise IOError('Epoch ZIP CRC mismatch')
            for n,h in hashes.items():
                if hashlib.sha256(z.read(n)).hexdigest()!=h:raise IOError('Epoch member hash mismatch')
        os.replace(partial,archive)
    record=dict(epoch=epoch,path=name,sha256=sha256(archive),bytes=archive.stat().st_size,
                n_words=len(words),n_phones=len(phones),class_head_enabled=bool(bundle.config.use_class_head))
    target=destination/name;target.parent.mkdir(parents=True,exist_ok=True)
    if target.exists():raise FileExistsError('Destination epoch already exists')
    partial=target.with_suffix('.zip.partial');shutil.copyfile(archive,partial)
    if sha256(partial)!=record['sha256']:raise IOError('Epoch output copy hash mismatch')
    os.replace(partial,target)
    index['epochs'].append(record);atomic_json(index_path,index)
    atomic_json(destination/'epoch_exports.json',index)
    return record


def epoch_export_files(source, completed_epochs):
    """Validate the new optional archive set; legacy bundles remain unchanged."""
    source=Path(source);p=source/'epoch_exports.json'
    if not p.exists():return {}
    index=json.loads(p.read_text(encoding='utf8'))
    if index.get('schema')!='hierdrn_all_epoch_outputs_v1' or [r['epoch'] for r in index['epochs']]!=list(range(1,completed_epochs+1)):
        raise ValueError('Incomplete/unsupported all-epoch export index')
    result={'epoch_exports.json':p,'validation_phone_predictions.csv':source/'validation_phone_predictions.csv'}
    for record in index['epochs']:
        name=f'epochs/epoch_{record["epoch"]:03d}.zip'
        path=source/name
        if record['path']!=name or path.is_symlink() or not path.is_file() or sha256(path)!=record['sha256']:
            raise ValueError('Epoch archive missing or corrupt')
        with zipfile.ZipFile(path) as z:
            manifest=json.loads(z.read('manifest.json'))
            if manifest['epoch']!=record['epoch'] or manifest['n_words']!=record['n_words'] or manifest['n_phones']!=record['n_phones']:
                raise ValueError('Epoch member identity differs')
            for n,h in manifest['files'].items():
                if hashlib.sha256(z.read(n)).hexdigest()!=h:raise ValueError('Epoch member corrupt')
        result[name]=path
    if any(not p.is_file() for p in result.values()):raise ValueError('Missing phone prediction artifact')
    return result


def package_all_epochs(local,destination,zip_prefix):
    """One final downloadable ZIP; epoch ZIPs were already copied individually."""
    local,destination=Path(local),Path(destination)
    state=json.loads((local/'run_manifest.json').read_text(encoding='utf8'))
    files={p.name:p for p in local.iterdir() if p.is_file() and not p.name.endswith('.partial')}
    files.update(epoch_export_files(local,state['completed_epochs']))
    archive=destination/(zip_prefix+'_all_epochs.zip')
    hashes={n:sha256(p) for n,p in files.items()}
    with archive.open('xb') as stream, zipfile.ZipFile(stream,'w',zipfile.ZIP_DEFLATED) as z:
        for name,p in sorted(files.items()):
            if name.startswith('epochs/'):
                info=zipfile.ZipInfo(name);info.compress_type=zipfile.ZIP_STORED
                with z.open(info,'w',force_zip64=True) as out,p.open('rb') as incoming:shutil.copyfileobj(incoming,out)
            else:z.write(p,name)
        z.writestr('snapshot_manifest.json',json.dumps(dict(files=hashes,status=state['status']),sort_keys=True))
    return str(archive)
