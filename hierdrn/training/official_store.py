"""Separate private release/index storage for official Train2500/Test2500 runs."""
import csv
import hashlib
import json
from pathlib import Path
import shutil
import zipfile
from .github_store import REPOSITORY,ensure_private,digest,encoded,publish_assets,safe_name
from .official_protocol import STUDY,DATA_TAG
from .official_epoch_catalog import STUDY as EACH_EPOCH_STUDY, build_catalog


def download_inputs(client,destination,expected):
    ensure_private(client)
    release=client.api('GET',f'repos/{REPOSITORY}/releases/tags/{DATA_TAG}')
    asset=next((a for a in release['assets'] if a['name']=='hierdrn_official_gop2500.zip'),None)
    if asset is None or asset['size']!=expected['bytes'] or asset.get('digest')!='sha256:'+expected['sha256']:
        raise ValueError('Official input release hash/size differs')
    return client.download(asset,Path(destination)/asset['name'],expected['sha256'],expected['bytes'])


def publish_data(client,repo,archive,output):
    repo,archive,output=map(Path,(repo,archive,output))
    expected=json.loads((repo/'configs/official_train_test/data_bundle.json').read_text())
    if archive.stat().st_size!=expected['bytes'] or digest(archive)!=expected['sha256']:
        raise ValueError('Input archive differs from committed config')
    with zipfile.ZipFile(archive) as z:
        manifest=json.loads(z.read('data_manifest.json'))
        if digest_bytes(z.read('data_manifest.json'))!=expected['data_manifest_sha256'] or manifest['files']!=expected['files']:
            raise ValueError('Input member manifest differs')
        for name,record in expected['files'].items():
            value=z.read(name)
            if len(value)!=record['bytes'] or digest_bytes(value)!=record['sha256']:
                raise ValueError('Input archive member differs')
    import subprocess
    commit=subprocess.run(['git','-C',str(repo),'rev-parse','HEAD'],capture_output=True,text=True,check=True).stdout.strip()
    output.mkdir(parents=True,exist_ok=True);meta=output/'data.json';meta.write_bytes(encoded(expected))
    return publish_assets(client,tag=DATA_TAG,target_commit=commit,title='Official GOP Train2500/Test2500 inputs',
        body='Author GOPT raw features, original expert quality targets, official disjoint partitions and normalization fitted on Train2500 only.',
        assets=[archive,meta],index_path='experiments/official_train_test/data.json',metadata=expected)


def digest_bytes(value):return hashlib.sha256(value).hexdigest()


def prepare_run(source,output):
    source,output=Path(source),Path(output)
    names=('contract.json','history.json','run_manifest.json','epoch_index.json','test_metrics.json',
           'test_word_predictions.csv','test_phone_predictions.csv')
    paths={n:source/n for n in names}
    if any(not p.is_file() or p.is_symlink() for p in paths.values()):raise ValueError('Missing official run artifact')
    read=lambda n:json.loads(paths[n].read_text(encoding='utf8'))
    contract,history,state,index,metrics=(read(n) for n in names[:5])
    each=contract.get('schema')==EACH_EPOCH_STUDY
    schema=EACH_EPOCH_STUDY if each else STUDY
    if (contract.get('schema')!=schema or contract.get('official_test') is not True or
        contract.get('test_used_for_selection') is not each or state.get('status')!='COMPLETE' or
        state['completed_epochs']!=50 or state['selected_epoch']!=50 or state['test_evaluations']!=(50 if each else 1) or
        metrics.get('official_test') is not True or metrics['checkpoint_epoch']!=50 or
        metrics.get('test_used_for_selection') is not each):
        raise ValueError('Official Test protocol differs')
    if index.get('schema')!=schema or [r['epoch'] for r in history]!=list(range(1,51)) or [r['epoch'] for r in index['epochs']]!=list(range(1,51)):
        raise ValueError('Official all-epoch sequence differs')
    if each and (contract.get('test_used_for_training') is not False or
        state.get('test_used_for_selection') is not True or state.get('test_used_for_training') is not False or
        index.get('test_used_for_selection') is not True):
        raise ValueError('Every-epoch Test protocol labels differ')
    for entry,row in zip(index['epochs'],history):
        name=f'epochs/epoch_{entry["epoch"]:03d}.zip';path=source/name
        if entry['path']!=name or path.is_symlink() or digest(path)!=entry['sha256'] or path.stat().st_size!=entry['bytes']:
            raise ValueError('Official checkpoint archive differs')
        with zipfile.ZipFile(path) as z:
            members={'model.pt','training_metrics.json'}
            if each:members|={'manifest.json','test_metrics.json','test_word_predictions.csv','test_phone_predictions.csv'}
            if (len(z.namelist())!=len(members) or set(z.namelist())!=members or
                digest_bytes(z.read('model.pt'))!=entry['model_sha256']):
                raise ValueError('Official checkpoint member differs')
            training_row={k:v for k,v in row.items() if k!='test'} if each else row
            if json.loads(z.read('training_metrics.json'))!=training_row:raise ValueError('Training history differs')
            if each:
                manifest=json.loads(z.read('manifest.json'))
                if (manifest.get('schema')!=schema or manifest['epoch']!=entry['epoch'] or
                    manifest['partition']!='official_test' or set(manifest['files'])!=members-{'manifest.json'}):
                    raise ValueError('Test epoch manifest differs')
                for member_name,expected in manifest['files'].items():
                    if digest_bytes(z.read(member_name))!=expected:raise ValueError('Test member hash differs')
                epoch_metrics=json.loads(z.read('test_metrics.json'))
                if (epoch_metrics!=row['test'] or epoch_metrics!=entry['test_metrics'] or
                    epoch_metrics['checkpoint_epoch']!=entry['epoch'] or
                    epoch_metrics['n_words']!=metrics['n_words'] or epoch_metrics['n_phones']!=metrics['n_phones'] or
                    epoch_metrics.get('test_used_for_selection') is not True or
                    epoch_metrics.get('official_test') is not True):
                    raise ValueError('Test history or selection label differs')
                for member,key,id_key in (('test_word_predictions.csv','n_words','word_id'),
                                          ('test_phone_predictions.csv','n_phones','phone_index')):
                    records=list(csv.DictReader(z.read(member).decode('utf-8-sig').splitlines()))
                    if (len(records)!=epoch_metrics[key] or len({(r['utt_id'],r[id_key]) for r in records})!=len(records)
                        or len({r['utt_id'] for r in records})!=2500):
                        raise ValueError('Epoch Test population differs')
                    if entry['epoch']==50 and digest_bytes(z.read(member))!=digest(paths[member]):
                        raise ValueError('Top-level predictions must match epoch50')
        paths[name]=path
    with paths['test_word_predictions.csv'].open(encoding='utf-8-sig',newline='') as f:words=list(csv.DictReader(f))
    with paths['test_phone_predictions.csv'].open(encoding='utf-8-sig',newline='') as f:phones=list(csv.DictReader(f))
    if (len(words)!=metrics['n_words'] or len({(r['utt_id'],r['word_id']) for r in words})!=len(words) or
        len(phones)!=metrics['n_phones'] or len({(r['utt_id'],r['phone_index']) for r in phones})!=len(phones) or
        len({r['utt_id'] for r in words})!=2500 or {r['utt_id'] for r in words}!={r['utt_id'] for r in phones}):
        raise ValueError('Official Test prediction population differs')
    cfg=contract['config'];config_id=digest_bytes(encoded(cfg))[:8]
    run_id=safe_name(f'official-{"eachtest-" if each else ""}{contract["backbone"].lower()}-seed{cfg["seed"]}-C{config_id}-{state["attempt"]}')
    meta=dict(schema=schema,run_id=run_id,source_commit=contract['source']['git_commit'],
        official_test=True,test_used_for_selection=each,selected_epoch=50,config=cfg,
        status=state['status'],metrics=metrics,epoch_index=index,training_seconds=state['training_seconds'],
        gpu=state['gpu'],artifact_hashes={name:digest(p) for name,p in paths.items()})
    if 'dca_study' in contract:
        meta.update(dca_study=contract['dca_study'],dca_spec=contract['dca_spec'],
                    transformer_type=contract['transformer_type'])
    if contract.get('input_study')=='official_gop_stress_v1':
        meta.update(input_study=contract['input_study'],stress_features=contract['stress_features'],
            feature_id=contract['feature_id'],stress_data_hashes=contract['stress_data_hashes'])
    if contract.get('cnn_study')=='official_gru_cnn_v1':
        meta.update(cnn_study=contract['cnn_study'],cnn_variant=contract['cnn_variant'],
            cnn_kernels=contract['cnn_kernels'],cnn_enabled=contract.get('cnn_enabled',True),
            primary_model_selection=contract['primary_model_selection'])
        if 'phone_use_mhsa' in contract:meta['phone_use_mhsa']=contract['phone_use_mhsa']
    if contract.get('optimizer_study')=='official_gru_weight_decay_v1':
        from hierdrn.experiments.official_weight_decay_plan import DECAYS,optimizer_spec
        spec=contract['optimizer_spec']
        if (contract['optimizer_variant'] not in DECAYS or
                spec!=optimizer_spec(DECAYS[contract['optimizer_variant']]) or state.get('optimizer_spec')!=spec or
                any(r.get('optimizer_spec')!=spec for r in history)):
            raise ValueError('Saved optimizer spec differs from the weight decay contract')
        groups=state.get('optimizer_parameter_groups',[])
        if (len(groups)!=2 or {g['name'] for g in groups}!={'matrix_weights','bias_and_norm'} or
                any(g['parameters']<=0 or not g['parameter_names'] or g['weight_decay']!=
                    (spec['weight_decay'] if g['name']=='matrix_weights' else 0.) for g in groups)):
            raise ValueError('Saved weight decay parameter groups differ')
        meta.update(optimizer_study=contract['optimizer_study'],optimizer_variant=contract['optimizer_variant'],
            optimizer_spec=spec,optimizer_parameter_groups=groups)
    if each:
        catalog=source/'epoch_catalog.json'
        if not catalog.is_file() or catalog.is_symlink() or json.loads(catalog.read_text(encoding='utf8'))!=build_catalog(index['epochs']):
            raise ValueError('Test selections/catalog differs')
        if metrics!=index['epochs'][-1]['test_metrics']:
            raise ValueError('Top-level Test metrics must be epoch50')
        paths['epoch_catalog.json']=catalog
        meta['artifact_hashes']['epoch_catalog.json']=digest(catalog)
        meta['epoch_catalog']=json.loads(catalog.read_text(encoding='utf8'))
        meta['test_used_for_training']=False
        if contract.get('cnn_study')=='official_gru_cnn_v1':
            best=min(meta['epoch_catalog']['epochs'],key=lambda e:e['metrics']['word_loss_0_to_2'])
            meta['best_word_mse']=dict(epoch=best['epoch'],metrics=best['metrics'],location=best['location'])
    output=output/run_id;output.mkdir(parents=True,exist_ok=True)
    meta_path=output/'run.json';meta_path.write_bytes(encoded(meta))
    archive=output/'run_bundle.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for name,path in sorted(paths.items()):
            info=zipfile.ZipInfo(name,date_time=(1980,1,1,0,0,0))
            info.compress_type=zipfile.ZIP_STORED if name.startswith('epochs/') else zipfile.ZIP_DEFLATED
            with z.open(info,'w',force_zip64=True) as target,path.open('rb') as incoming:shutil.copyfileobj(incoming,target)
        z.writestr('run.json',meta_path.read_bytes())
    return meta,archive,meta_path


def publish_run(client,source,output):
    metadata,archive,meta=prepare_run(source,output)
    each=metadata['schema']==EACH_EPOCH_STUDY
    return publish_assets(client,tag='run-'+metadata['run_id'],target_commit=metadata['source_commit'],
        title='Official Train2500/Test2500 '+metadata['config']['run_name'],
        body=('All 50 checkpoints and Test Word/Phone outputs. Per-metric Test selections are exploratory; Test does not update weights.'
              if each else 'All 50 Train checkpoints. Official Test evaluated only at the preselected final epoch 50; no Test checkpoint selection.'),
        assets=[archive,meta],index_path='experiments/official_train_test/'+('each_epoch_runs/' if each else 'runs/')+metadata['run_id']+'.json',metadata=metadata)
