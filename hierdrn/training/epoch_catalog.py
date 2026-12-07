"""Read saved epoch archives and publish a JSON catalog without model execution."""
import hashlib
import io
import json
import math
from pathlib import Path
import zipfile

from .github_store import REPOSITORY, digest, encoded, publish_assets, safe_name


MEMBERS = ('model.pt', 'word_predictions.csv', 'phone_predictions.csv', 'metrics.json')
SCHEMA = 'hierdrn_epoch_catalog_v1'


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _identity(contract, state):
    config = contract['config']
    weights = [float(config['word_loss_weight']), float(config['class_loss_weight'])]
    loss_id = hashlib.sha256(json.dumps(weights, separators=(',', ':')).encode()).hexdigest()[:8]
    run_id = f'{contract["backbone_id"].lower()}-seed{config["seed"]}-L{loss_id}-{state["attempt"]}'
    if contract.get('study') == 'gop_stress_backbones_v1':
        run_id = 'stress-F'+contract['feature_id']+'-'+run_id
    if contract.get('study')=='gop_phone_mse_v1':run_id='phone_mse-'+run_id
    return safe_name(run_id)


def build_epoch_catalog(source, output, *, run_publication=None):
    """Source is a saved attempt directory or its existing release run_bundle.zip.

    Every archive and member is verified. No checkpoint is unpickled. Remote
    locations use the actual bundle URL plus explicit ZIP member paths; a ZIP
    member is not misrepresented as a separately downloadable GitHub asset.
    """
    source = Path(source).resolve()
    outer = zipfile.ZipFile(source) if source.is_file() else None
    try:
        if outer is not None and len(outer.namelist()) != len(set(outer.namelist())):
            raise ValueError('Duplicate bundle members')

        def read(name):
            if outer is not None:
                return outer.read(name)
            path = source/name
            if path.is_symlink() or not path.resolve().is_relative_to(source):
                raise ValueError('Unsafe artifact path')
            return path.read_bytes()

        top = {n: read(n) for n in ('contract.json', 'history.json', 'run_manifest.json', 'epoch_exports.json')}
        contract, history, state, index = (json.loads(top[n]) for n in top)
        run_id = _identity(contract, state)
        completed = state['completed_epochs']
        config = contract['config']
        expected = list(range(1, completed+1))
        if (type(completed) is not int or not 1 <= completed <= 50 or
                [r['epoch'] for r in history] != expected or
                [r['epoch'] for r in index['epochs']] != expected or
                index.get('schema') != 'hierdrn_all_epoch_outputs_v1' or
                index.get('partition') != 'validation' or contract.get('official_test')):
            raise ValueError('Run/index/history identity or epoch sequence differs')
        if state['status'] == 'COMPLETE' and completed != 50:
            raise ValueError('COMPLETE requires 50 saved epochs')
        if state['status'] not in ('COMPLETE', 'PILOT_COMPLETE', 'INCOMPLETE'):
            raise ValueError('Unsupported saved run status')
        remote = None
        if run_publication is not None:
            pub = run_publication
            if (pub.get('repository') != REPOSITORY or pub['run_id'] != run_id or
                    pub['source_commit'] != contract['source']['git_commit'] or
                    pub['completed_epochs'] != completed or pub['status'] != state['status']):
                raise ValueError('Publication is from another run')
            remote = pub['github_assets']['run_bundle.zip']
            prefix = f'https://github.com/{REPOSITORY}/releases/download/run-{run_id}/'
            if remote['download_url'] != prefix+'run_bundle.zip':
                raise ValueError('Unexpected published bundle URL')
            if outer is not None and (source.stat().st_size != remote['bytes'] or digest(source) != remote['sha256']):
                raise ValueError('Release bundle size/hash differs')
            for name, value in top.items():
                if hashlib.sha256(value).hexdigest() != pub['artifact_hashes'][name]:
                    raise ValueError('Published top-level artifact differs: '+name)

        epochs = []
        for record, row in zip(index['epochs'], history):
            epoch = record['epoch']
            name = f'epochs/epoch_{epoch:03d}.zip'
            data = read(name)
            sha = hashlib.sha256(data).hexdigest()
            if record['path'] != name or len(data) != record['bytes'] or sha != record['sha256']:
                raise ValueError('Epoch archive hash/size/path differs')
            if run_publication is not None and run_publication['artifact_hashes'][name] != sha:
                raise ValueError('Published epoch archive hash differs')
            with zipfile.ZipFile(io.BytesIO(data)) as z:
                if len(z.namelist()) != len(set(z.namelist())) or set(z.namelist()) != set(MEMBERS) | {'manifest.json'}:
                    raise ValueError('Unexpected epoch member set')
                manifest = json.loads(z.read('manifest.json'))
                if (manifest.get('schema') != 'hierdrn_epoch_v1' or manifest['epoch'] != epoch or
                        manifest['partition'] != 'validation' or
                        manifest['class_head_enabled'] != config['use_class_head'] or
                        manifest['n_words'] != record['n_words'] or manifest['n_phones'] != record['n_phones'] or
                        set(manifest['files']) != set(MEMBERS)):
                    raise ValueError('Epoch manifest identity differs')
                for member, member_sha in manifest['files'].items():
                    if hashlib.sha256(z.read(member)).hexdigest() != member_sha:
                        raise ValueError('Epoch member hash differs: '+member)
                metrics = json.loads(z.read('metrics.json'))
            if metrics != row['validation'] or metrics.get('official_test') is not False:
                raise ValueError('Epoch metrics differ from Validation history')
            word_mse = [metrics['word'][head]['mse_0_to_2'] for head in ('accuracy', 'stress', 'total')]
            if any(not _number(v) or v < 0 for v in word_mse):
                raise ValueError('Invalid Word MSE')
            word_loss = sum(word_mse)/3
            ce = metrics.get('classification', {}).get('cross_entropy') if config['use_class_head'] else None
            if ce is not None and (not _number(ce) or ce < 0):
                raise ValueError('Invalid Class CE')
            total = (config['word_loss_weight']*word_loss + config['class_loss_weight']*(ce or 0)
                     if ce is not None or not config['use_class_head'] else None)
            phone_mse=metrics.get('phone',{}).get('mse_0_to_2')
            mse_study=contract.get('study')=='gop_phone_mse_v1'
            if mse_study:
                if not _number(phone_mse) or phone_mse<0:raise ValueError('Missing Phone MSE evaluation')
                total=config['word_loss_weight']*word_loss+config['class_loss_weight']*phone_mse
            location = dict(archive_path=name, archive_sha256=sha, archive_bytes=len(data))
            if remote:
                location.update(bundle_download_url=remote['download_url'], bundle_sha256=remote['sha256'],
                                bundle_bytes=remote['bytes'], bundle_asset_id=remote['asset_id'])
            else:
                location['local_source'] = str(source)
            epochs.append(dict(epoch=epoch, location=location,
                artifacts={n: dict(member_path=n, sha256=h) for n, h in manifest['files'].items()},
                n_words=manifest['n_words'], n_phones=manifest['n_phones'],
                metrics=metrics, training_batch_mean=row.get('training_batch_mean'),
                validation_loss_recomputed=dict(word_mse_0_to_2=word_loss, class_ce=ce, total=total,
                    **(dict(phone_mse_0_to_2=phone_mse,ce_training_weight=0.) if mse_study else {}))))

        selections = {}
        def select(key, candidates, value, mode):
            eligible = [(entry, value(entry)) for entry in candidates]
            eligible = [(e, v) for e, v in eligible if _number(v)]
            if not eligible:
                selections[key] = dict(status='unavailable', reason='Metric disabled, undefined or epoch not saved')
                return
            chosen, score = eligible[0]
            for entry, v in eligible[1:]:
                if (v > score+1e-12 if mode == 'max' else v < score-1e-12):
                    chosen, score = entry, v
            selections[key] = dict(status='available', epoch=chosen['epoch'], value=score,
                mode=mode, epoch_record_pointer=f'/epochs/{chosen["epoch"]-1}',
                location=chosen['location'], artifacts=chosen['artifacts'], metrics=chosen['metrics'],
                training_batch_mean=chosen['training_batch_mean'],
                validation_loss_recomputed=chosen['validation_loss_recomputed'])
        for head in ('accuracy', 'stress', 'total'):
            select(head+'_pcc_max', [e for e in epochs if e['metrics']['word'][head].get('pcc_defined', True)],
                   lambda e: e['metrics']['word'][head].get('pcc'), 'max')
            select(head+'_mse_min', epochs, lambda e: e['metrics']['word'][head]['mse_0_to_2'], 'min')
        for mode in ('min', 'max'):
            select('class_ce_'+mode, epochs, lambda e: e['validation_loss_recomputed']['class_ce'], mode)
        if any('phone' in e['metrics'] for e in epochs):
            select('phone_mse_min', epochs, lambda e:e['metrics'].get('phone', {}).get('mse_0_to_2'), 'min')
            select('phone_pcc_max', epochs, lambda e:e['metrics'].get('phone', {}).get('pcc'), 'max')
        select('epoch_50', [e for e in epochs if e['epoch'] == 50], lambda e: 50, 'fixed')
        catalog = dict(schema=SCHEMA, run_id=run_id, attempt=state['attempt'],
            source_commit=contract['source']['git_commit'], config=config, status=state['status'],
            partition='validation', official_test=False, completed_epochs=completed,
            all_50_epochs_saved=completed == 50, checkpoint_format='model_only_not_optimizer_resume',
            tie_rule='earliest epoch within absolute tolerance 1e-12', mse_selection_scale='0_to_2',
            mse_conversion='MSE_0_to_10 = 25 * MSE_0_to_2',
            location_format='Download bundle once; extract location.archive_path; extract artifact.member_path inside that epoch ZIP.',
            training_loss_semantics='Saved mean of training batch losses; model.train()',
            validation_loss_semantics=('Global Word MSE plus weighted Phone MSE; CE diagnostic only; model.eval()' if mse_study
                else 'Global Word MSE averaged over three heads plus weighted global Class CE; model.eval()'),
            catalog_builder_sha256=digest(Path(__file__)),
            source_artifact_hashes={n: hashlib.sha256(v).hexdigest() for n, v in top.items()},
            epochs=epochs, selections=selections)
        target = Path(output)/'epoch_catalog.json'
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = encoded(catalog)
        # Repeated read-only exports are deterministic; never replace a different catalog.
        if target.exists() and target.read_bytes() != payload:
            raise FileExistsError('Catalog differs; choose a fresh output directory')
        temporary = target.with_suffix('.json.partial')
        temporary.write_bytes(payload)
        temporary.replace(target)
        return catalog, target
    finally:
        if outer is not None:
            outer.close()


def publish_epoch_catalog(client, source, output, *, run_publication):
    """Supplement an existing immutable run Release with a separate catalog Release."""
    if run_publication.get('repository') != REPOSITORY:
        raise ValueError('Authorized repository required')
    run_id = safe_name(run_publication['run_id'])
    catalog, path = build_epoch_catalog(source, Path(output)/run_id, run_publication=run_publication)
    directory = 'gop_phone_mse' if run_id.startswith('phone_mse-') else 'gop_stress_backbones' if run_id.startswith('stress-F') else 'gop_backbones'
    return publish_assets(client, tag='catalog-'+run_id+'-v1', target_commit=catalog['source_commit'],
        title='Epoch catalog: '+run_id,
        body='All saved epochs and nine Validation selections. JSON references the existing verified run bundle; weights are stored once per epoch.',
        assets=[path], index_path=f'experiments/{directory}/catalogs/{run_id}-v1.json', metadata=catalog)
