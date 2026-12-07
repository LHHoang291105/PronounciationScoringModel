"""Private GitHub Releases storage, immutable run bundles and small Git indexes.

Standard library only. No training or automatic network calls on import.
Tokens are supplied transiently by Colab Secrets or managed by GitHub CLI.
"""
import base64
import csv
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from urllib.error import HTTPError
from urllib.parse import quote, urlencode, urlparse
from urllib.request import Request, HTTPRedirectHandler, build_opener
import zipfile

REPOSITORY = 'LHHoang291105/PronunciationScoringAI'
DATA_TAG = 'data-gop84-wordclass-v1'
SOURCE_TAG = 'gop-backbones-github-v2.1'
API_VERSION = '2022-11-28'


def encoded(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False).encode('utf8')


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def safe_name(name):
    if type(name) is not str or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', name) or '..' in name:
        raise ValueError('Unsafe asset/tag name')
    return name


class SafeRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if urlparse(newurl).scheme != 'https':
            raise RuntimeError('Only HTTPS redirects are accepted')
        result = super().redirect_request(req, fp, code, msg, headers, newurl)
        if result is not None and urlparse(newurl).hostname not in ('api.github.com', 'uploads.github.com'):
            result.remove_header('Authorization')
        return result


class GitHubHTTP:
    def __init__(self, token):
        if type(token) is not str or not token.strip():
            raise ValueError('A GitHub token from Colab Secrets is required')
        self._token = token
        self._opener = build_opener(SafeRedirect())

    def _request(self, method, path, data=None, accept='application/vnd.github+json', content_type='application/json'):
        url = path if path.startswith('https://') else 'https://api.github.com/'+path.lstrip('/')
        parsed = urlparse(url)
        if parsed.scheme != 'https' or parsed.hostname not in ('api.github.com', 'uploads.github.com'):
            raise ValueError('GitHub API host required')
        request = Request(url, data=data, method=method, headers={
            'Authorization': 'Bearer '+self._token, 'Accept': accept,
            'Content-Type': content_type, 'X-GitHub-Api-Version': API_VERSION,
            'User-Agent': 'PronunciationScoringAI-artifacts'})
        return self._opener.open(request, timeout=60)

    def api(self, method, path, value=None, missing_ok=False):
        try:
            with self._request(method, path, None if value is None else encoded(value)) as response:
                data = response.read()
                return json.loads(data) if data else None
        except HTTPError as error:
            if missing_ok and error.code == 404:
                return None
            raise RuntimeError(f'GitHub API HTTP {error.code}; check repository access and Contents permission') from None

    def upload(self, repo, release, path):
        path = Path(path)
        url = f'https://uploads.github.com/repos/{repo}/releases/{release["id"]}/assets?'+urlencode({'name': path.name})
        try:
            with self._request('POST', url, path.read_bytes(), content_type='application/octet-stream') as response:
                return json.loads(response.read())
        except HTTPError as error:
            raise RuntimeError(f'GitHub upload HTTP {error.code}; local artifacts are preserved for retry') from None

    def download(self, asset, destination, expected_sha, expected_bytes):
        destination = Path(destination)
        if destination.exists():
            if destination.stat().st_size == expected_bytes and digest(destination) == expected_sha:
                return destination
            raise FileExistsError('Existing download differs; choose a fresh input directory')
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(destination.name+'.partial')
        try:
            with self._request('GET', asset['url'], accept='application/octet-stream') as response, temporary.open('wb') as f:
                total = 0
                for block in iter(lambda: response.read(1024*1024), b''):
                    total += len(block)
                    if total > expected_bytes:
                        raise ValueError('Downloaded asset exceeds expected size')
                    f.write(block)
        except HTTPError as error:
            raise RuntimeError(f'GitHub download HTTP {error.code}; check private repository read access') from None
        if temporary.stat().st_size != expected_bytes or digest(temporary) != expected_sha:
            raise ValueError('Downloaded asset hash/size differs')
        temporary.replace(destination)
        return destination


class GitHubCLI:
    """Desktop backend uses gh's keyring; never extracts/prints a token."""
    def __init__(self, executable='gh'):
        self.executable = str(executable)

    def api(self, method, path, value=None, missing_ok=False):
        command = [self.executable, 'api', '--method', method, path,
            '-H', 'X-GitHub-Api-Version:'+API_VERSION]
        with tempfile.TemporaryDirectory(prefix='hierdrn_gh_api_') as name:
            if value is not None:
                body = Path(name)/'body.json'; body.write_bytes(encoded(value))
                command += ['--input', str(body)]
            result = subprocess.run(command, capture_output=True, text=True, encoding='utf8')
        if result.returncode:
            if missing_ok and ('HTTP 404' in result.stderr or '"status": "404"' in result.stdout):
                return None
            raise RuntimeError('GitHub CLI request failed: '+method+' '+path+'; '+result.stderr.strip())
        return json.loads(result.stdout) if result.stdout.strip() else None

    def upload(self, repo, release, path):
        result = subprocess.run([self.executable, 'release', 'upload', release['tag_name'], str(path),
            '--repo', repo], capture_output=True, text=True, encoding='utf8')
        if result.returncode:
            raise RuntimeError('GitHub CLI upload failed; original artifact preserved: '+result.stderr.strip())
        current = self.api('GET', f'repos/{repo}/releases/{release["id"]}')
        return next(a for a in current['assets'] if a['name'] == Path(path).name)


def ensure_private(client, repo=REPOSITORY):
    if repo not in (REPOSITORY, 'LHHoang291105/PronuciationAIResult'):
        raise ValueError('This study publishes only to its authorized repository')
    result = client.api('GET', 'repos/'+repo)
    if result.get('private') is not True:
        raise RuntimeError('Publication/download requires the repository to be private')
    return result


def download_inputs(client, destination, expected, repo=REPOSITORY, tag=DATA_TAG):
    ensure_private(client, repo)
    release = client.api('GET', f'repos/{repo}/releases/tags/{quote(safe_name(tag), safe="")}')
    asset = next((a for a in release['assets'] if a['name'] == 'hierdrn_word_class_train.zip'), None)
    if asset is None or asset['size'] != expected['bytes'] or asset.get('digest') != 'sha256:'+expected['sha256']:
        raise ValueError('GitHub input asset size/digest differs from source contract')
    return client.download(asset, Path(destination)/asset['name'], expected['sha256'], expected['bytes'])


def write_index(client, repo, path, value):
    roots = ('experiments/gop_backbones/', 'experiments/gop_stress_backbones/', 'experiments/official_train_test/', 'experiments/gop_phone_mse/', 'experiments/validation13/')
    if not path.startswith(roots) or '..' in path or not path.endswith('.json'):
        raise ValueError('Index must stay within a registered experiment directory')
    endpoint = f'repos/{repo}/contents/{path}'
    existing = client.api('GET', endpoint, missing_ok=True)
    if existing:
        if json.loads(base64.b64decode(existing['content'])) == value:
            return existing['html_url']
        raise FileExistsError('An immutable run index already exists with different contents')
    result = client.api('PUT', endpoint, dict(message='results: register '+path.rsplit('/', 1)[-1],
        content=base64.b64encode(encoded(value)).decode(), branch='main'))
    return result['content']['html_url']


def publish_assets(client, *, tag, target_commit, title, body, assets, index_path, metadata, repo=REPOSITORY):
    ensure_private(client, repo)
    safe_name(tag)
    if not re.fullmatch(r'[0-9a-f]{40}', target_commit):
        raise ValueError('A resolved source commit is required')
    assets = [Path(p) for p in assets]
    if len({p.name for p in assets}) != len(assets) or any(not p.is_file() for p in assets):
        raise ValueError('Missing/duplicate assets')
    prefix = f'repos/{repo}'
    release = client.api('GET', prefix+'/releases/tags/'+quote(tag, safe=''), missing_ok=True)
    if release is None:
        # Draft-first transaction. Failed uploads remain retryable drafts and
        # never overwrite an older completed run or remove its assets.
        release = client.api('POST', prefix+'/releases', dict(tag_name=tag,
            target_commitish=target_commit, name=title, body=body, draft=True, make_latest='false'))
    if release.get('target_commitish') != target_commit:
        raise ValueError('Release source commit differs')
    remote_assets = {a['name']: a for a in release.get('assets', [])}
    verified = {}
    for path in assets:
        asset = remote_assets.get(path.name)
        if asset is None:
            if not release['draft']:
                raise ValueError('Published release is incomplete; do not mutate it')
            asset = client.upload(repo, release, path)
        if asset['size'] != path.stat().st_size or asset.get('digest') != 'sha256:'+digest(path):
            raise ValueError('Remote asset digest/size differs; release is not verified')
        verified[path.name] = dict(sha256=digest(path), bytes=path.stat().st_size,
            asset_id=asset['id'], download_url=asset['browser_download_url'])
    if set(remote_assets)-{p.name for p in assets}:
        raise ValueError('Unexpected existing release asset')
    if release['draft']:
        release = client.api('PATCH', prefix+f'/releases/{release["id"]}', dict(draft=False, make_latest='false'))
    # GitHub draft assets use temporary untagged-* download URLs. Read the
    # published assets again before indexing so first publication and retry
    # have identical metadata and all download links use the final tag.
    published = {a['name']: a for a in release.get('assets', [])}
    if set(published) != set(verified):
        raise ValueError('Published release asset population differs')
    for name, record in verified.items():
        asset = published[name]
        if (asset['id'] != record['asset_id'] or asset['size'] != record['bytes'] or
                asset.get('digest') != 'sha256:'+record['sha256']):
            raise ValueError('Published asset identity/digest differs')
        record['download_url'] = asset['browser_download_url']
    result = dict(metadata, repository=repo, release_tag=tag, release_url=release['html_url'],
        github_assets=verified)
    result['index_url'] = write_index(client, repo, index_path, result)
    return result


RUN_FILES = ('best_model.pt', 'contract.json', 'final_metrics.json', 'history.json',
             'run_manifest.json', 'validation_predictions.csv')


def prepare_run(source, output, csv_name='validation_predictions.csv', *, study='gop'):
    """Validate an existing saved run, then build a deterministic immutable ZIP.

    Opaque checkpoint bytes are hash-verified, not unpickled or executed here.
    """
    if study not in ('gop', 'gop_stress', 'gop_phone_mse'):
        raise ValueError('Unsupported publication study')
    source, output = Path(source), Path(output)
    if Path(csv_name).name != csv_name:
        raise ValueError('CSV override must be a basename')
    paths = {name: source/(csv_name if name.endswith('.csv') else name) for name in RUN_FILES}
    if any(not p.is_file() for p in paths.values()):
        raise ValueError('A complete saved best-checkpoint artifact set is required')
    if (source/'epoch_exports.json').exists():
        from .epoch_exports import epoch_export_files
        completed=json.loads(paths['run_manifest.json'].read_text(encoding='utf8'))['completed_epochs']
        paths.update(epoch_export_files(source,completed))
    snapshot = source/'snapshot_manifest.json'
    if snapshot.is_file():
        manifest = json.loads(snapshot.read_text(encoding='utf8'))
        for name, expected in manifest['files'].items():
            if name not in paths or digest(paths[name]) != expected:
                raise ValueError('Snapshot hash mismatch or unsupported artifact: '+name)
    contract = json.loads(paths['contract.json'].read_text(encoding='utf8'))
    state = json.loads(paths['run_manifest.json'].read_text(encoding='utf8'))
    if state.get('epoch_export_policy') and 'epoch_exports.json' not in paths:
        raise ValueError('Declared all-epoch exports are missing')
    metrics = json.loads(paths['final_metrics.json'].read_text(encoding='utf8'))
    history = json.loads(paths['history.json'].read_text(encoding='utf8'))
    config = contract['config']
    mse_study=contract.get('study')=='gop_phone_mse_v1'
    if mse_study != (study=='gop_phone_mse'):
        raise ValueError('Phone MSE study must use its separate publication namespace')
    if mse_study and (contract.get('phone_supervision')!='mse_class_expectation' or
            contract.get('ce_training_weight')!=0 or not config['use_class_head']):
        raise ValueError('Invalid Phone MSE training contract')
    if contract.get('backbone_id') not in ('BASELINE_LSTM', 'BILSTM', 'GRU', 'CNN_K5', 'NO_RECURRENT', 'NO_CNN', 'NO_GATES'):
        raise ValueError('Only the GOP backbone study is supported')
    if contract.get('official_test'):
        raise ValueError('Official Test publication is not supported by this study')
    if study in ('gop', 'gop_phone_mse'):
        if config['stress_mode'] != 'none' or config['use_reference_stress']:
            raise ValueError('GOP-only Train/Validation contract required')
    else:
        from hierdrn.experiments.stress_backbones import (
            STUDY, stress_backbone_config, stress_features, feature_id)
        from hierdrn.experiments.reviewed_config import ReviewedConfig
        cfg = ReviewedConfig.from_dict(config)
        expected = stress_backbone_config(contract['backbone_id'], seed=cfg.seed,
            epochs=cfg.epochs, run_name=cfg.run_name, word_loss_weight=cfg.word_loss_weight,
            class_loss_weight=cfg.class_loss_weight, stress_mode=cfg.stress_mode,
            adapter_type=cfg.adapter_type, use_reference_stress=cfg.use_reference_stress)
        if (contract.get('study') != STUDY or cfg != expected or
                contract.get('stress_features') != stress_features(cfg) or
                contract.get('feature_id') != feature_id(cfg) or
                contract.get('stress_lpr_enabled') != (cfg.stress_mode != 'none') or
                contract.get('reference_stress_enabled') != cfg.use_reference_stress):
            raise ValueError('Stress-study contract/features differ')
    if state['status'] not in ('COMPLETE', 'PILOT_COMPLETE', 'INCOMPLETE'):
        raise ValueError('Unsupported run status')
    if [r['epoch'] for r in history] != list(range(1, len(history)+1)) or len(history) != state['completed_epochs']:
        raise ValueError('History/completed epoch count differs')
    if state['status'] == 'COMPLETE' and state['completed_epochs'] != 50:
        raise ValueError('COMPLETE requires50epochs')
    if state['best_epoch'] not in [r['epoch'] for r in history] or history[state['best_epoch']-1]['validation'] != metrics:
        raise ValueError('Best checkpoint metrics/history differ')
    if metrics['word']['stress']['pcc'] != state['best_pcc']:
        raise ValueError('Best PCC differs')
    with paths['validation_predictions.csv'].open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    keys = {(r['utt_id'], r['word_id']) for r in rows}
    if len(rows) != metrics['n_words'] or len(keys) != len(rows):
        raise ValueError('Prediction population/identity differs')
    loss = [float(config['word_loss_weight']), float(config['class_loss_weight'])]
    loss_hash = hashlib.sha256(json.dumps(loss, separators=(',', ':')).encode()).hexdigest()[:8]
    attempt = safe_name(state['attempt'])
    run_id = safe_name(f'{contract["backbone_id"].lower()}-seed{config["seed"]}-L{loss_hash}-{attempt}')
    hashes = {name: digest(path) for name, path in paths.items()}
    metadata = dict(schema='gop_github_run_v1', run_id=run_id, backbone=contract['backbone_id'],
        seed=config['seed'], original_run_name=config['run_name'], source_commit=contract['source']['git_commit'],
        status=state['status'], completed_epochs=state['completed_epochs'], best_epoch=state['best_epoch'],
        loss_weights=dict(word=loss[0], classification=loss[1]), metrics=metrics,
        training_seconds=state.get('training_seconds'), gpu=state.get('gpu'),
        peak_gpu_allocated_bytes=state.get('peak_gpu_allocated_bytes'), artifact_hashes=hashes,
        naming_note='Actual seed comes from contract, not the user-chosen run name')
    if mse_study:
        run_id=safe_name('phone_mse-'+run_id)
        metadata.update(schema='gop_phone_mse_run_v1',run_id=run_id,study='gop_phone_mse_v1',
            phone_supervision='mse_class_expectation',loss_weights=dict(word=loss[0],phone_mse=loss[1],classification=0.))
    if 'epoch_exports.json' in paths:
        metadata['epoch_outputs']=dict(schema='hierdrn_all_epoch_outputs_v1',count=state['completed_epochs'],
            includes=['model.pt','word_predictions.csv','phone_predictions.csv','metrics.json'],
            phone_scalar='class_expectation_0_to_2_not_regression',class_head_enabled=config['use_class_head'])
    if study == 'gop_stress':
        run_id = safe_name('stress-F'+contract['feature_id']+'-'+run_id)
        metadata.update(schema='gop_stress_github_run_v1', run_id=run_id,
            study=contract['study'], feature_id=contract['feature_id'],
            stress_features=contract['stress_features'])
    output = output/run_id
    output.mkdir(parents=True, exist_ok=True)
    contents = {name: path.read_bytes() for name, path in paths.items() if not name.startswith('epochs/')}
    contents['snapshot_manifest.json'] = encoded(dict(files=hashes, status=state['status']))
    contents['run.json'] = encoded(metadata)
    archive = output/'run_bundle.zip'
    with tempfile.TemporaryDirectory(prefix='hierdrn_run_zip_') as temporary:
        staged = Path(temporary)/'bundle.zip'
        with zipfile.ZipFile(staged, 'w', zipfile.ZIP_DEFLATED) as z:
            for name in sorted(set(contents) | set(paths)):
                info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
                info.compress_type = zipfile.ZIP_STORED if name.startswith('epochs/') else zipfile.ZIP_DEFLATED
                info.external_attr = 0o100644 << 16
                if name.startswith('epochs/'):
                    with z.open(info,'w',force_zip64=True) as target, paths[name].open('rb') as incoming:
                        shutil.copyfileobj(incoming,target)
                else:z.writestr(info, contents[name])
        if archive.exists() and digest(archive) != digest(staged):
            raise FileExistsError('Run archive already exists with different contents')
        if not archive.exists():
            shutil.copyfile(staged,archive)
    with zipfile.ZipFile(archive) as z:
        if z.testzip() is not None or any(hashlib.sha256(z.read(n)).hexdigest() != h for n, h in hashes.items()):
            raise ValueError('Run ZIP failed CRC/member verification')
    meta_path = output/'run.json'
    if meta_path.exists() and meta_path.read_bytes() != contents['run.json']:
        raise FileExistsError('Run metadata differs')
    meta_path.write_bytes(contents['run.json'])
    return metadata, archive, meta_path


def publish_run(client, source, output, csv_name='validation_predictions.csv', *, study='gop'):
    metadata, archive, meta = prepare_run(source, output, csv_name, study=study)
    directory = 'gop_phone_mse' if study=='gop_phone_mse' else 'gop_stress_backbones' if study == 'gop_stress' else 'gop_backbones'
    return publish_assets(client, tag='run-'+metadata['run_id'], target_commit=metadata['source_commit'],
        title=(metadata['original_run_name']+' | ' if study == 'gop_stress' else '')+
            f'{metadata["backbone"]} seed{metadata["seed"]} weights {metadata["loss_weights"]}',
        body=('Saved GOP + optional learner/reference stress run. ' if study == 'gop_stress' else 'Saved GOP-only run. ')+
            'Actual seed and loss weights are recorded in run.json. '
            'The verified ZIP contains checkpoint, predictions, history, metrics and original contract.',
        assets=[archive, meta], index_path='experiments/'+directory+'/runs/'+metadata['run_id']+'.json', metadata=metadata)


def publish_stress_run(client, source, output, csv_name='validation_predictions.csv'):
    return publish_run(client, source, output, csv_name, study='gop_stress')
