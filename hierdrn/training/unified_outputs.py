"""V2 local/Drive outputs with immutable snapshots; no model or training imports.

Readers follow a verified snapshot manifest. Only the latest pointer is replaced;
attempt/snapshot/ZIP contents are never silently overwritten.
"""
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import shutil
import uuid
import zipfile

from hierdrn.experiments.unified_config import ResolvedExperiment


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def _read(path):
    with Path(path).open(encoding='utf8') as stream:
        return json.load(stream)


def _bytes(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2,
                      allow_nan=False).encode('utf8')


def _child(root, relative):
    name = PurePosixPath(relative)
    if (not relative or name.is_absolute() or '..' in name.parts or '\\' in relative
            or ':' in relative or name.as_posix() != relative):
        raise ValueError('Unsafe output relative path')
    root = Path(root).resolve()
    path = root.joinpath(*name.parts).resolve()
    if not path.is_relative_to(root):
        raise ValueError('Output path/symlink escapes configured root')
    return path


def _new_file(path, data):
    # Exclusive creation also prevents a concurrent publisher overwriting a file.
    path = Path(path)
    with path.open('xb') as stream:
        stream.write(data); stream.flush(); os.fsync(stream.fileno())


def _replace_pointer(path, data):
    path = Path(path)
    temp = path.with_name('.' + path.name + '.' + uuid.uuid4().hex + '.partial')
    try:
        _new_file(temp, _bytes(data))
        os.replace(temp, path)
    finally:
        if temp.exists():
            temp.unlink()


def require_drive_mount():
    mount = Path('/content/drive')
    if os.name == 'nt' or not mount.is_mount():
        raise RuntimeError('SAVE_TO_DRIVE requires the mounted Colab Drive at /content/drive')
    return mount.resolve()


def new_attempt_id():
    return datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '_' + uuid.uuid4().hex[:16]


class UnifiedOutputStore:
    def __init__(self, config, bundle_fingerprint):
        if type(config) is not ResolvedExperiment:
            raise ValueError('Expected resolved V2 config')
        if (type(bundle_fingerprint) is not str or len(bundle_fingerprint) != 64
                or any(c not in '0123456789abcdef' for c in bundle_fingerprint)):
            raise ValueError('Expected bundle SHA256 fingerprint')
        self.config = config
        self.bundle_fingerprint = bundle_fingerprint

    def _roots(self):
        policy = self.config.output
        local = Path(policy.local_root)
        destination = Path(policy.effective_root)
        if not local.is_absolute() or not destination.is_absolute():
            raise ValueError('Output path syntax is incompatible with the current operating system')
        local, destination = local.resolve(), destination.resolve()
        # Local evidence must remain outside the standard Drive mount.
        if os.name != 'nt' and local.is_relative_to(Path('/content/drive').resolve()):
            raise ValueError('local_root must be runtime storage, not Drive storage')
        if policy.save_to_drive:
            mount = require_drive_mount()
            if not destination.is_relative_to(mount):
                raise ValueError('OUTPUT_ROOT must remain inside the verified Drive mount')
        return local, destination

    @property
    def relative_selection(self):
        r = self.config
        return f'{r.output.run_name}/{r.feature.condition}/{r.architecture.tag}/seed{r.seed}'

    def locations(self):
        local, destination = self._roots()
        return dict(local_selection=_child(local, self.relative_selection),
                    selection=_child(destination, self.relative_selection))

    def prepare(self):
        """Check destination and write permission before any training/optimizer."""
        locations = self.locations()  # Drive errors occur before any mkdir.
        for path in set(locations.values()):
            path.mkdir(parents=True, exist_ok=True)
            probe = _child(path, '.write_probe_' + uuid.uuid4().hex)
            try:
                _new_file(probe, b'write probe')
            finally:
                if probe.exists(): probe.unlink()
        return locations

    def create_workspace(self, attempt_id):
        self.config.output_layout(attempt_id)  # Validate date and identifier.
        location = self.prepare()['local_selection']
        workspace = _child(location, 'work/' + attempt_id)
        workspace.parent.mkdir(parents=True, exist_ok=True)
        workspace.mkdir(exist_ok=False)
        _replace_pointer(_child(location, 'active_local_attempt.json'), dict(attempt_id=attempt_id))
        return workspace

    def identity(self):
        r = self.config
        return dict(condition=r.feature.condition, seed=r.seed,
                    runtime_fingerprint=r.runtime_fingerprint,
                    unified_model_fingerprint=r.model_fingerprint,
                    bundle_fingerprint=self.bundle_fingerprint)

    def _state(self, local):
        local = Path(local).resolve()
        locations = self.locations()
        work = _child(locations['local_selection'], 'work')
        if local.parent != work or local.is_symlink():
            raise ValueError('Attempt workspace is outside its local output namespace')
        state = _read(_child(local, 'run_manifest.json'))
        if any(state.get(k) != v for k, v in self.identity().items()):
            raise ValueError('Attempt identity differs from active config/source/output selection')
        if state.get('attempt_id') != local.name:
            raise ValueError('Attempt ID and workspace disagree')
        self.config.output_layout(local.name)
        epochs = state.get('completed_epochs')
        if (state.get('status') not in ('INCOMPLETE', 'COMPLETE', 'INVALID')
                or type(epochs) is not int or not 0 <= epochs <= 50
                or (state['status'] != 'INCOMPLETE' and epochs != 50)):
            raise ValueError('Invalid status/epoch count')
        return local, state, locations

    @staticmethod
    def _best_group(local, state):
        meta_path = local / 'best_checkpoint_metadata.json'
        if not meta_path.exists():
            if state['status'] == 'COMPLETE':
                raise ValueError('COMPLETE requires an eligible best-checkpoint group')
            return
        meta = _read(meta_path)
        epoch = meta.get('epoch')
        if epoch is None:
            if state['status'] == 'COMPLETE': raise ValueError('COMPLETE has no eligible checkpoint')
            return
        value = meta.get('selection_value')
        if (type(epoch) is not int or not 1 <= epoch <= state['completed_epochs']
                or meta.get('selection_metric') != 'validation_word_stress_pcc'
                or type(value) not in (int, float) or not math.isfinite(value) or not -1 <= value <= 1):
            raise ValueError('Invalid best-checkpoint selection metadata')
        for name, key in (('best_model.pt', 'checkpoint_sha256'),
                          ('validation_predictions_best.csv', 'predictions_sha256'),
                          ('validation_phone_predictions_best.csv', 'phone_predictions_sha256')):
            file = _child(local, name)
            if not file.is_file() or digest(file) != meta.get(key):
                raise IOError('Best-checkpoint group hash mismatch: ' + name)

    def publish(self, local, tag, *, export_zip=False):
        """Publish a snapshot; callers flush log/checkpoint writes before this call."""
        if (type(tag) is not str or not tag or len(tag) > 80
                or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in tag)):
            raise ValueError('Snapshot tag must be a simple identifier')
        local, state, locations = self._state(local)
        self._best_group(local, state)
        selection = locations['selection']
        attempt = _child(selection, 'attempts/' + state['attempt_id'])
        snapshot = _child(attempt, 'snapshots/' + tag)
        files = []
        for file in local.iterdir():
            if file.is_symlink(): raise ValueError('Symlinks are not output artifacts')
            if file.is_file() and not file.name.startswith('.') and not file.name.endswith('.partial'):
                if file.name in ('snapshot_manifest.json', 'FINALIZED.json'):
                    raise ValueError('Reserved snapshot metadata is not a source artifact')
                if PurePosixPath(file.name).name != file.name: raise ValueError('Unsafe artifact name')
                files.append(file)
        if not any(p.name == 'model_configuration.json' for p in files):
            raise ValueError('Missing model configuration artifact')
        expected = {p.name: digest(p) for p in sorted(files)}
        finalized = _child(attempt, 'FINALIZED.json')
        if finalized.exists() and _read(finalized).get('files') != expected:
            raise FileExistsError('Cannot alter a finalized attempt; create a fresh attempt')
        snapshot.parent.mkdir(parents=True, exist_ok=True)
        snapshot.mkdir(exist_ok=False)
        for source in files:
            target = _child(snapshot, source.name)
            with source.open('rb') as incoming, target.open('xb') as outgoing:
                shutil.copyfileobj(incoming, outgoing)
                outgoing.flush(); os.fsync(outgoing.fileno())
            if digest(target) != expected[source.name]: raise IOError('Snapshot copy hash mismatch')
        manifest = dict(schema_version=2, **self.identity(), attempt_id=state['attempt_id'],
                        status=state['status'], completed_epochs=state['completed_epochs'], files=expected)
        _new_file(_child(snapshot, 'snapshot_manifest.json'), _bytes(manifest))
        self._verify_snapshot(snapshot)
        archive = None
        if export_zip and self.config.output.export_zip:
            # Preserve a distinct archive for an INCOMPLETE manual export.
            layout = self.config.output_layout(state['attempt_id'])
            archive = Path(layout['zip_path']).resolve()
            if state['status'] == 'INCOMPLETE':
                archive = archive.with_name(archive.stem + '__' + tag + '.zip')
            if not archive.is_relative_to(selection): raise ValueError('ZIP escapes output selection')
            archive.parent.mkdir(parents=True, exist_ok=True)
            self._zip(snapshot, archive)
        if state['status'] in ('COMPLETE', 'INVALID') and not finalized.exists():
            _new_file(finalized, _bytes(manifest))
        relative = snapshot.relative_to(selection).as_posix()
        pointer = dict(schema_version=2, snapshot_relative_path=relative,
                       attempt_id=state['attempt_id'], files=expected, **self.identity())
        _replace_pointer(_child(selection, 'latest_snapshot.json'), pointer)
        return dict(status=state['status'], snapshot=str(snapshot), output=str(selection),
                    attempt_id=state['attempt_id'], zip_path=None if archive is None else str(archive))

    def _verify_snapshot(self, snapshot):
        snapshot = Path(snapshot)
        manifest = _read(_child(snapshot, 'snapshot_manifest.json'))
        if (manifest.get('schema_version') != 2
                or any(manifest.get(k) != v for k, v in self.identity().items())
                or type(manifest.get('files')) is not dict):
            raise ValueError('Snapshot schema/identity differs')
        self.config.output_layout(manifest.get('attempt_id'))
        for name, expected in manifest['files'].items():
            if PurePosixPath(name).name != name or not name:
                raise ValueError('Unsafe snapshot artifact name')
            file = _child(snapshot, name)
            if not file.is_file() or digest(file) != expected:
                raise IOError('Snapshot integrity mismatch: ' + name)
        return manifest

    def verify_latest(self):
        selection = self.locations()['selection']
        pointer = _read(_child(selection, 'latest_snapshot.json'))
        if (pointer.get('schema_version') != 2
                or any(pointer.get(k) != v for k, v in self.identity().items())):
            raise ValueError('Latest pointer identity differs')
        self.config.output_layout(pointer.get('attempt_id'))
        snapshot = _child(selection, pointer['snapshot_relative_path'])
        expected_parent = _child(selection, 'attempts/' + pointer['attempt_id'] + '/snapshots')
        if snapshot.parent != expected_parent:
            raise ValueError('Latest pointer does not identify its attempt snapshot')
        manifest = self._verify_snapshot(snapshot)
        if manifest['attempt_id'] != pointer['attempt_id'] or manifest['files'] != pointer['files']:
            raise ValueError('Pointer and committed snapshot disagree')
        return snapshot, manifest

    @staticmethod
    def _zip(snapshot, archive):
        expected = {p.name: digest(p) for p in snapshot.iterdir() if p.is_file()}
        if archive.exists():
            UnifiedOutputStore._verify_zip(archive, expected)
            return
        # Exclusive creation protects existing downloads. A failed new ZIP is ours
        # to remove; snapshots and prior committed exports are left untouched.
        created = False
        try:
            with archive.open('xb') as stream:
                created = True
                with zipfile.ZipFile(stream, 'w', compression=zipfile.ZIP_DEFLATED) as z:
                    for name in sorted(expected): z.write(snapshot / name, name)
                stream.flush(); os.fsync(stream.fileno())
            UnifiedOutputStore._verify_zip(archive, expected)
        except BaseException:
            if created and archive.exists(): archive.unlink()
            raise

    @staticmethod
    def _verify_zip(archive, expected):
        with zipfile.ZipFile(archive) as z:
            if len(z.namelist()) != len(expected) or set(z.namelist()) != set(expected) or z.testzip() is not None:
                raise IOError('ZIP member/CRC mismatch')
            for name, h in expected.items():
                if hashlib.sha256(z.read(name)).hexdigest() != h: raise IOError('ZIP content hash mismatch')

    def latest_local_workspace(self):
        location = self.locations()['local_selection']
        pointer = _child(location, 'active_local_attempt.json')
        if not pointer.exists(): return None
        attempt_id = _read(pointer)['attempt_id']
        self.config.output_layout(attempt_id)
        local = _child(location, 'work/' + attempt_id)
        self._state(local)
        return local
