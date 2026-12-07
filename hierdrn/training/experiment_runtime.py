"""Verified portable selection for E1-E4 and independent C2-L3 ablations."""
import json
from pathlib import Path
from hierdrn.data.dataset import SpeechOceanNPZDataset
from hierdrn.data.normalization import file_hash
from hierdrn.models.experiment_factory import resolve_config,make_paired_model,ALL_CONDITIONS
from .colab_runtime import E0Bundle,load_e0_bundle,verify_staged,safe_relative,atomic_json
from .protocol import canonical_hash


def verify_sidecars(root):
    root=Path(root);manifest=json.loads((root/'manifests/sidecar_archive.json').read_text(encoding='utf8'))
    if manifest.get('schema_version')!=1 or manifest.get('kind')!='sidecar':raise ValueError('Sidecar archive schema differs')
    result={}
    for relative,record in manifest['files'].items():
        path=safe_relative(root,relative)
        if not path.is_file() or path.stat().st_size!=record['bytes'] or file_hash(path)!=record['sha256']:
            raise ValueError('Sidecar resource hash differs: '+relative)
        result[relative]=record['sha256']
    return result


class SelectedBundle(E0Bundle):
    @property
    def model_config(self):return self.selected_config

    @property
    def run_name(self):return f'{self.condition}_seed{self.seed}'

    @property
    def fingerprint(self):
        return canonical_hash(dict(hashes=self.hashes,condition=self.condition,seed=self.seed,
            model_config=self.model_config.to_json()))

    def verify(self):
        verified=verify_staged(self.root)
        if self.model_config.stress.active or self.model_config.reference.enabled:verified.update(verify_sidecars(self.root))
        lock=self.root/'runtime/selected_run.json'
        if self.selection_locked and json.loads(lock.read_text())!=dict(condition=self.condition,seed=self.seed):
            raise ValueError('Runtime selector changed; start a new runtime for another run')
        return verified

    def make_model(self):
        model,self.initialization_audit=make_paired_model(self.model_config,self.seed)
        return model

    def checkpoint_contract(self):
        contract=super().checkpoint_contract()
        contract.update(seed=self.seed,condition=self.condition,architecture_variant=self.model_config.architecture_variant,
            stress_mode=self.model_config.stress.stress_mode,adapter_type=self.model_config.stress.adapter_type,
            code_data_sidecar_hashes=self.hashes,initialization='matched_baseline_common_tensors_independent_component_rng_v1')
        if self.model_config.reference.enabled:
            contract['reference_stress']=dict(enabled=True,scale=self.model_config.reference.scale,
                source='verified_C2E_reference_class',mapping='PAD0_NA1_unstressed2_primary3_secondary4',
                eligibility='all_explicit_reference_vowels_independent_of_LPR_validity',expert_scores_as_input=False)
        return contract


def load_selected_bundle(root,condition,seed,*,lock_selection=True):
    if condition not in ALL_CONDITIONS or type(seed) is not int or seed not in (42,43,44):
        raise ValueError('Choose one E1-E4/architecture condition and seed42/43/44')
    base=load_e0_bundle(root);bundle=SelectedBundle(**vars(base))
    bundle.condition=condition;bundle.seed=seed;bundle.selected_config=resolve_config(base.protocol,condition)
    bundle.selection_locked=lock_selection
    needs_reference=bundle.model_config.reference.enabled
    if bundle.model_config.stress.active or needs_reference:
        bundle.hashes={**bundle.hashes,**verify_sidecars(bundle.root)}
        sidecar_root=bundle.root/'sidecars'
        aliases={str(bundle.dataset.path.resolve()):bundle.roles['training_npz']['original_path']}
    if bundle.model_config.stress.active:
        bundle.dataset=SpeechOceanNPZDataset(bundle.dataset.path.parent,'train',expected_dimension=84,
            stress_mode=bundle.model_config.stress.stress_mode,stress_sidecar_root=sidecar_root,
            source_path_aliases=aliases)
    if needs_reference:
        from hierdrn.data.reference_inputs import ReferenceStressDataset
        bundle.dataset=ReferenceStressDataset(bundle.dataset,sidecar_root,source_path_aliases=aliases)
    if lock_selection:
        lock=bundle.root/'runtime/selected_run.json';selection=dict(condition=condition,seed=seed)
        if lock.exists() and json.loads(lock.read_text())!=selection:raise ValueError('One condition/seed per runtime; use a new runtime')
        atomic_json(lock,selection)
    return bundle


def executing_source_hashes():
    """Hash the source actually imported, not an unrelated staged code archive."""
    package = Path(__file__).resolve().parents[1]
    return {'executing/src/hierdrn/' + p.relative_to(package).as_posix(): file_hash(p)
            for p in sorted(package.rglob('*.py')) if '__pycache__' not in p.parts}


def claim_unified_selection(directory, selection):
    """Exclusive, fail-closed runtime lock; never replace another selection."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / 'selected_unified_run.json'
    try:
        with path.open('x', encoding='utf8') as stream:
            json.dump(selection, stream, ensure_ascii=False, sort_keys=True, allow_nan=False)
            stream.flush()
            import os
            os.fsync(stream.fileno())
    except FileExistsError:
        try:
            actual = json.loads(path.read_text(encoding='utf8'))
        except (ValueError, OSError) as error:
            raise RuntimeError('Malformed/incomplete runtime lock; use a new runtime') from error
        if actual != selection:
            raise ValueError('Runtime config/source/output changed; use a new runtime')
    return path


class UnifiedBundle(E0Bundle):
    @property
    def model_config(self): return self.selected_config

    @property
    def condition(self): return self.selected_config.feature.condition

    @property
    def seed(self): return self.selected_config.seed

    @property
    def run_name(self): return self.selected_config.output.run_name

    @property
    def fingerprint(self):
        return canonical_hash(dict(hashes=self.hashes,
                                   runtime=self.selected_config.runtime_fingerprint))

    def selection(self):
        return dict(schema_version=2, runtime_fingerprint=self.selected_config.runtime_fingerprint,
                    bundle_fingerprint=self.fingerprint)

    def verify(self):
        verified = verify_staged(self.root)
        feature = self.selected_config.feature
        if feature.lpr_enabled or feature.reference_enabled:
            verified.update(verify_sidecars(self.root))
        verified.update(executing_source_hashes())
        if self.selection_locked:
            path = self.root / 'runtime/selected_unified_run.json'
            if not path.is_file() or json.loads(path.read_text(encoding='utf8')) != self.selection():
                raise ValueError('Unified runtime selection changed; use a new runtime')
        return verified

    def execution_is_staged(self):
        package = Path(__file__).resolve().parents[1]
        for name, h in executing_source_hashes().items():
            relative = name.removeprefix('executing/')
            actual = package / relative.removeprefix('src/hierdrn/')
            staged = self.root / relative
            if actual.resolve() != staged.resolve() or self.hashes.get(relative) != h:
                return False
        return True

    def assert_training_ready(self, user_requested):
        if user_requested is not True or self.selected_config.run_training is not True:
            raise RuntimeError('Unified training requires RUN_TRAINING=True and explicit user execution')
        if self.verify() != self.hashes:
            raise RuntimeError('Unified source/data changed after inspection')
        if not self.execution_is_staged():
            raise RuntimeError('V2 executing source is not the verified staged package; build/stage the V2 package first')

    def make_model(self):
        from hierdrn.models.experiment_factory import make_unified_model
        model, self.initialization_audit = make_unified_model(self.selected_config)
        return model

    def checkpoint_contract(self):
        from .checkpoint import unified_checkpoint_contract
        result = unified_checkpoint_contract(super().checkpoint_contract(), self.selected_config)
        result.update(code_data_sidecar_hashes=self.hashes,
                      initialization='unified_v2_independent_components_v1')
        return result

    @property
    def output_store(self):
        from .unified_outputs import UnifiedOutputStore
        return UnifiedOutputStore(self.selected_config, self.fingerprint)

    def prepare_output(self, output_base):
        locations = self.output_store.locations()
        if Path(output_base).resolve() != locations['selection']:
            raise ValueError('Output base differs from the selected V2 output namespace')
        return self.output_store.prepare()

    def create_attempt_workspace(self, attempt):
        return self.output_store.create_workspace(attempt)

    def publish_attempt(self, local, output_base, tag):
        if Path(output_base).resolve() != self.output_store.locations()['selection']:
            raise ValueError('Output base differs from active V2 config')
        return self.output_store.publish(local, tag,
            export_zip=(tag == 'final' or tag.startswith('manual_export_')))

    def run_metadata(self):
        return dict(schema_version=2, **self.output_store.identity(),
                    requested_configuration=self.requested_config.to_dict(),
                    effective_configuration=self.selected_config.effective_dict(),
                    study_status=self.selected_config.study_status,
                    output_policy=self.selected_config.output.to_dict(),
                    execution_source_is_staged=self.execution_is_staged())

    def preview(self):
        result = self.requested_config.preview()
        result.update(bundle_fingerprint=self.fingerprint, input_hashes=dict(self.hashes),
                      execution_source_is_staged=self.execution_is_staged(),
                      validation_scope='verified_train_data_and_config_gpu_training_not_executed')
        return result


def load_unified_bundle(root, config, *, lock_selection=True):
    """Read existing Train/sidecars; no refit, inference, output export or training."""
    from hierdrn.experiments.unified_config import UnifiedExperimentConfig
    if type(config) is not UnifiedExperimentConfig or type(lock_selection) is not bool:
        raise ValueError('Expected UnifiedExperimentConfig and bool lock_selection')
    base = load_e0_bundle(root)
    bundle = UnifiedBundle(**vars(base))
    bundle.requested_config = config
    bundle.selected_config = config.resolve()
    bundle.selection_locked = lock_selection
    feature = bundle.selected_config.feature
    if feature.lpr_enabled or feature.reference_enabled:
        bundle.hashes = {**bundle.hashes, **verify_sidecars(bundle.root)}
        sidecars = bundle.root / 'sidecars'
        aliases = {str(bundle.dataset.path.resolve()): bundle.roles['training_npz']['original_path']}
    if feature.lpr_enabled:
        bundle.dataset = SpeechOceanNPZDataset(bundle.dataset.path.parent, 'train',
            expected_dimension=84, stress_mode=feature.stress_mode,
            stress_sidecar_root=sidecars, source_path_aliases=aliases)
    if feature.reference_enabled:
        from hierdrn.data.reference_inputs import ReferenceStressDataset
        bundle.dataset = ReferenceStressDataset(bundle.dataset, sidecars, source_path_aliases=aliases)
    bundle.hashes = {**bundle.hashes, **executing_source_hashes()}
    if lock_selection:
        claim_unified_selection(bundle.root / 'runtime', bundle.selection())
    return bundle
