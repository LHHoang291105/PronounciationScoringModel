"""Attach verified learner/reference stress to existing official every-epoch runtime."""
import json
from pathlib import Path
from old_gop_baseline.artifacts import verify_data,sha256
from hierdrn.data.dataset import SpeechOceanNPZDataset
from hierdrn.data.reference_inputs import ReferenceStressDataset
from hierdrn.data.phone_quality import PhoneQualityDataset
from hierdrn.experiments.stress_backbones import stress_backbone_config,stress_features,feature_id
from .official_epoch_runtime import EpochTestBundle
from .official_protocol import check_populations
from .reviewed_runtime import source_identity

DATA_TAG='data-official-stress-sidecars-v1'
ARCHIVE_NAME='hierdrn_official_stress_sidecars.zip'


class OfficialStressBundle(EpochTestBundle):
    def __init__(self,repo,data,backbone='BASELINE_LSTM',*,stress_data,batch_id,seed=42,run_name='',
                 word_loss_weight=1.,class_loss_weight=1.,stress_mode='multi_only',
                 adapter_type='mlp',use_reference_stress=True):
        if type(seed) is not int or seed not in (42,43,44):raise ValueError('Choose seed42/43/44')
        self.stress_root=Path(stress_data).resolve();self.batch_id=batch_id
        super().__init__(repo,data,backbone,seed=seed,run_name=run_name,
            word_loss_weight=word_loss_weight,class_loss_weight=class_loss_weight)
        self.stress_expected=json.loads((self.repo/'configs/official_train_test/stress_sidecars.json').read_text())
        self.stress_hashes=verify_data(self.stress_root,self.stress_expected)
        if sha256(self.stress_root/'data_manifest.json')!=self.stress_expected['data_manifest_sha256']:
            raise ValueError('Stress sidecar manifest changed')
        for part in ('train','test'):
            if self.stress_expected['source_gop_sha256'][part]!=self.hashes['data/'+part+'.npz']:
                raise ValueError('Stress sidecar belongs to another GOP source')
        self.config=stress_backbone_config(backbone,seed=seed,run_name=run_name,
            word_loss_weight=word_loss_weight,class_loss_weight=class_loss_weight,
            stress_mode=stress_mode,adapter_type=adapter_type,use_reference_stress=use_reference_stress)
        self.dataset=self._stress_dataset('train')
        self._test_dataset=None
        from .gop_batch_runtime import EXTRA_SOURCES
        self.expected['source_files']=list(dict.fromkeys(self.expected['source_files']+list(EXTRA_SOURCES)+[
            'configs/official_train_test/stress_sidecars.json','src/hierdrn/experiments/official_stress_plan.py',
            'src/hierdrn/experiments/stress_backbones.py','src/hierdrn/training/official_stress_runtime.py',
            'src/hierdrn/training/official_batch_report.py','scripts/build_official_stress_package.py',
            'scripts/build_official_stress_notebook.py','notebooks/HierDRN_Stress_Train2500_Test2500_LSTM_Seed42.ipynb',
            'scripts/build_official_stress_full_notebook.py',
            'notebooks/HierDRN_Stress_Train2500_Test2500_FourBackbones_ThreeSeeds.ipynb']))
        self.source=source_identity(self.repo,self.expected)

    def _stress_dataset(self,part):
        path=self.root/'data'/(part+'.npz')
        aliases={str(path.resolve()):self.stress_expected['source_gop_paths'][part]}
        base=SpeechOceanNPZDataset(self.root/'data',part,expected_dimension=84,
            stress_mode=self.config.stress_mode,stress_sidecar_root=self.stress_root,source_path_aliases=aliases)
        if self.config.use_reference_stress:
            base=ReferenceStressDataset(base,self.stress_root,source_path_aliases=aliases)
        return PhoneQualityDataset(base,self.root/('quality_'+part+'.json'),self.vocabulary)

    def loader(self,partition,epoch=1,batch_size=25,*,completed_epochs=0):
        if partition=='test' and self._test_dataset is None:
            if type(epoch) is not int or not 1<=epoch<=50 or completed_epochs!=epoch:
                raise RuntimeError('Test requires matching completed training epoch')
            candidate=self._stress_dataset('test')
            check_populations(self.dataset.utt_ids,candidate.utt_ids)
            self._test_dataset=candidate
        return super().loader(partition,epoch=epoch,batch_size=batch_size,completed_epochs=completed_epochs)

    def verify(self,strict=False):
        if verify_data(self.stress_root,self.stress_expected)!=self.stress_hashes:
            raise ValueError('Stress inputs changed')
        if sha256(self.stress_root/'data_manifest.json')!=self.stress_expected['data_manifest_sha256']:
            raise ValueError('Stress manifest changed')
        super().verify(strict=strict)

    def contract(self):
        result=super().contract()
        result.update(input_study='official_gop_stress_v1',stress_features=stress_features(self.config),
            feature_id=feature_id(self.config),stress_data_hashes=self.stress_hashes,
            automatic_matrix=True,batch_id=self.batch_id,fresh_weights_per_case=True,
            learner_stress_provenance='Saved detector output; not expert ground truth')
        return result


def download_stress_inputs(client,destination,expected):
    from .github_store import ensure_private,REPOSITORY
    ensure_private(client)
    release=client.api('GET',f'repos/{REPOSITORY}/releases/tags/{DATA_TAG}')
    asset=next((a for a in release['assets'] if a['name']==ARCHIVE_NAME),None)
    if asset is None or asset['size']!=expected['bytes'] or asset.get('digest')!='sha256:'+expected['sha256']:
        raise ValueError('Official stress release asset differs')
    return client.download(asset,Path(destination)/ARCHIVE_NAME,expected['sha256'],expected['bytes'])
