"""Weight decay changes the optimizer, never model/loss/data configuration."""
from hierdrn.experiments.official_weight_decay_plan import DECAYS,STUDY,optimizer_spec
from .official_cnn_runtime import OfficialCNNBundle
from .reviewed_runtime import source_identity


class OfficialWeightDecayBundle(OfficialCNNBundle):
    def __init__(self,*args,optimizer_variant,**kwargs):
        if optimizer_variant not in DECAYS:raise ValueError('Unknown AdamW decay variant')
        self.optimizer_variant=optimizer_variant
        self.optimizer_spec=optimizer_spec(DECAYS[optimizer_variant])
        super().__init__(*args,cnn_variant='K131',**kwargs)
        self.expected['source_files']=list(dict.fromkeys(self.expected['source_files']+[
            'src/hierdrn/experiments/official_weight_decay_plan.py',
            'src/hierdrn/training/weight_decay_optimizer.py',
            'src/hierdrn/training/official_weight_decay_runtime.py',
            'scripts/build_official_weight_decay_notebook.py',
            'notebooks/HierDRN_GRU_Stress_CNN131_WeightDecay_ThreeSeeds.ipynb']))
        self.source=source_identity(self.repo,self.expected)

    def verify(self,strict=False):
        if self.optimizer_spec!=optimizer_spec(DECAYS[self.optimizer_variant]):
            raise ValueError('Optimizer spec differs from the registered decay variant')
        super().verify(strict=strict)

    def contract(self):
        result=super().contract()
        result.update(optimizer_study=STUDY,optimizer_variant=self.optimizer_variant,
            optimizer_spec=self.optimizer_spec,cnn_enabled=True,phone_use_mhsa=True,
            optimizer_control='AdamW zero decay; no old optimizer/model state loaded')
        return result
