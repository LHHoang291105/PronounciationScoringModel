"""Full-epoch stress batch using existing features/model/CE training runtime."""
from .stress_backbone_runtime import StressBackboneBundle
from .reviewed_runtime import source_identity
from .gop_batch_runtime import EXTRA_SOURCES


class StressBatchBundle(StressBackboneBundle):
    log_full_metrics=True

    def __init__(self,*args,batch_id,**kwargs):
        self.batch_id=batch_id
        super().__init__(*args,**kwargs)
        extra=[*EXTRA_SOURCES,'src/hierdrn/experiments/stress_batch_plan.py',
            'src/hierdrn/training/stress_batch_runtime.py','scripts/recover_gop_batch_progress.py',
            'scripts/build_stress_batch_notebook.py','notebooks/HierDRN_GOP_Stress_CE_AllBackbones_ThreeSeeds.ipynb']
        self.expected['source_files']=list(dict.fromkeys(self.expected['source_files']+extra))
        self.source=source_identity(self.repo,self.expected)

    def contract(self):
        result=super().contract()
        result.update(automatic_matrix=True,batch_id=self.batch_id,fresh_weights_per_case=True)
        return result
