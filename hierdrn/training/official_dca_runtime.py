"""DCA architecture study, unchanged official every-epoch trainer and CE loss."""
from hierdrn.experiments.official_dca_plan import dca_config,DCA_SPEC,STUDY
from .official_cnn_runtime import OfficialCNNBundle
from .reviewed_runtime import source_identity


class OfficialDCABundle(OfficialCNNBundle):
    def __init__(self,*args,seed=42,run_name='',word_loss_weight=1.,class_loss_weight=1.,**kwargs):
        super().__init__(*args,cnn_variant='K131',seed=seed,run_name=run_name,
            word_loss_weight=word_loss_weight,class_loss_weight=class_loss_weight,**kwargs)
        self.config=dca_config(seed=seed,run_name=run_name,
            word_weight=word_loss_weight,class_weight=class_loss_weight)
        self.expected['source_files']=list(dict.fromkeys(self.expected['source_files']+[
            'src/hierdrn/models/deep_cross_attention.py',
            'src/hierdrn/experiments/official_dca_plan.py',
            'src/hierdrn/training/official_dca_runtime.py',
            'scripts/build_official_dca_notebook.py',
            'notebooks/HierDRN_GRU_Stress_DCA_AllTransformers_ThreeSeeds.ipynb']))
        self.source=source_identity(self.repo,self.expected)

    def contract(self):
        result=super().contract()
        result.update(dca_study=STUDY,dca_spec=DCA_SPEC.copy(),
            transformer_type='dca',cnn_enabled=True,phone_use_mhsa=True,
            primary_model_selection='minimum_test_word_mse_exploratory')
        return result
