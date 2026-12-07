"""A CNN-kernel study bundle uses the unchanged official Train/Test trainer."""
from hierdrn.experiments.official_cnn_plan import cnn_config,kernel_values,STUDY
from .official_stress_runtime import OfficialStressBundle
from .reviewed_runtime import source_identity


class OfficialCNNBundle(OfficialStressBundle):
    def __init__(self,repo,data,*,stress_data,batch_id,cnn_variant,seed=42,run_name='',
                 word_loss_weight=1.,class_loss_weight=1.):
        self.cnn_variant=cnn_variant
        super().__init__(repo,data,'GRU',stress_data=stress_data,batch_id=batch_id,
            seed=seed,run_name=run_name,word_loss_weight=word_loss_weight,
            class_loss_weight=class_loss_weight,stress_mode='multi_only',adapter_type='mlp',use_reference_stress=True)
        self.config=cnn_config(cnn_variant,seed=seed,run_name=run_name,
            word_weight=word_loss_weight,class_weight=class_loss_weight)
        self.expected['source_files']=list(dict.fromkeys(self.expected['source_files']+[
            'src/hierdrn/experiments/official_cnn_plan.py','src/hierdrn/training/official_cnn_runtime.py',
            'scripts/recover_official_batch_progress.py','scripts/recover_gop_batch_progress.py',
            'scripts/build_official_cnn_notebook.py',
            'notebooks/HierDRN_GRU_Stress_CNN_ThreeSeeds.ipynb']))
        if cnn_variant=='NO_CNN':
            self.expected['source_files']+=['scripts/build_official_nocnn_notebook.py',
                'src/hierdrn/training/official_nocnn_comparison.py',
                'notebooks/HierDRN_GRU_Stress_NoCNN_ThreeSeeds.ipynb']
        if cnn_variant=='NO_MHSA':
            self.expected['source_files']+=['scripts/build_official_nocnn_notebook.py',
                'scripts/build_official_nomhsa_notebook.py',
                'src/hierdrn/training/official_nocnn_comparison.py',
                'notebooks/HierDRN_GRU_Stress_NoMHSA_ThreeSeeds.ipynb']
        self.source=source_identity(self.repo,self.expected)

    def contract(self):
        result=super().contract()
        result.update(cnn_study=STUDY,cnn_variant=self.cnn_variant,
            cnn_kernels=kernel_values(self.cnn_variant),cnn_scope='unit_and_word',
            checkpoint_selection='minimum_mean_Test_Word_MSE_with_epoch50_reference',
            primary_model_selection='minimum_test_word_mse_exploratory')
        if self.cnn_variant=='NO_CNN':result['cnn_enabled']=False
        if self.cnn_variant=='NO_MHSA':
            result.update(phone_use_mhsa=False,phone_context='LayerNorm(Dropout(GRU output)); no attention residual',
                cnn_enabled=True)
        return result
