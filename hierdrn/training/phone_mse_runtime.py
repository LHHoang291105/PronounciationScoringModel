"""Original model/data/optimizer; separate supervision and immutable run identity."""
from .gop_batch_runtime import BatchValBundle
from .reviewed_runtime import source_identity


class PhoneMSEBundle(BatchValBundle):
    phone_supervision='mse_class_expectation'

    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        if not self.config.use_class_head:raise ValueError('Keep the original three-logit phone head')
        extra=['src/hierdrn/experiments/phone_mse_plan.py','src/hierdrn/training/phone_mse_runtime.py',
            'scripts/recover_gop_batch_progress.py',
            'scripts/build_phone_mse_training_notebook.py','notebooks/HierDRN_GOP_PhoneMSE_AllBackbones_ThreeSeeds.ipynb']
        self.expected['source_files']=list(dict.fromkeys(self.expected['source_files']+extra))
        self.source=source_identity(self.repo,self.expected)

    def contract(self):
        result=super().contract()
        result.update(study='gop_phone_mse_v1',phone_supervision=self.phone_supervision,
            loss='word_mse_plus_phone_expected_mse',phone_head='unchanged_linear_128_to_3',
            phone_target='expert_mean_q1_plus_2q2',ce_training_weight=0.,
            loss_weight_semantics=dict(word_loss_weight='Word MSE',class_loss_weight='Phone MSE; legacy config field name'))
        return result

    def verify(self,strict=False):
        if self.phone_supervision!='mse_class_expectation':raise ValueError('Phone supervision changed')
        super().verify(strict=strict)
