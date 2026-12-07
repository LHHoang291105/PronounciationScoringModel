"""Existing BiLSTM/LPR core with an explicit feature-before-head Word readout."""
from .stress_posterior import StressPosteriorModel


class WordFeatureMeanModel(StressPosteriorModel):
    def __init__(self, config):
        super().__init__(config, 'lpr')

    def forward_batch(self, batch):
        return super().forward_batch(batch, word_feature_mean=True)
