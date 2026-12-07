"""Mean features over phones belonging to each word, without expert labels."""
import torch


def mean_word_features(features, padding, mapping, word_count):
    if (not isinstance(features, torch.Tensor) or features.ndim != 3 or
            not features.is_floating_point()):
        raise ValueError('Expected floating [B,L,D] features')
    if (padding.shape != features.shape[:2] or padding.dtype != torch.bool or
            mapping.shape != padding.shape or mapping.dtype != torch.long or
            any(t.device != features.device for t in (padding, mapping))):
        raise ValueError('Word alignment shape/device/dtype differs')
    if type(word_count) is not int or word_count <= 0:
        raise ValueError('Positive word_count required')
    if not torch.equal(mapping >= 0, ~padding) or (mapping[padding] != -1).any():
        raise ValueError('Word mapping and padding disagree')
    indices = mapping[~padding]
    selected = features[~padding]
    if not len(indices) or (indices >= word_count).any() or not torch.isfinite(selected).all():
        raise ValueError('Invalid valid-phone features or word index')
    counts = torch.bincount(indices, minlength=word_count)
    if (counts == 0).any():
        raise ValueError('A word has no phones')
    # A word may span phones in one utterance only, even with shared spelling.
    owners = torch.arange(features.shape[0], device=features.device)[:, None].expand_as(mapping)[~padding]
    pairs = torch.unique(indices * features.shape[0] + owners)
    if len(pairs) != word_count:
        raise ValueError('One word index cannot combine different utterances')
    pooled = features.new_zeros((word_count, features.shape[-1]))
    pooled.index_add_(0, indices, selected)
    return pooled / counts.to(features.dtype)[:, None]
