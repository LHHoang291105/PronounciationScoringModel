"""Reference-only view of already verified C2-E canonical classes.

No scores or detector validity determine the reference IDs. The existing C2-F
join verifies identity/labels; only reference_class is transformed into input.
"""
import torch
from torch.utils.data import Dataset
from .dataset import _check
from .stress_sidecar import StressSidecar


def embedding_reference_ids(reference_class,padding_mask):
    if (not isinstance(reference_class,torch.Tensor) or not isinstance(padding_mask,torch.Tensor)
            or reference_class.dtype!=torch.long or padding_mask.dtype!=torch.bool
            or reference_class.shape!=padding_mask.shape or reference_class.ndim<1
            or reference_class.device!=padding_mask.device):
        raise ValueError('Expected matching long reference classes and boolean padding mask')
    if ((reference_class < -1)|(reference_class>2)).any():raise ValueError('Reference class must be -1/0/1/2')
    if (reference_class[padding_mask]!=-1).any():raise ValueError('Padding cannot have a reference class')
    known=(reference_class>=0)&~padding_mask
    ids=torch.where(known,reference_class+2,torch.ones_like(reference_class))
    ids=ids.masked_fill(padding_mask,0)
    return ids,known


class ReferenceStressDataset(Dataset):
    """Keep all samples/targets while attaching independent reference inputs."""
    def __init__(self,base,sidecar_root,*,source_path_aliases=None):
        self.base=base
        self.provider=base.sidecar
        if self.provider is None:
            self.provider=StressSidecar(sidecar_root,base.partition,'all_nucleus_tagged',
                base.path,base._arrays,_check,source_path_aliases=source_path_aliases)

    def __len__(self):return len(self.base)

    def __getattr__(self,name):return getattr(self.base,name)

    def __getitem__(self,index):
        sample=self.base[index]
        if self.base.sidecar is not None:metadata=sample['stress']
        else:
            _,metadata=self.provider.sample(sample['utt_id'],sample['word_ids'].tolist(),sample['targets']['word_scores_raw'].numpy())
        ids,mask=embedding_reference_ids(metadata['reference_class'].long(),sample['inputs']['padding_mask'])
        sample['inputs']['reference_stress_ids']=ids
        sample['inputs']['reference_stress_mask']=mask
        return sample
