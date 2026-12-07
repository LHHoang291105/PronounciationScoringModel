"""English expert quality targets only; no expert values in encoder inputs."""
import re
import torch
from torch.utils.data import Dataset
from .dataset import collate_phone_words


class PURDataset(Dataset):
    def __init__(self,base,annotations,vocabulary):
        self.base=base;self.annotations=annotations['utterances'];self.vocabulary=tuple(vocabulary)
        self.decoder_vocabulary=('<PAD>',)+tuple(p for p in vocabulary if p!='<PAD>' and not p.startswith('<UNUSED'))
        self.utt_ids=base.utt_ids;self.path=base.path;self.feature_columns=base.feature_columns
        if set(self.utt_ids)!=set(self.annotations):raise ValueError('Annotation coverage differs from Train2500')

    def __len__(self):return len(self.base)

    def __getitem__(self,index):
        sample=self.base[index];uid=sample['utt_id'];valid=sample['inputs']['phone_valid_mask']
        quality=torch.zeros((*valid.shape,3),dtype=torch.float32);ids=torch.zeros(valid.shape,dtype=torch.long)
        words=self.annotations[uid]
        if len(words)!=len(sample['word_ids']):raise ValueError('Word counts differ from annotation')
        for wid,word in zip(sample['word_ids'].tolist(),words):
            positions=sample['word_id']==wid
            phones=[self.vocabulary[p] for p in sample['inputs']['phone_ids'][positions].tolist()]
            if phones!=[re.sub(r'[012]$','',p) for p in word['phones']]:raise ValueError('Phone order/identity differs')
            q=torch.tensor(word['probabilities'],dtype=torch.float32)
            if q.shape!=(len(phones),3) or not torch.isfinite(q).all() or (q<0).any() or not torch.allclose(q.sum(-1),torch.ones(len(phones))):
                raise ValueError('Invalid expert distributions')
            means=q[:,1]+2*q[:,2]
            if not torch.allclose(means,sample['targets']['phone_accuracy'][positions],atol=1e-6,rtol=0):
                raise ValueError('Expert mean differs from frozen NPZ')
            quality[positions]=q
            ids[positions]=torch.tensor([self.decoder_vocabulary.index(p) for p in phones])
        trusted=valid&(quality[...,2]==1)
        result=dict(sample);result['targets']=dict(sample['targets'],pur_quality_probabilities=quality,
            pur_quality_valid=valid.clone(),pur_recognition_ids=ids.masked_fill(~trusted,0),
            pur_recognition_valid=trusted)
        return result


def collate_pur(samples):
    batch=collate_phone_words(samples)
    for name in ('pur_quality_probabilities','pur_quality_valid','pur_recognition_ids','pur_recognition_valid'):
        example=samples[0]['targets'][name]
        value=torch.zeros((*batch['inputs']['phone_ids'].shape,*example.shape[1:]),dtype=example.dtype)
        for i,sample in enumerate(samples):
            item=sample['targets'][name];value[i,:item.shape[0]]=item
        batch['targets'][name]=value
    return batch
