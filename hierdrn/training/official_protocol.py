"""Full official Train2500/Test2500 protocol, distinct from development studies."""
import hashlib
import json
import math
import re

STUDY = 'official_gop_train2500_test2500_v1'
DATA_TAG = 'data-official-gop2500-v1'
SOURCE_TAG = 'hierdrn-official2500-v1'


def parse_experts(word):
    reference = word['ref-phones'].split()
    if len(word['phones']) != 5 or not reference:
        raise ValueError('Expected five expert annotations')
    ratings = []
    for text in word['phones']:
        phones, scores = [], []
        for token in text.split():
            match = re.fullmatch(r'(?:([A-Z]+[012]?)|\{([A-Z]+[012]?)\}|\(([A-Z]+[012]?)\)|\[([A-Z]+[012]?)\])', token)
            if match is None: raise ValueError('Unknown original expert annotation')
            normal, accent, wrong, inserted = match.groups()
            if inserted: continue
            phones.append(normal or accent or wrong)
            scores.append(2 if normal else 1 if accent else 0)
        if phones != reference: raise ValueError('Expert/reference alignment differs')
        ratings.append(scores)
    return dict(phones=reference, probabilities=[
        [sum(r[i] == c for r in ratings)/5 for c in range(3)] for i in range(len(reference))])


def fit_train_statistics(arrays):
    """Only the official training array is accepted; labels are never accessed."""
    import numpy as np
    x, mask, ids = arrays['x'], arrays['mask'], arrays['utt_ids'].tolist()
    if len(ids) != len(set(ids)) or mask.dtype != np.bool_ or mask.shape != x.shape[:2]:
        raise ValueError('Invalid Train feature population')
    count = 0
    mean = np.zeros(x.shape[-1], dtype=np.float64); m2 = np.zeros_like(mean)
    for row in sorted(range(len(ids)), key=lambda i:ids[i]):
        values = x[row, mask[row]].astype(np.float64)
        if not len(values) or not np.isfinite(values).all(): raise ValueError('Invalid Train features')
        n = len(values); local_mean = values.mean(0); delta = local_mean-mean; total = count+n
        m2 += ((values-local_mean)**2).sum(0) + delta*delta*(count*n/total)
        mean += delta*(n/total); count = total
    std = np.sqrt(np.maximum(m2/count, 0))
    return dict(schema='official_train_statistics_v1', fit_partition='official_train',
        fit_utterance_ids=sorted(ids), valid_phone_count=count, feature_columns=arrays['feature_columns'].tolist(),
        mean=mean.tolist(), std=std.tolist(), scale=np.where(std <= 1e-8,1.,std).tolist(),
        epsilon=1e-8, variance_ddof=0, arithmetic='float64 Welford; masked real phones only')


def check_populations(train_ids, test_ids, expected=2500):
    if (len(train_ids) != expected or len(test_ids) != expected or
            len(set(train_ids)) != expected or len(set(test_ids)) != expected or set(train_ids)&set(test_ids)):
        raise ValueError('Official Train/Test population counts or overlap differ')


def regression(predictions, targets):
    import numpy as np
    p, t = np.asarray(predictions,dtype=np.float64), np.asarray(targets,dtype=np.float64)
    if p.shape != t.shape or not len(p) or not np.isfinite(p).all() or not np.isfinite(t).all():
        raise ValueError('Invalid metric arrays')
    mse = float(((p-t)**2).mean())
    defined = bool(len(p)>1 and np.ptp(p)>0 and np.ptp(t)>0)
    return dict(n=len(p),pcc=float(np.corrcoef(p,t)[0,1]) if defined else None,pcc_defined=defined,
        mae=float(abs(p-t).mean()),rmse=math.sqrt(mse),mse_0_to_10=mse,mse_0_to_2=mse/25)


def sha_bytes(value): return hashlib.sha256(value).hexdigest()


def json_bytes(value):
    return json.dumps(value,sort_keys=True,ensure_ascii=False,indent=2,allow_nan=False).encode('utf8')
