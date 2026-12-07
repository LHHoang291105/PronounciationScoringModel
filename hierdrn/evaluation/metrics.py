"""Word metrics over globally collected unique words, never batch-average PCC."""
import torch
from hierdrn.data.dataset import HEAD_NAMES
from hierdrn.training.losses import word_view


def regression_metrics(prediction, target, *, scale=5.):
    p = torch.as_tensor(prediction, dtype=torch.float64).detach().cpu().flatten()
    t = torch.as_tensor(target, dtype=torch.float64).detach().cpu().flatten()
    if p.shape != t.shape or not torch.isfinite(p).all() or not torch.isfinite(t).all():
        raise ValueError("Metrics require equally sized finite vectors")
    if type(scale) not in (int, float) or not 0 < scale < float("inf"):
        raise ValueError("Metric inverse-normalization scale must be positive and finite")
    n = p.numel()
    reason = None
    if n < 2:
        reason = "fewer_than_two_words"
    elif torch.max(p) == torch.min(p):
        reason = "constant_prediction"
    elif torch.max(t) == torch.min(t):
        reason = "constant_target"
    pcc = None
    if reason is None:
        pc, tc = p - p.mean(), t - t.mean()
        pcc = float((torch.dot(pc, tc) / (pc.norm() * tc.norm())).clamp(-1., 1.))
    error = (p - t) * scale
    return dict(n_words=n, pcc=pcc, pcc_defined=reason is None, undefined_reason=reason,
                mae=None if n == 0 else float(error.abs().mean()),
                rmse=None if n == 0 else float(error.square().mean().sqrt()),
                error_units="original_word_score_0_to_10" if scale == 5 else "caller_scaled",
                inverse_normalization_scale=scale)


class WordMetricAccumulator:
    def __init__(self):
        self._seen = set()
        self._predictions = [[] for _ in HEAD_NAMES]
        self._targets = [[] for _ in HEAD_NAMES]
        self.records = []

    def add(self, outputs, batch):
        p, t, valid = word_view(outputs, batch)
        p, t, valid = p.detach().cpu(), t.detach().cpu(), valid.cpu()
        keys = batch["alignment"]["word_keys"]
        if self._seen.intersection(keys):
            raise ValueError("Word was counted twice across evaluation batches")
        if not torch.isfinite(p[valid]).all():
            raise ValueError("Nonfinite valid word prediction")
        self._seen.update(keys)
        for i, name in enumerate(HEAD_NAMES):
            self._predictions[i].extend(p[:, i][valid[:, i]].double().tolist())
            self._targets[i].extend(t[:, i][valid[:, i]].double().tolist())
        for row, key in enumerate(keys):
            if valid[row].any():
                self.records.append(dict(utt_id=key[0], word_id=int(key[1]),
                    predictions=[float(p[row, i]) * 5 if valid[row, i] else None for i in range(3)],
                    targets=[float(t[row, i]) * 5 if valid[row, i] else None for i in range(3)]))

    def compute(self):
        return dict(word_records=len(self.records), heads={name: regression_metrics(self._predictions[i], self._targets[i])
                                                        for i, name in enumerate(HEAD_NAMES)})


class PhoneMetricAccumulator:
    """Optional real-phone metrics on normalized[0,2], independent of LPR.

    Phone identities are (utterance_id, phone_position), not repeated words.
    This does not change WordMetricAccumulator or the validation word contract.
    """
    def __init__(self):
        self._seen=set();self._predictions=[];self._targets=[]
        self.records=[]

    def add(self,outputs,batch):
        p=outputs["phn_score_pred"].detach().cpu()
        t=batch["targets"]["phone_accuracy"].detach().cpu()
        valid=batch["inputs"]["phone_valid_mask"].cpu()
        padding=batch["inputs"]["padding_mask"].cpu()
        if (p.shape!=t.shape or valid.shape!=p.shape or valid.dtype!=torch.bool
                or padding.dtype!=torch.bool or not torch.equal(valid,~padding)):
            raise ValueError("Phone metric shape/mask mismatch")
        if "phone_accuracy_valid" in batch["targets"]:
            label_valid=batch["targets"]["phone_accuracy_valid"].cpu()
            if label_valid.shape!=valid.shape or label_valid.dtype!=torch.bool:raise ValueError("Invalid phone label mask")
            valid=valid&label_valid
        if not torch.isfinite(p[valid]).all() or not torch.isfinite(t[valid]).all():raise ValueError("Nonfinite valid phone score")
        if ((t[valid]<0)|(t[valid]>2)).any():raise ValueError("Phone target outside[0,2]")
        keys=[(uid,int(pos)) for b,uid in enumerate(batch["utt_ids"]) for pos in torch.where(valid[b])[0]]
        if len(set(keys))!=len(keys) or self._seen.intersection(keys):raise ValueError("Duplicate phone metric identity")
        phone_ids=batch['inputs'].get('phone_ids')
        mapping=batch.get('alignment',{}).get('phone_to_word')
        word_keys=batch.get('alignment',{}).get('word_keys')
        if phone_ids is not None:phone_ids=phone_ids.detach().cpu()
        if mapping is not None:mapping=mapping.detach().cpu()
        if phone_ids is not None and phone_ids.shape!=valid.shape:raise ValueError('Phone ID shape mismatch')
        if mapping is not None and mapping.shape!=valid.shape:raise ValueError('Phone word-map shape mismatch')
        records=[]
        for b,uid in enumerate(batch['utt_ids']):
            for pos in torch.where(valid[b])[0].tolist():
                word_id=None
                if mapping is not None and word_keys is not None:
                    word_index=int(mapping[b,pos])
                    if not 0<=word_index<len(word_keys) or word_keys[word_index][0]!=uid:
                        raise ValueError('Phone prediction word alignment mismatch')
                    word_id=int(word_keys[word_index][1])
                records.append(dict(utt_id=uid,phone_position=pos,word_id=word_id,
                    phone_id=None if phone_ids is None else int(phone_ids[b,pos]),
                    prediction=float(p[b,pos]),target=float(t[b,pos])))
        self._seen.update(keys);self._predictions.extend(p[valid].double().tolist());self._targets.extend(t[valid].double().tolist())
        self.records.extend(records)

    def compute(self):
        result=regression_metrics(self._predictions,self._targets,scale=1.)
        result["n_phones"]=result.pop("n_words");result["error_units"]="phone_accuracy_0_to_2"
        result["mse"]=None if result["rmse"] is None else result["rmse"]**2
        return result


def evaluate_validation(model, batches, expected_utterance_ids):
    """Caller supplies frozen Validation IDs and device-ready batches.

    Reject out-of-protocol/duplicate/missing utterances; restore the model mode.
    No Test loader construction, fitting, checkpoint selection or loss reweighting.
    The preflight invokes this only with synthetic unit-test fixtures.
    """
    ids = tuple(expected_utterance_ids)
    expected = set(ids)
    if not expected or len(expected) != len(ids):
        raise ValueError("Validation protocol requires nonempty unique utterance IDs")
    seen = set()
    accumulator = WordMetricAccumulator()
    was_training = model.training
    try:
        model.eval()
        with torch.no_grad():
            for batch in batches:
                current = set(batch["utt_ids"])
                if len(current) != len(batch["utt_ids"]) or current - expected or current & seen:
                    raise ValueError("Validation utterance outside frozen split or repeated")
                seen.update(current)
                accumulator.add(model.forward_batch(batch), batch)
        if seen != expected:
            raise ValueError("Incomplete frozen Validation population")
        return accumulator.compute(), accumulator.records
    finally:
        model.train(was_training)
