"""Derived labels and percentages for display only; no tensors or training losses."""
import math

DISPLAY_FIELDS = ('predicted_class_argmax', 'predicted_class_from_expected_score',
    'predicted_percent_0', 'predicted_percent_1', 'predicted_percent_2',
    'expert_percent_0', 'expert_percent_1', 'expert_percent_2',
    'expert_expected_score_0_to_2', 'expert_class_from_expected_score', 'expert_modal_classes',
    'expert_percent_at_argmax_class', 'expert_percent_at_expected_score_class')


def class_from_expected_score(score):
    """Threshold convention: [0,.5) -> 0, [.5,1.5) -> 1, [1.5,2] -> 2."""
    if not math.isfinite(score) or score < -1e-6 or score > 2+1e-6:
        raise ValueError('Expected quality score must be finite in [0,2]')
    return 0 if score < .5 else 1 if score < 1.5 else 2


def _distribution(row, prefix):
    values = [row.get(prefix+str(c)) for c in range(3)]
    missing = [v is None or v == '' for v in values]
    if all(missing):
        return None
    if any(missing):
        raise ValueError('Incomplete probability distribution')
    values = list(map(float, values))
    if (any(not math.isfinite(v) or v < 0 or v > 1+1e-6 for v in values)
            or not math.isclose(sum(values), 1, abs_tol=1e-6, rel_tol=0)):
        raise ValueError('Invalid probability distribution')
    return values


def phone_display_fields(row):
    """Keep original probabilities, logits and CE intact. Accept saved CSV strings."""
    result = dict.fromkeys(DISPLAY_FIELDS)
    p = _distribution(row, 'probability_')
    q = _distribution(row, 'target_probability_')
    if p is not None:
        argmax = max(range(3), key=lambda c: p[c])
        derived = class_from_expected_score(p[1]+2*p[2])
        result.update(predicted_class_argmax=argmax, predicted_class_from_expected_score=derived)
        for c in range(3):
            result[f'predicted_percent_{c}'] = round(100*p[c], 4)
    if q is not None:
        score = q[1]+2*q[2]
        result.update(expert_expected_score_0_to_2=score,
            expert_class_from_expected_score=class_from_expected_score(score),
            expert_modal_classes='|'.join(str(c) for c in range(3) if abs(q[c]-max(q)) <= 1e-6))
        for c in range(3):
            result[f'expert_percent_{c}'] = round(100*q[c], 4)
        if p is not None:
            result['expert_percent_at_argmax_class'] = round(100*q[argmax], 4)
            result['expert_percent_at_expected_score_class'] = round(100*q[derived], 4)
    return result


def phone_score_metrics(predictions, targets, *, class_head_enabled=True):
    """Global metrics of Class expectation vs expert expectation, native 0..2."""
    p, q = list(map(float, predictions)), list(map(float, targets))
    if len(p) != len(q) or any(not math.isfinite(v) or not -1e-6 <= v <= 2+1e-6 for v in p+q):
        raise ValueError('Invalid paired phone quality scores')
    if not class_head_enabled and p:
        raise ValueError('Disabled Class head cannot have phone predictions')
    result = dict(status='available' if p else 'unavailable', n_phones=len(p),
        score_source='Class expectation: probability_1+2*probability_2',
        target_source='Expert mean: target_probability_1+2*target_probability_2',
        error_units='phone_quality_0_to_2', phone_regression=False,
        mse_0_to_2=None, mae=None, rmse=None, pcc=None, pcc_defined=False)
    if not p:
        result['reason'] = 'Class head disabled' if not class_head_enabled else 'No valid phone pairs'
        return result
    n = len(p)
    mse = math.fsum((a-b)**2 for a,b in zip(p,q))/n
    result.update(mse_0_to_2=mse, mae=math.fsum(abs(a-b) for a,b in zip(p,q))/n, rmse=math.sqrt(mse))
    mp, mq = math.fsum(p)/n, math.fsum(q)/n
    vp, vq = math.fsum((v-mp)**2 for v in p), math.fsum((v-mq)**2 for v in q)
    if n >= 2 and max(p)>min(p) and max(q)>min(q) and vp > 0 and vq > 0:
        covariance = math.fsum((a-mp)*(b-mq) for a,b in zip(p,q))
        result.update(pcc=max(-1., min(1., covariance/math.sqrt(vp*vq))), pcc_defined=True)
    else:
        result['pcc_undefined_reason'] = 'Fewer than two pairs or constant prediction/target scores'
    return result


def phone_score_metrics_from_records(records, *, class_head_enabled):
    predictions, targets = [], []
    for row in records:
        p = _distribution(row, 'probability_')
        q = _distribution(row, 'target_probability_')
        if not class_head_enabled:
            if p is not None:
                raise ValueError('Disabled Class head has saved probabilities')
            continue
        if q is None:
            continue
        if p is None:
            raise ValueError('Missing Class probabilities for a labeled phone')
        predictions.append(p[1]+2*p[2]); targets.append(q[1]+2*q[2])
    return phone_score_metrics(predictions, targets, class_head_enabled=class_head_enabled)
