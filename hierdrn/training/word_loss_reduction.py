"""Paired LSTM GOP-only experiment: CE + mean versus CE + sum of Word MSEs.

Reuses the unchanged model, criterion, training, exports and selected-Test protocol.
No optimization or network requests occur on import.
"""
import hashlib
import json
from pathlib import Path

from old_gop_baseline.artifacts import atomic_json, claim
from hierdrn.experiments.validation13_plan import make_plan as base_plan
from . import validation13_store as store
from .github_store import encoded, publish_assets
from .validation13_runtime import ValidationBundle

STUDY = 'validation13_lstm_gop_word_reduction_v1'
SOURCE_TAG = 'hierdrn-lstm-gop-word-sum-v1'
NAME = 'HierDRN_LSTM_GOPOnly_WordMean_vs_WordSum_ThreeSeeds.ipynb'
FORMULAS = {
    'mean': 'ClassCE + (AccuracyMSE + StressMSE + TotalMSE) / 3',
    'sum': 'ClassCE + AccuracyMSE + StressMSE + TotalMSE',
}


def make_plans(*, reductions=('mean', 'sum'), seeds=(42, 43, 44)):
    if (not reductions or len(set(reductions)) != len(reductions)
            or any(r not in FORMULAS for r in reductions)):
        raise ValueError('Choose unique mean/sum reductions')
    plans = {}
    for reduction in reductions:
        plan = base_plan(seeds=seeds, features=('gop_only',),
            word_weight=3. if reduction == 'sum' else 1., class_weight=1.,
            dataset_profile='stress_stratified_v2')
        plan.pop('plan_id')
        cases = [dict(c, case_id='word' + reduction + '-' + c['case_id'],
                      word_reduction=reduction, objective_formula=FORMULAS[reduction])
                 for c in plan['cases'] if c['backbone'] == 'BASELINE_LSTM']
        plan.update(study=STUDY, cases=cases, total_runs=len(cases),
            backbones=['BASELINE_LSTM'], word_reduction=reduction,
            objective_formula=FORMULAS[reduction], class_objective='soft_target_ce',
            word_metric_reduction='mean_in_both_arms', fresh_initialization=True,
            paper_word_reduction_confirmed=False)
        plan['plan_id'] = hashlib.sha256(encoded(plan)).hexdigest()[:16]
        plans[reduction] = plan
    return plans


def audit_complete_word_heads(bundle):
    """3 * element mean equals the sum of task means only for matched masks."""
    counts = {}
    for partition in ('train', 'validation'):
        count = 0
        for raw in bundle.loader(partition):
            targets = raw['targets']
            word_valid = targets['word_target_valid']
            valid = targets.get('word_score_valid')
            if valid is not None:
                valid = valid[word_valid]
                if valid.ndim != 2 or valid.shape[1] != 3 or not bool(valid.all()):
                    raise ValueError('Word sum equivalence requires all three task labels per word')
            scores = targets['word_scores'][word_valid]
            if scores.ndim != 2 or scores.shape[1] != 3 or not bool(scores.isfinite().all()):
                raise ValueError('Expected three finite Word labels')
            count += int(word_valid.sum())
        if count != bundle.expected['counts'][partition]['words']:
            raise ValueError('Incomplete Word label audit')
        counts[partition] = count
    return counts


def prepare_phase(repo, data, plan, progress, client):
    """Read GitHub even with uploads off; refuse a lost partial checkpoint."""
    first = ValidationBundle(repo, data, plan['cases'][0], dataset_profile=plan['dataset_profile'])
    first.verify(strict=True)
    identity = dict(plan=plan, source=first.source,
                    dataset=first.contract()['dataset_manifest_sha256'])
    key = hashlib.sha256(encoded(identity)).hexdigest()[:16]
    root = Path(progress).resolve() / ('validation13-' + key)
    root.mkdir(parents=True, exist_ok=True)
    claim(root / 'plan.json', identity)
    path = root / 'batch_manifest.json'
    state = json.loads(path.read_text()) if path.exists() else dict(
        study=store.STUDY, batch_key=key, source_commit=first.source['git_commit'],
        status='RUNNING', cases={}, manifest_path=str(path))
    if (state.get('batch_key') != key or state.get('source_commit') != first.source['git_commit']):
        raise ValueError('Progress source/plan differs')
    for case in plan['cases']:
        bundle = first if case == plan['cases'][0] else ValidationBundle(
            repo, data, case, dataset_profile=plan['dataset_profile'])
        saved = state['cases'].get(case['case_id'], {})
        if saved.get('status') == 'PUBLISHED':
            if saved['result']['fingerprint'] != bundle.fingerprint:
                raise ValueError('Published case fingerprint differs')
            continue
        remote = store.recover_remote(client, bundle, key)
        if remote:
            state['cases'][case['case_id']] = dict(status='PUBLISHED', result=remote,
                                                   recovered_from_github=True)
            atomic_json(path, state)
            print('RECOVER GitHub', case['case_id'], flush=True)
            continue
        run = root / 'runs' / case['case_id']
        partial = (any((run / name).exists() for name in
                       ('progress.json', 'epoch_index.json', 'history.json', 'storage.json'))
                   or any((run / 'epochs').glob('*.zip'))
                   or saved.get('status') in ('PUBLISHED', 'COMPLETE', 'COMPLETE_PENDING_UPLOAD'))
        if partial and not (run / 'complete.json').exists() and not (run / 'resume.pt').exists():
            raise RuntimeError('Missing partial checkpoint; refusing epoch1 restart: ' + str(run))
    atomic_json(path, state)
    return first, root


def run_comparison(repo, data, plans, progress, client, *, save_github=True,
                   keep_full_runs_on_drive=False, continue_on_error=False):
    if client is None:
        raise ValueError('GitHub read client required, including when uploads are disabled')
    store.ensure_private(client, store.RESULT_REPOSITORY)
    progress = Path(progress).resolve()
    report = dict(study=STUDY, selection='minimum_validation_mean_word_mse',
        groups={}, test_used_for_selection=False, prior_test_exploration_disclosed=True,
        total_loss_between_arms='different_objectives; compare unweighted Word MSE, PCC and CE',
        total_runs=sum(p['total_runs'] for p in plans.values()))
    for reduction, plan in plans.items():
        first, root = prepare_phase(repo, data, plan, progress / reduction, client)
        audit = audit_complete_word_heads(first)
        print('\nWORD REDUCTION:', reduction, '|', plan['objective_formula'], flush=True)
        print('Full Word-label audit:', audit, '| Progress:', root, flush=True)
        state, phase = store.run_matrix(repo, data, plan, progress / reduction,
            client=client if save_github else None, user_requested=True,
            continue_on_error=continue_on_error,
            keep_full_runs_on_drive=keep_full_runs_on_drive)
        group = phase['groups']['gop_only/BASELINE_LSTM']
        group.update(formula=plan['objective_formula'], word_reduction=reduction,
            word_weight=plan['cases'][0]['word_weight'], class_weight=1.,
            execution_status=state['status'],
            batch_manifest=str(root / 'batch_manifest.json'), summary=str(root / 'summary.json'),
            epoch50_validation={})
        # Full histories remain on Drive after verified weight compaction.
        for case in plan['cases']:
            history = root / 'runs' / case['case_id'] / 'history.json'
            if history.exists():
                rows = json.loads(history.read_text())
                if len(rows) == 50 and rows[-1]['epoch'] == 50:
                    group['epoch50_validation'][str(case['seed'])] = store.metric_values(rows[-1]['validation'])
        group['epoch50_note'] = 'Available from local retained history; GitHub-only recovery retains full history in run_bundle.zip'
        report['groups'][reduction] = group
        report['source_commit'] = state['source_commit']
        report['status'] = 'COMPLETE' if len(report['groups']) == len(plans) and all(
            g['status'] == 'COMPLETE' and g['execution_status'] == 'COMPLETE'
            for g in report['groups'].values()) else 'INCOMPLETE'
        atomic_json(progress / 'word_reduction_comparison.json', report)
    if report['status'] == 'COMPLETE' and len(plans) == 2:
        report['mean_differences_sum_minus_mean'] = {
            part: {metric: report['groups']['sum']['mean_sample_std'][part][metric]['mean']
                          - report['groups']['mean']['mean_sample_std'][part][metric]['mean']
                   for metric in report['groups']['mean']['mean_sample_std'][part]
                   if metric in report['groups']['sum']['mean_sample_std'][part]}
            for part in ('validation', 'test')}
    destination = progress / 'word_reduction_comparison.json'
    atomic_json(destination, report)
    if save_github:
        version = hashlib.sha256(encoded(report)).hexdigest()[:16]
        tag = 'word-reduction-summary-' + version
        receipt = publish_assets(client, repo=store.RESULT_REPOSITORY, tag=tag,
            target_commit=store.result_target(client, tag), title='LSTM GOP-only Word mean versus sum',
            body='Same frozen V2 split and three seeded initializations. CE unchanged. Word mean versus sum; select minimum Val mean Word MSE, Test once at selected epoch. Sample SD ddof1.',
            assets=[destination], index_path='experiments/validation13/word_reduction/summaries/' + version + '.json',
            metadata=report)
        print('Comparison GitHub:', receipt['release_url'], flush=True)
    print('Comparison JSON:', destination, '| Status:', report['status'], flush=True)
    return report
