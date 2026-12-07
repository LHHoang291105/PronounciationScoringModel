"""Read-only comparison with the published K131 control; never load weights."""
import base64
import hashlib
import json
import statistics
from .github_store import REPOSITORY,ensure_private

BASELINE_REF='1b06dd5b2a742cb783efe8808f2af45daebfcf7b'
BASELINE_SOURCE='1b302040d73ac47fcc74d287ba23c0e3c5be2545'
BASELINE_PATH='experiments/official_train_test/cnn_batch_summaries/f9924a3e86667642-v1.json'
CRITERION='minimum_test_word_mse_exploratory'


def fetch_reference(client):
    ensure_private(client)
    entry=client.api('GET',f'repos/{REPOSITORY}/contents/{BASELINE_PATH}?ref={BASELINE_REF}')
    raw=base64.b64decode(entry['content'])
    blob=hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()
    if blob!=entry['sha']:raise ValueError('Baseline GitHub blob differs')
    return json.loads(raw)


def compare(report,reference,*,variant='NO_CNN'):
    """Pair identical requested seeds, with every metric at the Word-MSE minimum."""
    if variant not in ('NO_CNN','NO_MHSA'):raise ValueError('Unknown ablation variant')
    delta_key='delta_'+variant.lower()+'_minus_k131'
    group=report.get('groups',{}).get(variant,{})
    if group.get('status')!='COMPLETE':
        return dict(status='unavailable',reason='Requested '+variant+' seeds have not all completed')
    plan=report['plan'];baseline=reference.get('plan',{})
    if (reference.get('source_commit')!=BASELINE_SOURCE or reference.get('status')!='COMPLETE' or
            reference.get('primary_selection')!=CRITERION or report.get('primary_selection')!=CRITERION or
            reference.get('repository')!=REPOSITORY or baseline.get('protocol')!=plan['protocol'] or
            baseline.get('backbones')!=['GRU'] or plan.get('backbones')!=['GRU'] or
            reference.get('stress_features')!=report.get('stress_features') or
            reference.get('test_utterances')!=2500 or report.get('test_utterances')!=2500):
        raise ValueError('Reference study/protocol/features differ')
    if any(c['word_loss_weight']!=1 or c['class_loss_weight']!=1 for c in plan['cases']):
        return dict(status='unavailable',reason='Published K131 reference uses Word1/Class1 loss weights')
    control=reference['groups']['K131']
    if control['status']!='COMPLETE':raise ValueError('Incomplete K131 reference')
    paired=[]
    for seed in plan['seeds']:
        old=next(r for r in control['per_seed'] if r['seed']==seed)
        new=next(r for r in group['per_seed'] if r['seed']==seed)
        if old['status']!='COMPLETE' or new['status']!='COMPLETE':raise ValueError('Incomplete seed pair')
        a,b=old[CRITERION],new[CRITERION]
        if set(a['values'])!=set(b['values']):raise ValueError('Metric columns differ')
        paired.append({'seed':seed,'K131':a,variant:b,
            delta_key:{k:(b['values'][k]-a['values'][k]
                if a['values'][k] is not None and b['values'][k] is not None else None) for k in a['values']}})
    keys=paired[0]['K131']['values'];means={}
    for name in ('K131',variant):
        means[name]={}
        for key in keys:
            values=[r[name]['values'][key] for r in paired]
            means[name][key]=(dict(mean=statistics.mean(values),std=statistics.pstdev(values))
                if all(v is not None for v in values) else dict(mean=None,std=None))
    delta={k:(means[variant][k]['mean']-means['K131'][k]['mean']
        if means[variant][k]['mean'] is not None and means['K131'][k]['mean'] is not None else None) for k in keys}
    result=dict(status='available',criterion=CRITERION,seeds=plan['seeds'],
        reference_url=reference['release_url'],reference_source=BASELINE_SOURCE,
        reference_index_commit=BASELINE_REF,reference_index_path=BASELINE_PATH,
        current_source=report['source_commit'],mean_population_std=means,
        per_seed=paired,
        checkpoint_weights_downloaded=False,test_used_for_selection=True)
    result[delta_key]=delta
    return result
