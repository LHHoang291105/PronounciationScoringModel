"""Summarize saved official-Test queues; never execute or modify a model."""
import json
from pathlib import Path
import statistics


def flat_metrics(metric):
    result={'word_mean_mse_0_to_2':metric['word_loss_0_to_2'],
        'class_ce':metric['classification']['cross_entropy'],
        'phone_pcc':metric.get('phone',{}).get('pcc'),
        'phone_mse_0_to_2':metric.get('phone',{}).get('mse_0_to_2'),
        'total_loss':metric.get('total_loss')}
    for head in ('accuracy','stress','total'):
        for name in ('pcc','mse_0_to_2','mse_0_to_10'):
            result[head+'_'+name]=metric['word'][head].get(name)
    return result


def decay_control_comparisons(groups,criterion):
    control=groups['WD0'];result={}
    for name,group in groups.items():
        if control['status']!='COMPLETE' or group['status']!='COMPLETE':
            result[name]=dict(status='unavailable',reason='Complete both requested seed groups first')
            continue
        paired=[]
        for row in group['per_seed']:
            old=next(r for r in control['per_seed'] if r['seed']==row['seed'])
            a,b=old[criterion],row[criterion]
            paired.append(dict(seed=row['seed'],control_epoch=a['epoch'],candidate_epoch=b['epoch'],
                control=a['values'],candidate=b['values'],
                delta_candidate_minus_control={k:(b['values'][k]-a['values'][k]
                    if a['values'][k] is not None and b['values'][k] is not None else None) for k in a['values']}))
        a=control['mean_population_std'][criterion];b=group['mean_population_std'][criterion]
        delta={k:(b[k]['mean']-a[k]['mean'] if a[k]['mean'] is not None and b[k]['mean'] is not None else None) for k in a}
        result[name]=dict(status='available',control='WD0',criterion=criterion,per_seed=paired,
            delta_candidate_minus_control=delta,
            percent_word_mse_change=100*(b['word_mean_mse_0_to_2']['mean']/a['word_mean_mse_0_to_2']['mean']-1)
                if a['word_mean_mse_0_to_2']['mean'] else None)
    return result


def summarize(plan, manifest, *, primary_selection='epoch_50'):
    if plan['protocol']!='train2500_test2500_each_epoch' or plan['variants']!=['Class']:
        raise ValueError('Expected official every-epoch Test, Class-only plan')
    if primary_selection not in ('epoch_50','minimum_test_word_mse_exploratory'):
        raise ValueError('Unknown primary checkpoint selection')
    manifest=Path(manifest)
    state=json.loads(manifest.read_text(encoding='utf8'))
    if state['plan']!=plan:raise ValueError('Saved queue differs from selected plan')
    result=dict(schema='official_four_backbones_report_v1',source_commit=state['source_commit'],
        plan=plan,status=state['status'],train_utterances=2500,test_utterances=2500,
        validation_utterances=0,test_used_for_training=False,test_used_for_selection=True,
        primary='fixed_epoch_50' if primary_selection=='epoch_50' else primary_selection,
        exploratory='minimum mean Test Word MSE per seed, not an independent Test estimate',
        groups={})
    if plan.get('schema')=='official_gop_stress_plan_v1':
        result.update(schema='official_lstm42_stress_report_v1',stress_features=plan['stress_features'],feature_id=plan['feature_id'])
        if plan['backbones']!=['BASELINE_LSTM'] or plan['seeds']!=[42]:
            result['schema']='official_stress_matrix_report_v1'
    if primary_selection!='epoch_50':result['primary_selection']=primary_selection
    if plan.get('schema')=='official_gru_dca_plan_v1':
        if primary_selection!='minimum_test_word_mse_exploratory':
            raise ValueError('DCA primary selection must be minimum mean Word MSE')
        result.update(schema='official_gru_dca_report_v1',dca_study=plan['dca_study'],
            dca_spec=plan['dca_spec'],stress_features=plan['stress_features'],feature_id=plan['feature_id'])
    cnn_study=plan.get('schema')=='official_gru_cnn_plan_v1'
    decay_study=plan.get('schema')=='official_gru_weight_decay_plan_v1'
    if cnn_study:
        if primary_selection!='minimum_test_word_mse_exploratory':
            raise ValueError('CNN study primary selection must be minimum mean Word MSE')
        result.update(schema='official_gru_cnn_report_v1',cnn_kernels=plan['cnn_kernels'],
            stress_features=plan['stress_features'],feature_id=plan['feature_id'])
    if decay_study:
        if primary_selection!='minimum_test_word_mse_exploratory':
            raise ValueError('Weight decay study primary selection must be minimum mean Word MSE')
        result.update(schema='official_gru_weight_decay_report_v1',optimizer_study=plan['optimizer_study'],
            optimizer_variants=plan['optimizer_variants'],optimizer_control='WD0',
            stress_features=plan['stress_features'],feature_id=plan['feature_id'])
    group_field='optimizer_variant' if decay_study else ('cnn_variant' if cnn_study else 'backbone')
    group_names=list(plan['optimizer_variants']) if decay_study else (plan['cnn_variants'] if cnn_study else plan['backbones'])
    for backbone in group_names:
        rows=[]
        for case in (c for c in plan['cases'] if c[group_field]==backbone):
            record=state['cases'].get(case['case_id'],{})
            row=dict(seed=case['seed'],case_id=case['case_id'],status=record.get('status','PENDING'))
            if cnn_study:
                row.update(cnn_variant=case['cnn_variant'],cnn_kernels=case['cnn_kernels'],
                    parameters=record.get('cpu_smoke',{}).get('parameters'))
            if decay_study:
                row.update(optimizer_variant=case['optimizer_variant'],optimizer_spec=case['optimizer_spec'],
                    parameters=record.get('cpu_smoke',{}).get('parameters'))
            if record.get('status')=='COMPLETE':
                summary=record['summary'];catalog_path=Path(summary['catalog_path'])
                catalog=json.loads(catalog_path.read_text(encoding='utf8'))
                if catalog.get('partition')!='official_test' or [e['epoch'] for e in catalog['epochs']]!=list(range(1,51)):
                    raise ValueError('Expected complete official Test catalog')
                remote=record.get('publication',{}).get('run_bundle',{})
                def point(entry):
                    location=dict(entry['location'])
                    if remote.get('download_url'):
                        location.update(bundle_download_url=remote['download_url'],bundle_sha256=remote['sha256'])
                    return dict(epoch=entry['epoch'],metrics=entry['metrics'],values=flat_metrics(entry['metrics']),
                        training_batch_mean=entry.get('training_batch_mean'),checkpoint=location)
                best=min(catalog['epochs'],key=lambda e:e['metrics']['word_loss_0_to_2'])
                row.update(epoch_50=point(catalog['epochs'][-1]),minimum_test_word_mse_exploratory=point(best),
                    catalog_path=str(catalog_path),publication=record.get('publication',{}),
                    selections={k:{f:v.get(f) for f in ('status','epoch','value')} for k,v in catalog['selections'].items()})
            rows.append(row)
        complete=all(r['status']=='COMPLETE' for r in rows) and len(rows)==len(plan['seeds'])
        group=dict(status='COMPLETE' if complete else 'INCOMPLETE',per_seed=rows)
        if complete:
            group['mean_population_std']={}
            for criterion in ('epoch_50','minimum_test_word_mse_exploratory'):
                group['mean_population_std'][criterion]={}
                for name in rows[0][criterion]['values']:
                    values=[r[criterion]['values'][name] for r in rows]
                    group['mean_population_std'][criterion][name]=(
                        dict(mean=statistics.mean(values),std=statistics.pstdev(values))
                        if all(v is not None for v in values) else dict(mean=None,std=None))
        result['groups'][backbone]=group
    if cnn_study or decay_study:
        complete=[(name,g['mean_population_std'][primary_selection]['word_mean_mse_0_to_2']['mean'])
            for name,g in result['groups'].items() if g['status']=='COMPLETE']
        if len(complete)==len(group_names):
            name,score=min(complete,key=lambda item:item[1])
            result['model_selection']=dict(status='available',
                criterion='minimum_mean_selected_Word_MSE_across_all_requested_seeds',value=score)
            if decay_study:
                result['model_selection'].update(optimizer_variant=name,optimizer_spec=plan['optimizer_variants'][name])
            else:result['model_selection'].update(cnn_variant=name,kernels=plan['cnn_kernels'][name])
        else:result['model_selection']=dict(status='unavailable',reason='All requested variants and seeds must complete')
    if decay_study:result['control_comparisons']=decay_control_comparisons(result['groups'],primary_selection)
    return result
