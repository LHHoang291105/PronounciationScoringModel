"""Exploratory per-epoch Test selections; no model execution."""
import math

STUDY='official_gop_train2500_test2500_each_epoch_v1'


def build_catalog(entries):
    """Nine selections, each carrying all metrics and exact ZIP paths."""
    epochs=[]
    for entry in entries:
        epochs.append(dict(epoch=entry['epoch'],metrics=entry['test_metrics'],
            training_batch_mean=entry['training_metrics']['training_batch_mean'],
            location=dict(archive_path=entry['path'],archive_sha256=entry['sha256'],
                members={n:n for n in ('model.pt','test_metrics.json','test_word_predictions.csv','test_phone_predictions.csv')})))
    selections={}
    def choose(key,value,mode,candidates=epochs):
        eligible=[(e,value(e)) for e in candidates]
        eligible=[(e,v) for e,v in eligible if type(v) in (int,float) and math.isfinite(v)]
        if not eligible:
            selections[key]=dict(status='unavailable',reason='Metric disabled, undefined or epoch not saved')
            return
        best,score=eligible[0]
        for e,v in eligible[1:]:
            if (v>score+1e-12 if mode=='max' else v<score-1e-12):best,score=e,v
        selections[key]=dict(status='available',value=score,mode=mode,**best)
    for head in ('accuracy','stress','total'):
        choose(head+'_pcc_max',lambda e:e['metrics']['word'][head].get('pcc'),'max')
        choose(head+'_mse_min',lambda e:e['metrics']['word'][head]['mse_0_to_2'],'min')
    for mode in ('min','max'):
        choose('class_ce_'+mode,lambda e:e['metrics']['classification']['cross_entropy'],mode)
    if any('phone' in e['metrics'] for e in epochs):
        choose('phone_mse_min',lambda e:e['metrics'].get('phone',{}).get('mse_0_to_2'),'min')
        choose('phone_pcc_max',lambda e:e['metrics'].get('phone',{}).get('pcc'),'max')
    choose('epoch_50',lambda e:50,'fixed',[e for e in epochs if e['epoch']==50])
    return dict(schema=STUDY,partition='official_test',test_used_for_selection=True,
        test_used_for_training=False,primary_checkpoint_epoch=50,
        interpretation='Per-metric best values selected on Test; exploratory, not independent Test estimates',
        tie_rule='earliest epoch within 1e-12',
        location_format='Extract archive_path from run_bundle.zip, then extract the listed members from that epoch ZIP.',
        epochs=epochs,selections=selections)
