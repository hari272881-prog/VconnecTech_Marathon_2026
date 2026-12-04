"""Known-record chronological controls; no global/DS2 model weights are reused."""
from pathlib import Path
import argparse
import json
import numpy as np
from model6_sampling_study import ROOT,OUT,INPUTS,ORDER,CLASS,read,write,load,digest,configure_tf,run_fit,predict
from train_model6_step9 import classification_metrics

def study_folder(dataset):
    return OUT/'personalized' if dataset=='DS1' else ROOT/'outputs/model6_DS2_personalized'

def prepare(dataset='DS1'):
    folder=study_folder(dataset);folder.mkdir(parents=True,exist_ok=True)
    plan={'interpretation':'one separate fresh model per DS1 patient/record, plus one shared intra-patient control on the same partitions',
          'records':'all 22 DS1 records; no DS2 records or previous trained weights',
          'partition':'recording-time first 60% training, next20% validation, last20% test',
          'purge':'require entire 64-sample requested waveform and adjacent pre/post RR endpoints inside the partition',
          'RR_context':'past unlabeled intervals may carry across boundaries, matching streaming availability; no future-label fitting',
          'initialization':'templates from this model training portion only; missing subtype falls back to training super-class mean; absent super-class uses zeros',
          'architecture':'unchanged Model 6, 3 outputs and 1267 parameters; no class weights or undersampling',
          'selection':'maximum validation macro F1 over fixed labels N/SVEB/VEB; earliest tie',
          'personal_budget':'100 reporting blocks x10 updates =1000 updates per record',
          'shared_control_budget':'100 reporting blocks x50 updates =5000 updates',
          'seed':1070,'optimizer':'same Adam and loss-based ReduceLROnPlateau as sampling experiment',
          'reporting':'pooled held-out predictions; per-record support and scores; separate subset with all3 classes present in every partition',
          'missing_class_policy':'fixed-label macro F1 includes zero for missing classes; also report supported-class recall; do not call missing classes learned',
          'comparability':'patient-specific/intra-patient held-out DS1 tail differs from unseen-record DS2; not a paper inter-patient replication'}
    if dataset=='DS2':
        plan.update(interpretation='one separate fresh model per DS2 patient/record, plus one shared intra-patient control on the same partitions',
                    records='all 22 DS2 records; no DS1 records or previous trained weights',
                    comparability='DS2 is now partitioned for known-patient training/validation/testing; this is not the previous held-out inter-patient DS2 test')
    if (folder/'plan.json').exists():assert read(folder/'plan.json')==plan
    else:write(folder/'plan.json',plan)
    manifest=[];pooled={s:[] for s in ['train','validation','test']}
    for original_split in (['train','validation'] if dataset=='DS1' else ['test']):
        base=load(INPUTS/f'{original_split}.npz')
        for rec in np.unique(base['record_ids']):
            mask=base['record_ids']==rec
            d={k:v[mask] for k,v in base.items() if isinstance(v,np.ndarray) and len(v)==len(base['labels'])}
            t=d['original_samples_360'].astype(float)/360
            start=np.minimum((d['samples_128']-32)/128,t-d['pre_post_seconds'][:,0])
            stop=np.maximum((d['samples_128']+32)/128,t+d['pre_post_seconds'][:,1])
            bounds=np.array([0.,650000/360*.6,650000/360*.8,650000/360])
            rows=[];masks=[]
            target=folder/'inputs'/f'record{int(rec)}';target.mkdir(parents=True,exist_ok=True)
            for i,subset in enumerate(['train','validation','test']):
                keep=(start>=bounds[i])&(stop<bounds[i+1]);masks.append(keep)
                assert keep.any()
                part={k:d[k][keep] for k in ['morphology','rr_features','labels','record_ids','original_samples_360','subtypes']}
                np.savez_compressed(target/f'{subset}.npz',**part);pooled[subset].append(part)
                rows.append({'subset':subset,'examples':int(keep.sum()),'class_counts':np.bincount(part['labels'],minlength=3).tolist(),
                             'first_target_seconds':float(t[keep].min()),'last_target_seconds':float(t[keep].max()),
                             'context_start_seconds':float(start[keep].min()),'context_stop_seconds':float(stop[keep].max())})
            assert np.max(np.sum(masks,axis=0))<=1
            manifest.append({'record':int(rec),'original_global_role':original_split,'partitions':rows,
                             'purged':int((~np.any(masks,axis=0)).sum()),
                             'all_three_classes_in_every_partition':bool(np.all([np.asarray(r['class_counts'])>0 for r in rows]))})
    target=folder/'inputs/shared';target.mkdir(parents=True,exist_ok=True)
    for subset,parts in pooled.items():
        d={k:np.concatenate([p[k] for p in parts]) for k in parts[0]}
        order=np.lexsort((d['original_samples_360'],d['record_ids']))
        d={k:v[order] for k,v in d.items()}
        np.savez_compressed(target/f'{subset}.npz',**d)
    write(folder/'split_manifest.json',{'records':sorted(manifest,key=lambda r:r['record']),
          'pooled_class_counts':{s:np.bincount(np.concatenate([p['labels'] for p in parts]),minlength=3).tolist() for s,parts in pooled.items()}})
    expected=read(ROOT/'outputs/model6_steps1_3/paper_record_splits.json')[dataset]
    assert sorted(r['record'] for r in manifest)==sorted(expected)
    print('Prepared',dataset,'chronological patient partitions with purged feature boundaries.',flush=True)

def template_weights(training,seed,folder):
    from model6_architecture import initialize_weights
    x=training['morphology'][:,:,0].astype(np.float64);symbols=training['subtypes'];y=training['labels']
    kernels=[];fallback=[]
    for symbol in ORDER:
        m=symbols==symbol
        if m.any():a=x[m].mean(axis=0)
        elif (y==CLASS[symbol]).any():
            a=x[y==CLASS[symbol]].mean(axis=0);fallback.append({'symbol':symbol,'method':'training super-class mean'})
        else:
            a=np.zeros(64);fallback.append({'symbol':symbol,'method':'zeros; super-class absent from training'})
        kernels.append(a[16:48])
    path=folder/'training_only_templates.npz'
    np.savez_compressed(path,conv1d_kernel=np.asarray(kernels,dtype=np.float32).T[:,None,:],conv1d_bias=np.zeros(11,dtype=np.float32))
    write(folder/'template_manifest.json',{'scope':'this model training partition only','training_class_counts':np.bincount(y,minlength=3).tolist(),
           'fallbacks':fallback,'source_examples':len(y),'no_validation_or_test_examples':True})
    return initialize_weights(path,seed)

def run_all(dataset='DS1',records=None,shared_only=False):
    tf=configure_tf(1070,threads=2)
    folder=study_folder(dataset);manifest=read(folder/'split_manifest.json')
    if shared_only:names=['shared']
    elif records is not None:
        assert set(records).issubset({r['record'] for r in manifest['records']})
        names=['record'+str(r) for r in records]
    else:names=['record'+str(r['record']) for r in manifest['records']]+['shared']
    for name in names:
        target=folder/'runs'/name
        if (target/'test_results.json').exists():continue
        if target.exists() and any(target.iterdir()):raise ValueError('Partial run exists; preserve explicitly before restart.')
        target.mkdir(parents=True)
        tf.keras.utils.set_random_seed(1070)
        training=load(folder/'inputs'/name/'train.npz');validation=load(folder/'inputs'/name/'validation.npz')
        weights=template_weights(training,1070,target)
        model,result=run_fit(tf,training,validation,weights,target,100,50 if name=='shared' else 10,1070)
        # Freeze selected weights before opening this model's held-out tail file.
        write(target/'frozen_selection.json',{'selected':result['selected'],'sha256':result['model_sha256'],
              'selection_used_test':False,'plan_sha256':digest(folder/'plan.json')})
        test=load(folder/'inputs'/name/'test.npz');p=predict(model,test)
        m=classification_metrics(test['labels'],p)
        supports=np.bincount(test['labels'],minlength=3)>0
        recalls=np.array([m['per_class'][c]['recall_percent'] for c in ['N','SVEB','VEB']])
        m['balanced_accuracy_supported_classes_percent']=float(recalls[supports].mean())
        np.savez_compressed(target/'test_predictions.npz',probabilities=p,**{k:test[k] for k in ['labels','record_ids','original_samples_360']})
        assert digest(target/'best_macro_f1.keras')==result['model_sha256']
        write(target/'test_results.json',{'model':name,'training_class_counts':np.bincount(training['labels'],minlength=3).tolist(),
              'validation_class_counts':np.bincount(validation['labels'],minlength=3).tolist(),'test':m,
              'selection_used_test':False,'DS2_used':dataset=='DS2','dataset':dataset,
              'test_population':'later20% of the same DS2 recording(s)' if dataset=='DS2' else 'later20% of the same DS1 recording(s)'})
        print('Patient/control complete',name,'test macro F1',m['macro_f1_percent'],flush=True)
        tf.keras.backend.clear_session()
    print(dataset,'requested personalized/control models completed.',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','train'])
    p.add_argument('--dataset',choices=['DS1','DS2'],default='DS1')
    p.add_argument('--records',type=int,nargs='+',default=None)
    p.add_argument('--shared-only',action='store_true');a=p.parse_args()
    if a.stage=='prepare':prepare(a.dataset)
    else:run_all(a.dataset,a.records,a.shared_only)
