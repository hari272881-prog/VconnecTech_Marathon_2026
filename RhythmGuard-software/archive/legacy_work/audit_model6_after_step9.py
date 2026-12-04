"""Read-only second audit; reconstruct development data without production helpers."""
from pathlib import Path
import hashlib
import json
import os
import numpy as np
import pandas as pd
from scipy.special import logsumexp

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/model6_second_audit'
OUT.mkdir(exist_ok=True)
SOURCE=Path(r'C:\Users\hari2\OneDrive\Documents\Final_year_project_B.Tech\Dataset\New_MIT_BIH_dataset')
run=ROOT/'outputs/model6_step9/run_seed1070'
inputs=ROOT/'outputs/model6_steps6_7/model_inputs'
prior=ROOT/'outputs/model6_steps4_5'
splits=json.loads((ROOT/'outputs/model6_steps1_3/paper_record_splits.json').read_text())
mapping={**dict.fromkeys('NLRej',0),**dict.fromkeys('ASJa',1),**dict.fromkeys('EV',2)}
beats=set('NLRejASJaEVFQ/f')
report={'scope':'training and validation only; no DS2 input/prediction loading',
        'training_performed':False,'saved_models_modified':False,'checks':{},'subsets':{}}
before={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in run.glob('*.keras')}
data={}
for subset in ['train','validation']:
    with np.load(inputs/f'{subset}.npz',allow_pickle=False) as z:d={k:z[k] for k in z.files}
    data[subset]=d
    with np.load(prior/'heartbeat_segments'/f'{subset}.npz',allow_pickle=False) as z:raw={k:z[k] for k in z.files}
    rows=d['source_step5_rows'];n=len(rows)
    assert np.array_equal(raw['labels'][rows],d['labels'])
    assert np.array_equal(raw['record_ids'][rows],d['record_ids'])
    assert np.array_equal(raw['original_samples_360'][rows],d['original_samples_360'])
    x=raw['segments_raw'][rows].astype(np.float64)
    lo=x.min(axis=1)[:,None];span=np.ptp(x,axis=1)[:,None]
    scaled=2*(x-lo)/np.where(span>1e-12,span,1)-1
    scaled[span[:,0]<=1e-12]=0
    derivative=np.zeros_like(scaled);derivative[:,1:]=scaled[:,1:]-scaled[:,:-1]
    assert np.allclose(scaled,d['segments_normalized'],atol=1e-7,rtol=1e-7)
    assert np.array_equal(derivative.astype(np.float32),d['morphology'][:,:,0])
    max_rr_error=0.;max_segment_error=0.;source_annotations_checked=0
    for rec in splits[subset]:
        ann=pd.read_csv(SOURCE/f'{rec}_annotations_1.csv',keep_default_na=False)
        mask=d['record_ids']==rec
        accepted=ann[ann['annotation_symbol'].isin(beats)]
        timestamps=accepted['index'].to_numpy(np.int64)
        all_symbols=accepted['annotation_symbol'].to_numpy()
        indices=np.searchsorted(timestamps,d['original_samples_360'][mask])
        assert np.array_equal(timestamps[indices],d['original_samples_360'][mask])
        assert np.array_equal(all_symbols[indices],d['subtypes'][mask])
        assert np.array_equal(np.array([mapping[s] for s in all_symbols[indices]]),d['labels'][mask])
        delta=np.diff(timestamps).astype(np.float64)/360
        expected=[]
        for i in indices:
            assert 0<i<len(timestamps)-1
            pre=delta[i-1];post=delta[i]
            local=np.mean(delta[max(0,i-80):i]);glob=np.mean(delta[max(0,i-400):i])
            expected.append([pre/local,post/local,pre/glob,post/glob])
        expected=np.asarray(expected)
        err=float(np.max(np.abs(expected-d['rr_features'][mask,:,0])))
        assert np.allclose(expected,d['rr_features'][mask,:,0],rtol=2e-6,atol=2e-6)
        max_rr_error=max(max_rr_error,err)
        with np.load(prior/'resampled_records'/f'{rec}.npz',allow_pickle=False) as z:signal=z['signal']
        centers=np.floor(timestamps*128/360+.5).astype(int)
        for row,i in zip(np.flatnonzero(mask),indices):
            center=centers[i]
            left=max(0,center-32,int(np.ceil((centers[i-1]+center)/2)))
            right=min(len(signal),center+32,int(np.ceil((center+centers[i+1])/2)))
            # Nearest available index implements edge-repeat padding independently.
            sampled=signal[np.clip(np.arange(center-32,center+32),left,right-1)]
            error=float(np.max(np.abs(sampled-raw['segments_raw'][rows[row]])))
            max_segment_error=max(max_segment_error,error)
            assert error==0
        source_annotations_checked+=len(indices)
    with np.load(run/f'{subset}_predictions.npz',allow_pickle=False) as z:pred={k:z[k] for k in z.files}
    for k in ['labels','record_ids','original_samples_360']:assert np.array_equal(pred[k],d[k])
    assert len(np.unique(np.stack([d['record_ids'],d['original_samples_360']],axis=1),axis=0))==n
    report['subsets'][subset]={'examples_reconstructed':n,'source_labels_checked':source_annotations_checked,
        'max_segment_error':max_segment_error,'max_rr_error_float32':max_rr_error,
        'normalization_and_derivative_exact_float32':True,'prediction_row_alignment':True,
        'class_counts':np.bincount(d['labels'],minlength=3).tolist()}
    print(subset,'preprocessing audit passed',n,flush=True)

with np.load(ROOT/'outputs/model6_steps6_7/matched_filter_templates.npz',allow_pickle=False) as z:t={k:z[k] for k in z.files}
all_x=np.concatenate([data[s]['morphology'][:,:,0] for s in data]).astype(np.float64)
all_s=np.concatenate([data[s]['subtypes'] for s in data])
reconstructed=np.stack([all_x[all_s==sym].mean(axis=0)[16:48] for sym in t['subtypes']]).astype(np.float32).T[:,None,:]
assert np.array_equal(reconstructed,t['conv1d_kernel'])
assert set(np.unique(data['train']['record_ids'])).isdisjoint(np.unique(data['validation']['record_ids']))
report['checks']['templates_exact_from_DS1_development_data']=True
report['checks']['record_split_disjoint']=True

os.environ['TF_CPP_MIN_LOG_LEVEL']='2'
import tensorflow as tf
tf.config.threading.set_intra_op_parallelism_threads(4)
tf.config.threading.set_inter_op_parallelism_threads(2)
best=tf.keras.models.load_model(run/'best_validation.keras',compile=False)
saved=tf.keras.models.load_model(run/'model6_trained.keras',compile=False)
initial=tf.keras.models.load_model(ROOT/'outputs/model6_step8/native_tensorflow_check/model6_untrained.keras',compile=False)
assert all(np.array_equal(a,b) for a,b in zip(best.get_weights(),saved.get_weights()))
assert np.array_equal(initial.get_layer('conv1d').get_weights()[0],t['conv1d_kernel'])
assert saved.count_params()==1267 and sum(int(np.prod(w.shape)) for w in saved.trainable_weights)==1245
assert saved.get_layer('conv1d').trainable
assert [saved.get_layer(f'rr_dense{i}').units for i in [1,2,3]]==[32,16,8]
assert tuple(saved.get_layer('rr_dense1').kernel.shape)==(1,32)
report['checks']['architecture_counts_and_initial_template_loading']=True
report['checks']['selected_and_exported_model_weights_equal']=True
summary=json.loads((run/'training_summary.json').read_text())
feature_model=tf.keras.Model(saved.inputs,saved.get_layer('class_probabilities').input)
head_kernel,head_bias=saved.get_layer('class_probabilities').get_weights()
for subset,d in data.items():
    probabilities=[];logits=[]
    for start in range(0,len(d['labels']),512):
        batch={'morphology':d['morphology'][start:start+512],'rr_features':d['rr_features'][start:start+512]}
        probabilities.append(saved(batch,training=False).numpy())
        logits.append((feature_model(batch,training=False).numpy()@head_kernel+head_bias).astype(np.float64))
    p=np.concatenate(probabilities)
    with np.load(run/f'{subset}_predictions.npz',allow_pickle=False) as z:stored=z['probabilities']
    assert np.allclose(p,stored,rtol=1e-5,atol=1e-6)
    y=d['labels'];pred=p.argmax(axis=1)
    cm=np.zeros((3,3),dtype=int)
    np.add.at(cm,(y,pred),1)
    recalls=np.diag(cm)/cm.sum(axis=1)
    logits=np.concatenate(logits)
    # Keras retains pre-softmax logits for numerically stable cross-entropy.
    # Clipping exported probabilities would undercount loss on extreme RR outliers.
    loss=np.mean(logsumexp(logits,axis=1)-logits[np.arange(len(y)),y])
    probability_clipped_loss=-np.mean(np.log(np.clip(p[np.arange(len(y)),y],1e-7,1-1e-7)))
    assert np.array_equal(cm,summary[subset]['confusion_matrix_true_rows_predicted_columns'])
    assert abs(float(loss)-summary[subset]['categorical_crossentropy_loss'])<1e-5
    report['subsets'][subset].update(native_prediction_max_error=float(np.max(np.abs(p-stored))),
        balanced_accuracy_percent=float(100*np.mean(recalls)),confusion_matrix=cm.tolist(),
        crossentropy_recomputed=float(loss),probability_clipped_loss=float(probability_clipped_loss),
        metrics_match_saved_report=True)
    losses=logsumexp(logits,axis=1)-logits[np.arange(len(y)),y]
    by_record=[]
    for rec in np.unique(d['record_ids']):
        m=d['record_ids']==rec
        by_record.append({'record':int(rec),'examples':int(m.sum()),'crossentropy':float(losses[m].mean()),
            'fraction_of_total_loss':float(losses[m].sum()/losses.sum()),
            'max_RR_feature':float(d['rr_features'][m].max()),
            'accuracy_percent':float(100*np.mean(pred[m]==y[m]))})
    extreme=np.max(d['rr_features'],axis=(1,2))>10
    report['subsets'][subset]['record_diagnostics']=by_record
    report['subsets'][subset]['RR_above_10_diagnostic']={
        'examples':int(extreme.sum()),'fraction_of_total_loss':float(losses[extreme].sum()/losses.sum()),
        'note':'Exploratory diagnostic only; threshold is not a filtering or medical criterion.'}
    print(subset,'native predictions and metrics passed',flush=True)

# Read-only diagnostic: batch-normalization moving statistics versus complete training population.
conv=tf.keras.Model(saved.inputs,saved.get_layer('conv1d').output)
d=data['train'];sums=np.zeros(11);squares=np.zeros(11);count=0
for start in range(0,len(d['labels']),512):
    a=conv({'morphology':d['morphology'][start:start+512],
            'rr_features':d['rr_features'][start:start+512]},training=False).numpy().astype(np.float64)
    sums+=a.sum(axis=(0,1));squares+=(a*a).sum(axis=(0,1));count+=a.shape[0]*a.shape[1]
mean=sums/count;var=squares/count-mean**2
gamma,beta,moving_mean,moving_var=saved.get_layer('batch_norm').get_weights()
report['batch_norm_diagnostic']={'moving_variance':moving_var.tolist(),'training_population_variance':var.tolist(),
    'moving_to_population_variance_ratio':(moving_var/var).tolist(),
    'note':'Difference alone is not a bug: weights evolve and moving statistics are exponential estimates. No BN recalibration performed.'}
history=json.loads((run/'history.json').read_text())
assert int(np.argmin(history['val_loss']))+1==summary['best_epoch']==5
assert abs(min(history['val_loss'])-summary['validation']['categorical_crossentropy_loss'])<1e-4
assert before=={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in run.glob('*.keras')}
report['checks']['checkpoint_is_raw_validation_loss_minimum']=True
report['checks']['model_files_unchanged']=True
report['confirmed_limitations']=[
    'Training --seed controls runtime/shuffling but initial-model file is fixed; fresh dense initializations require rebuilding per repetition.',
    'All-DS1 initialization includes validation labels; not an independent validation holdout.',
    'Missing-RR endpoint exclusions also remove morphology-only examples from template computation; paper does not require this coupling.'
]
report['passed']=True
(OUT/'audit_results.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
print(json.dumps(report,indent=2),flush=True)
