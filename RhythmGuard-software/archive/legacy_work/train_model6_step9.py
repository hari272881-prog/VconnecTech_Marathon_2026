"""Train the documented Model 6 baseline; never loads the DS2 test inputs."""
from pathlib import Path
from datetime import datetime,timezone,timedelta
import argparse
import csv
import hashlib
import importlib.metadata
import json
import math
import os
import sys
import time
import numpy as np

CLASSES=['N','SVEB','VEB']

def write_json(path,obj):
    temporary=path.with_name(path.name+'.tmp')
    temporary.write_text(json.dumps(obj,indent=2)+'\n',encoding='utf-8')
    # Windows file indexers can briefly hold an existing progress file without
    # delete-sharing. Retry the atomic replace rather than aborting a valid run.
    for attempt in range(12):
        try:
            temporary.replace(path)
            return
        except PermissionError:
            if attempt==11:raise
            time.sleep(min(.025*(attempt+1),.3))

def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()

def now_ist():return datetime.now(timezone(timedelta(hours=5,minutes=30))).isoformat()

def load_development_data(folder,split_manifest,subsets=None):
    split=json.loads(split_manifest.read_text())
    data={}
    # No wildcard scan or loading of test.npz: only these two exact files.
    for subset in (['train','validation'] if subsets is None else subsets):
        path=folder/f'{subset}.npz'
        with np.load(path,allow_pickle=False) as z:
            d={key:z[key] for key in ['morphology','rr_features','labels','record_ids','original_samples_360','source_step5_rows']}
        n=len(d['labels'])
        assert d['morphology'].shape==(n,64,1) and d['rr_features'].shape==(n,4,1)
        assert np.isfinite(d['morphology']).all() and np.isfinite(d['rr_features']).all()
        assert set(np.unique(d['labels']))=={0,1,2}
        assert set(np.unique(d['record_ids']))==set(split[subset])
        d['onehot']=np.eye(3,dtype=np.float32)[d['labels']]
        d['source_sha256']=digest(path)
        data[subset]=d
    if 'validation' in data:assert set(data['train']['record_ids']).isdisjoint(set(data['validation']['record_ids']))
    return data

def classification_metrics(y,p):
    pred=p.argmax(axis=1)
    cm=np.bincount(y.astype(np.int64)*3+pred,minlength=9).reshape(3,3)
    tp=np.diag(cm).astype(np.float64);support=cm.sum(axis=1);flagged=cm.sum(axis=0)
    precision=np.divide(tp,flagged,out=np.zeros(3),where=flagged>0)
    recall=np.divide(tp,support,out=np.zeros(3),where=support>0)
    f1=np.divide(2*precision*recall,precision+recall,out=np.zeros(3),where=(precision+recall)>0)
    return {'accuracy_percent':100*float(tp.sum()/len(y)),
            'balanced_accuracy_percent':100*float(recall.mean()),
            'macro_precision_percent':100*float(precision.mean()),'macro_recall_percent':100*float(recall.mean()),
            'macro_f1_percent':100*float(f1.mean()),'confusion_matrix_true_rows_predicted_columns':cm.tolist(),
            'per_class':{name:{'support':int(support[i]),'predicted_count':int(flagged[i]),
                              'precision_percent':100*float(precision[i]),'recall_percent':100*float(recall[i]),
                              'f1_percent':100*float(f1[i])} for i,name in enumerate(CLASSES)}}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inputs',type=Path,default=Path('outputs/model6_steps6_7/model_inputs'))
    p.add_argument('--initial-model',type=Path,default=None,help='Explicit legacy/replay mode; otherwise rebuild fresh weights for --initialization-seed.')
    p.add_argument('--templates',type=Path,default=Path('outputs/model6_steps6_7/matched_filter_templates.npz'))
    p.add_argument('--initialization-seed',type=int,default=None)
    p.add_argument('--experiment-label',default='documented Model 6 baseline')
    p.add_argument('--splits',type=Path,default=Path('outputs/model6_steps1_3/paper_record_splits.json'))
    p.add_argument('--output',type=Path,default=Path('outputs/model6_step9/run_seed1070'))
    p.add_argument('--seed',type=int,default=1070)
    p.add_argument('--max-epochs',type=int,default=500)
    p.add_argument('--sanity-balanced',action='store_true',help='TRAINING-ONLY diagnostic: 32 unique examples per class; not paper sampling.')
    p.add_argument('--sanity-per-class',type=int,default=32)
    a=p.parse_args()
    if a.output.exists() and any(a.output.iterdir()):raise ValueError('Output directory is nonempty; choose a new directory to preserve prior runs.')
    a.output.mkdir(parents=True,exist_ok=True)
    os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL','1')
    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(4)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    tf.keras.utils.set_random_seed(a.seed)
    tf.config.experimental.enable_op_determinism()
    data=load_development_data(a.inputs,a.splits,['train'] if a.sanity_balanced else None)
    source_split_counts={name:len(d['labels']) for name,d in data.items()}
    if a.sanity_balanced:
        # No validation input is evaluated or used for selection by this diagnostic.
        original=data['train'];rng=np.random.default_rng(a.seed)
        selected=np.concatenate([rng.choice(np.flatnonzero(original['labels']==i),a.sanity_per_class,replace=False) for i in range(3)])
        selected=np.sort(selected)
        data={'train':{key:value[selected] if isinstance(value,np.ndarray) and len(value)==len(original['labels']) else value for key,value in original.items()}}
        write_json(a.output/'sanity_training_indices.json',selected.tolist())
    init_seed=a.seed if a.initialization_seed is None else a.initialization_seed
    if a.initial_model is None:
        from model6_architecture import initialize_weights
        from build_model6_keras import build_model
        weights=initialize_weights(a.templates,seed=init_seed)
        model=build_model(weights)
        model.save(a.output/'model6_initial.keras')
        initial_path=a.output/'model6_initial.keras'
        initialization={'mode':'fresh','seed':init_seed,'templates':str(a.templates.resolve()),'template_sha256':digest(a.templates)}
    else:
        model=tf.keras.models.load_model(a.initial_model,compile=False)
        initial_path=a.initial_model
        initialization={'mode':'explicit saved-model replay','seed':None,'note':'--seed affects shuffling; weights are fixed by the supplied model.'}
    dense_hash=hashlib.sha256(b''.join(model.get_layer(name).get_weights()[0].tobytes() for name in ['rr_dense1','rr_dense2','rr_dense3','class_probabilities'])).hexdigest()
    config={
      'stage':9,'run_type':'training-only sanity diagnostic' if a.sanity_balanced else 'one development run; not a ten-run paper average','seed':a.seed,
      'experiment_label':a.experiment_label,'initialization':initialization,'initial_dense_sha256':dense_hash,
      'initial_model':str(initial_path.resolve()),'initial_model_sha256':digest(initial_path),
      'input_directory':str(a.inputs.resolve()),'split_manifest':str(a.splits.resolve()),
      'split_counts':{name:{'examples':len(d['labels']),'records':sorted(int(v) for v in np.unique(d['record_ids'])),
                            'classes':{cls:int(np.sum(d['labels']==i)) for i,cls in enumerate(CLASSES)},
                            'source_sha256':d['source_sha256']} for name,d in data.items()},
      'optimizer':{'name':'Adam','learning_rate':.001,'beta_1':.9,'beta_2':.999,'epsilon':1e-7,'amsgrad':False,'weight_decay':None,'gradient_clipping':None},
      'loss':{'name':'CategoricalCrossentropy','from_logits':False,'label_smoothing':0.0},
      'batch_size':512,'maximum_epochs':a.max_epochs,'class_weight':None,'sample_weights':None,
      'shuffle':{'buffer':'full training subset','seed':a.seed,'reshuffle_each_epoch':True},
      'learning_rate_callback':None if a.sanity_balanced else {'name':'ReduceLROnPlateau','monitor':'val_loss','factor':.5,'patience':5,'min_delta':1e-4,'cooldown':0,'min_lr':1e-6},
      'early_stopping':None if a.sanity_balanced else {'monitor':'val_loss','patience':20,'min_delta':1e-4,'restore_best_weights':True,'mode':'min'},
      'selection':'last diagnostic epoch; train-only >=99% balanced accuracy / SVEB recall stopping rule after epoch 100' if a.sanity_balanced else 'saved checkpoint with the smallest observed validation loss; never selected on DS2',
      'selection_note':'Training-only final epoch; no validation selection.' if a.sanity_balanced else 'ModelCheckpoint tracks raw minimum val_loss; EarlyStopping uses min_delta=1e-4. The exact saved minimum is explicitly reloaded after fit.',
      'RR_gap_policy':'RR intervals spanning ! [ ] annotations excluded, target eligibility/history reset as declared in experiment_plan.json.' if a.experiment_label=='rr_episode_reset' else 'Preserve supplied RR features, with no additional clipping or synthesized peaks; see experiment input manifest.',
      'initialization_scope':'Sanity: templates recomputed from this diagnostic training subset only' if a.sanity_balanced else 'All-DS1 morphology templates; validation participates in initialization.',
      'source_development_split_counts':source_split_counts,
      'DS2_loaded':False,'test_metrics_computed':False,
      'paper_repetitions':10,'current_training_repetition':1,'remaining_repetitions_deferred':9,
      'threading':{'intra_op':4,'inter_op':2,'tfdata_private_pool':2,'tfdata_max_intra_op':1},
      'deterministic_ops':True,'started_ist':now_ist(),
      'environment':{'python':sys.version,'tensorflow':tf.__version__,'keras':tf.keras.__version__,'numpy':np.__version__,
                     'GPU_devices':[str(x) for x in tf.config.list_physical_devices('GPU')]}}
    write_json(a.output/'run_config.json',config)
    options=tf.data.Options();options.deterministic=True
    options.threading.private_threadpool_size=2;options.threading.max_intra_op_parallelism=1
    def dataset(subset,shuffle=False):
        d=data[subset]
        ds=tf.data.Dataset.from_tensor_slices(({'morphology':d['morphology'],'rr_features':d['rr_features']},d['onehot']))
        if shuffle:ds=ds.shuffle(len(d['labels']),seed=a.seed,reshuffle_each_iteration=True)
        return ds.batch(512,drop_remainder=False).with_options(options).prefetch(1)
    train_ds=dataset('train',True);val_ds=None if a.sanity_balanced else dataset('validation')
    assert model.count_params()==1267 and model.get_layer('conv1d').trainable
    assert sum(int(np.prod(v.shape)) for v in model.trainable_weights)==1245
    initial=[v.numpy().copy() for v in model.weights]
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=.001,beta_1=.9,beta_2=.999,epsilon=1e-7,amsgrad=False),
                  loss=tf.keras.losses.CategoricalCrossentropy(from_logits=False,label_smoothing=0),
                  metrics=[tf.keras.metrics.CategoricalAccuracy(name='accuracy')],jit_compile=False)
    started=time.perf_counter();epoch_times=[]
    class Progress(tf.keras.callbacks.Callback):
        def on_epoch_begin(self,epoch,logs=None):
            self.started=time.perf_counter();self.rate=float(tf.keras.backend.get_value(self.model.optimizer.learning_rate))
        def on_epoch_end(self,epoch,logs=None):
            logs=logs if logs is not None else {}
            for key in ['loss','accuracy']+([] if a.sanity_balanced else ['val_loss','val_accuracy']):
                if not np.isfinite(logs[key]):raise RuntimeError(f'Nonfinite {key}; run halted without treating this as a valid model.')
            duration=time.perf_counter()-self.started;epoch_times.append(duration)
            logs['learning_rate_used']=self.rate
            logs['learning_rate_next']=float(tf.keras.backend.get_value(self.model.optimizer.learning_rate))
            logs['epoch_seconds']=duration
            status={'status':'training','epoch':epoch+1,'elapsed_seconds':time.perf_counter()-started,
                    'metrics':{k:float(v) for k,v in logs.items()},'DS2_loaded':False,'updated_ist':now_ist()}
            write_json(a.output/'progress.json',status)
            if epoch==0 or (epoch+1)%10==0:
                print(f"Epoch {epoch+1}: loss={logs['loss']:.6f}, val_loss={logs.get('val_loss',float('nan')):.6f}, train_BA={logs['train_eval_balanced_accuracy']:.4%}, val_BA={logs.get('val_balanced_accuracy',float('nan')):.4%}, SVEB_recall={logs.get('val_SVEB_recall',logs['train_eval_SVEB_recall']):.4%}, lr={self.rate:.8g}",flush=True)
    from model6_training_diagnostics import make_class_metrics_callback
    class_callback=make_class_metrics_callback(data,classification_metrics,write_json,a.output)
    callbacks=[class_callback,tf.keras.callbacks.ModelCheckpoint(a.output/'best_validation.keras',monitor='val_loss',mode='min',save_best_only=True),
               tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss',factor=.5,patience=5,min_delta=1e-4,cooldown=0,min_lr=1e-6,mode='min'),
               tf.keras.callbacks.EarlyStopping(monitor='val_loss',patience=20,min_delta=1e-4,restore_best_weights=True,mode='min'),
               tf.keras.callbacks.TerminateOnNaN(),Progress(),tf.keras.callbacks.CSVLogger(a.output/'history.csv')]
    if a.sanity_balanced:
        class SanityStop(tf.keras.callbacks.Callback):
            def on_epoch_end(self,epoch,logs=None):
                if epoch+1>=100 and logs['train_eval_balanced_accuracy']>=.99 and logs['train_eval_SVEB_recall']>=.99:self.model.stop_training=True
        callbacks=[class_callback,tf.keras.callbacks.TerminateOnNaN(),SanityStop(),Progress(),tf.keras.callbacks.CSVLogger(a.output/'history.csv')]
    print('Starting',a.experiment_label,'seed',a.seed,'train',len(data['train']['labels']),'validation',0 if a.sanity_balanced else len(data['validation']['labels']),'DS2 not loaded',flush=True)
    history=model.fit(train_ds,validation_data=val_ds,epochs=a.max_epochs,callbacks=callbacks,verbose=0)
    elapsed=time.perf_counter()-started
    total_updates=int(model.optimizer.iterations.numpy())
    values={k:[float(v) for v in vs] for k,vs in history.history.items()}
    write_json(a.output/'history.json',values)
    best_epoch=len(values['loss']) if a.sanity_balanced else int(np.argmin(values['val_loss']))+1
    best=model if a.sanity_balanced else tf.keras.models.load_model(a.output/'best_validation.keras',compile=True)
    best.save(a.output/'model6_trained.keras')
    result={'stage':9,'completed':True,'seed':a.seed,'epochs_run':len(values['loss']),'best_epoch':best_epoch,
            'lowest_logged_validation_loss':None if a.sanity_balanced else float(min(values['val_loss'])),'elapsed_training_seconds':elapsed,
            'mean_epoch_seconds':float(np.mean(epoch_times)),'total_optimizer_updates_during_fit':total_updates,
            'selected_model_optimizer_updates':int(best.optimizer.iterations.numpy()),
            'early_stopped':len(values['loss'])<a.max_epochs,'DS2_loaded':False,'test_metrics_computed':False,
            'repetitions_completed':1,'paper_repetitions':10,'additional_repetitions_deferred':9,'completed_ist':now_ist()}
    for subset in data:
        ds=dataset(subset)
        prob=best.predict(ds,verbose=0)
        assert prob.shape==(len(data[subset]['labels']),3) and np.isfinite(prob).all() and np.allclose(prob.sum(axis=1),1,atol=1e-6)
        native=best.evaluate(ds,return_dict=True,verbose=0)
        metrics=classification_metrics(data[subset]['labels'],prob)
        assert abs(metrics['accuracy_percent']/100-native['accuracy'])<1e-5
        metrics['categorical_crossentropy_loss']=float(native['loss'])
        result[subset]=metrics
        np.savez_compressed(a.output/f'{subset}_predictions.npz',probabilities=prob,labels=data[subset]['labels'],
                            record_ids=data[subset]['record_ids'],original_samples_360=data[subset]['original_samples_360'])
    if not a.sanity_balanced:assert abs(result['validation']['categorical_crossentropy_loss']-result['lowest_logged_validation_loss'])<1e-4
    updated=[v.numpy() for v in best.weights]
    result['changed_weight_tensors']=sum(not np.array_equal(old,new) for old,new in zip(initial,updated))
    result['maximum_conv_kernel_change']=float(np.max(np.abs(initial[0]-best.get_layer('conv1d').get_weights()[0])))
    assert result['changed_weight_tensors']>0 and result['maximum_conv_kernel_change']>0
    reload_model=tf.keras.models.load_model(a.output/'model6_trained.keras',compile=True)
    sample={'morphology':data['train']['morphology'][:16],'rr_features':data['train']['rr_features'][:16]}
    assert np.allclose(best(sample,training=False).numpy(),reload_model(sample,training=False).numpy(),atol=1e-7)
    result['trained_save_reload_passed']=True
    result['trained_model_sha256']=digest(a.output/'model6_trained.keras')
    result['model_parameter_count']=best.count_params()
    write_json(a.output/'training_summary.json',result)
    write_json(a.output/'progress.json',{'status':'complete','epochs':result['epochs_run'],'best_epoch':best_epoch,
                                      'validation':result.get('validation'),'DS2_loaded':False,'updated_ist':now_ist()})
    print(json.dumps(result,indent=2),flush=True)

if __name__=='__main__':main()
