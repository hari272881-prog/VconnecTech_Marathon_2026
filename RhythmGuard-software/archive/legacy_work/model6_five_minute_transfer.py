"""DS1 pretraining, <=5-minute DS2 adaptation, untouched later-record evaluation."""
from pathlib import Path
import argparse, csv, json, math, time
from collections import Counter
import numpy as np
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support, matthews_corrcoef, cohen_kappa_score, average_precision_score
from model6_sampling_study import ROOT, INPUTS, load, read, write, digest, configure_tf, predict
from compare_model6_checkpoints import save_model

OUT=ROOT/'outputs/model6_five_minute_transfer'
KEYS=['morphology','rr_features','labels','subtypes','record_ids','original_samples_360','samples_128','pre_post_seconds']
SEED=1070
ADAPT_SECONDS=300
SELECTION_TRAIN_SECONDS=240

def names(task):return ['N_AAMI','SVEB','VEB'] if task=='ternary' else ['N_only','non_N']
def subset(d,m):return {k:v[m] for k,v in d.items()}
def combine(ds):return {k:np.concatenate([d[k] for d in ds]) for k in ds[0]}
def score(y,p,task):
    n=len(names(task));cm=confusion_matrix(y,p.argmax(1),labels=np.arange(n))
    pr,re,f,sup=precision_recall_fscore_support(y,p.argmax(1),labels=np.arange(n),zero_division=0)
    return {'examples':len(y),'accuracy_percent':float(100*np.trace(cm)/len(y)),
      'balanced_accuracy_percent':float(100*re[sup>0].mean()),'macro_f1_percent':float(100*f.mean()),
      'MCC':float(matthews_corrcoef(y,p.argmax(1))),
      'confusion_matrix_true_rows_predicted_columns':cm.tolist(),
      'per_class':{c:{'support':int(s),'precision_percent':float(100*a),'recall_percent':float(100*b),'f1_percent':float(100*z)} for c,a,b,z,s in zip(names(task),pr,re,f,sup)}}

def raw_binary(records):
    from model6_prepare_steps4_5 import segment
    from model6_prepare_steps6_7 import normalize_segments,backward_difference,rr_features
    parts=[]
    for rec in records:
        z=load(ROOT/f'outputs/model6_steps4_5/resampled_records/{rec}.npz')
        rows=np.flatnonzero(z['is_beat']);positions=z['original_annotation_samples'][rows];centers=z['annotation_samples_128'][rows]
        rr,valid,_,pp=rr_features(positions);ii=np.flatnonzero(valid)
        waves=[]
        for i in ii:
            a,*_=segment(z['signal'],int(centers[i]),int(centers[i-1]),int(centers[i+1]))
            waves.append(a)
        norm,_=normalize_segments(np.asarray(waves),'minmax');syms=z['annotation_symbols'][rows][ii]
        parts.append({'morphology':backward_difference(norm).astype('float32')[...,None],
          'rr_features':rr[ii].astype('float32')[...,None],'labels':(syms!='N').astype('int8'),
          'subtypes':syms,'record_ids':np.full(len(ii),rec,dtype='int16'),
          'original_samples_360':positions[ii],'samples_128':centers[ii],'pre_post_seconds':pp[ii]})
    return combine(parts)

def prepare(task):
    folder=OUT/task;folder.mkdir(parents=True,exist_ok=True)
    splits=read(ROOT/'outputs/model6_steps1_3/paper_record_splits.json')
    if task=='ternary':
        data={s:{k:v for k,v in load(INPUTS/f'{s}.npz').items() if k in KEYS} for s in ['train','validation','test']}
    else:
        data={s:raw_binary(splits[s]) for s in ['train','validation','test']}
        # Existing Model-6 inputs must be identical for their shared 11 subtypes.
        original=load(INPUTS/'test.npz');d=data['test'];keep=np.isin(d['subtypes'],list('NLRejASJaEV'))
        assert np.array_equal(d['original_samples_360'][keep],original['original_samples_360'])
        assert np.array_equal(d['morphology'][keep],original['morphology'])
        assert np.array_equal(d['rr_features'][keep],original['rr_features'])
    (folder/'inputs').mkdir(exist_ok=True)
    for s in ['train','validation']:np.savez_compressed(folder/'inputs'/f'DS1_{s}.npz',**data[s])
    full=combine([data['train'],data['validation']]);np.savez_compressed(folder/'inputs/DS1_full.npz',**full)
    manifest=[]
    for rec in splits['DS2']:
        d=subset(data['test'],data['test']['record_ids']==rec);t=d['original_samples_360']/360
        # Includes waveform support plus conservative 100-ms FIR guard and adjacent RR endpoints.
        start=np.minimum((d['samples_128']-32)/128-.1,t-d['pre_post_seconds'][:,0])
        stop=np.maximum((d['samples_128']+32)/128+.1,t+d['pre_post_seconds'][:,1])
        masks={'selection_train':(start>=0)&(stop<SELECTION_TRAIN_SECONDS),
               'selection_validation':(start>=SELECTION_TRAIN_SECONDS)&(stop<ADAPT_SECONDS),
               'adaptation':(start>=0)&(stop<ADAPT_SECONDS),'test':(start>=ADAPT_SECONDS)}
        assert not np.any(masks['adaptation']&masks['test'])
        assert not np.any(masks['selection_train']&masks['selection_validation'])
        target=folder/'inputs'/f'record{rec}';target.mkdir(exist_ok=True)
        info={'record':rec,'partitions':{},'source_examples':len(t),'boundary_purged':int((~(masks['adaptation']|masks['test'])).sum())}
        for s,m in masks.items():
            assert m.any();part=subset(d,m);np.savez_compressed(target/f'{s}.npz',**part)
            info['partitions'][s]={'examples':int(m.sum()),'class_counts':np.bincount(part['labels'],minlength=len(names(task))).tolist(),
              'subtype_counts':dict(Counter(part['subtypes'].tolist())),
              'first_target_seconds':float(t[m].min()),'last_target_seconds':float(t[m].max()),
              'earliest_feature_support_seconds':float(start[m].min()),'latest_feature_support_seconds':float(stop[m].max())}
        manifest.append(info)
    plan={'task':task,'classes':names(task),'seed':SEED,'DS1_scope':'all 22 DS1 records, original train + validation, no undersampling or weights',
      'base_duration_selection':'original DS1 validation macro F1; ternary existing seed1070 epoch36, binary separate 100-epoch DS1 selection',
      'base_refit':'fresh model trained on all DS1 for the selected number of epochs, replaying learning rates determined on DS1 only',
      'personalization':f'first {ADAPT_SECONDS} seconds of each DS2 record only; independent copy of identical full-DS1 base per record',
      'adaptation_selection':f'first{SELECTION_TRAIN_SECONDS} seconds train, next{ADAPT_SECONDS-SELECTION_TRAIN_SECONDS} seconds validation, max50 epochs, best fixed-label macroF1, earliest tie',
      'final_adaptation':f'reload unchanged DS1 base; refit entire first{ADAPT_SECONDS} seconds for selected epoch count; no test-based LR/threshold/selection',
      'fine_tuning':'all layers including BN; new Adam .0001, batch64, unweighted categorical CE, constant LR',
      'base_training':'Adam .001 initially, batch512; DS1-only replayed adaptive LR; 11 DS1 matched filters, otherwise same Model6 topology',
      'test':f'all targets after{ADAPT_SECONDS} seconds whose waveform+FIR guard and adjacent RR endpoints stay after{ADAPT_SECONDS} seconds',
      'RR':'past unlabeled running history continues causally; postRR still requires next beat',
      'label_scope':'AAMI three-class as before' if task=='ternary' else 'literal N versus every other is_beat annotation, including L/R/e/j/A/S/J/a/E/V/F/Q/other; Q is non-N label, not a clinical abnormality claim',
      'prior_DS2_exposure':True,'same_subject_exception':'DS1 record201 and DS2 record202 are same subject: full-DS1 pretraining now includes this person',
      'comparison':f'save unadapted and adapted predictions on exactly the same after-{ADAPT_SECONDS}-second beat identities',
      'validation_class_absence':'fixed-label macroF1 zeros for absent classes; class coverage explicitly reported'}
    write(folder/'plan.json',plan)
    write(folder/'split_manifest.json',{'records':manifest,'DS1_counts':np.bincount(full['labels'],minlength=len(names(task))).tolist(),
      'DS1_subtypes':dict(Counter(full['subtypes'].tolist())),
      'pooled_counts':{s:np.sum([r['partitions'][s]['class_counts'] for r in manifest],axis=0).tolist() for s in masks}})
    print(task,'prepared',len(full['labels']),'DS1 beats;',sum(r['partitions']['test']['examples'] for r in manifest),'tail test beats',flush=True)

def build(tf,task):
    from model6_architecture import initialize_weights
    from build_model6_keras import build_model
    model=build_model(initialize_weights(ROOT/'outputs/model6_steps6_7/matched_filter_templates.npz',SEED))
    if task=='binary':
        features=model.get_layer('class_probabilities').input
        rng=np.random.default_rng(SEED+1);limit=np.sqrt(6/(43+2));kernel=rng.uniform(-limit,limit,(43,2)).astype('float32')
        out=tf.keras.layers.Dense(2,activation='softmax',kernel_initializer=tf.keras.initializers.Constant(kernel),bias_initializer='zeros',name='N_vs_nonN')(features)
        model=tf.keras.Model(model.inputs,out,name='Model6_binary');assert model.count_params()==1223
    return model

def compile_model(tf,model,lr):
    model.compile(optimizer=tf.keras.optimizers.Adam(lr,beta_1=.9,beta_2=.999,epsilon=1e-7),loss='categorical_crossentropy',jit_compile=False)

def dataset(tf,d,task,batch,shuffle=False):
    ds=tf.data.Dataset.from_tensor_slices(({k:d[k] for k in ['morphology','rr_features']},np.eye(len(names(task)),dtype='float32')[d['labels']]))
    if shuffle:ds=ds.shuffle(len(d['labels']),seed=SEED,reshuffle_each_iteration=True)
    o=tf.data.Options();o.deterministic=True;o.threading.private_threadpool_size=2;o.threading.max_intra_op_parallelism=1
    return ds.batch(batch).with_options(o).prefetch(1)

def select_base(task):
    assert task=='binary';folder=OUT/task/'DS1_selection';folder.mkdir(exist_ok=True)
    assert not (folder/'selected.json').exists()
    tf=configure_tf(SEED,2);model=build(tf,task);compile_model(tf,model,.001)
    train=load(OUT/task/'inputs/DS1_train.npz');val=load(OUT/task/'inputs/DS1_validation.npz');hist=[];best={}
    class Track(tf.keras.callbacks.Callback):
        def on_epoch_end(self,epoch,logs=None):
            m=score(val['labels'],predict(self.model,val),task)
            hist.append({'epoch':epoch+1,'validation':m,'learning_rate_next':float(self.model.optimizer.learning_rate.numpy())})
            if not best or m['macro_f1_percent']>best['macro_f1_percent']:best.update(epoch=epoch+1,macro_f1_percent=m['macro_f1_percent'],validation=m)
            write(folder/'history.json',hist);write(folder/'progress.json',{'epoch':epoch+1,'selected_epoch':best['epoch']})
            if (epoch+1)%10==0:print('binary DS1 selection epoch',epoch+1,flush=True)
    model.fit(dataset(tf,train,task,512,True),validation_data=dataset(tf,val,task,512),epochs=100,verbose=0,
      callbacks=[tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss',factor=.5,patience=5,min_delta=1e-4,min_lr=1e-6),tf.keras.callbacks.TerminateOnNaN(),Track()])
    write(folder/'selected.json',best)

def pretrain(task):
    folder=OUT/task/'base';folder.mkdir(exist_ok=True)
    assert not (folder/'completed.json').exists()
    if task=='ternary':
        previous=ROOT/'outputs/model6_checkpoint_comparison/runs/seed1070'
        selected=read(previous/'selected_checkpoints.json')['macro_f1'];epochs=selected['epoch'];history=read(previous/'epoch_history.json')
        assert epochs==36
        source={'selection_file':str(previous/'selected_checkpoints.json'),'sha256':digest(previous/'selected_checkpoints.json'),'epoch':epochs}
    else:
        previous=OUT/task/'DS1_selection';selected=read(previous/'selected.json');epochs=selected['epoch'];history=read(previous/'history.json')
        source={'selection_file':str(previous/'selected.json'),'sha256':digest(previous/'selected.json'),'epoch':epochs}
    rates=[.001]+[h['learning_rate_next'] for h in history[:epochs-1]]
    write(folder/'frozen_training_plan.json',{'selected_on_DS1_only':True,**source,'learning_rates':rates,'plan_sha256':digest(OUT/task/'plan.json')})
    tf=configure_tf(SEED,2);model=build(tf,task);compile_model(tf,model,.001);d=load(OUT/task/'inputs/DS1_full.npz');hist=[];start=time.perf_counter()
    class Track(tf.keras.callbacks.Callback):
        def on_epoch_end(self,epoch,logs=None):
            hist.append({'epoch':epoch+1,'loss':float(logs['loss']),'lr':float(self.model.optimizer.learning_rate.numpy())})
            write(folder/'history.json',hist);write(folder/'progress.json',hist[-1])
            if epoch==0 or (epoch+1)%10==0:print(task,'full DS1 epoch',epoch+1,flush=True)
    model.fit(dataset(tf,d,task,512,True),epochs=epochs,verbose=0,callbacks=[tf.keras.callbacks.LearningRateScheduler(lambda epoch,lr:rates[epoch]),tf.keras.callbacks.TerminateOnNaN(),Track()])
    assert len(hist)==epochs and int(model.optimizer.iterations.numpy())==epochs*math.ceil(len(d['labels'])/512)
    save_model(model,folder/'DS1_full.keras');reloaded=tf.keras.models.load_model(folder/'DS1_full.keras',compile=False)
    assert np.allclose(predict(model,subset(d,slice(0,64))),predict(reloaded,subset(d,slice(0,64))),atol=1e-7)
    write(folder/'completed.json',{'epochs':epochs,'examples':len(d['labels']),'class_counts':np.bincount(d['labels'],minlength=len(names(task))).tolist(),
      'sha256':digest(folder/'DS1_full.keras'),'parameters':model.count_params(),'elapsed_seconds':time.perf_counter()-start,'save_reload_verified':True,'DS2_used_for_fitting':False})

def adapt(task,records):
    tf=configure_tf(SEED,2);folder=OUT/task;base=folder/'base/DS1_full.keras';base_hash=digest(base)
    assert base_hash==read(folder/'base/completed.json')['sha256']
    for rec in records:
        target=folder/'runs'/f'record{rec}'
        if (target/'results.json').exists():continue
        if target.exists() and any(target.iterdir()):raise ValueError('Preserve partial record run before restart: '+str(target))
        target.mkdir(parents=True);tf.keras.utils.set_random_seed(SEED);started=time.perf_counter()
        inp=folder/'inputs'/f'record{rec}';tr=load(inp/'selection_train.npz');val=load(inp/'selection_validation.npz')
        model=tf.keras.models.load_model(base,compile=False);compile_model(tf,model,.0001);history=[];best={}
        class Track(tf.keras.callbacks.Callback):
            def on_epoch_end(self,epoch,logs=None):
                m=score(val['labels'],predict(self.model,val),task)
                history.append({'epoch':epoch+1,'loss':float(logs['loss']),'validation':m})
                if not best or m['macro_f1_percent']>best['macro_f1_percent']:best.update(epoch=epoch+1,macro_f1_percent=m['macro_f1_percent'],validation=m)
                write(target/'selection_history.json',history)
                if (epoch+1)%10==0:write(target/'progress.json',{'phase':'selection','epoch':epoch+1})
        model.fit(dataset(tf,tr,task,64,True),epochs=50,verbose=0,callbacks=[tf.keras.callbacks.TerminateOnNaN(),Track()])
        assert len(history)==50
        # Fresh copy: selection-stage updates are discarded, not continued on top.
        tf.keras.backend.clear_session();tf.keras.utils.set_random_seed(SEED)
        model=tf.keras.models.load_model(base,compile=False);compile_model(tf,model,.0001)
        adaptation=load(inp/'adaptation.npz');model.fit(dataset(tf,adaptation,task,64,True),epochs=best['epoch'],verbose=0,callbacks=[tf.keras.callbacks.TerminateOnNaN()])
        updates=int(model.optimizer.iterations.numpy());assert updates==best['epoch']*math.ceil(len(adaptation['labels'])/64)
        save_model(model,target/'personalized.keras')
        frozen={'record':rec,'selected':best,'base_sha256':base_hash,'adapted_sha256':digest(target/'personalized.keras'),
          'selection_uses_test':False,'adaptation_seconds':ADAPT_SECONDS,'optimizer_updates':updates,'plan_sha256':digest(folder/'plan.json')}
        write(target/'frozen_selection.json',frozen)
        # First access to this record's held-out labels in this training worker is after freeze.
        test=load(inp/'test.npz');p=predict(model,test);reloaded=tf.keras.models.load_model(target/'personalized.keras',compile=False)
        assert np.allclose(p[:64],predict(reloaded,subset(test,slice(0,64))),atol=1e-7)
        original=tf.keras.models.load_model(base,compile=False);before=predict(original,test)
        np.savez_compressed(target/'test_predictions.npz',probabilities=p,base_probabilities=before,**{k:test[k] for k in ['labels','subtypes','record_ids','original_samples_360']})
        traincounts=np.bincount(adaptation['labels'],minlength=len(names(task)));testcounts=np.bincount(test['labels'],minlength=len(names(task)))
        write(target/'results.json',{'record':rec,'selected_epochs':best['epoch'],'adaptation_counts':traincounts.tolist(),'test_counts':testcounts.tolist(),
          'test_classes_absent_in_adaptation':[names(task)[i] for i in range(len(names(task))) if traincounts[i]==0 and testcounts[i]>0],
          'base':score(test['labels'],before,task),'adapted':score(test['labels'],p,task),'elapsed_seconds':time.perf_counter()-started,
          'save_reload_verified':True,'base_sha256':base_hash,'adapted_sha256':frozen['adapted_sha256'],'selection_used_test':False})
        assert digest(base)==base_hash
        print(task,'record',rec,'completed; selected epochs',best['epoch'],flush=True)
        tf.keras.backend.clear_session()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','select','pretrain','adapt']);p.add_argument('--task',choices=['ternary','binary'],required=True);p.add_argument('--records',nargs='+',type=int)
    a=p.parse_args()
    if a.stage=='prepare':prepare(a.task)
    elif a.stage=='select':select_base(a.task)
    elif a.stage=='pretrain':pretrain(a.task)
    else:adapt(a.task,a.records)
