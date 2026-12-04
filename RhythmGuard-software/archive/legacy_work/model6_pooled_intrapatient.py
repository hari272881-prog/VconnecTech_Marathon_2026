"""Fresh pooled intra-patient benchmark; shared record/subtype-stratified splits."""
from pathlib import Path
import argparse,json,math,time
from collections import Counter
import numpy as np
from model6_five_minute_transfer import ROOT,raw_binary,subset,combine,names,score,compile_model,dataset
from model6_sampling_study import load,read,write,digest,configure_tf,predict,ORDER,CLASS
from compare_model6_checkpoints import save_model

OUT=ROOT/'outputs/model6_pooled_intrapatient'
SEED=1070

def prepare():
    OUT.mkdir(exist_ok=True)
    assert not (OUT/'split_plan.json').exists(),'Preserve existing prepared study.'
    splits=read(ROOT/'outputs/model6_steps1_3/paper_record_splits.json');records=sorted(splits['DS1']+splits['DS2'])
    d=raw_binary(records);n=len(d['labels']);assignment=np.full(n,-1,dtype='int8');groups=[]
    for rec in records:
        for symbol in sorted(np.unique(d['subtypes'][d['record_ids']==rec])):
            ix=np.flatnonzero((d['record_ids']==rec)&(d['subtypes']==symbol));rng=np.random.default_rng(SEED+rec*1000+ord(str(symbol)))
            ix=rng.permutation(ix);count=len(ix);nt=max(1,int(.8*count));nv=int(.1*count)
            assignment[ix[:nt]]=0;assignment[ix[nt:nt+nv]]=1;assignment[ix[nt+nv:]]=2
            groups.append({'record':rec,'subtype':str(symbol),'total':count,'train':nt,'validation':nv,'test':count-nt-nv})
    assert np.all(assignment>=0)
    np.savez_compressed(OUT/'shared_split_assignments.npz',record_ids=d['record_ids'],original_samples_360=d['original_samples_360'],subtypes=d['subtypes'],partition_ids=assignment)
    manifest={}
    for task in ['ternary','binary']:
        folder=OUT/task;folder.mkdir(exist_ok=True);(folder/'inputs').mkdir(exist_ok=True)
        if task=='binary':current=d;ids=assignment
        else:
            keep=np.isin(d['subtypes'],ORDER);current=subset(d,keep);ids=assignment[keep]
            current['labels']=np.array([CLASS[str(s)] for s in current['subtypes']],dtype='int8')
        manifest[task]={}
        for i,part in enumerate(['train','validation','test']):
            a=subset(current,ids==i)
            assert sorted(np.unique(a['record_ids']).tolist())==records
            np.savez_compressed(folder/'inputs'/f'{part}.npz',**a)
            manifest[task][part]={'examples':len(a['labels']),'class_counts':np.bincount(a['labels'],minlength=len(names(task))).tolist(),
              'subtype_counts':dict(Counter(a['subtypes'].tolist())),'records':records}
        print(task,'prepared', {s:m['class_counts'] for s,m in manifest[task].items()},flush=True)
    plan={'interpretation':'one fresh shared model per task; all44 selected records contribute beats to training, validation and test',
      'data':'DS1+DS2 pooled; paper-excluded paced records remain excluded; no previous model weights',
      'split':'seed1070 random shuffle within each record/subtype; floor80% train (minimum1), floor10% validation, remainder test; rare singleton strata train-only',
      'common_assignment':'same raw beat gets same partition in both tasks; ternary filters F/Q targets after assignment',
      'template_scope':'11 morphology templates averaged from training subtype examples only; fallback training AAMI superclass mean if absent; zero if whole superclass absent',
      'preprocessing':'unchanged per-beat minmax then backward difference; RR from original timestamps and past80/400interval means; annotation R peaks',
      'architecture':'Model6 1267 parameters; literal N/non-N variant1223 parameters, identical feature topology with two-output head',
      'training':'Adam .001, batch512, categorical crossentropy; no class weights or undersampling; all layers trainable',
      'budget':'100 true finite-dataset epochs for both tasks; no early stopping',
      'LR_schedule':'ReduceLROnPlateau validation loss, factor .5, patience5, min_delta1e-4, min_lr1e-6',
      'selection':'highest validation fixed-label macro F1, earliest tie; freeze checkpoint before loading test labels in training process',
      'seed':SEED,'prior_dataset_exposure':True,
      'qualification':'random beat split has shared patients and neighboring RR/waveform context across partitions; no temporal purging; interpolation benchmark, not unseen-patient or future-record evaluation',
      'comparison':'pooled test metrics and per-record supports; not directly comparable to prior5/10min post-timecut tests'}
    write(OUT/'split_plan.json',plan);write(OUT/'split_manifest.json',{'groups':groups,'tasks':manifest})

def fresh_model(tf,task,training,folder):
    from model6_architecture import initialize_weights
    from build_model6_keras import build_model
    x=training['morphology'][:,:,0].astype('float64');symbols=training['subtypes'];kernels=[];info=[]
    for symbol in ORDER:
        mask=symbols==symbol;method='training subtype mean';count=int(mask.sum())
        if not mask.any():mask=np.isin(symbols,[s for s in ORDER if CLASS[s]==CLASS[symbol]]);method='training AAMI superclass mean'
        a=x[mask].mean(0) if mask.any() else np.zeros(64);kernels.append(a[16:48])
        info.append({'subtype':symbol,'training_subtype_examples':count,'method':method if mask.any() else 'zeros: superclass absent'})
    template=folder/'training_only_templates.npz'
    np.savez_compressed(template,conv1d_kernel=np.array(kernels,dtype='float32').T[:,None,:],conv1d_bias=np.zeros(11,dtype='float32'))
    write(folder/'template_manifest.json',{'scope':'this task training examples only','source_input_sha256':digest(OUT/task/'inputs/train.npz'),'templates':info})
    model=build_model(initialize_weights(template,SEED))
    if task=='binary':
        rng=np.random.default_rng(SEED+1);lim=np.sqrt(6/45);kernel=rng.uniform(-lim,lim,(43,2)).astype('float32')
        y=tf.keras.layers.Dense(2,activation='softmax',kernel_initializer=tf.keras.initializers.Constant(kernel),bias_initializer='zeros',name='N_vs_nonN')(model.get_layer('class_probabilities').input)
        model=tf.keras.Model(model.inputs,y,name='Model6_binary')
    assert model.count_params()==(1267 if task=='ternary' else 1223)
    return model

def train(task):
    folder=OUT/task/'run';folder.mkdir(exist_ok=True)
    if any(folder.iterdir()):raise ValueError('Existing run evidence is preserved.')
    tf=configure_tf(SEED,threads=3);training=load(OUT/task/'inputs/train.npz');validation=load(OUT/task/'inputs/validation.npz')
    model=fresh_model(tf,task,training,folder);save_model(model,folder/'initial.keras');compile_model(tf,model,.001)
    history=[];best={};start=time.perf_counter()
    write(folder/'run_config.json',{'plan_sha256':digest(OUT/'split_plan.json'),'training_input_sha256':digest(OUT/task/'inputs/train.npz'),
      'validation_input_sha256':digest(OUT/task/'inputs/validation.npz'),'source_sha256':digest(Path(__file__)),'parameters':model.count_params(),
      'previous_model_weights_used':False,'test_loaded':False,'seed':SEED})
    class Track(tf.keras.callbacks.Callback):
        def on_train_begin(self,logs=None):self.infer=tf.function(lambda batch:self.model(batch,training=False),reduce_retracing=True)
        def on_epoch_end(self,epoch,logs=None):
            p=np.concatenate([self.infer({k:validation[k][j:j+512] for k in ['morphology','rr_features']}).numpy() for j in range(0,len(validation['labels']),512)])
            m=score(validation['labels'],p,task)
            row={'epoch':epoch+1,'validation':m,'validation_loss':float(logs['val_loss']),'training_loss':float(logs['loss']),
              'learning_rate_next':float(self.model.optimizer.learning_rate.numpy()),'optimizer_updates':int(self.model.optimizer.iterations.numpy())}
            history.append(row)
            if not best or m['macro_f1_percent']>best['macro_f1_percent']:
                save_model(self.model,folder/'best_macro_f1.keras');best.update(epoch=epoch+1,macro_f1_percent=m['macro_f1_percent'],validation=m)
            write(folder/'history.json',history);write(folder/'progress.json',{'epoch':epoch+1,'selected_epoch':best['epoch']})
            if epoch==0 or (epoch+1)%10==0:print(task,'epoch',epoch+1,'validation macroF1',round(m['macro_f1_percent'],2),flush=True)
    model.fit(dataset(tf,training,task,512,True),validation_data=dataset(tf,validation,task,512),epochs=100,verbose=0,
      callbacks=[tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss',factor=.5,patience=5,min_delta=1e-4,min_lr=1e-6),tf.keras.callbacks.TerminateOnNaN(),Track()])
    assert len(history)==100 and int(model.optimizer.iterations.numpy())==100*math.ceil(len(training['labels'])/512)
    assert best['epoch']==int(np.argmax([h['validation']['macro_f1_percent'] for h in history]))+1
    selected=tf.keras.models.load_model(folder/'best_macro_f1.keras',compile=False);v=predict(selected,validation)
    assert abs(score(validation['labels'],v,task)['macro_f1_percent']-best['macro_f1_percent'])<1e-10
    checksum=digest(folder/'best_macro_f1.keras')
    write(folder/'frozen_selection.json',{'selected':best,'model_sha256':checksum,'plan_sha256':digest(OUT/'split_plan.json'),'test_used_for_selection':False})
    # Test labels are accessed only after the selected native model and rule are frozen.
    test=load(OUT/task/'inputs/test.npz');p=predict(selected,test)
    assert np.isfinite(p).all() and np.allclose(p.sum(1),1,atol=1e-6)
    np.savez_compressed(folder/'test_predictions.npz',probabilities=p,**{k:test[k] for k in ['labels','record_ids','original_samples_360','subtypes']})
    result=score(test['labels'],p,task)
    assert digest(folder/'best_macro_f1.keras')==checksum
    write(folder/'results.json',{'task':task,'selected':best,'test':result,'model_sha256':checksum,'save_reload_verified':True,
      'test_used_for_selection':False,'epochs_completed':100,'elapsed_seconds':time.perf_counter()-start,'final_optimizer_updates':int(model.optimizer.iterations.numpy())})
    print(task,'completed',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','train']);p.add_argument('--task',choices=['ternary','binary']);a=p.parse_args()
    if a.stage=='prepare':prepare()
    else:train(a.task)
