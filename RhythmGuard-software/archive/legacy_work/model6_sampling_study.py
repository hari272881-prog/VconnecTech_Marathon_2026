"""Controlled normal-beat sampling and separate personalized-model experiments."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
import numpy as np
from train_model6_step9 import write_json,classification_metrics

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/model6_sampling_patient_study'
INPUTS=ROOT/'outputs/model6_steps6_7/model_inputs'
ORDER=list('NLRejASJaEV')
CLASS={**dict.fromkeys('NLRej',0),**dict.fromkeys('ASJa',1),**dict.fromkeys('EV',2)}
def read(path):return json.loads(path.read_text())
def write(path,obj):write_json(path,obj)
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def load(path):
    with np.load(path,allow_pickle=False) as z:return {k:z[k] for k in z.files}

def prepare():
    OUT.mkdir(exist_ok=True)
    plan={'seeds':[1070,1071,1072],'normal_caps':{'all_N':23908,'N_1234':1234,'N_149':149},
       'selection':'maximum validation macro F1; earliest exact tie',
       'budget':'100 reporting blocks x 50 optimizer updates = 5000 updates for every sampling arm',
       'batch_size':512,'dataset':'shuffle finite selected examples, repeat, then batch; full batches cross repeat boundaries',
       'gradient_training_classes':'keep all 149 SVEB and 1234 VEB; only reduce N',
       'initialization':'unchanged all-DS1 morphology templates across sampling arms; fresh dense draws per seed',
       'optimizer':'Adam .001 beta1 .9 beta2 .999 epsilon 1e-7; no class/sample weights',
       'LR_schedule':'ReduceLROnPlateau val_loss factor .5 patience5 min_delta1e-4 min_lr1e-6; no early stopping',
       'test':'freeze all validation selections before DS2 evaluation; DS2 already exposed in prior authorized study; results exploratory',
       'baseline_note':'matched-update control rerun; reporting blocks are not full dataset passes for undersampled conditions'}
    if (OUT/'sampling_plan.json').exists():assert read(OUT/'sampling_plan.json')==plan
    else:write(OUT/'sampling_plan.json',plan)
    audit=read(ROOT/'outputs/model6_steps1_3/dataset_audit.json')
    counts={name:audit['aggregate_counts'][name]['aami_counts'] for name in ['DS1','train','validation','DS2']}
    counts['processed']={s:np.bincount(load(INPUTS/f'{s}.npz')['labels'],minlength=3).tolist() for s in ['train','validation']}
    counts['paper_interpretation']='Table 2 gives full DS1 counts; inner counts derived from our matching annotation export using Section 5.3 record rule. No normal-beat undersampling method/count is reported; class weights are used in some variants, not Model 6.'
    write(OUT/'paper_and_implementation_counts.json',counts)
    print('Declared matched-update normal-beat sampling experiment.',flush=True)

def configure_tf(seed,threads=4):
    os.environ['TF_CPP_MIN_LOG_LEVEL']='2'
    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(threads);tf.config.threading.set_inter_op_parallelism_threads(2)
    tf.keras.utils.set_random_seed(seed);tf.config.experimental.enable_op_determinism()
    return tf

def predict(model,d,batch_size=512):
    import tensorflow as tf
    infer=tf.function(lambda x:model(x,training=False),reduce_retracing=True)
    return np.concatenate([infer({k:d[k][j:j+batch_size] for k in ['morphology','rr_features']}).numpy() for j in range(0,len(d['labels']),batch_size)])

def run_fit(tf,training,validation,weights,folder,blocks,steps,seed):
    from build_model6_keras import build_model
    from compare_model6_checkpoints import save_model
    folder.mkdir(parents=True,exist_ok=True)
    model=build_model(weights)
    assert model.count_params()==1267
    model.compile(optimizer=tf.keras.optimizers.Adam(.001,beta_1=.9,beta_2=.999,epsilon=1e-7),
                  loss=tf.keras.losses.CategoricalCrossentropy(),metrics=['accuracy'],jit_compile=False)
    options=tf.data.Options();options.deterministic=True;options.threading.private_threadpool_size=2;options.threading.max_intra_op_parallelism=1
    def ds(d,train=False):
        result=tf.data.Dataset.from_tensor_slices(({k:d[k] for k in ['morphology','rr_features']},np.eye(3,dtype=np.float32)[d['labels']]))
        if train:result=result.shuffle(len(d['labels']),seed=seed,reshuffle_each_iteration=True).repeat()
        return result.batch(512).with_options(options).prefetch(1)
    history=[];best={};start=time.perf_counter()
    class Track(tf.keras.callbacks.Callback):
        def on_train_begin(self,logs=None):self.infer=tf.function(lambda x:self.model(x,training=False),reduce_retracing=True)
        def on_epoch_end(self,epoch,logs=None):
            p=np.concatenate([self.infer({k:validation[k][j:j+512] for k in ['morphology','rr_features']}).numpy() for j in range(0,len(validation['labels']),512)])
            m=classification_metrics(validation['labels'],p)
            row={'block':epoch+1,'updates':int(self.model.optimizer.iterations.numpy()),'validation':m,
                 'validation_loss':float(logs['val_loss']),'learning_rate_next':float(tf.keras.backend.get_value(self.model.optimizer.learning_rate))}
            history.append(row)
            score=m['macro_f1_percent']
            if not best or score>best['score']:
                save_model(self.model,folder/'best_macro_f1.keras')
                best.update(block=epoch+1,updates=row['updates'],score=score,validation=m)
            write(folder/'history.json',history);write(folder/'progress.json',row)
            if epoch==0 or (epoch+1)%25==0:
                print(folder.name,'block',epoch+1,'val BA',round(m['balanced_accuracy_percent'],2),'macro F1',round(score,2),'S F1',round(m['per_class']['SVEB']['f1_percent'],2),flush=True)
    model.fit(ds(training,True),steps_per_epoch=steps,epochs=blocks,validation_data=ds(validation),callbacks=[
        tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss',factor=.5,patience=5,min_delta=1e-4,min_lr=1e-6,mode='min'),
        tf.keras.callbacks.TerminateOnNaN(),Track()],verbose=0)
    assert len(history)==blocks and int(model.optimizer.iterations.numpy())==blocks*steps
    selected=tf.keras.models.load_model(folder/'best_macro_f1.keras',compile=False)
    p=predict(selected,validation)
    m=classification_metrics(validation['labels'],p)
    assert abs(m['macro_f1_percent']-best['score'])<1e-10
    result={'selected':best,'final_optimizer_updates':blocks*steps,'elapsed_seconds':time.perf_counter()-start,
            'model_sha256':digest(folder/'best_macro_f1.keras'),'reload_verified':True}
    np.savez_compressed(folder/'validation_predictions.npz',probabilities=p,**{k:validation[k] for k in ['labels','record_ids','original_samples_360']})
    write(folder/'fit_summary.json',result)
    return selected,result

def train_sampling(arm,seed):
    from model6_architecture import initialize_weights
    plan=read(OUT/'sampling_plan.json');assert arm in plan['normal_caps'] and seed in plan['seeds']
    folder=OUT/'sampling_runs'/f'{arm}_seed{seed}'
    if folder.exists() and any(folder.iterdir()):raise ValueError('Nonempty run directory; prior evidence is preserved.')
    folder.mkdir(parents=True)
    tf=configure_tf(seed);training=load(INPUTS/'train.npz');validation=load(INPUTS/'validation.npz')
    rng=np.random.default_rng(seed)
    normal=np.flatnonzero(training['labels']==0);other=np.flatnonzero(training['labels']!=0)
    selected=np.sort(np.r_[rng.choice(normal,plan['normal_caps'][arm],replace=False),other])
    # Sorting restores original ordering before deterministic training shuffling.
    d={k:v[selected] for k,v in training.items() if isinstance(v,np.ndarray) and len(v)==len(training['labels'])}
    assert np.bincount(d['labels'],minlength=3).tolist()==[plan['normal_caps'][arm],149,1234]
    np.savez_compressed(folder/'selected_training_examples.npz',source_rows=selected,labels=d['labels'],record_ids=d['record_ids'],original_samples_360=d['original_samples_360'])
    write(folder/'run_config.json',{'arm':arm,'seed':seed,'class_counts':np.bincount(d['labels'],minlength=3).tolist(),
          'unique_examples':len(selected),'plan_sha256':digest(OUT/'sampling_plan.json'),'DS2_used_for_selection':False})
    w=initialize_weights(ROOT/'outputs/model6_steps6_7/matched_filter_templates.npz',seed)
    run_fit(tf,d,validation,w,folder,100,50,seed)
    write(folder/'completed.json',{'arm':arm,'seed':seed,'DS2_loaded':False})

def all_sampling():
    plan=read(OUT/'sampling_plan.json')
    for seed in plan['seeds']:
        for arm in plan['normal_caps']:
            folder=OUT/'sampling_runs'/f'{arm}_seed{seed}'
            if (folder/'completed.json').exists():continue
            with (OUT/f'{arm}_seed{seed}.log').open('w',encoding='utf-8') as stream:
                subprocess.run([sys.executable,str(Path(__file__)),'train-sampling','--arm',arm,'--seed',str(seed)],cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,check=True)
            s=read(folder/'fit_summary.json');print('Completed',arm,seed,'val macro F1',s['selected']['score'],flush=True)

def freeze_sampling():
    if (OUT/'sampling_DS2_results.json').exists():raise ValueError('DS2 results already exist; do not reselect.')
    plan=read(OUT/'sampling_plan.json');rows=[]
    for seed in plan['seeds']:
        for arm in plan['normal_caps']:
            folder=OUT/'sampling_runs'/f'{arm}_seed{seed}'
            assert (folder/'completed.json').exists()
            s=read(folder/'fit_summary.json');path=folder/'best_macro_f1.keras'
            assert digest(path)==s['model_sha256']
            rows.append({'arm':arm,'seed':seed,'file':str(path.relative_to(ROOT)),'sha256':s['model_sha256'],
                         'selected':s['selected'],'class_counts':read(folder/'run_config.json')['class_counts']})
    write(OUT/'sampling_frozen_selection.json',{'plan_sha256':digest(OUT/'sampling_plan.json'),'selection_used_DS2':False,'records':rows})
    print('Frozen sampling selections.',flush=True)

def test_sampling():
    if (OUT/'sampling_DS2_results.json').exists():raise ValueError('Already evaluated; no silent overwrite.')
    from model6_checkpoint_metrics import metrics
    tf=configure_tf(1070);frozen_path=OUT/'sampling_frozen_selection.json';checksum=digest(frozen_path);frozen=read(frozen_path)
    assert frozen['selection_used_DS2'] is False
    test=load(INPUTS/'test.npz');assert np.bincount(test['labels'],minlength=3).tolist()==[44218,1836,3219]
    rows=[]
    for r in frozen['records']:
        path=ROOT/r['file'];assert digest(path)==r['sha256']
        model=tf.keras.models.load_model(path,compile=False);p=predict(model,test)
        m=metrics(test['labels'],p)
        folder=path.parent
        np.savez_compressed(folder/'DS2_predictions.npz',probabilities=p,**{k:test[k] for k in ['labels','record_ids','original_samples_360']})
        rows.append({**r,'DS2':m});print('DS2',r['arm'],r['seed'],'BA',m['balanced_accuracy_percent'],'SVEB F1',m['SVEB_f1_percent'],flush=True)
        tf.keras.backend.clear_session()
    assert checksum==digest(frozen_path)
    write(OUT/'sampling_DS2_results.json',{'selection_manifest_sha256':checksum,'DS2_examples':len(test['labels']),
           'selection_used_DS2':False,'previous_DS2_exposure_disclosed':True,'results':rows})

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','train-sampling','all-sampling','freeze-sampling','test-sampling']);p.add_argument('--arm',default='all_N');p.add_argument('--seed',type=int,default=1070);a=p.parse_args()
    {'prepare':prepare,'train-sampling':lambda:train_sampling(a.arm,a.seed),'all-sampling':all_sampling,'freeze-sampling':freeze_sampling,'test-sampling':test_sampling}[a.stage]()
