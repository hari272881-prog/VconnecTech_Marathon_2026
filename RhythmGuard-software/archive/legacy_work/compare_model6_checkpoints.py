"""Select on validation only; evaluate frozen selected checkpoints on DS2 once."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/model6_checkpoint_comparison'

def write(path,obj):
    from train_model6_step9 import write_json
    write_json(path,obj)
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def save_model(model,path):
    temporary=path.with_name(path.stem+'.pending.keras')
    model.save(temporary)
    for attempt in range(12):
        try:
            temporary.replace(path);return
        except PermissionError:
            if attempt==11:raise
            time.sleep(min(.025*(attempt+1),.3))

def prepare():
    from model6_checkpoint_metrics import CRITERIA
    OUT.mkdir(exist_ok=True)
    plan={'purpose':'Compare checkpoint-selection rules on shared training trajectories; DS2 evaluation explicitly authorized',
      'seeds':[1070,1071,1072],'epochs':100,
      'architecture':'unchanged Model 6, 1267 total parameters, trainable MF convolution',
      'preprocessing':'original min-max baseline; no new preprocessing or class weighting',
      'optimizer':'Adam lr .001, beta1 .9, beta2 .999, epsilon 1e-7; batch 512',
      'LR_schedule':'unchanged ReduceLROnPlateau val_loss, factor .5, patience 5, min_delta 1e-4, min_lr 1e-6',
      'early_stopping':'disabled for this comparison so all criteria see the same 100 epochs; distinct from the original loss-stopped run',
      'criteria':CRITERIA,'tie_break':'earliest epoch; all-zero minority F1 selectors explicitly marked uninformative',
      'primary_rule_declared_before_DS2':'validation macro F1',
      'extra_reported_metrics':['weighted F1','Cohen kappa','per-class precision/recall','N/SVEB/VEB average precision','confusion matrices'],
      'AP_definition':'non-interpolated one-vs-rest average precision; not trapezoidal PR-AUC',
      'thresholds':'argmax of 3 softmax outputs; no class-threshold optimization',
      'DS2_policy':'Load only after all three training runs finish and a hash-stamped validation checkpoint manifest is frozen; one evaluation per unique checkpoint; no retraining/reselection based on DS2',
      'qualifications':['all-DS1 template initialization includes validation labels','201/202 subject overlap applies','three runs are exploratory, not paper ten-run aggregate']}
    if (OUT/'experiment_plan.json').exists():
        assert json.loads((OUT/'experiment_plan.json').read_text())==json.loads(json.dumps(plan))
    else:write(OUT/'experiment_plan.json',plan)
    print('Comparison rules declared; DS2 not loaded.',flush=True)

def train(seed):
    os.environ['TF_CPP_MIN_LOG_LEVEL']='2'
    import tensorflow as tf
    from model6_architecture import initialize_weights
    from build_model6_keras import build_model
    from train_model6_step9 import load_development_data
    from model6_checkpoint_metrics import CRITERIA,metrics
    plan=json.loads((OUT/'experiment_plan.json').read_text())
    assert seed in plan['seeds']
    target=OUT/'runs'/f'seed{seed}'
    if target.exists() and any(target.iterdir()):raise ValueError('Nonempty output; preserve evidence before rerunning')
    target.mkdir(parents=True)
    tf.config.threading.set_intra_op_parallelism_threads(4);tf.config.threading.set_inter_op_parallelism_threads(2)
    tf.keras.utils.set_random_seed(seed);tf.config.experimental.enable_op_determinism()
    data=load_development_data(ROOT/'outputs/model6_steps6_7/model_inputs',ROOT/'outputs/model6_steps1_3/paper_record_splits.json')
    w=initialize_weights(ROOT/'outputs/model6_steps6_7/matched_filter_templates.npz',seed)
    model=build_model(w);save_model(model,target/'initial.keras')
    model.compile(optimizer=tf.keras.optimizers.Adam(.001,beta_1=.9,beta_2=.999,epsilon=1e-7),
                  loss=tf.keras.losses.CategoricalCrossentropy(),metrics=[tf.keras.metrics.CategoricalAccuracy(name='accuracy')],jit_compile=False)
    options=tf.data.Options();options.deterministic=True;options.threading.private_threadpool_size=2;options.threading.max_intra_op_parallelism=1
    def dataset(name,shuffle=False):
        d=data[name];ds=tf.data.Dataset.from_tensor_slices(({'morphology':d['morphology'],'rr_features':d['rr_features']},d['onehot']))
        if shuffle:ds=ds.shuffle(len(d['labels']),seed=seed,reshuffle_each_iteration=True)
        return ds.batch(512).with_options(options).prefetch(1)
    train_ds=dataset('train',True);val_ds=dataset('validation')
    history=[];selected={};started=time.perf_counter()
    class Compare(tf.keras.callbacks.Callback):
        def on_train_begin(self,logs=None):
            self.infer=tf.function(lambda batch:self.model(batch,training=False),reduce_retracing=True)
        def on_epoch_end(self,epoch,logs=None):
            d=data['validation'];p=[]
            for start in range(0,len(d['labels']),512):
                batch={key:d[key][start:start+512] for key in ['morphology','rr_features']}
                p.append(self.infer(batch).numpy())
            p=np.concatenate(p);m=metrics(d['labels'],p,logs['val_loss'])
            assert np.isfinite(m['crossentropy_loss'])
            row={'epoch':epoch+1,'train_batch_loss':float(logs['loss']),'train_batch_accuracy_percent':100*float(logs['accuracy']),
                 'learning_rate_next':float(tf.keras.backend.get_value(self.model.optimizer.learning_rate)),'validation':m}
            history.append(row)
            improved=[]
            for name,(key,direction) in CRITERIA.items():
                value=m[key]
                better=name not in selected or (value<selected[name]['value'] if direction=='min' else value>selected[name]['value'])
                if better:
                    path=target/f'best_{name}.keras';save_model(self.model,path)
                    selected[name]={'epoch':epoch+1,'value':value,'validation':m,'file':path.name,'metric':key,'mode':direction}
                    improved.append(name)
            write(target/'epoch_history.json',history);write(target/'selected_checkpoints.json',selected)
            write(target/'progress.json',{'epoch':epoch+1,'elapsed_seconds':time.perf_counter()-started,'validation':m,'DS2_loaded':False})
            if epoch==0 or (epoch+1)%10==0:print(f"Seed {seed} epoch {epoch+1}: val_BA={m['balanced_accuracy_percent']:.2f}%, macroF1={m['macro_f1_percent']:.2f}%, S_F1={m['SVEB_f1_percent']:.2f}%, V_F1={m['VEB_f1_percent']:.2f}%",flush=True)
    callback=Compare()
    config={'plan_sha256':digest(OUT/'experiment_plan.json'),'seed':seed,'initial_dense_sha256':hashlib.sha256(b''.join(w[k].tobytes() for k in ['rr1_kernel','rr2_kernel','rr3_kernel','head_kernel'])).hexdigest(),
            'train_examples':len(data['train']['labels']),'validation_examples':len(data['validation']['labels']),
            'train_input_sha256':data['train']['source_sha256'],'validation_input_sha256':data['validation']['source_sha256'],
            'source_sha256':digest(Path(__file__)),'DS2_loaded':False}
    write(target/'run_config.json',config)
    model.fit(train_ds,validation_data=val_ds,epochs=plan['epochs'],callbacks=[
       tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss',factor=.5,patience=5,min_delta=1e-4,min_lr=1e-6,mode='min'),
       tf.keras.callbacks.TerminateOnNaN(),callback],verbose=0)
    assert len(history)==plan['epochs']
    for name,(key,direction) in CRITERIA.items():
        values=np.array([h['validation'][key] for h in history]);idx=int(np.argmin(values) if direction=='min' else np.argmax(values))
        assert selected[name]['epoch']==idx+1
        selected[name]['constant_over_epochs']=bool(np.all(values==values[0]))
        selected[name]['uninformative_all_zero']=bool(np.all(values==0))
        selected[name]['sha256']=digest(target/selected[name]['file'])
        reloaded=tf.keras.models.load_model(target/selected[name]['file'],compile=False)
        d=data['validation'];prob=[]
        for start in range(0,len(d['labels']),512):
            prob.append(reloaded({key:d[key][start:start+512] for key in ['morphology','rr_features']},training=False).numpy())
        p=np.concatenate(prob);again=metrics(d['labels'],p)
        for metric in ['accuracy_percent','balanced_accuracy_percent','macro_f1_percent','SVEB_f1_percent','VEB_f1_percent','MCC']:
            assert abs(again[metric]-selected[name]['validation'][metric])<1e-9
        np.savez_compressed(target/f'validation_{name}.npz',probabilities=p,labels=d['labels'])
    write(target/'selected_checkpoints.json',selected)
    write(target/'completed.json',{'seed':seed,'epochs':len(history),'elapsed_seconds':time.perf_counter()-started,
                                 'DS2_loaded':False,'all_selected_models_reload_verified':True})
    print('Completed training and checkpoint checks for seed',seed,flush=True)

def freeze():
    from model6_checkpoint_metrics import CRITERIA
    if (OUT/'DS2_evaluation.json').exists():raise ValueError('DS2 already evaluated; do not rewrite selection manifests.')
    plan=json.loads((OUT/'experiment_plan.json').read_text());records=[]
    for seed in plan['seeds']:
        folder=OUT/'runs'/f'seed{seed}';done=json.loads((folder/'completed.json').read_text());assert done['epochs']==100 and not done['DS2_loaded']
        selected=json.loads((folder/'selected_checkpoints.json').read_text())
        for name in CRITERIA:
            s=selected[name];path=folder/s['file'];assert digest(path)==s['sha256']
            records.append({'seed':seed,'criterion':name,'epoch':s['epoch'],'sha256':s['sha256'],
                            'file':str(path.relative_to(ROOT)),'validation':s['validation'],
                            'uninformative_all_zero':s['uninformative_all_zero'],'constant_over_epochs':s['constant_over_epochs']})
    manifest={'plan_sha256':digest(OUT/'experiment_plan.json'),'primary_criterion':'macro_f1','selection_used_DS2':False,
              'selection_frozen_before_DS2_loading':True,'records':records}
    existing=OUT/'frozen_selection_manifest.json'
    if existing.exists():assert json.loads(existing.read_text())==manifest
    else:write(existing,manifest)
    print('Frozen validation-only selections for',len(records),'criterion/seed combinations.',flush=True)

def test():
    os.environ['TF_CPP_MIN_LOG_LEVEL']='2'
    import tensorflow as tf
    from model6_checkpoint_metrics import metrics
    tf.config.threading.set_intra_op_parallelism_threads(4);tf.config.threading.set_inter_op_parallelism_threads(2)
    manifest=OUT/'frozen_selection_manifest.json';frozen_hash=digest(manifest);frozen=json.loads(manifest.read_text())
    assert frozen['selection_frozen_before_DS2_loading'] and not frozen['selection_used_DS2']
    if (OUT/'DS2_evaluation.json').exists():raise ValueError('DS2 evaluation already exists; do not silently repeat or overwrite.')
    inputs=ROOT/'outputs/model6_steps6_7/model_inputs/test.npz'
    with np.load(inputs,allow_pickle=False) as z:d={k:z[k] for k in ['morphology','rr_features','labels','record_ids','original_samples_360']}
    splits=json.loads((ROOT/'outputs/model6_steps1_3/paper_record_splits.json').read_text())
    assert set(np.unique(d['record_ids']))==set(splits['test'])
    assert np.bincount(d['labels'],minlength=3).tolist()==[44218,1836,3219]
    results=[];cache={};pred_dir=OUT/'DS2_predictions';pred_dir.mkdir(exist_ok=True)
    for r in frozen['records']:
        path=ROOT/r['file'];assert digest(path)==r['sha256']
        identity=(r['seed'],r['epoch'])
        if identity not in cache:
            m=tf.keras.models.load_model(path,compile=False)
            probabilities=[];losses=[]
            head=tf.keras.Model(m.inputs,m.get_layer('class_probabilities').input)
            kernel,bias=m.get_layer('class_probabilities').get_weights()
            for start in range(0,len(d['labels']),512):
                batch={key:d[key][start:start+512] for key in ['morphology','rr_features']}
                probabilities.append(m(batch,training=False).numpy())
                logits=head(batch,training=False)@kernel+bias
                target=tf.one_hot(d['labels'][start:start+512].astype(np.int32),3)
                losses.append(tf.nn.softmax_cross_entropy_with_logits(labels=target,logits=logits).numpy())
            p=np.concatenate(probabilities);test_metrics=metrics(d['labels'],p,float(np.concatenate(losses).astype(np.float64).mean()))
            np.savez_compressed(pred_dir/f'seed{r["seed"]}_epoch{r["epoch"]}.npz',probabilities=p,**{k:d[k] for k in ['labels','record_ids','original_samples_360']})
            cache[identity]=test_metrics
            print('DS2 evaluated seed',r['seed'],'epoch',r['epoch'],'BA',test_metrics['balanced_accuracy_percent'],flush=True)
        results.append({**r,'DS2':cache[identity]})
    assert digest(manifest)==frozen_hash
    write(OUT/'DS2_evaluation.json',{'DS2_examples':len(d['labels']),'class_counts':np.bincount(d['labels'],minlength=3).tolist(),
          'DS2_input_sha256':digest(inputs),'frozen_manifest_sha256':frozen_hash,'unique_checkpoints_evaluated':len(cache),
          'selection_changed_after_DS2':False,'results':results})
    print('Finished authorized DS2 evaluation; selections unchanged.',flush=True)

def all_train():
    plan=json.loads((OUT/'experiment_plan.json').read_text())
    for seed in plan['seeds']:
        if (OUT/'runs'/f'seed{seed}'/'completed.json').exists():continue
        log=OUT/f'seed{seed}.log'
        with log.open('w',encoding='utf-8') as stream:
            subprocess.run([sys.executable,str(Path(__file__)),'train','--seed',str(seed)],cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,check=True)
        print('Finished seed',seed,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','train','all-train','freeze','test']);p.add_argument('--seed',type=int,default=1070);args=p.parse_args()
    {'prepare':prepare,'train':lambda:train(args.seed),'all-train':all_train,'freeze':freeze,'test':test}[args.stage]()
