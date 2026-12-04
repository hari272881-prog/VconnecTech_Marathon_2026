"""Five matched-update global N-sampling arms, three seeds, ten-minute personalization."""
from pathlib import Path
import argparse,json,math,time,os,sys,shutil
if 'worker' in sys.argv and '--offline' not in sys.argv:
    raise SystemExit('Training requires --offline: network connections and DNS must be disabled.')
if '--offline' in sys.argv:
    from model6_offline_guard import install
    NETWORK_GUARD_AUDIT=install(Path(__file__).resolve().parents[1]/'outputs/model6_binary_global_sampling/offline_worker_audits')
import numpy as np
from model6_sampling_study import ROOT,load,read,write,digest,configure_tf,ORDER,CLASS
from model6_five_minute_transfer import subset,combine,score,names
from compare_model6_checkpoints import save_model

OUT=ROOT/'outputs/model6_binary_global_sampling'
SOURCE=ROOT/'outputs/model6_five_minute_transfer/binary'
PATIENTS=ROOT/'outputs/model6_ten_minute_transfer/binary/inputs'
SEEDS=[1070,1071,1072]
ARMS={'full_N':38067,'ratio_2':25820,'ratio_1_5':19365,'ratio_1':12910,'ratio_0_5':6455}

def make_weights(training,seed,folder):
    from model6_architecture import initialize_weights
    x=training['morphology'][:,:,0].astype('float64');symbols=training['subtypes'];kernels=[];rows=[]
    for sym in ORDER:
        mask=symbols==sym;count=int(mask.sum());method='selected DS1 training subtype mean'
        if not mask.any():mask=np.isin(symbols,[s for s in ORDER if CLASS[s]==CLASS[sym]]);method='selected DS1 training AAMI superclass mean'
        a=x[mask].mean(0) if mask.any() else np.zeros(64);kernels.append(a[16:48]);rows.append({'subtype':sym,'count':count,'method':method if mask.any() else 'zeros: absent superclass'})
    template=folder/'training_only_templates.npz'
    np.savez_compressed(template,conv1d_kernel=np.array(kernels,dtype='float32').T[:,None,:],conv1d_bias=np.zeros(11,dtype='float32'))
    write(folder/'template_manifest.json',{'scope':'this arm/seed selected DS1 examples only','no_discarded_N_used':True,'templates':rows})
    return initialize_weights(template,seed)

def model_from_weights(tf,weights,seed):
    from build_model6_keras import build_model
    model=build_model(weights);rng=np.random.default_rng(seed+1);limit=np.sqrt(6/45)
    k=rng.uniform(-limit,limit,(43,2)).astype('float32')
    out=tf.keras.layers.Dense(2,activation='softmax',kernel_initializer=tf.keras.initializers.Constant(k),bias_initializer='zeros',name='N_vs_nonN')(model.get_layer('class_probabilities').input)
    model=tf.keras.Model(model.inputs,out,name='Model6_binary');assert model.count_params()==1223
    return model

class Engine:
    """One traced network/Adam per worker; reset every weight, BN value, moment and iteration."""
    def __init__(self,tf,model):
        self.tf=tf;self.model=model;self.optimizer=tf.keras.optimizers.Adam(.001,beta_1=.9,beta_2=.999,epsilon=1e-7)
        self.optimizer.build(model.trainable_variables)
        @tf.function(input_signature=[tf.TensorSpec([None,64,1],tf.float32),tf.TensorSpec([None,4,1],tf.float32),tf.TensorSpec([None,2],tf.float32)])
        def step(x,r,y):
            with tf.GradientTape() as tape:
                p=model({'morphology':x,'rr_features':r},training=True)
                loss=tf.reduce_mean(tf.keras.losses.categorical_crossentropy(y,p))
            g=tape.gradient(loss,model.trainable_variables)
            self.optimizer.apply_gradients(zip(g,model.trainable_variables));return loss
        @tf.function(input_signature=[tf.TensorSpec([None,64,1],tf.float32),tf.TensorSpec([None,4,1],tf.float32)])
        def infer(x,r):return model({'morphology':x,'rr_features':r},training=False)
        self.step=step;self.infer=infer
    def reset(self,weights,lr):
        self.model.set_weights(weights)
        for v in self.optimizer.variables:v.assign(self.tf.zeros_like(v))
        self.optimizer.learning_rate.assign(lr)
        assert int(self.optimizer.iterations.numpy())==0
    def predict(self,d,batch=512):
        return np.concatenate([self.infer(d['morphology'][j:j+batch],d['rr_features'][j:j+batch]).numpy() for j in range(0,len(d['labels']),batch)])
    def epoch(self,d,rng,batch=64):
        ix=rng.permutation(len(d['labels']));total=0.
        for start in range(0,len(ix),batch):
            rows=ix[start:start+batch];y=np.eye(2,dtype='float32')[d['labels'][rows]]
            loss=float(self.step(d['morphology'][rows],d['rr_features'][rows],y).numpy());assert np.isfinite(loss)
            total+=len(rows)*loss
        return total/len(ix)

def prepare():
    OUT.mkdir(exist_ok=True)
    assert not (OUT/'plan.json').exists(),'Existing study preserved.'
    full=load(SOURCE/'inputs/DS1_full.npz');assert np.bincount(full['labels'],minlength=2).tolist()==[38067,12910]
    old_plan=read(SOURCE/'base/frozen_training_plan.json');assert old_plan['epoch']==14 and np.allclose(old_plan['learning_rates'],.001)
    normal=np.flatnonzero(full['labels']==0);abnormal=np.flatnonzero(full['labels']==1)
    for seed in SEEDS:
        permutation=np.random.default_rng(seed).permutation(normal)
        previous=None
        for arm,cap in ARMS.items():
            selected=np.sort(np.r_[permutation[:cap],abnormal]);folder=OUT/'runs'/f'{arm}_seed{seed}';folder.mkdir(parents=True)
            np.savez_compressed(folder/'selected_DS1_rows.npz',source_rows=selected,record_ids=full['record_ids'][selected],original_samples_360=full['original_samples_360'][selected],labels=full['labels'][selected])
            assert np.array_equal(selected[full['labels'][selected]==1],abnormal)
            if previous is not None:assert set(selected).issubset(previous)
            previous=set(selected)
    plan={'arms':ARMS,'seeds':SEEDS,'non_N_count_each_arm':12910,
      'binary_labels':'literal N=0; every other beat annotation=1, including L/R/e/j/F/Q; unknown Q not confirmed pathology',
      'scope':'full DS1 train+validation; never gradient-fit any DS2 example during global training',
      'sampling':'uniform N selection without replacement; nested subsets within each seed; all non-N examples preserved',
      'initialization':'fresh dense draws per seed; 11 templates recomputed using only selected DS1 examples; discarded N never enter templates',
      'global_budget':'1400 full-batch512 Adam updates per arm/seed; equivalent update count to original full-DS1 fourteen-epoch fit; common budget chosen from earlier DS1-only validation',
      'global_optimizer':'Adam .001, beta1 .9 beta2 .999 epsilon1e-7; categorical CE, no class weights; final fixed-budget checkpoint, no DS2 reselection',
      'global_batches':'seeded NumPy random permutations repeated; carry remainder across repeats for full batches; epoch counts differ with N population',
      'personalization':'independent copy of this global model per22 DS2 records; first8min temporary training, min8to10 validation; max50 epochs, validation macroF1 earliest tie; reload global base and refit all first10min for selected duration',
      'fine_tuning':'all layers/BN trainable; fresh Adam .0001, batch64, all local N/non-N retained; same seed/shuffle algorithm across arms',
      'trainer':'traced TensorFlow GradientTape/Adam with full model+BN+optimizer-state reset between fits; checked against native Keras train_on_batch',
      'preprocessing':'unchanged minmax backward-difference morphology and RR ratios; annotated R peaks; input arrays reused',
      'test':'same33321 post10min DS2 targets each arm; N24434/nonN8887; waveform/FIR/RR boundary purge inherited unchanged',
      'selection':'global1400update budget frozen before runs; per-record duration uses first10min validation only; no thresholds/LR/caps chosen on later-test results',
      'comparison':'fresh matched-budget full-N control; prior97.20% baseline is historical and not substituted because batch/shuffle/global-update procedure differs',
      'reporting':'mean and sample SD across3 seeds, paired configurations on identical test targets; per-class/per-record metrics; unadapted global results also retained',
      'qualifications':['previous DS2 exposure: exploratory','DS1 record201 and DS2 record202 same subject; report excluding202 sensitivity','three seeds are not paper ten-run reproduction','template data and global gradients both change when N is reduced; natural selected-data training, not fixed-template gradient-only ablation']}
    write(OUT/'plan.json',plan)
    jobs=[{'arm':arm,'seed':seed} for seed in SEEDS for arm in ARMS];write(OUT/'jobs.json',jobs)
    write(OUT/'input_hashes.json',{'DS1_full':digest(SOURCE/'inputs/DS1_full.npz'),'DS2_split_manifest':digest(ROOT/'outputs/model6_ten_minute_transfer/binary/split_manifest.json'),
      'personal_inputs':{str(rec):{s:digest(PATIENTS/f'record{rec}'/f'{s}.npz') for s in ['selection_train','selection_validation','adaptation','test']} for rec in read(ROOT/'outputs/model6_steps1_3/paper_record_splits.json')['DS2']}})
    print('Prepared15 global models,330 independent patient adaptations.',flush=True)

def trainer_check(tf,engine,weights,seed,training,folder):
    native=model_from_weights(tf,weights,seed);initial=engine.model.get_weights();native.set_weights(initial)
    native.compile(optimizer=tf.keras.optimizers.Adam(.001,beta_1=.9,beta_2=.999,epsilon=1e-7),loss='categorical_crossentropy',jit_compile=False)
    x={k:training[k][:64] for k in ['morphology','rr_features']};y=np.eye(2,dtype='float32')[training['labels'][:64]]
    engine.reset(initial,.001);got=float(engine.step(x['morphology'],x['rr_features'],y).numpy());expected=float(native.train_on_batch(x,y))
    differences=[float(np.max(np.abs(a-b))) for a,b in zip(engine.model.get_weights(),native.get_weights())]
    assert np.allclose(got,expected,atol=1e-6,rtol=1e-5)
    assert max(differences)<2e-6
    assert int(engine.optimizer.iterations.numpy())==int(native.optimizer.iterations.numpy())==1
    write(folder/'native_Keras_trainer_check.json',{'passed':True,'loss_custom':got,'loss_Keras':expected,'max_weight_BN_difference':max(differences),'optimizer_iterations':1})
    engine.reset(initial,.001)

def global_fit(engine,training,seed,folder):
    initial=engine.model.get_weights();engine.reset(initial,.001);rng=np.random.default_rng(seed);buffer=np.empty(0,dtype='int64');history=[];losses=[];start=time.perf_counter()
    for update in range(1400):
        while len(buffer)<512:buffer=np.r_[buffer,rng.permutation(len(training['labels']))]
        rows=buffer[:512];buffer=buffer[512:];y=np.eye(2,dtype='float32')[training['labels'][rows]]
        loss=float(engine.step(training['morphology'][rows],training['rr_features'][rows],y).numpy());assert np.isfinite(loss);losses.append(loss)
        if (update+1)%100==0:
            row={'updates':update+1,'mean_last100_batch_loss':float(np.mean(losses[-100:]))};history.append(row)
            write(folder/'global_history.json',history);write(folder/'progress.json',{'phase':'global','updates':update+1})
    assert int(engine.optimizer.iterations.numpy())==1400
    save_model(engine.model,folder/'global_DS1.keras');checksum=digest(folder/'global_DS1.keras')
    reload=engine.tf.keras.models.load_model(folder/'global_DS1.keras',compile=False)
    sample=subset(training,slice(0,64));p=engine.predict(sample);q=reload({k:sample[k] for k in ['morphology','rr_features']},training=False).numpy()
    assert np.allclose(p,q,atol=1e-7)
    write(folder/'global_frozen.json',{'model_sha256':checksum,'updates':1400,'elapsed_seconds':time.perf_counter()-start,'reload_verified':True,
      'class_counts':np.bincount(training['labels'],minlength=2).tolist(),'selected_used_DS2':False,'plan_sha256':digest(OUT/'plan.json')})
    return engine.model.get_weights(),checksum

def personal_fit(engine,base_weights,base_hash,rec,seed,folder):
    target=folder/'patients'/f'record{rec}';target.mkdir(parents=True,exist_ok=True)
    inputs=PATIENTS/f'record{rec}';training=load(inputs/'selection_train.npz');validation=load(inputs/'selection_validation.npz')
    engine.reset(base_weights,.0001);rng=np.random.default_rng(seed);history=[];best={};best_predictions=None
    for epoch in range(50):
        loss=engine.epoch(training,rng);p=engine.predict(validation);m=score(validation['labels'],p,'binary')
        history.append({'epoch':epoch+1,'training_loss':loss,'validation':m})
        if not best or m['macro_f1_percent']>best['macro_f1_percent']:
            best={'epoch':epoch+1,'macro_f1_percent':m['macro_f1_percent'],'validation':m};best_predictions=p.copy()
    assert best['epoch']==int(np.argmax([h['validation']['macro_f1_percent'] for h in history]))+1
    write(target/'selection_history.json',history)
    np.savez_compressed(target/'selection_validation_predictions.npz',probabilities=best_predictions,labels=validation['labels'],original_samples_360=validation['original_samples_360'])
    engine.reset(base_weights,.0001);rng=np.random.default_rng(seed);adaptation=load(inputs/'adaptation.npz')
    for epoch in range(best['epoch']):engine.epoch(adaptation,rng)
    updates=int(engine.optimizer.iterations.numpy());assert updates==best['epoch']*math.ceil(len(adaptation['labels'])/64)
    save_model(engine.model,target/'personalized.keras');checksum=digest(target/'personalized.keras')
    write(target/'frozen_selection.json',{'record':rec,'seed':seed,'selected':best,'global_sha256':base_hash,'personalized_sha256':checksum,
      'adaptation_seconds':600,'optimizer_updates':updates,'test_used_for_selection':False,'plan_sha256':digest(OUT/'plan.json')})
    test=load(inputs/'test.npz');p=engine.predict(test)
    reloaded=engine.tf.keras.models.load_model(target/'personalized.keras',compile=False)
    q=reloaded({k:test[k][:64] for k in ['morphology','rr_features']},training=False).numpy();assert np.allclose(p[:64],q,atol=1e-7)
    engine.reset(base_weights,.0001);before=engine.predict(test)
    assert np.isfinite(p).all() and np.allclose(p.sum(1),1,atol=1e-6)
    np.savez_compressed(target/'test_predictions.npz',probabilities=p,global_probabilities=before,**{k:test[k] for k in ['labels','subtypes','record_ids','original_samples_360']})
    write(target/'results.json',{'record':rec,'selected_epochs':best['epoch'],'test':score(test['labels'],p,'binary'),'global_test':score(test['labels'],before,'binary'),
      'global_sha256':base_hash,'personalized_sha256':checksum,'reload_verified':True,'test_used_for_selection':False})
    return best['epoch']

def worker(number,total_workers):
    tf=configure_tf(1070,threads=2);jobs=read(OUT/'jobs.json');full=load(SOURCE/'inputs/DS1_full.npz');records=read(ROOT/'outputs/model6_steps1_3/paper_record_splits.json')['DS2']
    source_hash=digest(Path(__file__));versions=OUT/'source_versions';versions.mkdir(exist_ok=True)
    version=versions/(source_hash+'.py')
    if not version.exists():shutil.copyfile(Path(__file__),version)
    for index,job in enumerate(jobs):
        if index%total_workers!=number:continue
        arm=job['arm'];seed=job['seed'];folder=OUT/'runs'/f'{arm}_seed{seed}'
        if (folder/'completed.json').exists():continue
        tf.keras.utils.set_random_seed(seed);selected=load(folder/'selected_DS1_rows.npz')['source_rows'];training=subset(full,selected)
        has_global=(folder/'global_frozen.json').exists()
        if not has_global:
            existing=[p for p in folder.iterdir() if p.name!='selected_DS1_rows.npz']
            if existing:
                preserved=folder/'interrupted'/('global_'+str(time.time_ns()));preserved.mkdir(parents=True)
                assert preserved.resolve().is_relative_to(ROOT.resolve())
                for p in existing:
                    if p.name=='interrupted':continue
                    assert p.resolve().is_relative_to(ROOT.resolve());p.rename(preserved/p.name)
        w=make_weights(training,seed,folder);model=model_from_weights(tf,w,seed);engine=Engine(tf,model)
        if has_global:
            info=read(folder/'global_frozen.json');base_hash=digest(folder/'global_DS1.keras');assert info['model_sha256']==base_hash
            loaded=tf.keras.models.load_model(folder/'global_DS1.keras',compile=False);base_weights=loaded.get_weights();engine.reset(base_weights,.0001)
            write(folder/'offline_resume.json',{'source_sha256':source_hash,'preserved_global_sha256':base_hash,'network_guard_audit':str(NETWORK_GUARD_AUDIT),'preserved_completed_patient_models':True})
        else:
            trainer_check(tf,engine,w,seed,training,folder)
            write(folder/'config.json',{'arm':arm,'seed':seed,'class_counts':[ARMS[arm],12910],'selected_rows_sha256':digest(folder/'selected_DS1_rows.npz'),
              'source_sha256':source_hash,'plan_sha256':digest(OUT/'plan.json'),'threads':2,'offline_network_guard':str(NETWORK_GUARD_AUDIT)})
            base_weights,base_hash=global_fit(engine,training,seed,folder)
        for k,rec in enumerate(records):
            patient=folder/'patients'/f'record{rec}'
            if (patient/'results.json').exists():continue
            if patient.exists() and any(patient.iterdir()):
                preserved=folder/'interrupted'/(f'record{rec}_'+str(time.time_ns()));preserved.parent.mkdir(parents=True,exist_ok=True)
                assert patient.resolve().is_relative_to(ROOT.resolve()) and preserved.resolve().is_relative_to(ROOT.resolve());patient.rename(preserved)
            chosen=personal_fit(engine,base_weights,base_hash,rec,seed,folder)
            write(folder/'progress.json',{'phase':'personalization','completed_records':k+1,'record':rec,'selected_epochs':chosen})
            if (k+1)%5==0:print(arm,seed,'patients',k+1,'/22',flush=True)
        assert digest(folder/'global_DS1.keras')==base_hash
        write(folder/'completed.json',{'arm':arm,'seed':seed,'global_updates':1400,'personal_models':22,'global_sha256':base_hash,'test_selection_used':False})
        print('Completed',arm,seed,flush=True);tf.keras.backend.clear_session()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','worker']);p.add_argument('--worker',type=int,default=0);p.add_argument('--workers',type=int,default=4);p.add_argument('--offline',action='store_true');a=p.parse_args()
    if a.stage=='prepare':prepare()
    else:worker(a.worker,a.workers)
