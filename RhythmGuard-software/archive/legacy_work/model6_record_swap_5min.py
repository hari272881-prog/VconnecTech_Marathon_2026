"""Five-minute adaptation, original versus exploratory 222/234→train,124→test."""
from pathlib import Path
import sys,argparse,shutil,json,math
ROOT=Path(__file__).resolve().parents[1]
from model6_offline_guard import install
AUDIT=install(ROOT/'outputs/model6_record_swap_5min/offline_audits')
import numpy as np
from collections import Counter
import model6_binary_global_sampling as core
from model6_five_minute_transfer import raw_binary,subset
from model6_sampling_study import load,read,write,digest,configure_tf
from model6_record_swap import partition as partition10
OUT=ROOT/'outputs/model6_record_swap_5min'
OLD=ROOT/'outputs/model6_binary_global_sampling'
SWAP=ROOT/'outputs/model6_record_swap'
SEEDS=[1070,1071,1072]
PARTS=['selection_train','selection_validation','adaptation','test']

def describe(d):return {'examples':len(d['labels']),'class_counts':np.bincount(d['labels'],minlength=2).tolist(),'subtype_counts':dict(Counter(d['subtypes'].tolist()))}
def partition(d):
    t=d['original_samples_360']/360
    start=np.minimum((d['samples_128']-32)/128-.1,t-d['pre_post_seconds'][:,0]);stop=np.maximum((d['samples_128']+32)/128+.1,t+d['pre_post_seconds'][:,1])
    masks={'selection_train':(start>=0)&(stop<240),'selection_validation':(start>=240)&(stop<300),'adaptation':(start>=0)&(stop<300),'test':start>=300}
    assert not (masks['adaptation']&masks['test']).any() and not (masks['selection_train']&masks['selection_validation']).any()
    return {s:subset(d,m) for s,m in masks.items()}

def prepare():
    assert not (OUT/'plan.json').exists(),'Existing prepared experiment preserved.'
    OUT.mkdir(exist_ok=True);oldsplit=read(ROOT/'outputs/model6_steps1_3/paper_record_splits.json');oldplan=read(SWAP/'plan.json')
    testsets={'original':oldsplit['DS2'],'swapped':oldplan['held_out_records']};alltests=sorted(set(testsets['original'])|set(testsets['swapped']))
    manifests=[]
    for rec in alltests:
        parts=partition(raw_binary([rec]));folder=OUT/'inputs/patients'/f'record{rec}';folder.mkdir(parents=True)
        for s,d in parts.items():
            if rec!=124:
                old=load(ROOT/'outputs/model6_five_minute_transfer/binary/inputs'/f'record{rec}'/f'{s}.npz')
                for k in d:assert np.array_equal(d[k],old[k]),(rec,s,k)
            np.savez_compressed(folder/f'{s}.npz',**d)
        manifests.append({'record':rec,'partitions':{s:describe(d) for s,d in parts.items()}})
    trainsets={'original':oldsplit['DS1'],'swapped':oldplan['global_train_records']}
    plan={'name':'five_minute_original_vs_record_swap','model':'original derivative+RR binary1223params; no onehot change','seeds':SEEDS,
      'test_records':testsets,'global_training_records':trainsets,'common_test_records':oldplan['common_test_records'],'partitions':manifests,
      'global_data':{'original':{'examples':50977,'class_counts':[38067,12910],'j':16,'J':32},'swapped':oldplan['global_data']},
      'global_protocol':'same1400fullbatch512Adam0.001 fixed-budget global fits; reuse native-verified original and alternative globals byte-for-byte; no ten-minute personalized weights reused',
      'personal_protocol':'first4min selection training; min4–5validation;max50epochs macroF1 earliest tie; reload global and refit all first5min,Adam0.0001,batch64,all layers/BN trainable; no weights/undersampling',
      'test':'remainder after5min; waveform+100msFIRguard and RR endpoints purged; same common20target IDs for both options',
      'qualifications':oldplan['limitations']+['user changed local adaptation budget from10min to5min before current study; superseded10min local results not used','23vs22global records; composition and training size both change'],
      'source_sha256':digest(Path(__file__)),'source_model_hashes':{}}
    for option in ['original','swapped']:
        assert set(trainsets[option]).isdisjoint(testsets[option])
        plan['source_model_hashes'][option]={}
        for seed in SEEDS:
            src=(OLD/'runs'/f'full_N_seed{seed}') if option=='original' else SWAP/'runs'/f'seed{seed}'
            info=read(src/'global_frozen.json');assert info['updates']==1400 and info['reload_verified'] and read(src/'native_Keras_trainer_check.json')['passed']
            checksum=digest(src/'global_DS1.keras');assert checksum==info['model_sha256']
            dest=OUT/'options'/option/'runs'/f'seed{seed}';dest.mkdir(parents=True)
            for name in ['global_DS1.keras','global_frozen.json','global_history.json','native_Keras_trainer_check.json','training_only_templates.npz','template_manifest.json']:
                shutil.copyfile(src/name,dest/name)
            write(dest/'global_reuse.json',{'source_path':str(src),'sha256':checksum,'byte_identical':True,'local_10min_weights_reused':False})
            plan['source_model_hashes'][option][str(seed)]=checksum
    write(OUT/'plan.json',plan)
    write(OUT/'superseded10min.json',{'directory':str(SWAP),'not_current_protocol':True,'ten_minute_local_results_not_used':True})
    print(json.dumps({'record124':next(x for x in manifests if x['record']==124),'ready':True}),flush=True)

def personal_fit(engine,base,base_hash,rec,seed,folder):
    target=folder/'patients'/f'record{rec}';target.mkdir(parents=True)
    inputs=OUT/'inputs/patients'/f'record{rec}';tr=load(inputs/'selection_train.npz');val=load(inputs/'selection_validation.npz')
    engine.reset(base,.0001);rng=np.random.default_rng(seed);history=[];best={};bestp=None
    for epoch in range(50):
        loss=engine.epoch(tr,rng);p=engine.predict(val);m=core.score(val['labels'],p,'binary');history.append({'epoch':epoch+1,'training_loss':loss,'validation':m})
        if not best or m['macro_f1_percent']>best['macro_f1_percent']:best={'epoch':epoch+1,'macro_f1_percent':m['macro_f1_percent'],'validation':m};bestp=p.copy()
    assert best['epoch']==int(np.argmax([x['validation']['macro_f1_percent'] for x in history]))+1
    write(target/'selection_history.json',history);np.savez_compressed(target/'selection_validation_predictions.npz',probabilities=bestp,labels=val['labels'],original_samples_360=val['original_samples_360'])
    engine.reset(base,.0001);rng=np.random.default_rng(seed);adapt=load(inputs/'adaptation.npz')
    for _ in range(best['epoch']):engine.epoch(adapt,rng)
    assert int(engine.optimizer.iterations.numpy())==best['epoch']*math.ceil(len(adapt['labels'])/64)
    core.save_model(engine.model,target/'personalized.keras');checksum=digest(target/'personalized.keras')
    write(target/'frozen_selection.json',{'record':rec,'seed':seed,'selected':best,'global_sha256':base_hash,'personalized_sha256':checksum,'adaptation_seconds':300,
      'optimizer_updates':int(engine.optimizer.iterations.numpy()),'test_used_for_selection':False,'plan_sha256':digest(OUT/'plan.json')})
    test=load(inputs/'test.npz');p=engine.predict(test);reloaded=engine.tf.keras.models.load_model(target/'personalized.keras',compile=False)
    q=reloaded({k:test[k][:64] for k in ['morphology','rr_features']},training=False).numpy();assert np.allclose(p[:64],q,atol=1e-7)
    engine.reset(base,.0001);before=engine.predict(test)
    np.savez_compressed(target/'test_predictions.npz',probabilities=p,global_probabilities=before,**{k:test[k] for k in ['labels','subtypes','record_ids','original_samples_360']})
    write(target/'results.json',{'record':rec,'selected_epochs':best['epoch'],'test':core.score(test['labels'],p,'binary'),'global_test':core.score(test['labels'],before,'binary'),
      'global_sha256':base_hash,'personalized_sha256':checksum,'reload_verified':True,'test_used_for_selection':False})
    return best['epoch']

def run(seed):
    import warnings
    warnings.filterwarnings('ignore',message='A single label was found')
    plan=read(OUT/'plan.json');tf=configure_tf(seed,2)
    for option in ['original','swapped']:
        folder=OUT/'options'/option/'runs'/f'seed{seed}'
        if (folder/'completed.json').exists():continue
        tf.keras.utils.set_random_seed(seed);model=tf.keras.models.load_model(folder/'global_DS1.keras',compile=False);assert model.count_params()==1223
        engine=core.Engine(tf,model);base=model.get_weights();checksum=digest(folder/'global_DS1.keras')
        assert checksum==plan['source_model_hashes'][option][str(seed)]
        sample=load(OUT/'inputs/patients'/f"record{plan['test_records'][option][0]}"/'selection_train.npz')
        got=engine.predict(sample);expected=model({k:sample[k] for k in ['morphology','rr_features']},training=False).numpy();assert np.allclose(got,expected,atol=1e-7)
        write(folder/'config.json',{'option':option,'seed':seed,'parameters':1223,'plan_sha256':digest(OUT/'plan.json'),'source_sha256':digest(Path(__file__)),'isolated':bool(sys.flags.isolated),'site_disabled':bool(sys.flags.no_site),'offline_audit':str(AUDIT)})
        for i,rec in enumerate(plan['test_records'][option]):
            target=folder/'patients'/f'record{rec}'
            if (target/'results.json').exists():continue
            if target.exists():
                import time
                preserved=folder/'interrupted'/(f'record{rec}_'+str(time.time_ns()))
                preserved.parent.mkdir(exist_ok=True)
                assert target.resolve().is_relative_to(ROOT.resolve()) and preserved.resolve().is_relative_to(ROOT.resolve())
                target.rename(preserved)
            epoch=personal_fit(engine,base,checksum,rec,seed,folder)
            write(folder/'progress.json',{'completed_records':i+1,'record':rec,'selected_epochs':epoch});print(option,seed,'patient',i+1,'/',len(plan['test_records'][option]),'record',rec,flush=True)
        assert digest(folder/'global_DS1.keras')==checksum
        write(folder/'completed.json',{'option':option,'seed':seed,'personal_models':len(plan['test_records'][option]),'global_sha256':checksum,'adaptation_seconds':300,'test_selection_used':False})
        print('Completed',option,seed,flush=True);tf.keras.backend.clear_session()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','run']);p.add_argument('--seed',type=int,choices=SEEDS,default=1070);a=p.parse_args()
    if a.stage=='prepare':prepare()
    else:run(a.seed)
