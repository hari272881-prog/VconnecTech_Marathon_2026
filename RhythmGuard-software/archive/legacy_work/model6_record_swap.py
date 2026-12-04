"""Exploratory record swap: train on 222/234; hold out 124 globally."""
from pathlib import Path
import sys,argparse,json,shutil,time
ROOT=Path(__file__).resolve().parents[1]
from model6_offline_guard import install
AUDIT=install(ROOT/'outputs/model6_record_swap/offline_audits')
import numpy as np
from collections import Counter
import model6_binary_global_sampling as core
from model6_five_minute_transfer import raw_binary,subset,combine
from model6_sampling_study import load,read,write,digest,configure_tf

OUT=ROOT/'outputs/model6_record_swap'
OLD=ROOT/'outputs/model6_binary_global_sampling'
OLD_INPUTS=ROOT/'outputs/model6_ten_minute_transfer/binary/inputs'
SEEDS=[1070,1071,1072]
PARTS=['selection_train','selection_validation','adaptation','test']

def describe(d):
    return {'examples':len(d['labels']),'class_counts':np.bincount(d['labels'],minlength=2).tolist(),'subtype_counts':dict(Counter(d['subtypes'].tolist()))}

def partition(d):
    t=d['original_samples_360']/360
    start=np.minimum((d['samples_128']-32)/128-.1,t-d['pre_post_seconds'][:,0])
    stop=np.maximum((d['samples_128']+32)/128+.1,t+d['pre_post_seconds'][:,1])
    masks={'selection_train':(start>=0)&(stop<480),'selection_validation':(start>=480)&(stop<600),
           'adaptation':(start>=0)&(stop<600),'test':start>=600}
    assert not (masks['adaptation']&masks['test']).any()
    assert not (masks['selection_train']&masks['selection_validation']).any()
    return {s:subset(d,m) for s,m in masks.items()}

def prepare():
    OUT.mkdir(exist_ok=True)
    assert not (OUT/'plan.json').exists(),'Existing experiment preserved.'
    splits=read(ROOT/'outputs/model6_steps1_3/paper_record_splits.json')
    train=sorted((set(splits['DS1'])-{124})|{222,234})
    test=sorted((set(splits['DS2'])-{222,234})|{124})
    common=sorted(set(test)&set(splits['DS2']))
    assert len(train)==23 and len(test)==21 and len(common)==20 and not set(train)&set(test)
    full=raw_binary(train)
    assert set(full['record_ids'])==set(train) and 124 not in full['record_ids']
    # Verify all shared original global examples and all newly moved records against existing inputs.
    old=load(ROOT/'outputs/model6_five_minute_transfer/binary/inputs/DS1_full.npz')
    for rec in set(train)&set(splits['DS1']):
        a=subset(full,full['record_ids']==rec);b=subset(old,old['record_ids']==rec)
        for k in a:assert np.array_equal(a[k],b[k]),(rec,k)
    (OUT/'inputs').mkdir(exist_ok=True)
    np.savez_compressed(OUT/'inputs/global_train.npz',**full)
    manifests=[]
    for rec in test:
        folder=OUT/'inputs/patients'/f'record{rec}';folder.mkdir(parents=True)
        parts=partition(raw_binary([rec]))
        for s,d in parts.items():
            if rec in common:
                before=load(OLD_INPUTS/f'record{rec}'/f'{s}.npz')
                for k in d:assert np.array_equal(d[k],before[k]),(rec,s,k)
            np.savez_compressed(folder/f'{s}.npz',**d)
        manifests.append({'record':rec,'partitions':{s:describe(d) for s,d in parts.items()}})
    baseline={}
    for seed in SEEDS:
        f=OLD/'runs'/f'full_N_seed{seed}'
        baseline[str(seed)]={'global':digest(f/'global_DS1.keras'),'patients':{str(rec):digest(f/'patients'/f'record{rec}'/'personalized.keras') for rec in splits['DS2']}}
    plan={'name':'exploratory_222_234_to_train_124_to_test','model':'original derivative+RR binary,1223params',
      'seeds':SEEDS,'global_train_records':train,'held_out_records':test,'common_test_records':common,
      'moved_into_global_training':[222,234],'moved_out_of_global_training':[124],
      'global_data':describe(full),'partitions':manifests,'global_training':'fresh initialization;1400fullbatch512 Adam0.001 updates; final fixed-budget checkpoint; no class weights/undersampling',
      'templates':'recompute11subtype templates from alternative global training only; no124template or gradient exposure',
      'adaptation':'first8min training,next2min validation;max50epochs macroF1 earliest tie; reload fresh global and refit all first10min,Adam0.0001,batch64',
      'test':'post10min targets with unchanged waveform/FIR/RR boundary guards',
      'comparison':'primary paired comparison on same20common held-out records; full-cohort metrics not directly comparable because test composition differs',
      'limitations':['chosen after seeing prior test results; exploratory,not untouched confirmation','not paper benchmark split','23global-training/21test records vs22/22; data size and composition both change','201/202same-subject exception remains; report excluding202','patient-specific testing includes supervised adaptation; not unseen-patient inference','J/jcounts in test change strongly; do not compare subtype scores as if same patients'],
      'baseline_hashes':baseline,'source_sha256':digest(Path(__file__))}
    write(OUT/'plan.json',plan)
    print(json.dumps({'train_records':train,'test_records':test,'global':describe(full),'local_pooled':{s:dict(Counter({})) for s in []}}),flush=True)

def run(seed):
    plan=read(OUT/'plan.json');core.OUT=OUT;core.PATIENTS=OUT/'inputs/patients'
    folder=OUT/'runs'/f'seed{seed}';folder.mkdir(parents=True,exist_ok=True)
    if (folder/'completed.json').exists():print('Preserved completed',seed);return
    if any(folder.iterdir()):raise ValueError('Preserve incomplete run before restart')
    tf=configure_tf(seed,2);tf.keras.utils.set_random_seed(seed)
    training=load(OUT/'inputs/global_train.npz')
    w=core.make_weights(training,seed,folder)
    manifest=read(folder/'template_manifest.json');manifest['scope']='alternative global training records only; exclude124'
    for row in manifest['templates']:row['method']=row['method'].replace('DS1','alternative global')
    write(folder/'template_manifest.json',manifest)
    model=core.model_from_weights(tf,w,seed);engine=core.Engine(tf,model)
    core.trainer_check(tf,engine,w,seed,training,folder)
    write(folder/'config.json',{'seed':seed,'plan_sha256':digest(OUT/'plan.json'),'parameters':model.count_params(),'offline_audit':str(AUDIT)})
    base,checksum=core.global_fit(engine,training,seed,folder)
    metadata=read(folder/'global_frozen.json');metadata.update(selected_used_DS2=True,used_original_DS2_records=[222,234],used_alternative_test_records=False,global_training_records=plan['global_train_records'])
    write(folder/'global_frozen.json',metadata)
    for i,rec in enumerate(plan['held_out_records']):
        epoch=core.personal_fit(engine,base,checksum,rec,seed,folder)
        write(folder/'progress.json',{'completed_records':i+1,'record':rec,'selected_epochs':epoch})
        print(seed,'patient',i+1,'/21 record',rec,flush=True)
    assert digest(folder/'global_DS1.keras')==checksum
    write(folder/'completed.json',{'seed':seed,'global_updates':1400,'personal_models':21,'global_sha256':checksum,'test_selection_used':False})
    print('Completed alternative split',seed,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','run']);p.add_argument('--seed',type=int,choices=SEEDS,default=1070);a=p.parse_args()
    if a.stage=='prepare':prepare()
    else:run(a.seed)
