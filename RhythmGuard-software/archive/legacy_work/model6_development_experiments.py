"""Prepare and run declared development diagnostics. Never opens DS2 inputs."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import subprocess
import sys
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/model6_development_diagnostics'
BASE=ROOT/'outputs/model6_steps6_7/model_inputs'
PRIOR=ROOT/'outputs/model6_steps4_5'
SOURCE=Path(r'C:\Users\hari2\OneDrive\Documents\Final_year_project_B.Tech\Dataset\New_MIT_BIH_dataset')
ORDER=list('NLRejASJaEV')
CLASS={**dict.fromkeys('NLRej',0),**dict.fromkeys('ASJa',1),**dict.fromkeys('EV',2)}
BEATS=set('NLRejASJaEVFQ/f')
KEEP=['morphology','rr_features','labels','record_ids','original_samples_360','source_step5_rows','subtypes']

def write(path,obj):path.write_text(json.dumps(obj,indent=2)+'\n',encoding='utf-8')
def load(path):
    with np.load(path,allow_pickle=False) as z:return {k:z[k] for k in z.files}

def templates(data,path,training_only=False):
    x=np.concatenate([d['morphology'][:,:,0] for d in data.values()]).astype(np.float64)
    symbols=np.concatenate([d['subtypes'] for d in data.values()])
    labels=np.concatenate([d['labels'] for d in data.values()])
    kernels=[];fallback=[]
    for symbol in ORDER:
        mask=symbols==symbol
        if not mask.any():
            assert training_only
            mask=labels==CLASS[symbol];fallback.append(symbol)
        kernels.append(x[mask].mean(axis=0)[16:48])
    np.savez_compressed(path,conv1d_kernel=np.asarray(kernels,dtype=np.float32).T[:,None,:],conv1d_bias=np.zeros(11,dtype=np.float32))
    return {'fallback_subtypes':fallback,'examples':len(x),'scope':'selected training-only sanity subset' if training_only else 'DS1 training and validation morphology'}

def prepare():
    OUT.mkdir(exist_ok=True)
    plan={
      'purpose':'Development diagnostics; not a DS2 result or final paper reproduction',
      'DS2_access':False,'architecture':'unchanged Model 6; 1267 parameters; no class weights',
      'sanity':{'unique_training_examples_per_class':32,'seed':1070,'max_epochs':1000,
                'initialization':'training-only subtype means; missing subtypes use their selected training super-class mean',
                'selection':'last epoch; stop after epoch >=100 if training balanced accuracy and SVEB recall >=99%; no validation'},
      'controlled_runs':[
        {'name':'baseline','change':'none; fresh seed-1070 initialization must equal original weights'},
        {'name':'rr_episode_reset','change':'avoid RR intervals crossing ! [ ] annotations; omit targets touching invalid intervals; reset mean history after every invalid interval; keep morphology/templates fixed'},
        {'name':'zscore','change':'per-beat z-score instead of min-max; matched template convention changes with input'},
        {'name':'fixed_window','change':'full centered 64-sample window, with edge padding only at recording boundaries; matched template convention changes with input'},
        {'name':'no_amplitude_normalization','change':'differentiate raw segments, without per-beat amplitude normalization; matched templates follow inputs'}],
      'controlled_seed':1070,'max_epochs':500,'checkpoint_monitor':'val_loss minimum',
      'callback_settings':'same as original baseline; per-epoch inference class metrics added',
      'comparison':'same initialization/shuffle seed, architecture, optimizer, class weights and callbacks; one preprocessing factor at a time',
      'RR_comparison':'report retained validation subset and matched-subset baseline; changed support is not a direct same-example comparison',
      'followup':'If a changed variant improves validation balanced accuracy by >=5 percentage points at its predefined checkpoint, repeat it and baseline with seeds 1071/1072. Otherwise repeat baseline only to assess seed sensitivity. Exploratory; not ten-run confirmation.',
      'selection_limits':'No test-guided tuning; no automatic adoption of the numerically best variant as author-equivalent.'}
    write(OUT/'experiment_plan.json',plan)
    base={s:load(BASE/f'{s}.npz') for s in ['train','validation']}
    rng=np.random.default_rng(1070)
    chosen=np.sort(np.concatenate([rng.choice(np.flatnonzero(base['train']['labels']==i),32,replace=False) for i in range(3)]))
    sanity={k:v[chosen] for k,v in base['train'].items() if isinstance(v,np.ndarray) and len(v)==len(base['train']['labels'])}
    write(OUT/'sanity_template_manifest.json',templates({'train':sanity},OUT/'sanity_templates.npz',True))
    summary={}
    for variant in ['rr_episode_reset','zscore','fixed_window','no_amplitude_normalization']:
        folder=OUT/'inputs'/variant;folder.mkdir(parents=True,exist_ok=True)
        modified={};notes=[]
        for subset,b in base.items():
            d={k:b[k].copy() for k in KEEP};raw=load(PRIOR/'heartbeat_segments'/f'{subset}.npz')
            x=raw['segments_raw'][b['source_step5_rows']].astype(np.float64)
            if variant=='rr_episode_reset':
                eligible=np.ones(len(d['labels']),bool)
                for rec in np.unique(d['record_ids']):
                    ann=pd.read_csv(SOURCE/f'{rec}_annotations_1.csv',keep_default_na=False)
                    ann_symbols=ann['annotation_symbol'].to_numpy();rows=np.flatnonzero(np.isin(ann_symbols,list(BEATS)))
                    time=ann['index'].to_numpy()[rows]
                    invalid_prefix=np.r_[0,np.cumsum(np.isin(ann_symbols,['!','[',']']))]
                    invalid=(invalid_prefix[rows[1:]]-invalid_prefix[rows[:-1]+1])>0
                    if not invalid.any():
                        notes.append({'subset':subset,'record':int(rec),'invalid_intervals':0,'dropped_target_samples':[]})
                        continue
                    intervals=np.diff(time).astype(np.float64)/360
                    positions=np.flatnonzero(d['record_ids']==rec)
                    beat_idx=np.searchsorted(time,d['original_samples_360'][positions])
                    last_reset=np.zeros(len(time),dtype=int);start=0
                    for i in range(1,len(time)):
                        if invalid[i-1]:start=i
                        last_reset[i]=start
                    dropped=[]
                    for pos,i in zip(positions,beat_idx):
                        if invalid[i-1] or invalid[i]:
                            eligible[pos]=False;dropped.append(int(d['original_samples_360'][pos]));continue
                        start=last_reset[i]
                        local=intervals[max(start,i-80):i].mean();glob=intervals[max(start,i-400):i].mean()
                        assert np.isfinite(local) and local>0
                        pre,post=intervals[i-1:i+1]
                        d['rr_features'][pos,:,0]=[pre/local,post/local,pre/glob,post/glob]
                    notes.append({'subset':subset,'record':int(rec),'invalid_intervals':int(invalid.sum()),'dropped_target_samples':dropped})
                d={k:v[eligible] for k,v in d.items()}
            else:
                if variant=='fixed_window':
                    for rec in np.unique(d['record_ids']):
                        signal=load(PRIOR/'resampled_records'/f'{rec}.npz')['signal']
                        m=d['record_ids']==rec;c=b['samples_128'][m]
                        indices=np.clip(c[:,None]+np.arange(-32,32)[None,:],0,len(signal)-1)
                        x[m]=signal[indices]
                if variant=='zscore':
                    scale=x.std(axis=1,keepdims=True);normalized=(x-x.mean(axis=1,keepdims=True))/np.where(scale>1e-12,scale,1)
                    normalized[scale[:,0]<=1e-12]=0
                elif variant=='no_amplitude_normalization':normalized=x
                else:
                    scale=np.ptp(x,axis=1,keepdims=True);normalized=2*(x-x.min(axis=1,keepdims=True))/np.where(scale>1e-12,scale,1)-1
                    normalized[scale[:,0]<=1e-12]=0
                difference=np.zeros_like(normalized);difference[:,1:]=np.diff(normalized,axis=1)
                d['morphology']=difference.astype(np.float32)[...,None]
            assert np.isfinite(d['morphology']).all() and np.isfinite(d['rr_features']).all()
            np.savez_compressed(folder/f'{subset}.npz',**d);modified[subset]=d
        if variant=='rr_episode_reset':
            # Isolate RR change: fixed original template population and morphology.
            original=load(ROOT/'outputs/model6_steps6_7/matched_filter_templates.npz')
            np.savez_compressed(folder/'templates.npz',conv1d_kernel=original['conv1d_kernel'],conv1d_bias=original['conv1d_bias'])
            template_meta={'scope':'unchanged original DS1 template population'}
        else:template_meta=templates(modified,folder/'templates.npz')
        summary[variant]={'subsets':{s:{'examples':len(d['labels']),'classes':np.bincount(d['labels'],minlength=3).tolist(),
                          'max_rr':float(d['rr_features'].max())} for s,d in modified.items()},'template':template_meta,'RR_details':notes}
    write(OUT/'prepared_variants.json',summary)
    print('Prepared declared diagnostics and four single-factor variants; DS2 untouched.',flush=True)

def run(name,seed=1070):
    folder=OUT/'runs'/f'{name}_seed{seed}'
    summary=folder/'training_summary.json'
    if summary.exists():
        print('Already completed:',name,seed,flush=True);return json.loads(summary.read_text())
    args=[sys.executable,str(ROOT/'work/train_model6_step9.py'),'--output',str(folder),'--seed',str(seed),
          '--experiment-label',name,'--max-epochs','1000' if name=='sanity' else '500']
    if name=='sanity':args+=['--sanity-balanced','--templates',str(OUT/'sanity_templates.npz')]
    elif name!='baseline':args+=['--inputs',str(OUT/'inputs'/name),'--templates',str(OUT/'inputs'/name/'templates.npz')]
    folder.parent.mkdir(parents=True,exist_ok=True)
    log=OUT/f'{name}_seed{seed}.log'
    print('Running:',name,seed,flush=True)
    with log.open('w',encoding='utf-8') as stream:
        subprocess.run(args,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,check=True)
    result=json.loads(summary.read_text())
    write(OUT/'last_completed.json',{'name':name,'seed':seed,'epochs':result['epochs_run'],'best_epoch':result['best_epoch'],
                                    'metrics':result.get('validation',result.get('train'))})
    print(name,seed,'epochs',result['epochs_run'],'selected',result['best_epoch'],
          'BA',result.get('validation',result['train'])['balanced_accuracy_percent'],flush=True)
    return result

def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','sanity','controlled','followup']);a=p.parse_args()
    if a.stage=='prepare':prepare()
    elif a.stage=='sanity':run('sanity')
    elif a.stage=='controlled':
        for name in ['baseline','rr_episode_reset','zscore','fixed_window','no_amplitude_normalization']:run(name)
    else:
        results={name:json.loads((OUT/'runs'/f'{name}_seed1070'/'training_summary.json').read_text()) for name in ['baseline','rr_episode_reset','zscore','fixed_window','no_amplitude_normalization']}
        best=max(results,key=lambda name:results[name]['validation']['balanced_accuracy_percent'])
        gain=results[best]['validation']['balanced_accuracy_percent']-results['baseline']['validation']['balanced_accuracy_percent']
        chosen=['baseline',best] if best!='baseline' and gain>=5 else ['baseline']
        write(OUT/'followup_selection.json',{'variants':chosen,'single_run_gain_percentage_points':gain,'reason':'predeclared development-only rule; not author equivalence'})
        for seed in [1071,1072]:
            for name in chosen:run(name,seed)

if __name__=='__main__':main()
