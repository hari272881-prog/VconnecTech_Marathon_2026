"""Build derivative/RR inputs and MF initialization; does not build or train a model."""
from pathlib import Path
from collections import Counter
import argparse
import hashlib
import json
import sys
import numpy as np
import pandas as pd

ORDER=['N','L','R','e','j','A','S','J','a','E','V']
CLASS={'N':0,'L':0,'R':0,'e':0,'j':0,'A':1,'S':1,'J':1,'a':1,'E':2,'V':2}
NAMES=['N','SVEB','VEB']
RR_NAMES=['pre/local','post/local','pre/global','post/global']

def write_json(path,obj):path.write_text(json.dumps(obj,indent=2)+'\n',encoding='utf-8')

def normalize_segments(x,mode='minmax'):
    x=np.asarray(x,dtype=np.float64)
    if mode=='none':return x,np.zeros(len(x),dtype=bool)
    if mode=='minmax':
        lo=x.min(axis=1,keepdims=True);span=x.max(axis=1,keepdims=True)-lo
        flat=span[:,0]<=1e-12
        y=2*(x-lo)/np.where(span>1e-12,span,1)-1
        y[flat]=0
        return y,flat
    if mode=='zscore':
        mean=x.mean(axis=1,keepdims=True);std=x.std(axis=1,keepdims=True)
        flat=std[:,0]<=1e-12
        y=(x-mean)/np.where(std>1e-12,std,1);y[flat]=0
        return y,flat
    raise ValueError(mode)

def backward_difference(x):
    x=np.asarray(x,dtype=np.float64)
    return np.diff(x,axis=1,prepend=x[:,:1])

def rr_features(original_samples,fs=360):
    """At beat i, means include pre_i, never post_i. End beats stay invalid."""
    t=np.asarray(original_samples,dtype=np.float64)/fs
    intervals=np.diff(t)
    if not np.all(intervals>0):raise ValueError('Beat timestamps must strictly increase')
    n=len(t);features=np.full((n,4),np.nan);valid=np.zeros(n,dtype=bool)
    means=np.full((n,2),np.nan);pre_post=np.full((n,2),np.nan)
    prefix=np.r_[0.0,np.cumsum(intervals)]
    for i in range(1,n-1):
        pre=intervals[i-1];post=intervals[i]
        # intervals[0:i] are exactly the intervals known through current beat i.
        local=(prefix[i]-prefix[max(0,i-80)])/min(i,80)
        global_mean=(prefix[i]-prefix[max(0,i-400)])/min(i,400)
        features[i]=[pre/local,post/local,pre/global_mean,post/global_mean]
        means[i]=[local,global_mean];pre_post[i]=[pre,post];valid[i]=True
    return features,valid,means,pre_post

def selftest(out):
    # Unequal intervals expose off-by-one and future-information errors.
    times=np.array([0,360,1080,1440,2880])
    rr,valid,means,pair=rr_features(times)
    assert np.array_equal(valid,[False,True,True,True,False])
    assert np.allclose(rr[1],[1,2,1,2])
    assert np.allclose(rr[2],[2/1.5,1/1.5,2/1.5,1/1.5])
    altered=times.copy();altered[4]=36000
    _,_,means2,_=rr_features(altered)
    assert np.array_equal(means[:4],means2[:4],equal_nan=True)
    long=np.r_[0,np.cumsum(np.arange(1,503))]*360
    _,_,m,_=rr_features(long)
    assert np.allclose(m[450],[np.mean(np.arange(371,451)),np.mean(np.arange(51,451))])
    normalized,flat=normalize_segments([[2,3,4],[7,7,7]])
    assert np.array_equal(normalized,[[-1,0,1],[0,0,0]]) and flat.tolist()==[False,True]
    assert np.array_equal(backward_difference([[1,3,2,2]]),[[0,2,-1,0]])
    x=np.arange(3*64).reshape(3,64)**2
    assert np.allclose(backward_difference(x).mean(axis=0),backward_difference(x.mean(axis=0,keepdims=True))[0])
    result={'minmax_flat_segment_policy':'passed','derivative_shape_and_zero_first_value':'passed',
            'rr_worked_example':'passed','rr_80_400_window_indexing':'passed','means_exclude_future_intervals':'passed',
            'derivative_mean_linearity':'passed'}
    write_json(out/'algorithm_checks.json',result);print(json.dumps(result,indent=2))

def step6(prior,out,mode):
    dest=out/'model_inputs';dest.mkdir(parents=True,exist_ok=True)
    summary={};drops=[];manifest=[]
    for subset in ['train','validation','test']:
        with np.load(prior/'heartbeat_segments'/f'{subset}.npz',allow_pickle=False) as saved:
            d={k:saved[k] for k in saved.files}
        n=len(d['labels']);r=np.full((n,4),np.nan);mu=np.full((n,2),np.nan);pp=np.full((n,2),np.nan)
        valid=np.zeros(n,dtype=bool)
        for rec in np.unique(d['record_ids']):
            mask=d['record_ids']==rec;idx=np.flatnonzero(mask)
            with np.load(prior/'resampled_records'/f'{rec}.npz',allow_pickle=False) as z:
                rows=np.flatnonzero(z['is_beat']);positions=z['original_annotation_samples'][rows]
                assert np.array_equal(d['original_samples_360'][mask],positions[d['beat_timeline_indices'][mask]])
            features,ok,means,pair=rr_features(positions)
            bi=d['beat_timeline_indices'][mask]
            r[idx]=features[bi];mu[idx]=means[bi];pp[idx]=pair[bi];valid[idx]=ok[bi]
            for j in idx[~ok[bi]]:
                reason='missing_pre_RR' if d['beat_timeline_indices'][j]==0 else 'missing_post_RR'
                drops.append({'subset':subset,'source_step5_row':int(j),'record':int(rec),'subtype':str(d['subtypes'][j]),
                              'class_name':NAMES[int(d['labels'][j])],'original_sample':int(d['original_samples_360'][j]),'reason':reason})
        valid &= np.isfinite(r).all(axis=1)&(r>0).all(axis=1)
        source_rows=np.flatnonzero(valid)
        normalized,flat=normalize_segments(d['segments_raw'][valid],mode)
        derivative=backward_difference(normalized)
        waveform=derivative.astype(np.float32)[...,None]
        rr=r[valid].astype(np.float32)[...,None]
        assert waveform.shape==(len(source_rows),64,1) and rr.shape==(len(source_rows),4,1)
        assert np.isfinite(waveform).all() and np.isfinite(rr).all() and np.all(waveform[:,0,0]==0)
        copied={k:v[valid] for k,v in d.items() if k!='segments_raw'}
        np.savez_compressed(dest/f'{subset}.npz',morphology=waveform,rr_features=rr,
                            segments_normalized=normalized.astype(np.float32),
                            local_global_means_seconds=mu[valid],pre_post_seconds=pp[valid],
                            source_step5_rows=source_rows.astype(np.int32),flat_segments=flat,**copied)
        counts={name:int(np.sum(copied['labels']==i)) for i,name in enumerate(NAMES)}
        removed=Counter(NAMES[int(v)] for v in d['labels'][~valid])
        summary[subset]={'before':n,'after':len(source_rows),'dropped':int((~valid).sum()),'dropped_by_class':dict(removed),
                         'class_counts':counts,'morphology_shape':list(waveform.shape),'rr_shape':list(rr.shape),
                         'flat_segments':int(flat.sum()),'rr_feature_ranges':[[float(x.min()),float(x.max())] for x in rr[:,:,0].T]}
        for new,j in enumerate(source_rows):
            manifest.append({'subset':subset,'row':new,'source_step5_row':int(j),'record':int(d['record_ids'][j]),
                             'subtype':str(d['subtypes'][j]),'class_name':NAMES[int(d['labels'][j])],
                             'sample_360':int(d['original_samples_360'][j]),
                             **{name:float(val) for name,val in zip(RR_NAMES,r[j])}})
        print(f'Step 6 {subset}: {n} -> {len(source_rows)} examples; dropped {(~valid).sum()}',flush=True)
    pd.DataFrame(drops).to_csv(out/'dropped_examples.csv',index=False)
    pd.DataFrame(manifest).to_csv(out/'input_manifest.csv',index=False)
    config={'normalization':mode,'normalization_formula':'2*(x-min(x))/(max(x)-min(x))-1, per padded 64-sample beat' if mode=='minmax' else mode,
            'normalization_status':'explicit assumption: paper formula unspecified','flat_policy':'range <= 1e-12 -> all zeros',
            'derivative':'d[0]=0; d[k]=z[k]-z[k-1] for k=1..63; no multiplication by sampling rate',
            'pipeline_order':['resample','segment and edge-pad','per-beat normalize','backward difference'],
            'rr_features':RR_NAMES,'rr_means':'At beat i, average last min(i,80)/min(i,400) completed intervals through pre_i; exclude post_i.',
            'rr_timestamp_source':'original sample index / 360','rr_startup':'available past history; no zero padding or future filling',
            'rr_endpoints':'drop targets without either pre or post RR; do not cross record boundaries',
            'rr_clipping':False,'rr_record_history':'all AAMI beat types before target filtering',
            'amplitude_statistics_fit_on_other_records':False,'subsets':summary,'stage':6,'training_performed':False}
    write_json(out/'step6_summary.json',config)

def step7(out):
    signals=[];derivatives=[];symbols=[];source_split=[];records=[];source_rows=[]
    # Deliberately never open model_inputs/test.npz in this function.
    for subset in ['train','validation']:
        with np.load(out/'model_inputs'/f'{subset}.npz',allow_pickle=False) as z:
            signals.append(z['segments_normalized'].astype(np.float64));derivatives.append(z['morphology'][:,:,0].astype(np.float64))
            symbols.append(z['subtypes']);records.append(z['record_ids']);source_rows.append(z['source_step5_rows'])
            source_split.extend([subset]*len(z['labels']))
    signal=np.concatenate(signals);derivative=np.concatenate(derivatives);syms=np.concatenate(symbols)
    rec=np.concatenate(records);row=np.concatenate(source_rows);origin=np.asarray(source_split)
    mean_signal=[];mean_derivative=[];counts=[];metadata=[]
    for sym in ORDER:
        mask=syms==sym;count=int(mask.sum());assert count>0,f'Missing template subtype {sym}'
        a=signal[mask].mean(axis=0);b=derivative[mask].mean(axis=0)
        # Float32 storage of individual derivatives allows a small rounding residual.
        assert np.allclose(backward_difference(a[None,:])[0],b,rtol=1e-5,atol=2e-7)
        mean_signal.append(a);mean_derivative.append(b);counts.append(count)
        metadata.append({'filter_index':len(counts)-1,'subtype':sym,'class':NAMES[CLASS[sym]],'count':count,
                         'train_examples':int(np.sum(mask&(origin=='train'))),
                         'validation_examples':int(np.sum(mask&(origin=='validation'))),
                         'records':sorted(int(x) for x in np.unique(rec[mask]))})
    mean_signal=np.asarray(mean_signal,dtype=np.float32)
    mean_derivative=np.asarray(mean_derivative,dtype=np.float32)
    cropped=mean_derivative[:,16:48]
    kernel=cropped.T[:,None,:].copy();bias=np.zeros(11,dtype=np.float32)
    assert kernel.shape==(32,1,11) and np.isfinite(kernel).all()
    assert np.array_equal(kernel[:,0,:].T,cropped)
    np.savez_compressed(out/'matched_filter_templates.npz',subtypes=np.asarray(ORDER,dtype='U1'),
                        class_ids=np.asarray([CLASS[s] for s in ORDER],dtype=np.int8),
                        counts=np.asarray(counts,dtype=np.int32),mean_signal_64=mean_signal,
                        mean_derivative_64=mean_derivative,mean_derivative_32=cropped,
                        conv1d_kernel=kernel,conv1d_bias=bias)
    pd.DataFrame(metadata).to_csv(out/'template_manifest.csv',index=False)
    pd.DataFrame({'DS1_subset':origin,'record':rec,'source_step5_row':row,'subtype':syms}).to_csv(out/'template_source_examples.csv',index=False)
    write_json(out/'step7_summary.json',{'stage':7,'completed':True,'scope':'all DS1 after Step 6 RR eligibility exclusions: train + validation; no DS2',
               'template_examples':int(sum(counts)),'filter_order':ORDER,'filter_count':11,'full_template_shape':[11,64],
               'crop':'[16:48] along sample axis','kernel_shape':list(kernel.shape),'bias_shape':list(bias.shape),
               'kernel_orientation':'Use templates directly as cross-correlation kernels; no time reversal.',
               'bias_initialization':'zeros; explicit assumption','averaging_dtype':'float64, stored float32',
               'validation_participates_in_initialization':True,'test_participates_in_initialization':False,
               'template_training_in_model6':'These are initial weights; Conv1D remains trainable in later Step 8/9.',
               'templates':metadata,'model_built':False,'training_performed':False})
    print(json.dumps({'kernel_shape':list(kernel.shape),'template_counts':dict(zip(ORDER,counts)),'source_examples':sum(counts)},indent=2))

def plots(out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    with np.load(out/'matched_filter_templates.npz',allow_pickle=False) as z:
        means=z['mean_signal_64'];d=z['mean_derivative_64'];counts=z['counts']
    x=(np.arange(64)-32)/128*1000
    fig,axes=plt.subplots(3,4,figsize=(15,9),layout='constrained',sharex=True)
    for i,sym in enumerate(ORDER):
        ax=axes.flat[i];ax.plot(x,d[i],color=['#007f86','#d97706','#9f1239'][CLASS[sym]],lw=1.5)
        ax.axvspan(-125,117.1875,color='#64748b',alpha=.12)
        ax.axvline(0,color='#64748b',lw=.7,ls='--');ax.grid(alpha=.15)
        ax.set_title(f'{sym} ({NAMES[CLASS[sym]]}), n={counts[i]}',fontsize=11)
        if i>=8:ax.set_xlabel('Time relative to annotation (ms)')
        if i%4==0:ax.set_ylabel('Mean normalized difference')
    axes.flat[-1].axis('off')
    fig.suptitle('Step 7: 11 DS1 derivative templates; shaded region becomes the 32-sample kernel',fontsize=15)
    fig.savefig(out/'matched_filter_templates.png',dpi=140);plt.close(fig)
    with np.load(out/'model_inputs'/'train.npz',allow_pickle=False) as z:
        idx=int(np.flatnonzero(z['labels']==1)[0]);sig=z['segments_normalized'][idx];der=z['morphology'][idx,:,0];rr=z['rr_features'][idx,:,0]
        rec=int(z['record_ids'][idx]);pp=z['pre_post_seconds'][idx];mu=z['local_global_means_seconds'][idx]
    fig,axes=plt.subplots(1,3,figsize=(15,4.2),layout='constrained')
    axes[0].plot(x,sig,color='#007f86');axes[0].set(title=f'Normalized heartbeat: record {rec}',xlabel='Time (ms)',ylabel='Per-beat min-max amplitude')
    axes[1].plot(x,der,color='#9f1239');axes[1].set(title='Same-length backward difference',xlabel='Time (ms)',ylabel='Unscaled sample difference')
    axes[2].bar(['Pre/local','Post/local','Pre/global','Post/global'],rr,color='#d97706')
    axes[2].set(title='Four normalized RR features',ylabel='Ratio');axes[2].tick_params(axis='x',labelrotation=20)
    for ax in axes:ax.grid(alpha=.15)
    fig.savefig(out/'step6_example.png',dpi=140);plt.close(fig)
    write_json(out/'rr_worked_example.json',{'record':rec,'train_input_row':idx,'pre_seconds':float(pp[0]),'post_seconds':float(pp[1]),
              'local_mean_seconds':float(mu[0]),'global_mean_seconds':float(mu[1]),'feature_order':RR_NAMES,'features':rr.tolist()})

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--stage',required=True,choices=['selftest','6','7','plots'])
    p.add_argument('--prior',type=Path,default=Path('outputs/model6_steps4_5'))
    p.add_argument('--output',type=Path,default=Path('outputs/model6_steps6_7'))
    p.add_argument('--normalization',choices=['minmax','none','zscore'],default='minmax')
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    if a.stage=='selftest':selftest(a.output)
    elif a.stage=='6':step6(a.prior,a.output,a.normalization)
    elif a.stage=='7':step7(a.output)
    elif a.stage=='plots':plots(a.output)

if __name__=='__main__':main()
