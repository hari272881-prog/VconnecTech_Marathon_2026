"""Prepare Model 6 ECG signals and labelled segments; stop before derivatives/RR features."""
from pathlib import Path
from collections import Counter
import argparse
import csv
import hashlib
import json
import math
import platform
import shutil
import sys
import zipfile
import numpy as np
import pandas as pd
import scipy
from scipy.signal import resample_poly

TARGET_FS=128
UP=16
DOWN=45
WIDTH=64
CENTER=32
GROUPS={'N':list('NLRej'),'SVEB':list('ASJa'),'VEB':list('EV'),'F':['F'],'Q':['Q','/','f']}
SYMBOL_CLASS={s:g for g,ss in GROUPS.items() for s in ss}
CLASS_ID={'N':0,'SVEB':1,'VEB':2}
BEAT_SYMBOLS=set(SYMBOL_CLASS)
SOURCE=Path(r'C:\Users\hari2\OneDrive\Documents\Final_year_project_B.Tech\Dataset\New_MIT_BIH_dataset')

def save_json(path,obj):
    path.write_text(json.dumps(obj,indent=2,ensure_ascii=True)+'\n',encoding='utf-8')

def sha256(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def mapped_samples(original):
    # Exact nearest-integer mapping, avoiding floating-point rounding ambiguity.
    return (np.asarray(original,dtype=np.int64)*UP+DOWN//2)//DOWN

def resample_signal(x):
    # Line extension avoids an artificial jump to zero at record boundaries.
    return resample_poly(np.asarray(x,dtype=np.float64),UP,DOWN,
                         window=('kaiser',5.0),padtype='line')

def segment(signal,center,previous=None,following=None,midpoint_clip=True):
    desired_start=center-CENTER;desired_stop=center+(WIDTH-CENTER)
    start=max(0,desired_start);stop=min(len(signal),desired_stop)
    if midpoint_clip:
        if previous is not None:start=max(start,(previous+center+1)//2)
        if following is not None:stop=min(stop,(center+following+1)//2)
    if not 0<=start<=center<stop<=len(signal):
        raise ValueError(f'Invalid beat window: {previous}, {center}, {following}')
    left=start-desired_start;right=desired_stop-stop
    values=np.pad(signal[start:stop],(left,right),mode='edge')
    assert values.shape==(WIDTH,) and values[CENTER]==signal[center]
    return values.astype(np.float32),left,right,start,stop

def environment():
    return {'python':sys.version,'python_executable':sys.executable,'numpy':np.__version__,
            'pandas':pd.__version__,'scipy':scipy.__version__,'platform':platform.platform()}

def selftest(out):
    results={}
    indices=np.arange(650000,dtype=np.int64)
    mapped=mapped_samples(indices)
    error=np.abs(mapped/TARGET_FS-indices/360)
    assert float(error.max())<=0.5/TARGET_FS+1e-10
    results['annotation_mapping_max_error_ms']=float(error.max()*1000)
    x=np.arange(100,dtype=np.float32)
    normal,*_=segment(x,50,0,99,midpoint_clip=False)
    assert np.array_equal(normal,x[18:82])
    short,left,right,start,stop=segment(x,50,30,70)
    assert (start,stop,left,right)==(40,60,22,22)
    assert np.all(short[:22]==40) and short[32]==50 and np.all(short[-22:]==59)
    first,lp,_,_,_=segment(x,1,None,99)
    last,_,rp,_,_=segment(x,98,0,None)
    assert lp==31 and first[32]==1 and rp==30 and last[32]==98
    results['segment_boundaries_and_center']='passed: fixed, midpoint-clipped, record start/end'
    t=np.arange(360*20)/360
    tt=np.arange(math.ceil(len(t)*UP/DOWN))/128
    y=resample_signal(np.sin(2*np.pi*10*t))
    interior=(tt>2)&(tt<18)
    signal_rms=np.sqrt(np.mean(np.sin(2*np.pi*10*tt[interior])**2))
    passed_rms=np.sqrt(np.mean(y[interior]**2))
    assert abs(passed_rms/signal_rms-1)<0.01
    high=resample_signal(np.sin(2*np.pi*100*t))
    attenuation=20*np.log10(np.sqrt(np.mean(high[interior]**2))/np.sqrt(0.5))
    assert attenuation < -40
    impulse=np.zeros(360*20);impulse[3240]=1
    impulse_out=resample_signal(impulse)
    assert int(np.argmax(impulse_out))==1152
    results.update(low_frequency_gain=float(passed_rms/signal_rms),
                   high_frequency_100hz_attenuation_db=float(attenuation),
                   impulse_alignment='passed: 9 seconds remains sample 1152 at 128 Hz')
    save_json(out/'algorithm_checks.json',results)
    print(json.dumps(results,indent=2),flush=True)

def step4(source,prior,out):
    splits=json.loads((prior/'paper_record_splits.json').read_text())
    expected={x['file']:x for x in json.loads((prior/'source_file_sha256.json').read_text())}
    records=sorted(splits['DS1']+splits['DS2'])
    destination=out/'resampled_records';destination.mkdir(parents=True,exist_ok=True)
    manifest=[];hashes=[]
    for r in records:
        assignment=next(k for k in ['train','validation','test'] if r in splits[k])
        for name in [f'{r}_ekg.csv',f'{r}_ekg.json',f'{r}_annotations_1.csv']:
            digest=sha256(source/name)
            if digest!=expected[name]['sha256']:raise ValueError(f'Source changed since audit: {name}')
            hashes.append({'file':name,'sha256':digest})
        meta=json.loads((source/f'{r}_ekg.json').read_text(encoding='utf-8-sig'))
        assert meta['fs']==360 and 'MLII' in meta['sig_name']
        signal=pd.read_csv(source/f'{r}_ekg.csv',usecols=['MLII'])['MLII'].to_numpy(dtype=np.float64)
        assert len(signal)==meta['sig_len'] and np.isfinite(signal).all()
        sampled=resample_signal(signal)
        expected_length=(len(signal)*UP+DOWN-1)//DOWN
        assert len(sampled)==expected_length and np.isfinite(sampled).all()
        ann=pd.read_csv(source/f'{r}_annotations_1.csv',keep_default_na=False)
        positions=ann['index'].to_numpy(dtype=np.int64)
        symbols=ann['annotation_symbol'].to_numpy(dtype='U1')
        mapped=mapped_samples(positions)
        assert np.all((mapped>=0)&(mapped<len(sampled)))
        is_beat=np.isin(symbols,list(BEAT_SYMBOLS))
        assert np.all(np.diff(mapped[is_beat])>0),'Two beat annotations map to the same target sample'
        timing_error=mapped/128-positions/360
        assert np.max(np.abs(timing_error))<=0.5/128+1e-10
        np.savez_compressed(destination/f'{r}.npz',signal=sampled.astype(np.float32),
                            original_annotation_samples=positions.astype(np.int32),annotation_samples_128=mapped.astype(np.int32),
                            annotation_symbols=symbols,is_beat=is_beat,
                            original_fs=np.int16(360),target_fs=np.int16(128),record_id=np.int16(r))
        aligned=pd.DataFrame({'annotation_row':np.arange(len(ann)),'original_sample_360':positions,
                              'time_seconds_original':positions/360,'sample_128':mapped,
                              'rounding_error_ms':timing_error*1000,'symbol':symbols,'is_beat':is_beat})
        aligned.to_csv(destination/f'{r}_annotation_alignment.csv',index=False)
        row={'record':r,'split':assignment,'source_fs':360,'target_fs':128,'original_samples':len(signal),
             'resampled_samples':len(sampled),'annotation_count':len(ann),'beat_annotations':int(is_beat.sum()),
             'max_annotation_rounding_error_ms':float(np.max(np.abs(timing_error))*1000),
             'mlii_channel_zero_based':meta['sig_name'].index('MLII'),
             'signal_range_float32':[float(sampled.min()),float(sampled.max())],
             'max_float32_storage_error':float(np.max(np.abs(sampled-sampled.astype(np.float32))))}
        manifest.append(row)
        print(f'Step 4: {r} | 650000 -> {len(sampled)} samples | {assignment}',flush=True)
    pd.DataFrame(manifest).to_csv(out/'resampling_manifest.csv',index=False)
    save_json(out/'source_provenance_step4.json',hashes)
    save_json(out/'step4_summary.json',{'completed':True,'environment':environment(),'records':len(records),
              'total_original_samples':sum(r['original_samples'] for r in manifest),
              'total_resampled_samples':sum(r['resampled_samples'] for r in manifest),
              'resampling':{'up':UP,'down':DOWN,'window':['kaiser',5.0],'padtype':'line','calculation_dtype':'float64','storage_dtype':'float32'},
              'annotation_mapping':'nearest integer: (original_sample * 16 + 22) // 45',
              'max_rounding_error_ms':max(r['max_annotation_rounding_error_ms'] for r in manifest),
              'source_fingerprints_match_step1':True,'extra_denoising':False,'amplitude_normalization':False,
              'note':'128 Hz target and MLII lead follow paper; resampling algorithm, filter, boundary extension, and rounding are documented implementation choices.'})

def step5(prior,out):
    assert json.loads((out/'step4_summary.json').read_text())['completed']
    splits=json.loads((prior/'paper_record_splits.json').read_text())
    audit=json.loads((prior/'dataset_audit.json').read_text())
    dest=out/'heartbeat_segments';dest.mkdir(parents=True,exist_ok=True)
    aggregate={};all_rows=[];example_data={}
    for subset in ['train','validation','test']:
        segments=[];labels=[];subtypes=[];record_ids=[];original=[];target=[];beat_indices=[];ann_rows=[]
        left_pads=[];right_pads=[];fixed_indices=[];fixed_values=[];record_boundary_flags=[]
        for r in sorted(splits[subset]):
            with np.load(out/'resampled_records'/f'{r}.npz',allow_pickle=False) as data:
                signal=data['signal'];rows=np.flatnonzero(data['is_beat'])
                centers=data['annotation_samples_128'][rows];symbols=data['annotation_symbols'][rows]
                positions=data['original_annotation_samples'][rows]
            per_record=Counter();padded=0
            for bi,(c,s,old,ar) in enumerate(zip(centers,symbols,positions,rows)):
                cls=SYMBOL_CLASS[str(s)]
                if cls not in CLASS_ID:continue
                c=int(c);prev=int(centers[bi-1]) if bi else None
                following=int(centers[bi+1]) if bi+1<len(centers) else None
                window,lp,rp,start,stop=segment(signal,c,prev,following,True)
                fixed,*_=segment(signal,c,midpoint_clip=False)
                idx=len(segments);changed=not np.array_equal(window,fixed)
                if changed:fixed_indices.append(idx);fixed_values.append(fixed)
                boundary=(c-32<0 or c+32>len(signal))
                segments.append(window);labels.append(CLASS_ID[cls]);subtypes.append(str(s));record_ids.append(r)
                original.append(int(old));target.append(c);beat_indices.append(bi);ann_rows.append(int(ar))
                left_pads.append(lp);right_pads.append(rp);record_boundary_flags.append(boundary)
                per_record[cls]+=1;padded+=bool(lp or rp)
                all_rows.append({'subset':subset,'subset_row':idx,'record':r,'annotation_row':int(ar),'beat_timeline_index':bi,
                                 'subtype':str(s),'class_name':cls,'class_id':CLASS_ID[cls],'sample_360':int(old),
                                 'sample_128':c,'time_seconds_original':float(old)/360,
                                 'window_start_requested_128':c-32,'copied_start_128':start,'copied_stop_128_exclusive':stop,
                                 'left_edge_pad':lp,'right_edge_pad':rp,'record_boundary_padding':boundary,
                                 'differs_from_fixed_window':changed})
                if cls not in example_data:
                    example_data[cls]={'record':r,'symbol':str(s),'original_peak':int(old),'peak128':c,'segment':window.tolist(),'pad_left':lp,'pad_right':rp}
                if changed and 'padded' not in example_data:
                    example_data['padded']={'record':r,'symbol':str(s),'original_peak':int(old),'peak128':c,'segment':window.tolist(),
                                           'fixed_segment':fixed.tolist(),'pad_left':lp,'pad_right':rp}
            expected=next(v['aami_counts'] for v in audit['records'] if v['record']==r)
            assert all(per_record[k]==expected[k] for k in CLASS_ID)
            print(f'Step 5: {r} | {sum(per_record.values())} beats | {padded} padded',flush=True)
        values=np.stack(segments).astype(np.float32)
        y=np.asarray(labels,dtype=np.int8)
        assert values.shape==(len(y),64) and np.isfinite(values).all()
        counts={k:int(np.sum(y==v)) for k,v in CLASS_ID.items()}
        audit_key='DS2' if subset=='test' else subset
        assert all(counts[k]==audit['aggregate_counts'][audit_key]['aami_counts'][k] for k in CLASS_ID)
        np.savez_compressed(dest/f'{subset}.npz',segments_raw=values,labels=y,
                            subtypes=np.asarray(subtypes,dtype='U1'),record_ids=np.asarray(record_ids,dtype=np.int16),
                            original_samples_360=np.asarray(original,dtype=np.int32),samples_128=np.asarray(target,dtype=np.int32),
                            beat_timeline_indices=np.asarray(beat_indices,dtype=np.int32),annotation_rows=np.asarray(ann_rows,dtype=np.int32),
                            left_edge_pad=np.asarray(left_pads,dtype=np.uint8),right_edge_pad=np.asarray(right_pads,dtype=np.uint8),
                            record_boundary_padding=np.asarray(record_boundary_flags,dtype=bool))
        np.savez_compressed(dest/f'{subset}_fixed_window_reference.npz',
                            subset_rows=np.asarray(fixed_indices,dtype=np.int32),
                            segments_fixed=np.asarray(fixed_values,dtype=np.float32).reshape(-1,64))
        aggregate[subset]={'records':len(splits[subset]),'beats':len(y),'shape':list(values.shape),'class_counts':counts,
                           'padded_beats':int(np.sum((np.asarray(left_pads)>0)|(np.asarray(right_pads)>0))),
                           'record_boundary_padded_beats':int(np.sum(record_boundary_flags)),
                           'beats_changed_from_fixed_window':len(fixed_indices),
                           'class_distribution_percent':{k:100*v/len(y) for k,v in counts.items()}}
    pd.DataFrame(all_rows).to_csv(out/'beat_manifest.csv',index=False)
    save_json(out/'plot_examples.json',example_data)
    save_json(out/'step5_summary.json',{'completed':True,'class_ids':CLASS_ID,'subsets':aggregate,
              'segment_length':64,'target_fs':128,'r_peak_array_index':32,
              'segment_rule':'Start with [R-32,R+32), clip to record edges and ceil midpoints to preceding/following beat, then edge-repeat pad back to 64, preserving R at index 32.',
              'rule_status':'Midpoint clipping is an explicit interpretation of the paper short-beat edge-padding statement; exact author boundary code is not available.',
              'fixed_window_reference':'For changed examples only, separate reference files retain the un-clipped fixed 64-sample window for comparison.',
              'annotations_for_boundaries':'All AAMI beat types, including F/Q, before three-class filtering; non-beat markers excluded.',
              'dropped_beats':0,'rr_boundary_drops_deferred_to_step6':True,'amplitude_normalization':False,
              'derivatives_computed':False,'rr_features_computed':False,'templates_computed':False,'training_performed':False})
    print(json.dumps(aggregate,indent=2),flush=True)

def plot_results(source,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    examples=json.loads((out/'plot_examples.json').read_text())
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(2,2,figsize=(13,8),layout='constrained')
    sample=examples['N'];r=sample['record'];old=sample['original_peak'];center=sample['peak128']
    original=pd.read_csv(source/f'{r}_ekg.csv',usecols=['MLII'])['MLII'].to_numpy()
    with np.load(out/'resampled_records'/f'{r}.npz',allow_pickle=False) as z:sampled=z['signal']
    ii=np.arange(max(0,old-180),min(len(original),old+181));jj=np.arange(max(0,center-64),min(len(sampled),center+65))
    ax=axes[0,0];ax.plot((ii/360-old/360)*1000,original[ii],label='Original: 360 Hz',lw=1.5,color='#64748b')
    ax.plot((jj/128-old/360)*1000,sampled[jj],'.-',label='Resampled: 128 Hz',ms=3,lw=1,color='#007f86')
    ax.axvline(0,color='#b45309',ls='--',lw=1);ax.set(title=f'Record {r}: time alignment after resampling',xlabel='Time relative to original annotation (ms)',ylabel='ECG amplitude (source units)');ax.legend(fontsize=9)
    xx=(np.arange(64)-32)/128*1000
    for ax,cls,color in zip([axes[0,1],axes[1,0]],['N','SVEB'],['#007f86','#d97706']):
        item=examples[cls];ax.plot(xx,item['segment'],'o-',ms=2,color=color);ax.axvline(0,color='#64748b',ls='--',lw=1)
        ax.set(title=f"{cls} example: record {item['record']}, subtype {item['symbol']}",xlabel='Time relative to mapped R-peak (ms)',ylabel='ECG amplitude (source units)')
    ax=axes[1,1];item=examples['VEB'];ax.plot(xx,item['segment'],'o-',ms=2,color='#9f1239');ax.axvline(0,color='#64748b',ls='--',lw=1)
    ax.set(title=f"VEB example: record {item['record']}, subtype {item['symbol']}",xlabel='Time relative to mapped R-peak (ms)',ylabel='ECG amplitude (source units)')
    for ax in axes.flat:ax.grid(alpha=.15)
    fig.suptitle('Steps 4-5: resampled ECG and labelled 64-sample heartbeat windows',fontsize=15,fontweight='bold')
    fig.savefig(out/'step4_5_examples.png',dpi=150);plt.close(fig)
    if 'padded' in examples:
        item=examples['padded'];fig,ax=plt.subplots(figsize=(10,4.5),layout='constrained')
        ax.plot(xx,item['fixed_segment'],label='Fixed window reference',color='#64748b',lw=1.5)
        ax.plot(xx,item['segment'],'o-',ms=3,label='Midpoint-clipped and edge-padded',color='#007f86')
        if item['pad_left']:ax.axvspan(xx[0],xx[item['pad_left']],color='#d97706',alpha=.15)
        if item['pad_right']:ax.axvspan(xx[-item['pad_right']],xx[-1],color='#d97706',alpha=.15)
        ax.axvline(0,color='#9f1239',ls='--',label='Annotated R-peak')
        ax.set(title=f"Explicit padding assumption: record {item['record']}, subtype {item['symbol']}",xlabel='Time relative to mapped R-peak (ms)',ylabel='ECG amplitude (source units)')
        ax.legend();ax.grid(alpha=.15);fig.savefig(out/'padding_example.png',dpi=150);plt.close(fig)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',choices=['selftest','4','5','plots'],required=True)
    p.add_argument('--source',type=Path,default=SOURCE)
    p.add_argument('--prior',type=Path,default=Path('outputs/model6_steps1_3'))
    p.add_argument('--output',type=Path,default=Path('outputs/model6_steps4_5'))
    a=p.parse_args();out=a.output.resolve();source=a.source.resolve()
    if out==source or source in out.parents:raise ValueError('Output must be outside source dataset')
    out.mkdir(parents=True,exist_ok=True)
    if a.stage=='selftest':selftest(out)
    elif a.stage=='4':step4(source,a.prior,out)
    elif a.stage=='5':step5(a.prior,out)
    elif a.stage=='plots':plot_results(source,out)

if __name__=='__main__':main()
