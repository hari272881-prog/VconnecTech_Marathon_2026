"""Read-only dataset audit and record-split preparation. No signal preprocessing or training."""
from pathlib import Path
from collections import Counter
import argparse
import ast
import csv
import hashlib
import importlib.metadata
import json
import platform
import sys
import zipfile
import numpy as np
import pandas as pd

DS1 = [101,106,108,109,112,114,115,116,118,119,122,124,201,203,205,207,208,209,215,220,223,230]
DS2 = [100,103,105,111,113,117,121,123,200,202,210,212,213,214,219,221,222,228,231,232,233,234]
GROUPS = {'N':list('NLRej'), 'SVEB':list('ASJa'), 'VEB':list('EV'), 'F':['F'], 'Q':['Q','/','f']}
MAP = {s:g for g,ss in GROUPS.items() for s in ss}
EXPECTED = {'DS1':dict(N=45866,SVEB=944,VEB=3788,F=415,Q=8), 'DS2':dict(N=44259,SVEB=1837,VEB=3221,F=388,Q=7)}

def write_json(path, value):
    path.write_text(json.dumps(value,indent=2,ensure_ascii=True)+'\n',encoding='utf-8')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',required=True,type=Path)
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--full-signals',action='store_true',help='Read all CSV signal samples to check continuity, finite values, and embedded annotations.')
    a=p.parse_args(); root=a.dataset.resolve(); out=a.output.resolve()
    if out==root or root in out.parents:
        raise ValueError('Output must be outside the source dataset.')
    out.mkdir(parents=True,exist_ok=True)
    records=sorted(int(x.name.split('_')[0]) for x in root.glob('*_ekg.csv'))
    assert len(records)==len(set(records)), 'Duplicate record filenames'
    assert set(DS1).isdisjoint(DS2) and len(DS1)==22 and len(DS2)==22
    train=[r for r in DS1 if r<200]; validation=[r for r in DS1 if r>=200]
    assert set(train).isdisjoint(validation) and set(train+validation)==set(DS1)
    assert set(DS1+DS2).issubset(records), 'Missing paper records'
    split_lookup={r:'train' for r in train}|{r:'validation' for r in validation}|{r:'test' for r in DS2}
    all_symbols={}; rows=[]; alternates=[]; errors=[]; warnings=[]; hashes=[]
    for record in records:
        prefix=str(record)
        csv_path=root/f'{prefix}_ekg.csv'; json_path=root/f'{prefix}_ekg.json'
        meta=json.loads(json_path.read_text(encoding='utf-8-sig'))
        sig_names=meta['sig_name']; fs=meta['fs']; n_samples=meta['sig_len']
        ann_path=root/f'{prefix}_annotations_1.csv'
        ann=pd.read_csv(ann_path,keep_default_na=False)
        ann_index=ann['index'].to_numpy(dtype=np.int64); symbols=ann['annotation_symbol'].astype(str).tolist()
        counts=Counter(symbols); all_symbols[record]=counts
        if not np.all(np.diff(ann_index)>=0): errors.append(f'{record}: unsorted annotation indices')
        if np.any(ann_index<0) or np.any(ann_index>=n_samples): errors.append(f'{record}: out-of-range annotation')
        aj=json.loads((root/f'{prefix}_annotations_1.json').read_text(encoding='utf-8-sig'))
        samples=ast.literal_eval(aj['sample']) if isinstance(aj['sample'],str) else aj['sample']
        jsymbols=ast.literal_eval(aj['symbol']) if isinstance(aj['symbol'],str) else aj['symbol']
        annotation_json_agrees=(samples==ann_index.tolist() and jsymbols==symbols)
        if not annotation_json_agrees:
            beat_csv=[(int(i),s) for i,s in zip(ann_index,symbols) if s in MAP]
            beat_json=[(int(i),s) for i,s in zip(samples,jsymbols) if s in MAP]
            if samples!=ann_index.tolist() or beat_csv!=beat_json:
                errors.append(f'{record}: annotation sample indices or classified beat labels differ between CSV and JSON')
            else:
                differences=[{'sample':int(i),'csv_symbol':c,'json_symbol':j} for i,c,j in zip(ann_index,symbols,jsymbols) if c!=j]
                warnings.append({'record':record,'issue':'Non-beat annotation symbols differ between CSV and JSON; beat labels and all sample indices agree.','difference_count':len(differences),'examples':differences[:5]})
        header=pd.read_csv(csv_path,nrows=0).columns.tolist()
        if header[1:1+len(sig_names)]!=sig_names: errors.append(f'{record}: CSV/JSON channel names disagree')
        signal_checks={'performed':False}
        if a.full_signals:
            frame=pd.read_csv(csv_path,keep_default_na=False)
            indices=frame.iloc[:,0].to_numpy(dtype=np.int64)
            channels=frame[sig_names].to_numpy(dtype=np.float64)
            finite=bool(np.isfinite(channels).all())
            contiguous=bool(np.array_equal(indices,np.arange(n_samples)))
            if len(frame)!=n_samples or not contiguous or not finite: errors.append(f'{record}: invalid signal samples')
            embedded=frame['symbol'].astype(str).to_numpy()
            # A single CSV cell cannot preserve multiple annotations sharing a sample.
            unique=not bool(ann['index'].duplicated().any())
            match=bool(np.array_equal(embedded[ann_index],np.asarray(symbols)))
            if unique and not match: errors.append(f'{record}: primary annotations differ from embedded signal symbols')
            signal_checks=dict(performed=True,rows=len(frame),contiguous_indices=contiguous,all_values_finite=finite,
                               channel_ranges={name:[float(channels[:,i].min()),float(channels[:,i].max())] for i,name in enumerate(sig_names)},
                               embedded_matches_primary=match,annotation_indices_unique=unique)
            del frame,indices,channels,embedded
        for alt in sorted(root.glob(f'{prefix}_annotations_[23].csv')):
            other=pd.read_csv(alt,keep_default_na=False)
            primary_pairs=list(zip(ann_index.tolist(),symbols)); other_pairs=list(zip(other['index'].astype(int),other['annotation_symbol'].astype(str)))
            primary_map=dict(primary_pairs); alt_map=dict(other_pairs)
            differences=[{'sample':i,'primary':primary_map.get(i),'alternative':alt_map.get(i)} for i in sorted(set(primary_map)|set(alt_map)) if primary_map.get(i)!=alt_map.get(i)]
            alternates.append(dict(record=record,file=alt.name,primary_rows=len(ann),alternative_rows=len(other),identical=primary_pairs==other_pairs,differences=differences))
        class_counts={g:sum(counts[s] for s in ss) for g,ss in GROUPS.items()}
        rows.append(dict(record=record,split=split_lookup.get(record,'excluded_paced'),fs_hz=fs,n_samples=n_samples,
                         duration_seconds=n_samples/fs,channels=sig_names,mlii_channel_zero_based=sig_names.index('MLII') if 'MLII' in sig_names else None,
                         annotation_rows=len(ann),symbol_counts=dict(sorted(counts.items())),aami_counts=class_counts,
                         three_class_candidates=sum(class_counts[g] for g in ['N','SVEB','VEB']),non_target_annotations=sum(v for s,v in counts.items() if s not in MAP),
                         annotation_csv_json_agree=annotation_json_agrees,signal_checks=signal_checks))
        for file in [csv_path,json_path,ann_path,root/f'{prefix}_annotations_1.json']:
            digest=hashlib.sha256(file.read_bytes()).hexdigest()
            hashes.append(dict(file=file.name,bytes=file.stat().st_size,sha256=digest))
        print(f'Audited record {record} ({split_lookup.get(record,"excluded")})',flush=True)
        del meta,ann,aj
    aggregates={}
    for label,ids in [('train',train),('validation',validation),('DS1',DS1),('DS2',DS2),('excluded_paced',sorted(set(records)-set(DS1+DS2)))]:
        count=Counter()
        for record in ids: count.update(all_symbols[record])
        aggregates[label]={'record_count':len(ids),'symbols':dict(sorted(count.items())),
                           'aami_counts':{g:sum(count[s] for s in ss) for g,ss in GROUPS.items()}}
        aggregates[label]['three_class_candidates']=sum(aggregates[label]['aami_counts'][g] for g in ['N','SVEB','VEB'])
    comparison={group:{cls:{'paper':n,'observed':aggregates[group]['aami_counts'][cls],
                                'difference':aggregates[group]['aami_counts'][cls]-n} for cls,n in expected.items()} for group,expected in EXPECTED.items()}
    known={'target':'Table 4 Model 6','classes':['N','SVEB','VEB'],'label_ids':{'N':0,'SVEB':1,'VEB':2},
           'sampling_rate_hz':128,'segment_samples':64,'segment_seconds':0.5,'morphology_input':'first discrete derivative',
           'conv1d':{'filters':11,'kernel_size':32,'strides':1,'dilation_rate':1,'trainable':True,'use_bias':True,'initializer':'subtype mean derivative templates'},
           'morphology_layers':['Conv1D','BatchNormalization','tanh','GlobalMaxPooling1D'],
           'rr_input_shape':[4,1],'rr_local_window':80,'rr_global_window':400,'rr_dense_units':[32,16,8],'rr_activation':'relu',
           'rr_dense_application':'Shared Dense operations over the last axis, preserving four positions; flatten (4,8) to (32,)',
           'fusion_size':43,'output_units':3,'output_activation':'softmax','parameter_count':1267,
           'loss':'categorical_crossentropy','optimizer':'Adam','initial_learning_rate':0.001,'batch_size':512,'maximum_epochs':500,
           'adaptive_learning_rate':True,'early_stopping':True,'class_weight':None,'repetitions':10,
           'reported_DS2_metrics_percent':{'accuracy':98.18,'macro_precision':92.44,'macro_recall':91.90,'macro_f1':92.17,
                                          'SVEB_recall':81.60,'VEB_recall':95.00}}
    assumptions={
        'signal_source':{'choice':'Use named MLII CSV column; primary _annotations_1.csv only. JSON supplies fs and lead metadata.','status':'dataset-specific adapter'},
        'resampling':{'choice':'Later use scipy.signal.resample_poly with up=16, down=45 and its documented antialias filter.','status':'proposed; not executed'},
        'r_peak_alignment':{'choice':'Later map original annotation indices with nearest-integer rounding after resampling. Preserve original timestamps for RR features.','status':'proposed; not executed'},
        'conv_padding':{'choice':'same','status':'inferred from Table 3 preserving length 64; exact even-kernel alignment follows chosen framework'},
        'segment_boundary':{'choice':'Later take [R-32,R+32) and edge-pad only where needed; neighboring-beat clipping/padding remains unresolved.','status':'proposed; segmentation rule requires Step 5 review'},
        'derivative_boundary':{'choice':'Later use a same-length backward difference with first difference set to zero.','status':'explicit assumption; not specified by paper'},
        'amplitude_normalization':{'choice':None,'status':'unresolved: paper mentions normalization timing without specifying its formula; do not silently choose or fit on validation/test'},
        'rr_feature_order':{'choice':['pre/local_mean','post/local_mean','pre/global_mean','post/global_mean'],'status':'explicit order convention; division by the two stated means is inferred'},
        'rr_history':{'choice':'Use preceding beat intervals from the complete record before dropping non-target beat classes; local/global means use history available before the current beat, excluding its following interval.','status':'causal-history assumption; post-RR still requires waiting for the following beat'},
        'rr_start_end':{'choice':'Later use available past history with windows up to 80/400; omit first and last beat when pre/post RR are unavailable and report all removed counts.','status':'explicit assumption; paper does not specify startup/end handling'},
        'template_scope':{'choice':'paper_reproduction: extract templates from all DS1 records, as described in Sections 4.2/5.2. DS2 never contributes.','status':'literal paper procedure; validation labels therefore influence initialization, so validation is not independent of template fitting'},
        'strict_development_alternative':{'choice':'An optional separate experiment could fit templates on inner training records only.','status':'not selected; four subtypes are absent from inner training, so a documented fallback would be needed before Step 7'},
        'learning_rate_schedule':{'choice':{'monitor':'val_loss','factor':0.5,'patience':5,'min_lr':0.000001},'status':'proposed ReduceLROnPlateau settings, absent from paper'},
        'early_stopping':{'choice':{'monitor':'val_loss','patience':20,'min_delta':0.0001,'restore_best_weights':True},'status':'proposed settings, absent from paper'},
        'random_seeds':{'choice':list(range(1070,1080)),'status':'explicit reproduction convention; no run performed'},
        'batch_norm_optimizer_defaults':{'choice':'Record exact package versions/defaults when training environment is prepared.','status':'deferred; no TensorFlow installation performed'},
        'extra_denoising':{'choice':False,'status':'baseline follows paper training setup; antialias filtering needed for resampling is separate from added ECG denoising'},
    }
    splits={'source':'Farag 2023 Table 2 and Section 5.3','DS1':DS1,'DS2':DS2,'train':train,'validation':validation,'test':DS2,
            'excluded_records':sorted(set(records)-set(DS1+DS2)),'record_sets_disjoint':True,
            'strictly_patient_independent':False,'same_subject_exception':{'records':[201,202],'201_split':'validation','202_split':'test',
            'source':'https://physionet.org/files/mitdb/1.0.0/mitdbdir/intro.htm?inline'},
            'policy':'Preserve paper record split for reproduction. Any strictly subject-disjoint alternative must be labeled a separate experiment.'}
    subtypes={g:[s for s in GROUPS[g] if aggregates['DS1']['symbols'].get(s,0)>0] for g in ['N','SVEB','VEB']}
    missing=[s for ss in subtypes.values() for s in ss if aggregates['train']['symbols'].get(s,0)==0]
    findings={'observed_DS1_three_class_subtypes':subtypes,'observed_DS1_subtype_count':sum(map(len,subtypes.values())),
              'DS1_subtypes_missing_inner_training':missing,
              'paper_expected_three_class_filter_count':11,
              'note':'All DS1 contains 11 subtypes, matching the architecture. Inner training alone contains seven. Paper-reproduction template scope uses all DS1 and must disclose validation participation.'}
    audit={'dataset_path':str(root),'record_count':len(records),'file_count':len(list(root.iterdir())),
           'sampling_rates':sorted({r['fs_hz'] for r in rows}),'signal_lengths':sorted({r['n_samples'] for r in rows}),
           'full_signal_validation':a.full_signals,'errors':errors,'warnings':warnings,'aggregate_counts':aggregates,'paper_count_comparison':comparison,
           'template_findings':findings,'alternative_annotation_files':alternates,'records':rows,
           'environment':{'python':sys.version,'platform':platform.platform(),'numpy':importlib.metadata.version('numpy'),'pandas':importlib.metadata.version('pandas')},
           'scope':'Steps 1-3 only. Annotation counts are candidate beats before preprocessing and boundary handling; not final training sample counts.'}
    write_json(out/'dataset_audit.json',audit)
    write_json(out/'paper_record_splits.json',splits)
    write_json(out/'model6_reproduction_settings.json',{'paper_specified':known,'implementation_choices_and_open_items':assumptions,'template_findings':findings})
    write_json(out/'source_file_sha256.json',hashes)
    with (out/'record_manifest.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=['record','split','signal_csv','metadata_json','annotation_csv','fs_hz','samples','mlii_column','N','SVEB','VEB','F','Q','three_class_candidates'])
        writer.writeheader()
        for r in rows:
            writer.writerow({'record':r['record'],'split':r['split'],'signal_csv':f"{r['record']}_ekg.csv",'metadata_json':f"{r['record']}_ekg.json",'annotation_csv':f"{r['record']}_annotations_1.csv",'fs_hz':r['fs_hz'],'samples':r['n_samples'],'mlii_column':'MLII' if r['mlii_channel_zero_based'] is not None else '',**r['aami_counts'],'three_class_candidates':r['three_class_candidates']})
    print(json.dumps({'records':len(records),'errors':errors,'aggregate_counts':{k:v['aami_counts'] for k,v in aggregates.items()},
                      'paper_counts_match':all(v['difference']==0 for g in comparison.values() for v in g.values()),'template_findings':findings,
                      'nonbeat_warning_records':[w['record'] for w in warnings],
                      'alternatives':[{'file':x['file'],'differences':len(x['differences'])} for x in alternates]},indent=2))
    if errors: raise ValueError(errors)

if __name__=='__main__': main()
