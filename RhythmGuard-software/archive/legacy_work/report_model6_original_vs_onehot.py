"""Paired same-patient comparison of derivative morphology and 10-level one-hot amplitude."""
from pathlib import Path
import csv,json,shutil,zipfile,hashlib,sys,platform,importlib.metadata
import numpy as np
from model6_original_vs_onehot import ROOT,OUT,ORIGINAL,SOURCE,PATIENTS,SEEDS,PAPER,base_load,read,write,digest
from report_model6_ten_minute_transfer import metrics
from model6_five_minute_transfer import score

KEYS=['accuracy_percent','balanced_accuracy_percent','macro_f1_percent','weighted_f1_percent','MCC','N_F1','non_N_F1','non_N_precision','non_N_recall']
def flat(m):return {**{k:m[k] for k in KEYS[:5]},'N_F1':m['per_class']['N_only']['f1_percent'],'non_N_F1':m['per_class']['non_N']['f1_percent'],'non_N_precision':m['per_class']['non_N']['precision_percent'],'non_N_recall':m['per_class']['non_N']['recall_percent']}
def aggregate(rows):return {k:{'mean':float(np.mean([r[k] for r in rows])),'sample_sd':float(np.std([r[k] for r in rows],ddof=1))} for k in KEYS}

def collect():
    plan=read(OUT/'plan.json');records=read(ROOT/'outputs/model6_steps1_3/paper_record_splits.json')['DS2'];runs=[];seedrows=[];recordrows=[];audits=[];subrows=[]
    full_original=base_load(SOURCE);full_onehot=base_load(OUT/'prepared/onehot/DS1_full.npz')
    for k in ['rr_features','labels','record_ids','original_samples_360','subtypes']:assert np.array_equal(full_original[k],full_onehot[k])
    assert full_onehot['morphology'].shape==(50977,64,10) and np.all(full_onehot['morphology'].sum(2)==1)
    from model6_sampling_study import ORDER,CLASS
    expected_filters=[]
    for sym in ORDER:
        mask=full_onehot['subtypes']==sym
        if not mask.any():mask=np.isin(full_onehot['subtypes'],[s for s in ORDER if CLASS[s]==CLASS[sym]])
        mean=full_onehot['morphology'][mask].astype('float64').mean(0) if mask.any() else np.zeros((64,10))
        expected_filters.append(mean[16:48])
    expected_kernel=np.stack(expected_filters,axis=-1).astype('float32')
    # Quantization is local input processing; RR/labels/target identity remain byte-identical in every partition.
    for rec in records:
        for split in ['selection_train','selection_validation','adaptation','test']:
            a=base_load(PATIENTS/f'record{rec}'/f'{split}.npz');b=base_load(OUT/'prepared/onehot/patients'/f'record{rec}'/f'{split}.npz')
            for k in ['rr_features','labels','record_ids','original_samples_360','subtypes']:assert np.array_equal(a[k],b[k])
            assert np.all(b['morphology'].sum(2)==1)
    for option in ['original','onehot']:
        for seed in SEEDS:
            folder=OUT/'options'/option/'runs'/f'seed{seed}';global_info=read(folder/'global_frozen.json');global_hash=digest(folder/'global_DS1.keras')
            assert global_hash==global_info['model_sha256'] and global_info['updates']==1400 and global_info['class_counts']==[38067,12910] and global_info['reload_verified']
            assert read(folder/'native_Keras_trainer_check.json')['passed']
            if option=='original':
                old=ORIGINAL/'runs'/f'full_N_seed{seed}';assert global_hash==digest(old/'global_DS1.keras')
            else:
                cfg=read(folder/'config.json');assert cfg['plan_sha256']==digest(OUT/'plan.json') and cfg['source_sha256']==digest(ROOT/'work/model6_original_vs_onehot.py')
                assert np.array_equal(base_load(folder/'training_only_templates.npz')['conv1d_kernel'],expected_kernel)
            parts=[];valparts=[]
            for rec in records:
                target=folder/'patients'/f'record{rec}';frozen=read(target/'frozen_selection.json');result=read(target/'results.json');history=read(target/'selection_history.json');d=base_load(target/'test_predictions.npz')
                assert frozen['global_sha256']==result['global_sha256']==global_hash and frozen['adaptation_seconds']==600
                assert digest(target/'personalized.keras')==frozen['personalized_sha256']==result['personalized_sha256'] and result['reload_verified']
                assert not frozen['test_used_for_selection'] and not result['test_used_for_selection']
                assert len(history)==50 and frozen['selected']['epoch']==int(np.argmax([r['validation']['macro_f1_percent'] for r in history]))+1
                expected=base_load(PATIENTS/f'record{rec}'/'test.npz')
                for k in ['labels','record_ids','original_samples_360','subtypes']:assert np.array_equal(d[k],expected[k])
                adapt=base_load(PATIENTS/f'record{rec}'/'adaptation.npz');assert not np.intersect1d(adapt['original_samples_360'],d['original_samples_360']).size
                assert np.all(d['original_samples_360']>600*360)
                for k in ['probabilities','global_probabilities']:assert np.isfinite(d[k]).all() and np.allclose(d[k].sum(1),1,atol=1e-6)
                if option=='original':
                    assert digest(target/'personalized.keras')==digest(ORIGINAL/'runs'/f'full_N_seed{seed}'/'patients'/f'record{rec}'/'personalized.keras')
                else:
                    assert frozen['plan_sha256']==digest(OUT/'plan.json')
                    original=base_load(OUT/'options/original/runs'/f'seed{seed}'/'patients'/f'record{rec}'/'test_predictions.npz')
                    for k in ['labels','record_ids','original_samples_360','subtypes']:assert np.array_equal(d[k],original[k])
                vd=base_load(target/'selection_validation_predictions.npz');valparts.append(vd)
                assert abs(score(vd['labels'],vd['probabilities'],'binary')['macro_f1_percent']-frozen['selected']['macro_f1_percent'])<1e-10
                m=score(d['labels'],d['probabilities'],'binary')
                for k in ['accuracy_percent','balanced_accuracy_percent','macro_f1_percent']:assert abs(m[k]-result['test'][k])<1e-10
                row={'option':option,'seed':seed,'record':rec,'selected_epochs':frozen['selected']['epoch'],'test_examples':len(d['labels'])}
                for k in ['accuracy_percent','balanced_accuracy_percent','macro_f1_percent','MCC']:row[k]=m[k]
                for c in ['N_only','non_N']:row[c+'_support']=m['per_class'][c]['support'];row[c+'_F1']=m['per_class'][c]['f1_percent'] if m['per_class'][c]['support'] else ''
                recordrows.append(row);parts.append(d)
            assert len(parts)==22
            pooled={k:np.concatenate([p[k] for p in parts]) for k in parts[0]};assert np.bincount(pooled['labels'],minlength=2).tolist()==[24434,8887]
            assert len(np.unique(np.stack([pooled['record_ids'],pooled['original_samples_360']],1),axis=0))==33321
            np.savez_compressed(folder/'pooled_test_predictions.npz',**pooled)
            m=metrics(pooled['labels'],pooled['probabilities'],'binary');g=metrics(pooled['labels'],pooled['global_probabilities'],'binary')
            keep=pooled['record_ids']!=202;ex=metrics(pooled['labels'][keep],pooled['probabilities'][keep],'binary')
            vy=np.concatenate([v['labels'] for v in valparts]);vp=np.concatenate([v['probabilities'] for v in valparts]);vm=metrics(vy,vp,'binary')
            run={'option':option,'seed':seed,'parameters':1223 if option=='original' else 4391,'personalized':m,'global':g,'excluding202':ex,
              'selected_validation_pooled':vm,'global_sha256':global_hash};runs.append(run);write(folder/'comparison_metrics.json',run)
            for phase,mm in [('global',g),('personalized',m)]:seedrows.append({'option':option,'seed':seed,'phase':phase,**flat(mm)})
            for sym in np.unique(pooled['subtypes']):
                mask=pooled['subtypes']==sym;correct=float(100*np.mean(pooled['probabilities'][mask].argmax(1)==(sym!='N')))
                subrows.append({'option':option,'seed':seed,'annotation':str(sym),'test_examples':int(mask.sum()),'correct_binary_detection_recall_percent':correct})
            audits.append({'option':option,'seed':seed,'global1400updates_verified':True,'same33321_test_IDs_labels_RR_verified':True,'all22_saved_model_hashes_reload_verified':True,
              'validation_only_earliest_tie_selection_verified':True,'original_model_bytes_unchanged':True,'native_Keras_step_check_passed':True})
    results={}
    for option in ['original','onehot']:
        selected=[r for r in runs if r['option']==option]
        results[option]={'parameters':1223 if option=='original' else 4391,'global':aggregate([flat(r['global']) for r in selected]),
          'personalized':aggregate([flat(r['personalized']) for r in selected]),'excluding202':aggregate([flat(r['excluding202']) for r in selected]),'per_seed':selected}
    deltas={k:[flat(next(r for r in runs if r['option']=='onehot' and r['seed']==seed)['personalized'])[k]-flat(next(r for r in runs if r['option']=='original' and r['seed']==seed)['personalized'])[k] for seed in SEEDS] for k in KEYS}
    differences={k:{'per_seed':dict(zip(map(str,SEEDS),v)),'mean':float(np.mean(v)),'sample_sd':float(np.std(v,ddof=1))} for k,v in deltas.items()}
    grouped_sub=[]
    for option in ['original','onehot']:
        for sym in sorted({r['annotation'] for r in subrows}):
            rr=[r for r in subrows if r['option']==option and r['annotation']==sym];v=[r['correct_binary_detection_recall_percent'] for r in rr]
            grouped_sub.append({'option':option,'annotation':sym,'test_examples':rr[0]['test_examples'],'detection_recall_mean_percent':float(np.mean(v)),'sample_sd_percent':float(np.std(v,ddof=1))})
    summary={'seeds':SEEDS,'test_examples':33321,'test_counts':[24434,8887],'results':results,'onehot_minus_original':differences,'annotation_detection':grouped_sub,
      'qualification':'Raw-amplitude onehot representation and larger convolution capacity both differ; not an exact ASIC/TNN reproduction or isolated quantization-only experiment.'}
    write(OUT/'comparison_summary.json',summary);write(OUT/'verification.json',{'checks':audits,'all_onehot_inputs_one_active_bin_per_time':True,'original_raw_reconstruction_checked':True,
      'shared_labels_RR_IDs_verified_all_partitions':True,'original_models_retrained':False,'global_models_compared':6,'personal_models_compared':132})
    table=[]
    for option,r in results.items():
        for phase in ['global','personalized']:
            row={'option':option,'parameters':r['parameters'],'phase':phase}
            for k,v in r[phase].items():row[k+'_mean']=v['mean'];row[k+'_sample_sd']=v['sample_sd']
            table.append(row)
    for filename,rows in [('comparison.csv',table),('per_seed_metrics.csv',seedrows),('per_record_metrics.csv',recordrows),('annotation_detection.csv',grouped_sub),('annotation_detection_per_seed.csv',subrows)]:
        fields=list(dict.fromkeys(k for r in rows for k in r))
        with (OUT/filename).open('w',newline='',encoding='utf-8') as f:w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
    return summary

def finish(summary):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    results=summary['results'];fig,axes=plt.subplots(1,2,figsize=(12.5,4.8),layout='constrained')
    labels=['Accuracy','Balanced accuracy','Macro F1','Non-N F1'];keys=['accuracy_percent','balanced_accuracy_percent','macro_f1_percent','non_N_F1'];x=np.arange(4);width=.36
    for offset,option,label,color in [(-width/2,'original','Original derivative + RR','#64748b'),(width/2,'onehot','10-level one-hot amplitude + RR','#007f86')]:
        r=results[option]['personalized'];y=[r[k]['mean'] for k in keys];sd=[r[k]['sample_sd'] for k in keys]
        bars=axes[0].bar(x+offset,y,width,yerr=sd,capsize=3,label=label,color=color);axes[0].bar_label(bars,fmt='%.2f',padding=4,fontsize=7)
    axes[0].set_xticks(x,labels,rotation=12,ha='right');axes[0].set_ylim(0,108);axes[0].set_ylabel('Score (%) - mean ± sample SD, 3 seeds');axes[0].set_title('Same 33,321 post-10-minute test beats');axes[0].legend(fontsize=8,loc='lower left');axes[0].grid(axis='y',alpha=.15)
    codes=['A','J','j','L','R','V'];x=np.arange(len(codes))
    for offset,option,label,color in [(-width/2,'original','Original','#64748b'),(width/2,'onehot','One-hot','#007f86')]:
        rows=[next(a for a in summary['annotation_detection'] if a['option']==option and a['annotation']==c) for c in codes]
        bars=axes[1].bar(x+offset,[r['detection_recall_mean_percent'] for r in rows],width,yerr=[r['sample_sd_percent'] for r in rows],capsize=2,color=color,label=label);axes[1].bar_label(bars,fmt='%.1f',padding=3,fontsize=7)
    axes[1].set_xticks(x,codes);axes[1].set_ylim(0,110);axes[1].set_ylabel('Correct non-N detection recall (%)');axes[1].set_title('Annotation-wise detection (not subtype F1)');axes[1].legend(fontsize=8);axes[1].grid(axis='y',alpha=.15)
    graph=ROOT/'outputs/model6_original_vs_onehot_comparison.png';fig.savefig(graph,dpi=170);fig.savefig(OUT/'comparison.svg');plt.close(fig);shutil.copyfile(graph,OUT/'comparison.png')
    # Show the exact representation for one example; no generated or invented signal.
    example=base_load(OUT/'prepared/onehot/patients/record100/test.npz');original=base_load(PATIENTS/'record100/test.npz');i=0
    fig,axes=plt.subplots(1,2,figsize=(10.5,3.4),layout='constrained');t=(np.arange(64)-32)/128*1000
    axes[0].plot(t,original['morphology'][i,:,0],color='#64748b');axes[0].set(title='Original: normalized ECG backward difference',xlabel='Time relative to R annotation (ms)',ylabel='Derivative input')
    axes[1].imshow(example['morphology'][i].T,origin='lower',aspect='auto',interpolation='nearest',cmap='binary',extent=[t[0],t[-1],-.5,9.5]);axes[1].set(title='Option 2: one active amplitude level per sample',xlabel='Time relative to R annotation (ms)',ylabel='Amplitude bin (0=lowest,9=highest)');axes[1].set_yticks(range(10))
    fig.savefig(OUT/'encoding_example.png',dpi=160);plt.close(fig)
    lines=['# Original and one-hot options in one patient-specific binary pipeline','',
      'The original full-N control is preserved byte-for-byte. A second option applies the ten-level ECG amplitude image concept from Abubakar et al., A 746 nW ECG Processor ASIC Based on Ternary Neural Network, IEEE TBCAS 2022, DOI10.1109/TBCAS.2022.3196059, SectionIII-C/Fig5 (printed p706). Both options use seeds1070/1071/1072 and the identical post-ten-minute DS2 targets.','',
      '## Meaning of one-hot here','',
      'The paper divides each QRS window\'s local amplitude range into ten levels and activates exactly one level for each sample. It uses50 time samples, a500-input/5-hidden/3-output morphology TNN (Fig6), ternary weight training and additional rhythm decision logic. Here we apply its amplitude encoding idea to our existing64-sample,128-Hz,0.5-second windows and retain the CNN+RR topology and N/non-N task. We do not reproduce the ASIC, 50-sample acquisition window, ternary weights, moving-average/R detector or thirteen-rhythm decision logic.',
      'Our encoding is q[t]=clip(floor(10*(x[t]-min(x))/(max(x)-min(x))),0,9); x is the padded raw ECG beat. The maximum enters bin9; a constant beat maps to bin0. Time t has a ten-element vector with a single1 at q[t]. These bin-boundary, flat-signal and low-to-high index conventions are implementation choices where the paper is incomplete. No cross-patient amplitude statistics are fitted.',
      'Both models already use one-hot output labels for categorical cross-entropy. The new option changes the morphology INPUT, not the labels.','',
      '| Property | Original | One-hot option |','|---|---|---|',
      '| Morphology input | 64x1 normalized backward derivative | 64x10 one-hot raw ECG amplitude |',
      '| RR branch | Same four normalized ratios and dense branch | Unchanged |',
      '| Convolution | 11 filters, length32,1 input channel | 11 filters,length32,10 input channels |',
      '| Initialization | DS1 mean derivative templates | DS1 mean encoded occupancy templates |',
      '| Parameters including BN state | 1,223 | 4,391 |',
      '| Weights | Floating point | Floating point; no ternarization |',
      '| Labels | Literal N / all other beat annotations | Identical |','',
      'The parameter count increases by3.59x and the underlying signal representation changes from derivative to raw amplitude occupancy. A performance difference cannot be attributed to quantization alone or interpreted as an exact paper reproduction. No power, energy or RISC-V/ASIC speed measurement is claimed.','',
      '## Matched experimental protocol','',
      '- Full DS1 global training:38,067 literal N and12,910 non-N examples, no undersampling or weights. Global target order, labels, RR ratios, dense initialization and seeded shuffle procedure match the full-N control.',
      '- Each global fit uses1,400 full-batch512 Adam0.001 updates and the fixed final-budget model. One-hot templates use full DS1 only; no DS2 morphology enters initialization.',
      '- Independently adapt each DS2 record: first8min temporary training, min8-10 validation; maximum50 epochs, validation macroF1 earliest tie. Reload the global model and refit all first10min for the chosen duration. Adam0.0001, batch64, all layers/BN trainable. Test labels never select duration or thresholds.',
      '- Both variants test33,321 identical post10min targets (24,434 N/8,887 non-N). Existing waveform/FIR/RR boundary purging and annotation-based R positions are preserved. Exact reconstruction of the original derivative from the source windows is checked before one-hot conversion. RR, labels and target IDs are verified equal in every partition.',
      '- Original three-seed model files are copied and their hashes verified; they are not retrained or overwritten. New training passes a native-Keras one-step check and global/personalized save-reload checks. Python networking is denied before ML imports.','',
      '## Patient-specific results','',
      '| Option | Parameters | Accuracy | Balanced accuracy | Macro F1 | N F1 | Non-N F1 | Non-N precision | Non-N recall |',
      '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for option,r in results.items():
        cells=[f"{r['personalized'][k]['mean']:.2f} ± {r['personalized'][k]['sample_sd']:.2f}" for k in ['accuracy_percent','balanced_accuracy_percent','macro_f1_percent','N_F1','non_N_F1','non_N_precision','non_N_recall']]
        lines.append(f"| {option} | {r['parameters']:,} | "+' | '.join(cells)+' |')
    lines+=['','Percentages are mean ± sample SD across three seeds, after pooling the22 patient predictions within each seed. These are not an ensemble of predicted probabilities.','',
      '## Global model without patient adaptation','',
      '| Option | Accuracy | Balanced accuracy | Macro F1 |','|---|---:|---:|---:|']
    for option,r in results.items():lines.append('| '+option+' | '+' | '.join(f"{r['global'][k]['mean']:.2f} ± {r['global'][k]['sample_sd']:.2f}" for k in ['accuracy_percent','balanced_accuracy_percent','macro_f1_percent'])+' |')
    delta=summary['onehot_minus_original'];lines+=['',f"Paired one-hot minus original: macroF1 {delta['macro_f1_percent']['mean']:+.2f} pp (sampleSD of paired differences {delta['macro_f1_percent']['sample_sd']:.2f}), BA {delta['balanced_accuracy_percent']['mean']:+.2f} pp, non-N F1 {delta['non_N_F1']['mean']:+.2f} pp. Per-seed differences are stored in comparison_summary.json.",'',
      '## Annotation-conditioned detection','',
      'This remains a two-output model. Each original annotation can be evaluated for correct binary-label detection recall, not subtype-classification F1. For N the correct label is N; for all other types it is non-N.','',
      '| Annotation | Test support | Original detection recall | One-hot detection recall |','|---|---:|---:|---:|']
    for sym in sorted({r['annotation'] for r in summary['annotation_detection']}):
        a=next(r for r in summary['annotation_detection'] if r['option']=='original' and r['annotation']==sym);b=next(r for r in summary['annotation_detection'] if r['option']=='onehot' and r['annotation']==sym)
        lines.append(f"| {sym} | {a['test_examples']:,} | {a['detection_recall_mean_percent']:.2f} ± {a['sample_sd_percent']:.2f}% | {b['detection_recall_mean_percent']:.2f} ± {b['sample_sd_percent']:.2f}% |")
    lines+=['','E has one test example and Q only five; neither supports a reliable population estimate. No e or S subtype occurs in this post10min test set. Aggregate F1 should be interpreted alongside the weak rare-subtype detection.','',
      '## Qualifications and evidence','',
      'This is supervised known-patient adaptation on previously exposed DS2 with three seeds. DS1 record201 and DS2 record202 are the same subject. Excluding202 results are retained per seed. The paper\'s morphology outputs, decision logic, 75/25 split, ternary weights and hardware power measurements are different and are not directly comparable to our binary metrics.',
      'The single pipeline offers --option original, --option onehot and --option both. Original invokes preservation/hash verification of saved baseline results; onehot trains the alternative; both does these sequentially. No command silently changes original saved models. Raw/prepared feature arrays are not duplicated in the package.','',
      '```cmd','python work\\model6_original_vs_onehot.py prepare',
      'python work\\model6_original_vs_onehot.py run --option original --offline',
      'python work\\model6_original_vs_onehot.py run --option onehot --offline',
      'python work\\model6_original_vs_onehot.py compare','```','',
      'Use the original project with its resampled records, binary DS1 inputs, ten-minute patient partitions and full-N baseline. Existing prepared/completed runs are preserved; incomplete runs require explicit preservation. The package contains both options\' models, histories, frozen selections and predictions, comparison CSVs/graphs, source code and verification checks.','']
    (OUT/'README.md').write_text('\n'.join(lines),encoding='utf-8');shutil.copyfile(OUT/'README.md',ROOT/'outputs/model6_original_vs_onehot_report.md')
    write(OUT/'runtime_environment.json',{'python':sys.version,'python_executable':sys.executable,'platform':platform.platform(),
      'packages':{n:importlib.metadata.version(n) for n in ['tensorflow','keras','numpy','scipy','scikit-learn','matplotlib']},
      'source_sha256':{p.name:digest(p) for p in [ROOT/'work/model6_original_vs_onehot.py',Path(__file__)]},'seeds':SEEDS,'networking':'CPython socket/DNS guard installed'})
    review=ROOT/'outputs/model6_review_log.md';text=review.read_text(encoding='utf-8');heading='## Original and one-hot morphology options in the same pipeline';marker='## Independent full-N verification and annotation-type audit'
    if heading in text:
        before,rest=text.split(heading,1);_,after=rest.split(marker,1);text=before+marker+after
    section=[heading,'',
      'R46: user requested preserving original and adding the one-hot concept from the uploaded746nW ASIC/TNN paper. SectionIII-C/Fig5 uses50samples and10amplitude levels, one active level per sample. We apply10levels to the same64sample128Hz0.5sec raw ECG windows, retain the RR branch, and compare with original derivative morphology. This is an encoding-inspired alternative, not a500-5-3 TNN/ADL/ASIC reproduction. The output labels were already one-hot in both models. Bin boundaries floor/local-minmax, clipping maximum to9, low-to-high indices and constant-to-bin0 are disclosed assumptions.',
      'Original three full-N global models and66 patient adaptations preserved byte-for-byte. New option uses3seeds, sameDS1full counts38067N/12910nonN,1400globalupdates, same first8min/next2min selection then full10min adaptation, same33321 post10min targets and identical RR/labels/IDs. Raw source windows reconstruct all original derivative inputs exactly. Mean one-hot DS1 templates and10input channels increase parameters1223to4391; capacity and raw-versus-derivative representation both differ, so no isolated quantization-only causal claim. Float weights throughout; no hardware power/speed claim.','']
    for option,r in results.items():
        m=r['personalized'];section.append(f"{option}: accuracy {m['accuracy_percent']['mean']:.2f}±{m['accuracy_percent']['sample_sd']:.2f}%, BA {m['balanced_accuracy_percent']['mean']:.2f}±{m['balanced_accuracy_percent']['sample_sd']:.2f}%, macroF1 {m['macro_f1_percent']['mean']:.2f}±{m['macro_f1_percent']['sample_sd']:.2f}%, N F1 {m['N_F1']['mean']:.2f}%, nonN F1 {m['non_N_F1']['mean']:.2f}%.")
    section+=['','Annotation-conditioned recall, J/j limitations, per-seed differences and same-subject202 sensitivity are retained. No test-based threshold/global model selection; patient duration remains validation-only. Prior DS2 exposure and original normalization assumptions remain open.',
      'Evidence: model6_original_vs_onehot/README.md, plan.json, encoding_audit.json, comparison_summary.json, annotation_detection.csv, verification.json, both option model folders and source pipeline.','']
    assert marker in text;text=text.replace(marker,'\n'.join(section)+'\n'+marker)
    text='\n'.join('Last updated: 22 November 2026 (IST). Current checkpoint: original derivative+RR and paper-inspired10level amplitude-onehot+RR options compared in one patient-specific binary pipeline over3seeds. Original models preserved; new encoding/input checks and all saved model predictions verified. Single-seed historical and prior multi-seed results remain preserved; no ASIC/TNN hardware reproduction claimed.' if l.startswith('Last updated:') else l for l in text.splitlines())+'\n';review.write_text(text,encoding='utf-8')
    package=ROOT/'outputs/model6_original_vs_onehot_package';package.mkdir(exist_ok=True)
    for p in OUT.iterdir():
        if p.name in ['prepared','report_build.log']:continue
        if p.is_dir():shutil.copytree(p,package/p.name,ignore=shutil.ignore_patterns('*.pending.keras','*.tmp'),dirs_exist_ok=True)
        else:shutil.copyfile(p,package/p.name)
    shutil.copyfile(review,package/'model6_review_log.md');(package/'work').mkdir(exist_ok=True)
    for name in ['model6_original_vs_onehot.py','report_model6_original_vs_onehot.py','verify_model6_two_options.py','model6_binary_global_sampling.py','model6_offline_guard.py','model6_five_minute_transfer.py','model6_sampling_study.py','model6_prepare_steps4_5.py','model6_prepare_steps6_7.py','model6_architecture.py','build_model6_keras.py','compare_model6_checkpoints.py','train_model6_step9.py','report_model6_ten_minute_transfer.py']:
        shutil.copyfile(ROOT/'work'/name,package/'work'/name)
    hashes=[{'file':p.relative_to(package).as_posix(),'bytes':p.stat().st_size,'sha256':digest(p)} for p in sorted(package.rglob('*')) if p.is_file() and p!=package/'checkpoint_sha256.json'];write(package/'checkpoint_sha256.json',hashes)
    archive=ROOT/'outputs/model6_original_vs_onehot.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(package.rglob('*')):
            if p.is_file():z.write(p,'model6_original_vs_onehot/'+p.relative_to(package).as_posix())
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        assert all(hashlib.sha256(z.read('model6_original_vs_onehot/'+r['file'])).hexdigest()==r['sha256'] for r in hashes)
    print(json.dumps({'archive':str(archive),'bytes':archive.stat().st_size,'results':{option:r['personalized'] for option,r in results.items()},'onehot_minus_original':summary['onehot_minus_original']},indent=2))

def main():finish(collect())
if __name__=='__main__':main()
