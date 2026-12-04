"""Verify all five N-sampling arms, aggregate three seeds, and export comparison plots."""
from pathlib import Path
import csv,json,shutil,zipfile,hashlib,sys,platform,importlib.metadata
import numpy as np
from model6_binary_global_sampling import ROOT,OUT,SOURCE,PATIENTS,ARMS,SEEDS,ORDER,CLASS,load,read,write,digest,subset
from model6_five_minute_transfer import score
from report_model6_ten_minute_transfer import metrics

LABELS={'full_N':'Full N','ratio_2':'2:1','ratio_1_5':'1.5:1','ratio_1':'1:1','ratio_0_5':'0.5:1'}
METRICS=['accuracy_percent','balanced_accuracy_percent','macro_f1_percent','weighted_f1_percent','MCC','N_F1','non_N_F1','non_N_precision','non_N_recall']

def flatten(m):
    return {**{k:m[k] for k in ['accuracy_percent','balanced_accuracy_percent','macro_f1_percent','weighted_f1_percent','MCC']},
      'N_F1':m['per_class']['N_only']['f1_percent'],'non_N_F1':m['per_class']['non_N']['f1_percent'],
      'non_N_precision':m['per_class']['non_N']['precision_percent'],'non_N_recall':m['per_class']['non_N']['recall_percent']}

def mean_sd(items):
    return {k:{'mean':float(np.mean([x[k] for x in items])),'sample_sd':float(np.std([x[k] for x in items],ddof=1))} for k in METRICS}

def collect():
    plan=read(OUT/'plan.json');full=load(SOURCE/'inputs/DS1_full.npz');normal=np.flatnonzero(full['labels']==0);other=np.flatnonzero(full['labels']==1)
    records=read(ROOT/'outputs/model6_steps1_3/paper_record_splits.json')['DS2'];runrows=[];recordrows=[];runs=[];checks=[];input_hashes=read(OUT/'input_hashes.json')
    assert digest(SOURCE/'inputs/DS1_full.npz')==input_hashes['DS1_full']
    for rec in records:
        for s in ['selection_train','selection_validation','adaptation','test']:assert digest(PATIENTS/f'record{rec}'/f'{s}.npz')==input_hashes['personal_inputs'][str(rec)][s]
    for seed in SEEDS:
        permutation=np.random.default_rng(seed).permutation(normal);previous=None
        for arm,cap in ARMS.items():
            folder=OUT/'runs'/f'{arm}_seed{seed}';done=read(folder/'completed.json');config=read(folder/'config.json');selected=load(folder/'selected_DS1_rows.npz')['source_rows']
            assert np.array_equal(selected,np.sort(np.r_[permutation[:cap],other]))
            assert np.bincount(full['labels'][selected],minlength=2).tolist()==[cap,12910]
            if previous is not None:assert set(selected).issubset(previous)
            previous=set(selected)
            assert config['selected_rows_sha256']==digest(folder/'selected_DS1_rows.npz') and config['plan_sha256']==digest(OUT/'plan.json')
            source_version=OUT/'source_versions'/(config['source_sha256']+'.py')
            assert source_version.exists() and digest(source_version)==config['source_sha256']
            assert read(folder/'native_Keras_trainer_check.json')['passed']
            global_info=read(folder/'global_frozen.json');global_hash=digest(folder/'global_DS1.keras')
            assert global_hash==global_info['model_sha256']==done['global_sha256']
            assert global_info['updates']==done['global_updates']==1400 and done['personal_models']==22 and not done['test_selection_used']
            assert global_info['reload_verified'] and not global_info['selected_used_DS2']
            training=subset(full,selected);templates=load(folder/'training_only_templates.npz')
            for i,sym in enumerate(ORDER):
                mask=training['subtypes']==sym
                if not mask.any():mask=np.isin(training['subtypes'],[s for s in ORDER if CLASS[s]==CLASS[sym]])
                mean=training['morphology'][mask,:,0].astype('float64').mean(0) if mask.any() else np.zeros(64)
                assert np.array_equal(templates['conv1d_kernel'][:,0,i],mean[16:48].astype('float32'))
            predictions=[];validation_predictions=[];per=[]
            for rec in records:
                target=folder/'patients'/f'record{rec}';frozen=read(target/'frozen_selection.json');result=read(target/'results.json');history=read(target/'selection_history.json')
                assert len(history)==50 and frozen['selected']['epoch']==int(np.argmax([h['validation']['macro_f1_percent'] for h in history]))+1
                assert frozen['global_sha256']==result['global_sha256']==global_hash and frozen['adaptation_seconds']==600
                assert not frozen['test_used_for_selection'] and not result['test_used_for_selection'] and result['reload_verified']
                assert digest(target/'personalized.keras')==frozen['personalized_sha256']==result['personalized_sha256']
                assert frozen['plan_sha256']==digest(OUT/'plan.json')
                expected=load(PATIENTS/f'record{rec}'/'test.npz');adapt=load(PATIENTS/f'record{rec}'/'adaptation.npz');d=load(target/'test_predictions.npz')
                assert frozen['optimizer_updates']==frozen['selected']['epoch']*int(np.ceil(len(adapt['labels'])/64))
                for k in ['labels','record_ids','original_samples_360','subtypes']:assert np.array_equal(d[k],expected[k])
                assert not np.intersect1d(adapt['original_samples_360'],d['original_samples_360']).size
                assert np.all(adapt['original_samples_360']<600*360) and np.all(d['original_samples_360']>600*360)
                for k in ['probabilities','global_probabilities']:assert np.isfinite(d[k]).all() and np.allclose(d[k].sum(1),1,atol=1e-6)
                for key,pkey in [('test','probabilities'),('global_test','global_probabilities')]:
                    m=score(d['labels'],d[pkey],'binary')
                    for metric in ['accuracy_percent','balanced_accuracy_percent','macro_f1_percent']:assert abs(m[metric]-result[key][metric])<1e-10
                per.append(result);predictions.append(d)
                vd=load(target/'selection_validation_predictions.npz');validation=load(PATIENTS/f'record{rec}'/'selection_validation.npz')
                assert np.array_equal(vd['labels'],validation['labels']) and np.array_equal(vd['original_samples_360'],validation['original_samples_360'])
                assert abs(score(vd['labels'],vd['probabilities'],'binary')['macro_f1_percent']-frozen['selected']['macro_f1_percent'])<1e-10
                validation_predictions.append(vd)
                row={'arm':arm,'N_count':cap,'seed':seed,'record':rec,'selected_epochs':result['selected_epochs'],'test_examples':len(d['labels'])}
                for key,pkey in [('personalized','probabilities'),('global','global_probabilities')]:
                    m=score(d['labels'],d[pkey],'binary')
                    for metric in ['accuracy_percent','balanced_accuracy_percent','macro_f1_percent','MCC']:row[key+'_'+metric]=m[metric]
                    for i,c in enumerate(['N_only','non_N']):
                        support=int(np.sum(d['labels']==i));row[c+'_support']=support;row[key+'_'+c+'_F1']=m['per_class'][c]['f1_percent'] if support else ''
                recordrows.append(row)
            pooled={k:np.concatenate([p[k] for p in predictions]) for k in predictions[0]}
            assert np.bincount(pooled['labels'],minlength=2).tolist()==[24434,8887] and len(pooled['labels'])==33321
            assert len(np.unique(np.stack([pooled['record_ids'],pooled['original_samples_360']],axis=1),axis=0))==33321
            np.savez_compressed(folder/'pooled_test_predictions.npz',**pooled)
            personal=metrics(pooled['labels'],pooled['probabilities'],'binary');global_m=metrics(pooled['labels'],pooled['global_probabilities'],'binary')
            val_y=np.concatenate([v['labels'] for v in validation_predictions]);val_p=np.concatenate([v['probabilities'] for v in validation_predictions])
            val_metric=metrics(val_y,val_p,'binary')
            keep=pooled['record_ids']!=202;without202=metrics(pooled['labels'][keep],pooled['probabilities'][keep],'binary')
            r={'arm':arm,'seed':seed,'N_count':cap,'non_N_count':12910,'global':global_m,'personalized':personal,
              'selected_patient_validation_pooled':val_metric,'excluding202':without202,'global_sha256':global_hash,
              'patient_epoch_range':[min(p['selected_epochs'] for p in per),max(p['selected_epochs'] for p in per)]}
            write(folder/'pooled_metrics.json',r);runs.append(r)
            for phase,m in [('global',global_m),('personalized',personal)]:runrows.append({'arm':arm,'seed':seed,'N_count':cap,'non_N_count':12910,'phase':phase,**flatten(m)})
            checks.append({'arm':arm,'seed':seed,'matched1400_global_updates':True,'all_nonN_retained':True,'nested_N_subset_verified':True,
              'discarded_N_not_in_templates':True,'trainer_native_Keras_check_passed':True,'all22_personal_models_verified':True,
              'saved_weights_reload_passed':True,'validation_selection_earliest_tie_verified':True,'common33321_test_targets_verified':True})
    aggregates=[];csvrows=[]
    for arm,cap in ARMS.items():
        rr=[r for r in runs if r['arm']==arm];assert len(rr)==3
        result={'arm':arm,'label':LABELS[arm],'N_count':cap,'non_N_count':12910,'N_retained_percent':100*cap/38067,
          'N_to_non_N_ratio':cap/12910,'global_updates':1400,'equivalent_selected_dataset_passes':1400*512/(cap+12910),
          'global':mean_sd([flatten(r['global']) for r in rr]),'personalized':mean_sd([flatten(r['personalized']) for r in rr]),
          'excluding202':mean_sd([flatten(r['excluding202']) for r in rr]),
          'validation_macro_F1_mean':float(np.mean([r['selected_patient_validation_pooled']['macro_f1_percent'] for r in rr])),
          'per_seed':rr}
        aggregates.append(result)
        for phase in ['global','personalized']:
            row={k:result[k] for k in ['arm','label','N_count','non_N_count','N_retained_percent','N_to_non_N_ratio','equivalent_selected_dataset_passes']};row['phase']=phase
            for metric,stats in result[phase].items():row[metric+'_mean']=stats['mean'];row[metric+'_sample_sd']=stats['sample_sd']
            csvrows.append(row)
    baseline=aggregates[0]
    for result in aggregates:
        result['personalized_change_vs_fullN']={k:result['personalized'][k]['mean']-baseline['personalized'][k]['mean'] for k in METRICS}
        paired=[r['personalized']['macro_f1_percent']-next(b for b in baseline['per_seed'] if b['seed']==r['seed'])['personalized']['macro_f1_percent'] for r in result['per_seed']]
        result['paired_macro_F1_change_vs_fullN']={'per_seed':dict(zip(map(str,SEEDS),paired)),'mean':float(np.mean(paired)),
          'sample_sd':float(np.std(paired,ddof=1)),'seeds_improved':int(np.sum(np.asarray(paired)>1e-10))}
    summary={'test_examples':33321,'test_counts':[24434,8887],'seeds':SEEDS,'standard_deviation':'sample SD across3 seeds, not across patients',
      'arms':aggregates,'best_observed_test_macro_F1_arm':max(aggregates,key=lambda r:r['personalized']['macro_f1_percent']['mean'])['arm'],
      'best_mean_selected_patient_validation_macro_F1_arm':max(aggregates,key=lambda r:r['validation_macro_F1_mean'])['arm'],
      'selection_qualification':'Observed test ranking is descriptive, not independent final model selection; previous DS2 exposure disclosed'}
    write(OUT/'comparison_summary.json',summary);write(OUT/'verification.json',{'runs':checks,'global_models':15,'personalized_models':330,'seeds':SEEDS})
    for filename,rows in [('comparison.csv',csvrows),('per_seed_metrics.csv',runrows),('per_record_metrics.csv',recordrows)]:
        fields=list(dict.fromkeys(k for row in rows for k in row))
        with (OUT/filename).open('w',newline='',encoding='utf-8') as f:w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
    return summary

def finish(summary):
    arms=summary['arms'];plot_path=ROOT/'outputs/model6_binary_N_sampling_comparison.png'
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    x=np.arange(5);ticklabels=[f"{a['label']}\nN={a['N_count']:,}" for a in arms]
    fig,axes=plt.subplots(1,2,figsize=(14,5.2),layout='constrained')
    colors=['#007f86','#d97706','#8b3d88'];markers=['o','s','^']
    for key,label,color,marker in zip(['balanced_accuracy_percent','macro_f1_percent','non_N_F1'],['Balanced accuracy','Macro F1','Non-N F1'],colors,markers):
        means=[a['personalized'][key]['mean'] for a in arms];sd=[a['personalized'][key]['sample_sd'] for a in arms]
        axes[0].errorbar(x,means,yerr=sd,capsize=4,marker=marker,color=color,label=label,lw=1.8)
    lower=min(a['personalized'][key]['mean']-a['personalized'][key]['sample_sd'] for a in arms for key in ['balanced_accuracy_percent','macro_f1_percent','non_N_F1'])
    axes[0].set_ylim(max(0,lower-1.5),min(101,max(a['personalized'][key]['mean']+a['personalized'][key]['sample_sd'] for a in arms for key in ['balanced_accuracy_percent','macro_f1_percent','non_N_F1'])+1.5))
    axes[0].set_title('Patient-specific results after first-10-minute fine-tuning');axes[0].set_ylabel('Score (%) — mean ± sample SD, 3 seeds')
    axes[0].set_xticks(x,ticklabels,fontsize=8);axes[0].set_xlabel('Global DS1 training N:non-N ratio');axes[0].legend(fontsize=8,loc='best');axes[0].grid(axis='y',alpha=.2)
    width=.36
    for offset,phase,label,color in [(-width/2,'global','Global model only','#64748b'),(width/2,'personalized','After patient fine-tuning','#007f86')]:
        y=[a[phase]['macro_f1_percent']['mean'] for a in arms];sd=[a[phase]['macro_f1_percent']['sample_sd'] for a in arms]
        bars=axes[1].bar(x+offset,y,width,yerr=sd,capsize=3,label=label,color=color);axes[1].bar_label(bars,fmt='%.2f',padding=4,fontsize=7)
    axes[1].set_xticks(x,ticklabels,fontsize=8);axes[1].set_ylim(0,108);axes[1].set_ylabel('Macro F1 (%) — mean ± sample SD, 3 seeds');axes[1].set_title('Same 33,321 post-10-minute DS2 test beats');axes[1].legend(fontsize=8,loc='lower left');axes[1].grid(axis='y',alpha=.15)
    fig.savefig(plot_path,dpi=180);fig.savefig(OUT/'comparison.svg');plt.close(fig);shutil.copyfile(plot_path,OUT/'comparison.png')
    lines=['# Five global N-sampling models: patient-specific binary ECG comparison','',
      'Five global-training configurations were repeated with seeds 1070/1071/1072: 15 fresh global models and 330 independent DS2 patient/record adaptations. Every configuration is evaluated on the identical 33,321 post-ten-minute DS2 targets (24,434 literal N; 8,887 non-N). Results are pooled over patients within each seed, then averaged over three seeds. Standard deviations are sample SD across seeds, not across patients.','',
      '## Controlled protocol','',
      '- Binary labels remain literal annotation N versus all other beat annotations, including L/R/e/j/F/Q. Q is uncertain; non-N does not mean confirmed dangerous disease.',
      '- Global data: full DS1, combining the paper\'s original inner train and validation records. All 12,910 non-N examples are retained in every arm. Only literal N is reduced. Selection is uniform without replacement; lower-N arms are nested within larger arms separately for each seed.',
      '- Initialize fresh models for each seed. Recompute the 11 trainable matched-filter templates using this arm\'s selected DS1 examples only. Discarded N beats do not enter the templates. Other template subtypes and all non-N training examples remain available. This compares the natural selected-data training procedure, not an isolated gradient-only ablation with fixed N templates.',
      '- All global models receive exactly 1,400 full-batch-512 Adam updates at 0.001, beta1=0.9, beta2=0.999, epsilon=1e-7, unweighted categorical cross-entropy. That update count is inherited from the earlier 14-epoch full-DS1 validation-selected budget. NumPy permutations repeat and carry remainders across dataset passes. Smaller datasets are revisited more often; compare updates rather than epochs.',
      '- Keep each fixed-budget global checkpoint. No DS2 test result selects a global checkpoint, sampling cap, learning rate or class threshold.',
      '- Patient-specific stage: independent copy of the arm/seed global model for each of 22 DS2 records. First eight minutes temporarily train; minutes eight to ten select duration by validation macro F1 over 50 epochs, earliest tie. Discard the temporary model, reload the unchanged global base and refit all first ten minutes for the selected duration. Adam 0.0001, batch 64, all layers/BN trainable. All local N/non-N beats are retained.',
      '- The same seeded NumPy shuffle algorithm is used across arms. One traced TensorFlow GradientTape/Adam engine is reused only after resetting every model weight, BN statistic, Adam moment and iteration. Each global run passes a one-update native-Keras train_on_batch equivalence check. Native save/reload is verified for every global and personalized model.',
      '- Preprocessing and the original post-ten-minute partitions are unchanged, including waveform/FIR guard and adjacent RR endpoint boundary purging. Test probabilities use softmax argmax; no threshold tuning.',
      '- The full-N arm is a fresh matched-budget control. The historical 97.20% accuracy / 95.33% balanced accuracy / 96.34% macro F1 model used a different finite-batch/shuffle procedure and a single seed, so it is not substituted for this control.','',
      '## Five-model patient-specific comparison','',
      '| Global training arm | N | Non-N | N retained | Accuracy | Balanced accuracy | Macro F1 | N F1 | Non-N F1 | Non-N recall |',
      '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for a in arms:
        cells=[f"{a['personalized'][k]['mean']:.2f} ± {a['personalized'][k]['sample_sd']:.2f}" for k in ['accuracy_percent','balanced_accuracy_percent','macro_f1_percent','N_F1','non_N_F1','non_N_recall']]
        lines.append(f"| {a['label']} ({a['N_to_non_N_ratio']:.2f}:1) | {a['N_count']:,} | 12,910 | {a['N_retained_percent']:.2f}% | "+' | '.join(cells)+' |')
    lines+=['','All score cells are percentages: mean ± sample SD over three seeds. N/non-N class metrics, precision/recall, MCC, weighted F1, AP, ROC AUC, kappa and confusion matrices are retained per run.','',
      'Paired per-seed macro-F1 changes relative to the full-N control are retained in comparison_summary.json, including the number of seeds that improved; no significance claim is based on three runs alone.','',
      '## Global model before personalization','',
      '| Arm | Equivalent selected-data passes | Global accuracy | Global balanced accuracy | Global macro F1 | Personalized macro F1 |',
      '|---|---:|---:|---:|---:|---:|']
    for a in arms:
        vals=[f"{a['global'][k]['mean']:.2f} ± {a['global'][k]['sample_sd']:.2f}" for k in ['accuracy_percent','balanced_accuracy_percent','macro_f1_percent']]
        p=a['personalized']['macro_f1_percent'];lines.append(f"| {a['label']} | {a['equivalent_selected_dataset_passes']:.2f} | "+' | '.join(vals)+f" | {p['mean']:.2f} ± {p['sample_sd']:.2f} |")
    best=next(a for a in arms if a['arm']==summary['best_observed_test_macro_F1_arm']);delta=best['personalized_change_vs_fullN']
    lines+=['',f"Highest observed mean personalized test macro F1: {best['label']} (N={best['N_count']:,}), {best['personalized']['macro_f1_percent']['mean']:.2f}%. Difference versus the new full-N control: macro F1 {delta['macro_f1_percent']:+.2f} pp, balanced accuracy {delta['balanced_accuracy_percent']:+.2f} pp, non-N F1 {delta['non_N_F1']:+.2f} pp. This is a descriptive test ranking, not an independently validated deployment selection.",
      f"The arm with highest pooled selected patient-validation macro F1 averaged across seeds is {LABELS[summary['best_mean_selected_patient_validation_macro_F1_arm']]}. Those validation predictions come from the temporary first-eight-minute fit, before the final full-ten-minute refit; they do not give an independent estimate of the final model's test performance.",'',
      '## Scope and limitations','',
      'These remain supervised patient-specific experiments on previously observed DS2, not the paper\'s untouched inter-patient evaluation or ten-run average. First-ten-minute labels are required. Fine-tuning can include learning a patient\'s dominant label, especially records dominated by persistent L/R patterns.',
      'DS1 record 201 and DS2 record 202 share a subject. All full-DS1 global models include record 201. Sensitivity results excluding 202 are retained below; they do not remove the intended within-patient overlap used for local adaptation.','',
      '| Arm | Excluding202 balanced accuracy | Excluding202 macro F1 |',
      '|---|---:|---:|']
    for a in arms:
        b=a['excluding202']['balanced_accuracy_percent'];m=a['excluding202']['macro_f1_percent'];lines.append(f"| {a['label']} | {b['mean']:.2f} ± {b['sample_sd']:.2f} | {m['mean']:.2f} ± {m['sample_sd']:.2f} |")
    lines+=['','Reducing N changes class balance and data diversity. Equal global updates mean smaller datasets are reused more, rather than receiving fewer optimization steps. Patient fine-tuning remains validation-selected separately per arm/seed and can use different epoch/update counts. A higher non-N recall should be interpreted alongside N recall/precision, F1 and false positives. Three seeds provide an initial variability estimate; overlapping SDs are not themselves a formal statistical significance test.','',
      '## Interrupted worker and offline continuation','',
      'Automatic approval review blocked one worker action after an HTTPS connection to an untrusted telemetry host was detected and its possible payload was not established. The remaining workers were stopped. Completed models and original source were preserved; interrupted partial outputs were moved into per-run interrupted folders. Subsequent workers require an explicit offline flag and install a CPython audit hook before ML imports, denying IPv4/IPv6 socket creation and DNS. Guard checks confirm rejection before system calls; audit logs and source versions are retained. No machine-wide firewall setting was changed. The arithmetic training protocol is unchanged.','',
      '## Files and reproduction','',
      'comparison_summary.json contains means/SDs, all per-seed metrics and ranking qualifications. comparison.csv, per_seed_metrics.csv and per_record_metrics.csv retain exact tables. runs/ contains selected DS1 row identities, templates, global models, all 330 personalized models, validation histories, frozen selections and paired global/personalized test predictions. The plot includes error bars and a global-versus-personalized macro-F1 comparison. Raw ECG/prepared feature arrays and Python environments are not duplicated.',
      'Use the existing project with the prepared DS1 binary inputs and DS2 ten-minute partitions:','',
      '```cmd','python work\\model6_binary_global_sampling.py prepare',
      'python work\\model6_binary_global_sampling.py worker --worker 0 --workers 4 --offline',
      'python work\\model6_binary_global_sampling.py worker --worker 1 --workers 4 --offline',
      'python work\\model6_binary_global_sampling.py worker --worker 2 --workers 4 --offline',
      'python work\\model6_binary_global_sampling.py worker --worker 3 --workers 4 --offline',
      'python work\\report_model6_binary_global_sampling.py','```','',
      'Completed runs are skipped; valid frozen global models and complete patient fits can resume. Partial files are preserved before deterministic restart. All model and source hashes are checked in reporting.','']
    (OUT/'README.md').write_text('\n'.join(lines),encoding='utf-8');shutil.copyfile(OUT/'README.md',ROOT/'outputs/model6_binary_N_sampling_report.md')
    write(OUT/'runtime_environment.json',{'python':sys.version,'python_executable':sys.executable,'platform':platform.platform(),
      'packages':{n:importlib.metadata.version(n) for n in ['tensorflow','keras','numpy','scipy','scikit-learn','matplotlib']},
      'seeds':SEEDS,'worker_intra_op_threads':2,'inter_op_threads':2,'deterministic_ops':True,
      'source_sha256':{p.name:digest(p) for p in [ROOT/'work/model6_binary_global_sampling.py',ROOT/'work/model6_offline_guard.py',Path(__file__)]}})
    review=ROOT/'outputs/model6_review_log.md';text=review.read_text(encoding='utf-8');heading='## Five global N-sampling configurations with patient-specific binary adaptation';marker='## Protocol qualifications to preserve in reporting'
    if heading in text:
        before,rest=text.split(heading,1);_,after=rest.split(marker,1);text=before+marker+after
    section=[heading,'',
      'R44: user requested different runs, N reduction in global training, five-model comparison and a graph, preserving the patient-specific binary focus. Five DS1 N counts38067/25820/19365/12910/6455; nonN12910 fixed; nested without-replacement N subsets per seeds1070/1071/1072. Recomputed selected-data templates exclude discarded N. Fresh global models each receive1400 full-batch512 Adam0.001 updates; no weights or test-based checkpoint selection. Native-Keras one-step equivalence checks validate the traced trainer. Every global arm/seed undergoes22 independent first10min patient adaptations, with first8min/next2min validation-macroF1 selection followed by base reload/full10min refit. All local beats retained, Adam0.0001 batch64. Test33321 fixed post10min targets (24434 N/8887 nonN).',
      'All330 personalized models and15 globals are verified. Means and sample SD over3seeds, global-versus-personalized metrics, per-seed/per-record details and excluding202 sensitivity retained. Fresh full-N control differs from the historical finite-batch baseline; that historical result is not substituted. No claim of untouched DS2 or paper ten-run replication.',
      'An automatic approval review blocked one worker action over an untrusted telemetry connection with unspecified potential payload. Workers were stopped and partial outputs preserved. Continuation uses an explicit offline guard denying CPython IPv4/IPv6 socket creation and DNS before ML imports, verified by guard checks. Source versions and audit logs are retained; arithmetic training settings remain unchanged.','']
    for a in arms:
        p=a['personalized'];section.append(f"{a['label']}: N{a['N_count']}/nonN12910, patient-specific accuracy {p['accuracy_percent']['mean']:.2f}±{p['accuracy_percent']['sample_sd']:.2f}%, BA {p['balanced_accuracy_percent']['mean']:.2f}±{p['balanced_accuracy_percent']['sample_sd']:.2f}%, macroF1 {p['macro_f1_percent']['mean']:.2f}±{p['macro_f1_percent']['sample_sd']:.2f}%, nonN F1 {p['non_N_F1']['mean']:.2f}±{p['non_N_F1']['sample_sd']:.2f}%.")
    section+=['',f"Highest observed test mean macroF1 arm: {best['label']}; test ranking is descriptive, not independent final selection. Training-subset changes affect templates and gradients; equal updates cause different effective dataset passes. Same-subject201/202 and prior normalization assumptions remain.",
      'Evidence: model6_binary_global_sampling/README.md, plan.json, comparison_summary.json, comparison.csv, per_seed_metrics.csv, per_record_metrics.csv, verification.json, source_versions, offline guard checks/audits, every frozen global/personalized model and prediction file.','']
    text=text.replace(marker,'\n'.join(section)+'\n'+marker)
    text='\n'.join('Last updated: 22 November 2026 (IST). Current checkpoint: five matched-update global N-sampling arms compared for patient-specific binary classification over3 seeds,15 globals and330 adaptations. All post10min target identities fixed; prior results preserved. Source and offline-continuation checks documented; paper ten-run inter-patient result remains unreplicated.' if s.startswith('Last updated:') else s for s in text.splitlines())+'\n';review.write_text(text,encoding='utf-8')
    package=ROOT/'outputs/model6_binary_global_sampling_package';package.mkdir(exist_ok=True)
    for p in OUT.iterdir():
        if p.name in ['report_build.log']:continue
        if p.is_dir():shutil.copytree(p,package/p.name,ignore=shutil.ignore_patterns('*.tmp','*.pending.keras'),dirs_exist_ok=True)
        else:shutil.copyfile(p,package/p.name)
    shutil.copyfile(review,package/'model6_review_log.md');(package/'work').mkdir(exist_ok=True)
    for name in ['model6_binary_global_sampling.py','model6_offline_guard.py','report_model6_binary_global_sampling.py','model6_five_minute_transfer.py','model6_sampling_study.py','report_model6_ten_minute_transfer.py','model6_architecture.py','build_model6_keras.py','compare_model6_checkpoints.py','train_model6_step9.py']:
        shutil.copyfile(ROOT/'work'/name,package/'work'/name)
    shutil.copyfile(ROOT/'outputs/model6_ten_minute_transfer/binary/split_manifest.json',package/'DS2_ten_minute_split_manifest.json')
    shutil.copyfile(ROOT/'outputs/model6_steps1_3/paper_record_splits.json',package/'paper_record_splits.json')
    hashes=[{'file':p.relative_to(package).as_posix(),'bytes':p.stat().st_size,'sha256':digest(p)} for p in sorted(package.rglob('*')) if p.is_file() and p!=package/'checkpoint_sha256.json'];write(package/'checkpoint_sha256.json',hashes)
    archive=ROOT/'outputs/model6_binary_global_sampling.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(package.rglob('*')):
            if p.is_file():z.write(p,arcname='model6_binary_global_sampling/'+p.relative_to(package).as_posix())
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        assert all(hashlib.sha256(z.read('model6_binary_global_sampling/'+r['file'])).hexdigest()==r['sha256'] for r in hashes)
    print(json.dumps({'archive':str(archive),'bytes':archive.stat().st_size,'best_observed_test_arm':best['label'],'comparison':[{k:a[k] for k in ['arm','label','N_count','non_N_count','personalized','global']} for a in arms]},indent=2))

def main():
    summary=collect()
    finish(summary)

if __name__=='__main__':main()
