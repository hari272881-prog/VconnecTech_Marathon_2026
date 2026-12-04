"""Verify and report both predeclared first-five-minute transfer experiments."""
from pathlib import Path
import csv,json,shutil,zipfile,sys,platform,importlib.metadata
import numpy as np
from model6_five_minute_transfer import ROOT,OUT,load,read,write,digest,score,names

def main():
    summary={};csvrows=[];checks=[]
    input_checks={}
    for s in ['train','validation']:
        d=load(OUT/'binary/inputs'/f'DS1_{s}.npz');o=load(ROOT/'outputs/model6_steps6_7/model_inputs'/f'{s}.npz')
        keep=np.isin(d['subtypes'],list('NLRejASJaEV'))
        for k in ['morphology','rr_features','record_ids','original_samples_360']:assert np.array_equal(d[k][keep],o[k])
        assert np.array_equal(d['labels'],d['subtypes']!='N')
        input_checks[s]='passed exact shared-subtype morphology/RR/sample identity and literal N labels'
    write(OUT/'independent_input_checks.json',input_checks)
    for task in ['ternary','binary']:
        folder=OUT/task;manifest=read(folder/'split_manifest.json');base=read(folder/'base/completed.json')
        assert digest(folder/'base/DS1_full.keras')==base['sha256'] and base['save_reload_verified']
        assert base['class_counts']==manifest['DS1_counts'] and base['DS2_used_for_fitting'] is False
        records=[];preds=[];coverage=[]
        for r in manifest['records']:
            rec=r['record'];target=folder/'runs'/f'record{rec}'
            result=read(target/'results.json');frozen=read(target/'frozen_selection.json');hist=read(target/'selection_history.json');d=load(target/'test_predictions.npz')
            assert result['save_reload_verified'] and not result['selection_used_test'] and not frozen['selection_uses_test']
            assert digest(target/'personalized.keras')==result['adapted_sha256']==frozen['adapted_sha256']
            assert result['base_sha256']==base['sha256']==frozen['base_sha256']
            best=int(np.argmax([h['validation']['macro_f1_percent'] for h in hist]))+1
            assert len(hist)==50 and result['selected_epochs']==best==frozen['selected']['epoch']
            expected=load(folder/'inputs'/f'record{rec}'/'test.npz')
            for k in ['labels','subtypes','record_ids','original_samples_360']:assert np.array_equal(d[k],expected[k])
            adapt=load(folder/'inputs'/f'record{rec}'/'adaptation.npz')
            assert not np.intersect1d(adapt['original_samples_360'],d['original_samples_360']).size
            assert np.all(adapt['original_samples_360']<300*360) and np.all(d['original_samples_360']>300*360)
            assert r['partitions']['adaptation']['latest_feature_support_seconds']<300
            assert r['partitions']['test']['earliest_feature_support_seconds']>=300
            for mkey,pkey in [('base','base_probabilities'),('adapted','probabilities')]:
                assert np.isfinite(d[pkey]).all() and np.all(d[pkey]>=0) and np.allclose(d[pkey].sum(1),1,atol=1e-6)
                m=score(d['labels'],d[pkey],task)
                for key in ['accuracy_percent','balanced_accuracy_percent','macro_f1_percent']:assert abs(m[key]-result[mkey][key])<1e-10
            preds.append(d);records.append(result)
            coverage.append({'record':rec,'test_classes_absent_in_adaptation':result['test_classes_absent_in_adaptation']})
            row={'task':task,'record':rec,'selected_epochs':best,'adaptation_examples':len(adapt['labels']),'test_examples':len(d['labels']),
                 'test_classes_absent_in_adaptation':','.join(result['test_classes_absent_in_adaptation'])}
            for i,c in enumerate(names(task)):
                row['adaptation_'+c]=result['adaptation_counts'][i];row['test_'+c]=result['test_counts'][i]
                for key in ['base','adapted']:
                    row[key+'_'+c+'_F1_percent']=result[key]['per_class'][c]['f1_percent'] if result['test_counts'][i] else ''
            for key in ['base','adapted']:
                for metric in ['accuracy_percent','balanced_accuracy_percent','macro_f1_percent','MCC']:row[key+'_'+metric]=result[key][metric]
            csvrows.append(row)
        assert len(records)==22
        pooled={k:np.concatenate([p[k] for p in preds]) for k in preds[0]}
        assert len(np.unique(np.stack([pooled['record_ids'],pooled['original_samples_360']],axis=1),axis=0))==len(pooled['labels'])
        assert np.bincount(pooled['labels'],minlength=len(names(task))).tolist()==manifest['pooled_counts']['test']
        np.savez_compressed(folder/'pooled_test_predictions.npz',**pooled)
        result={'classes':names(task),'base':score(pooled['labels'],pooled['base_probabilities'],task),
          'adapted':score(pooled['labels'],pooled['probabilities'],task),'DS1_pretraining':base,
          'counts':manifest['pooled_counts'],'per_record':records,'class_coverage':coverage,
          'selected_epochs':{str(r['record']):r['selected_epochs'] for r in records},
          'test_subtypes':dict(zip(*[a.tolist() for a in np.unique(pooled['subtypes'],return_counts=True)]))}
        covered=[r['record'] for r in records if np.all(np.asarray(r['adaptation_counts'])>0) and np.all(np.asarray(r['test_counts'])>0)]
        eligible=np.isin(pooled['record_ids'],covered)
        result['all_class_adaptation_and_test_cohort']={'records':covered,'examples':int(eligible.sum()),
          **{key:score(pooled['labels'][eligible],pooled[pkey][eligible],task) for key,pkey in [('base','base_probabilities'),('adapted','probabilities')]}}
        result['single_class_first5minute_records']=[r['record'] for r in records if np.count_nonzero(r['adaptation_counts'])==1]
        # Record202 is a known same-subject exception in full DS1 pretraining (record201).
        keep=pooled['record_ids']!=202
        result['excluding_202_sensitivity']={key:score(pooled['labels'][keep],pooled[pkey][keep],task) for key,pkey in [('base','base_probabilities'),('adapted','probabilities')]}
        summary[task]=result;write(folder/'summary.json',result)
        checks.append({'task':task,'all_22_records_completed':True,'native_reload_all_passed':True,'base_hash_identical_for_every_record':True,
          'adaptation_test_support_disjoint':True,'selection_first5minutes_only':True,'test_never_selects_checkpoints':True,
          'all_prediction_metrics_recomputed':True,'test_examples':len(pooled['labels']),'DS1_base_epochs':base['epochs']})
    write(OUT/'summary.json',summary);write(OUT/'verification.json',checks)
    write(OUT/'runtime_environment.json',{'python':sys.version,'python_executable':sys.executable,'platform':platform.platform(),
      'packages':{n:importlib.metadata.version(n) for n in ['tensorflow','keras','numpy','scipy','scikit-learn','matplotlib']},
      'seed':1070,'intra_op_threads':2,'inter_op_threads':2,'deterministic_ops':True,
      'source_sha256':{p.name:digest(p) for p in [ROOT/'work/model6_five_minute_transfer.py',Path(__file__)]}})
    fields=list(dict.fromkeys(k for r in csvrows for k in r))
    with (OUT/'per_record_results.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(csvrows)
    lines=['# Full-DS1 pretraining and five-minute DS2 personalization','',
      'Two fixed, single-seed experiments requested by the user: original three-class Model6 and literal N-versus-non-N classification. Each uses all22 DS1 records for the final base fit and an independent copy of that base for each of22 DS2 recordings. Historical models and results are preserved.','',
      '## Protocol','',
      '1. Determine the base training duration on the original DS1 training/validation record split only. For three-class classification, reuse the previously declared validation-macro-F1 selection at seed1070: epoch36. For binary classification, run its own100-epoch selection on the same DS1 split. Replay the selected DS1 learning-rate schedule while refitting a fresh base on all DS1. This combines the original DS1 train and validation roles after selection; it does not keep an independent validation set during the full refit.',
      '2. For each DS2 record, use only its first300 seconds as labeled adaptation data. Temporarily train on the first240 seconds and select the fine-tuning epoch using seconds240–300. Search50 epochs, select maximum fixed-label macroF1, earliest tie. Neither the later-record labels nor their scores select duration, thresholds or learning rates.',
      '3. Reload the unchanged full-DS1 base and fine-tune all layers on the entire first300 seconds for that selected epoch count. The selection-stage model is discarded. Adam0.0001, batch64, unweighted categorical cross-entropy, constant learning rate. This is transfer learning; each record starts from the same base, without carrying adaptation from another DS2 record.',
      '4. Freeze/save the adapted model, then test every eligible beat after300 seconds. Require the complete centered waveform plus a conservative100-ms resampling support guard and adjacent pre/post-RR endpoints to stay within each partition. Boundary-crossing examples are excluded. Past unlabeled RR history continues across the boundary as in a streaming recorder. Both the original base and personalized model are evaluated on identical held-out targets.','',
      'The five-minute limit refers to ECG recording duration, not wall-clock training time. Adaptation needs reference labels for those first five minutes. R positions are database annotations, not a new automatic detector. Preprocessing remains the previously documented per-beat min-max derivative and normalized RR implementation.','',
      '## Task definitions','',
      '- Three-class: original AAMI N (including N/L/R/e/j), SVEB and VEB; F/Q target beats remain excluded as in the earlier Model6 experiments. Architecture has1267 parameters.',
      '- Binary: literal annotation N is class0; every other annotation flagged as a beat is class1 (non-N), including L/R/e/j/A/S/J/a/E/V/F/Q where present. Non-beat event/rhythm annotations remain excluded. All four previously paper-excluded records102/104/107/217 remain excluded. The same morphology/RR feature extractor has a new two-output softmax head:1223 parameters. A three-class AAMI checkpoint cannot simply be collapsed into this target because L/R/e/j were previously labeled normal. The binary model is trained separately with the revised labels.',
      '- Q and other uncertain annotations are counted as non-N by this literal labeling rule; this does not establish that they are clinically abnormal. Subtype counts are retained in every split manifest.','',
      '## Counts','',
      '| Task | DS1 base fit | DS2 first5min adaptation | DS2 remaining test |',
      '|---|---|---|---|']
    for task,r in summary.items():
        lines.append(f"| {task} ({'/'.join(r['classes'])}) | {' / '.join(map(str,r['DS1_pretraining']['class_counts']))} | {' / '.join(map(str,r['counts']['adaptation']))} | {' / '.join(map(str,r['counts']['test']))} |")
    lines+=['','Counts are listed in the class order shown. Endpoint and partition-boundary exclusions mean totals differ from raw annotations. All eligible N beats are retained; no class weights or undersampling.','',
      '## Pooled held-out results','',
      '| Task / model | Accuracy | Balanced accuracy | Macro F1 | Per-class F1 |','|---|---:|---:|---:|---|']
    for task,r in summary.items():
        for key,label in [('base','Full-DS1 base'),('adapted','Five-minute personalized')]:
            m=r[key];f=', '.join(f"{c}: {m['per_class'][c]['f1_percent']:.2f}%" for c in r['classes'])
            lines.append(f"| {task}: {label} | {m['accuracy_percent']:.2f}% | {m['balanced_accuracy_percent']:.2f}% | {m['macro_f1_percent']:.2f}% | {f} |")
    lines+=['','Scores pool every record’s predictions before computing metrics. Per-record counts, fixed-label macroF1 and F1 for test-supported classes are in per_record_results.csv. Per-record balanced accuracy averages recall only for true test-supported classes; pooled results contain every class. The binary task has a different label space and includes F/Q targets, so its aggregate scores cannot establish that it is a better three-class classifier.','',
      '## Interpretation and limitations','',
      'This is supervised patient-specific transfer on DS2, rather than the paper’s unadapted inter-patient protocol. The original DS2 has also been observed in earlier explicitly authorized experiments, so this is exploratory evaluation rather than a pristine final benchmark.',
      'DS1 record201 and DS2 record202 are the same subject. Because this experiment trains on full DS1, record202 now has a same-subject pretraining overlap. Both the all22-record result and a sensitivity analysis excluding202 are retained. This caveat is stronger than the original strict inner-training split, where201 was validation only.',
      'Some records lack a minority class in their first five minutes or in the one-minute selection validation window. The DS1 base can still recognize a class without local adaptation examples. Coverage is explicitly listed below; test classes are never silently removed from pooled reporting. These are one-seed results, not ten-run averages or a clinical validation.','']
    for task,r in summary.items():
        lines.append(f"- {task}: selected adaptation epochs {min(r['selected_epochs'].values())}–{max(r['selected_epochs'].values())}; base refit {r['DS1_pretraining']['epochs']} epochs. Test-present/first5min-absent class cases: "+'; '.join(f"{a['record']}: {','.join(a['test_classes_absent_in_adaptation'])}" for a in r['class_coverage'] if a['test_classes_absent_in_adaptation'])+'.')
        x=r['excluding_202_sensitivity']['adapted'];lines.append(f"  Excluding202, personalized balanced accuracy {x['balanced_accuracy_percent']:.2f}%, macroF1 {x['macro_f1_percent']:.2f}% ({x['examples']:,} targets).")
        cohort=r['all_class_adaptation_and_test_cohort'];x=cohort['adapted']
        lines.append(f"  Records with every task class present in both first5min and test: {cohort['records']}; personalized balanced accuracy {x['balanced_accuracy_percent']:.2f}%, macroF1 {x['macro_f1_percent']:.2f}% ({x['examples']:,} targets). This label-coverage subset does not replace the all-record result.")
        lines.append(f"  Single-class first5min adaptation records: {r['single_class_first5minute_records']}. In particular, literal non-N includes persistent L/R patterns, so a record can contain almost entirely non-N targets. The binary gain can include learning a patient's dominant label; it does not prove general arrhythmia recognition.")
    lines+=['','## Reproduction and outputs','',
      'summary.json retains pooled/per-record metrics and confusion matrices. Each task contains its base model, per-record personalized.keras models, first-five-minute selection histories, frozen selections, paired held-out predictions and split manifest. verification.json records the completed consistency checks. checkpoint_sha256.json fingerprints the packaged evidence. Input ECG arrays and Python environments are not duplicated.',
      'From the original project with its Step4/5 resampled_records and Step6/7 model_inputs, use the project TensorFlow Python interpreter:','',
      '```cmd','python work\\model6_five_minute_transfer.py prepare --task ternary','python work\\model6_five_minute_transfer.py pretrain --task ternary',
      'python work\\model6_five_minute_transfer.py prepare --task binary','python work\\model6_five_minute_transfer.py select --task binary',
      'python work\\model6_five_minute_transfer.py pretrain --task binary',
      'python work\\model6_five_minute_transfer.py adapt --task ternary --records 100 103 105 111 113 117 121 123 200 202 210 212 213 214 219 221 222 228 231 232 233 234',
      'python work\\model6_five_minute_transfer.py adapt --task binary --records 100 103 105 111 113 117 121 123 200 202 210 212 213 214 219 221 222 228 231 232 233 234',
      'python work\\report_model6_five_minute_transfer.py','```','',
      'Ternary base selection reads the preserved earlier seed1070 checkpoint-comparison history. The relevant frozen selection metadata and LR schedule are included under ternary/base. To reconstruct from this package without that older experiment, use the exact epochs and rates in frozen_training_plan.json. Completed record runs are skipped; incomplete nonempty runs are deliberately preserved.','']
    (OUT/'README.md').write_text('\n'.join(lines),encoding='utf-8')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(11,4.7),layout='constrained')
    for ax,(task,r) in zip(axes,summary.items()):
        labels=['Balanced accuracy','Macro F1']+r['classes'];x=np.arange(len(labels));width=.36
        for offset,key,label,color in [(-width/2,'base','DS1 base','#64748b'),(width/2,'adapted','First-5-min fine-tuning','#007f86')]:
            m=r[key];vals=[m['balanced_accuracy_percent'],m['macro_f1_percent']]+[m['per_class'][c]['f1_percent'] for c in r['classes']]
            bars=ax.bar(x+offset,vals,width,label=label,color=color);ax.bar_label(bars,fmt='%.1f',fontsize=7,padding=2)
        ax.set_xticks(x,labels,rotation=18,ha='right',fontsize=8);ax.set_ylim(0,108);ax.set_ylabel('Score (%)');ax.grid(axis='y',alpha=.15)
        ax.set_title(f"{task.capitalize()}: {r['adapted']['examples']:,} later-record test beats");ax.legend(fontsize=8,loc='lower left')
    fig.savefig(OUT/'comparison.png',dpi=160);plt.close(fig)
    review=ROOT/'outputs/model6_review_log.md';text=review.read_text(encoding='utf-8');marker='## Protocol qualifications to preserve in reporting'
    heading='## Full-DS1 base and first-five-minute DS2 fine-tuning'
    if heading in text:
        before,rest=text.split(heading,1);_,after=rest.split(marker,1);text=before+marker+after
    section=[heading,'','User changed the requested DS2 protocol from fresh60/20/20 patient models to full-DS1 pretraining and adaptation on only the first five minutes of each DS2 record. Completed earlier models are preserved; their scores are not substituted for this requested experiment. The user additionally requested literal N versus all other beat annotations.','',
      'R40: train/validation duration selection is DS1-only, followed by a fresh all-DS1 refit. Every DS2 record starts from identical full-DS1 weights. Select local epochs within the first5min (first4min train, next1min validation; max50, macroF1, earliest tie), then reload the base and refit all5min for the selected duration. Adam0.0001, batch64, all layers/BN trainable, no class weights/undersampling. Freeze before evaluating the remaining record; purge waveform/FIR/RR boundary crossings. Record201 is now gradient-trained, so DS2 record202 has direct same-subject pretraining overlap; excluding202 sensitivity is reported.',
      'R41: binary labels are literal N versus non-N, including L/R/e/j and F/Q/other beat annotations. This differs from AAMI N/SVEB/VEB and changes the output head from3 to2 classes (1267 to1223 parameters); otherwise the Model6 feature architecture is unchanged. Binary DS1 selection uses its own validation-macroF1 trajectory. Q/non-N must not be equated with a confirmed clinical abnormality.','']
    for task,r in summary.items():
        section.append(f"{task}: fullDS1 counts {r['DS1_pretraining']['class_counts']}; base refit {r['DS1_pretraining']['epochs']} epochs; first5min adaptation {r['counts']['adaptation']}; later test {r['counts']['test']}.")
        for key in ['base','adapted']:
            m=r[key];f=', '.join(f"{c} F1 {m['per_class'][c]['f1_percent']:.2f}%" for c in r['classes'])
            section.append(f"{task} {key}: accuracy {m['accuracy_percent']:.2f}%, balanced accuracy {m['balanced_accuracy_percent']:.2f}%, macroF1 {m['macro_f1_percent']:.2f}%; {f}.")
    section+=['','Both are single-seed exploratory patient-specific experiments on previously exposed DS2; neither reproduces the paper’s untouched inter-patient ten-run benchmark. Existing amplitude-normalization assumptions and annotated R positions remain. All22 paired base/adapted test predictions, native save/reload checks and validation-only selections were verified. Evidence: model6_five_minute_transfer/README.md, summary.json, per_record_results.csv, verification.json, both task manifests, frozen base plans and per-record model files.','']
    text=text.replace(marker,'\n'.join(section)+'\n'+marker)
    text='\n'.join('Last updated: 22 November 2026 (IST). Current checkpoint: full-DS1 pretraining plus first-five-minute DS2 fine-tuning completed for three-class and literal N-versus-non-N tasks. Both use22 independently adapted base copies and post-five-minute held-out tests. Prior baselines preserved; paper ten-run inter-patient result remains unreplicated.' if s.startswith('Last updated:') else s for s in text.splitlines())+'\n'
    review.write_text(text,encoding='utf-8')
    package=ROOT/'outputs/model6_five_minute_transfer_package';package.mkdir(exist_ok=True)
    for task in ['ternary','binary']:
        shutil.copytree(OUT/task,package/task,ignore=shutil.ignore_patterns('inputs','*.pending.keras','*.tmp'),dirs_exist_ok=True)
    for name in ['README.md','summary.json','per_record_results.csv','verification.json','independent_input_checks.json','runtime_environment.json','comparison.png']:shutil.copyfile(OUT/name,package/name)
    shutil.copyfile(review,package/'model6_review_log.md');(package/'work').mkdir(exist_ok=True)
    for name in ['model6_five_minute_transfer.py','report_model6_five_minute_transfer.py','model6_sampling_study.py','model6_architecture.py','build_model6_keras.py','compare_model6_checkpoints.py','train_model6_step9.py','model6_prepare_steps4_5.py','model6_prepare_steps6_7.py']:
        shutil.copyfile(ROOT/'work'/name,package/'work'/name)
    # Include complete initialization and original DS1 selection evidence required by the source.
    assets=package/'reference_assets';assets.mkdir(exist_ok=True)
    shutil.copyfile(ROOT/'outputs/model6_steps6_7/matched_filter_templates.npz',assets/'matched_filter_templates.npz')
    shutil.copyfile(ROOT/'outputs/model6_steps1_3/paper_record_splits.json',assets/'paper_record_splits.json')
    for name in ['selected_checkpoints.json','epoch_history.json']:shutil.copyfile(ROOT/'outputs/model6_checkpoint_comparison/runs/seed1070'/name,assets/name)
    checksums=[{'file':p.relative_to(package).as_posix(),'bytes':p.stat().st_size,'sha256':digest(p)} for p in sorted(package.rglob('*')) if p.is_file() and p!=package/'checkpoint_sha256.json']
    write(package/'checkpoint_sha256.json',checksums)
    archive=ROOT/'outputs/model6_five_minute_transfer.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(package.rglob('*')):
            if p.is_file():z.write(p,arcname='model6_five_minute_transfer/'+p.relative_to(package).as_posix())
    with zipfile.ZipFile(archive) as z:assert z.testzip() is None
    print(json.dumps({'archive':str(archive),'bytes':archive.stat().st_size,'checks':checks,'results':{t:{k:r[k] for k in ['base','adapted']} for t,r in summary.items()}},indent=2))

if __name__=='__main__':main()
