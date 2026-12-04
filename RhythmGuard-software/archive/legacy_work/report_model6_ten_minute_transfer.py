"""Verify paired 5/10-minute transfer results on identical post-10-minute targets."""
from pathlib import Path
import csv,json,shutil,zipfile,sys,platform,importlib.metadata
import numpy as np
from sklearn.metrics import f1_score,balanced_accuracy_score,cohen_kappa_score,average_precision_score,roc_auc_score
from model6_five_minute_transfer import ROOT,load,read,write,digest,score,names

OLD=ROOT/'outputs/model6_five_minute_transfer'
OUT=ROOT/'outputs/model6_ten_minute_transfer'

def metrics(y,p,task):
    m=score(y,p,task);pred=p.argmax(1)
    m['weighted_f1_percent']=float(100*f1_score(y,pred,average='weighted',zero_division=0))
    m['macro_precision_percent']=float(np.mean([v['precision_percent'] for v in m['per_class'].values()]))
    m['macro_recall_percent']=float(np.mean([v['recall_percent'] for v in m['per_class'].values()]))
    m['cohen_kappa']=float(cohen_kappa_score(y,pred))
    m['crossentropy_loss']=float(-np.log(np.maximum(p[np.arange(len(y)),y],1e-15)).astype('float64').mean())
    for i,c in enumerate(names(task)):
        t=y==i
        m['per_class'][c]['average_precision_percent']=float(100*average_precision_score(t,p[:,i])) if t.any() else None
        m['per_class'][c]['ROC_AUC_percent']=float(100*roc_auc_score(t,p[:,i])) if t.any() and (~t).any() else None
    assert abs(m['balanced_accuracy_percent']-100*balanced_accuracy_score(y,pred))<1e-9
    assert abs(m['macro_f1_percent']-100*f1_score(y,pred,labels=np.arange(len(names(task))),average='macro',zero_division=0))<1e-9
    return m

def main():
    summary={};rows=[];audit=[];classrows=[]
    for task in ['ternary','binary']:
        folder=OUT/task;manifest=read(folder/'split_manifest.json');records=[];predictions=[]
        base_hash=digest(folder/'base/DS1_full.keras')
        assert base_hash==digest(OLD/task/'base/DS1_full.keras')==read(folder/'base/reuse.json')['sha256']
        for r in manifest['records']:
            rec=r['record'];target=folder/'runs'/f'record{rec}';oldtarget=OLD/task/'runs'/f'record{rec}'
            new=read(target/'results.json');frozen=read(target/'frozen_selection.json');oldf=read(oldtarget/'frozen_selection.json')
            assert new['save_reload_verified'] and not new['selection_used_test'] and not frozen['selection_uses_test']
            assert frozen['base_sha256']==new['base_sha256']==oldf['base_sha256']==base_hash
            assert frozen['adaptation_seconds']==600 and oldf['adaptation_seconds']==300
            assert digest(target/'personalized.keras')==new['adapted_sha256']==frozen['adapted_sha256']
            assert digest(oldtarget/'personalized.keras')==oldf['adapted_sha256']
            history=read(target/'selection_history.json');best=int(np.argmax([h['validation']['macro_f1_percent'] for h in history]))+1
            assert len(history)==50 and best==new['selected_epochs']==frozen['selected']['epoch']
            assert frozen['plan_sha256']==digest(folder/'plan.json')
            ten=load(target/'test_predictions.npz');five=load(oldtarget/'test_predictions.npz');expected=load(folder/'inputs'/f'record{rec}'/'test.npz')
            a=load(folder/'inputs'/f'record{rec}'/'adaptation.npz');a5=load(OLD/task/'inputs'/f'record{rec}'/'adaptation.npz')
            # Identity alignment, not equal-length truncation or random resampling.
            assert np.all(np.diff(five['original_samples_360'])>0)
            indices=np.searchsorted(five['original_samples_360'],ten['original_samples_360'])
            assert indices.max()<len(five['labels'])
            for k in ['labels','subtypes','record_ids','original_samples_360']:
                assert np.array_equal(five[k][indices],ten[k]) and np.array_equal(ten[k],expected[k])
            assert np.allclose(five['base_probabilities'][indices],ten['base_probabilities'],atol=2e-6,rtol=2e-6)
            assert np.array_equal(five['base_probabilities'][indices].argmax(1),ten['base_probabilities'].argmax(1))
            assert not np.intersect1d(a['original_samples_360'],ten['original_samples_360']).size
            assert not np.intersect1d(a5['original_samples_360'],ten['original_samples_360']).size
            assert np.all(a['original_samples_360']<600*360) and np.all(ten['original_samples_360']>600*360)
            assert r['partitions']['adaptation']['latest_feature_support_seconds']<600
            assert r['partitions']['test']['earliest_feature_support_seconds']>=600
            assert r['partitions']['selection_train']['latest_feature_support_seconds']<480
            assert r['partitions']['selection_validation']['earliest_feature_support_seconds']>=480
            assert r['partitions']['selection_validation']['latest_feature_support_seconds']<600
            paired={k:ten[k] for k in ['labels','subtypes','record_ids','original_samples_360']}
            paired.update(base_probabilities=ten['base_probabilities'],five_minute_probabilities=five['probabilities'][indices],ten_minute_probabilities=ten['probabilities'])
            for k in ['base_probabilities','five_minute_probabilities','ten_minute_probabilities']:
                assert np.isfinite(paired[k]).all() and np.all(paired[k]>=0) and np.allclose(paired[k].sum(1),1,atol=1e-6)
            np.savez_compressed(target/'paired_post10min_predictions.npz',**paired);predictions.append(paired)
            per={'record':rec,'test_counts':np.bincount(paired['labels'],minlength=len(names(task))).tolist(),
              'adaptation_counts_5min':np.bincount(a5['labels'],minlength=len(names(task))).tolist(),
              'adaptation_counts_10min':np.bincount(a['labels'],minlength=len(names(task))).tolist(),
              'selected_epochs_5min':oldf['selected']['epoch'],'selected_epochs_10min':best,
              'updates_5min':oldf['optimizer_updates'],'updates_10min':frozen['optimizer_updates']}
            for label,key in [('DS1_base','base_probabilities'),('5min','five_minute_probabilities'),('10min','ten_minute_probabilities')]:
                # The common helper uses fixed-label macro-F1, supported-label BA for single-class record tails.
                per[label]=score(paired['labels'],paired[key],task)
                row={'task':task,'record':rec,'adaptation':label,'test_examples':len(paired['labels']),
                  'selected_epochs':per.get('selected_epochs_'+label,''),'optimizer_updates':per.get('updates_'+label,'')}
                for metric in ['accuracy_percent','balanced_accuracy_percent','macro_f1_percent','MCC']:row[metric]=per[label][metric]
                for i,c in enumerate(names(task)):
                    row[c+'_test_support']=per['test_counts'][i]
                    row[c+'_F1_percent']=per[label]['per_class'][c]['f1_percent'] if per['test_counts'][i] else ''
                rows.append(row)
            per['change_10min_minus_5min']={k:per['10min'][k]-per['5min'][k] for k in ['accuracy_percent','balanced_accuracy_percent','macro_f1_percent','MCC']}
            records.append(per)
        assert len(records)==22
        pooled={k:np.concatenate([p[k] for p in predictions]) for k in predictions[0]}
        assert len(np.unique(np.stack([pooled['record_ids'],pooled['original_samples_360']],axis=1),axis=0))==len(pooled['labels'])
        assert np.bincount(pooled['labels'],minlength=len(names(task))).tolist()==manifest['pooled_counts']['test']
        np.savez_compressed(folder/'pooled_paired_post10min_predictions.npz',**pooled)
        result={'classes':names(task),'test_counts':manifest['pooled_counts']['test'],'adaptation_counts_10min':manifest['pooled_counts']['adaptation'],
          'adaptation_counts_5min':read(OLD/task/'split_manifest.json')['pooled_counts']['adaptation'],
          'base_sha256':base_hash,'DS1_base_metadata':read(folder/'base/completed.json'),'per_record':records}
        for label,key in [('DS1_base','base_probabilities'),('5min','five_minute_probabilities'),('10min','ten_minute_probabilities')]:
            result[label]=metrics(pooled['labels'],pooled[key],task)
            for c,v in result[label]['per_class'].items():classrows.append({'task':task,'adaptation':label,'class':c,**v})
        result['change_10min_minus_5min']={k:result['10min'][k]-result['5min'][k] for k in ['accuracy_percent','balanced_accuracy_percent','macro_f1_percent','weighted_f1_percent','MCC']}
        changes=np.array([r['change_10min_minus_5min']['macro_f1_percent'] for r in records])
        result['per_record_macro_F1_changes']={'improved':int((changes>1e-10).sum()),'declined':int((changes< -1e-10).sum()),'unchanged':int((abs(changes)<=1e-10).sum())}
        keep=pooled['record_ids']!=202
        result['excluding_record202']={label:metrics(pooled['labels'][keep],pooled[key][keep],task) for label,key in [('5min','five_minute_probabilities'),('10min','ten_minute_probabilities')]}
        # Same label-coverage cohort for both durations; no performance-based patient selection.
        cohort=[r['record'] for r in records if np.all(np.asarray(r['adaptation_counts_5min'])>0) and np.all(np.asarray(r['adaptation_counts_10min'])>0) and np.all(np.asarray(r['test_counts'])>0)]
        keep=np.isin(pooled['record_ids'],cohort)
        result['all_class_adaptation_and_test_cohort']={'records':cohort,'examples':int(keep.sum()),
          **{label:metrics(pooled['labels'][keep],pooled[key][keep],task) for label,key in [('5min','five_minute_probabilities'),('10min','ten_minute_probabilities')]}}
        result['single_class_adaptation_records']={label:[r['record'] for r in records if np.count_nonzero(r['adaptation_counts_'+label])==1] for label in ['5min','10min']}
        result['historical_5min_original_post5min_test']=read(OLD/task/'summary.json')['adapted']
        summary[task]=result;write(folder/'duration_comparison.json',result)
        audit.append({'task':task,'records':22,'same_DS1_model_bytes_for_both_durations':True,'old_models_unchanged':True,
          'five_and_ten_minute_predictions_aligned_by_record_and_sample':True,'same_test_labels_and_counts':True,
          'no_adaptation_or_selection_targets_after_600_seconds':True,'whole_waveform_FIR_guard_RR_boundaries_checked':True,
          'native_reload_checks_all_passed':True,'selection_only_validation_macro_F1_earliest_tie':True,
          'all_probabilities_finite_and_normalized':True,'pooled_metrics_crosschecked_with_sklearn':True})
    write(OUT/'duration_comparison.json',summary);write(OUT/'verification.json',audit)
    for filename,data in [('per_record_duration_comparison.csv',rows),('per_class_metrics.csv',classrows)]:
        fields=list(dict.fromkeys(k for r in data for k in r))
        with (OUT/filename).open('w',newline='',encoding='utf-8') as f:w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(data)
    write(OUT/'runtime_environment.json',{'python':sys.version,'python_executable':sys.executable,'platform':platform.platform(),
      'packages':{n:importlib.metadata.version(n) for n in ['tensorflow','keras','numpy','scipy','scikit-learn','matplotlib']},'seed':1070,
      'source_sha256':{p.name:digest(p) for p in [ROOT/'work/model6_five_minute_transfer.py',ROOT/'work/model6_ten_minute_transfer.py',Path(__file__)]}})
    lines=['# Three-class versus binary: five- and ten-minute DS2 personalization','',
      'The ten-minute experiment reuses the byte-identical full-DS1 base models from the five-minute experiment. It trains 22 independent patient/record copies per task. The primary duration comparison evaluates every model on identical post-ten-minute beat identities within each task. Earlier post-five-minute scores remain historical results, not the baseline for computing duration gains.','',
      '## Task definitions','',
      '| Property | Three-class | Binary |','|---|---|---|',
      '| Outputs | AAMI N / SVEB / VEB | Literal annotation N / all other beat annotations |',
      '| L, R, e, j labels | Included in AAMI N | Included in non-N |',
      '| F/Q target beats | Excluded | Included as non-N; Q is uncertain, not confirmed abnormality |',
      '| Parameters | 1,267 | 1,223 |',
      '| DS1 final training examples | 50,555 | 50,977 |',
      '| DS1 base-fit epochs | 36 | 14 |',
      '| Useful output | Distinguishes ventricular and supraventricular beat categories | Flags literal non-N morphology/rhythm beat types without subtype |','',
      'These are different label definitions, not merely a three-class softmax collapsed to two classes. Binary macro F1 and balanced accuracy average over two classes, and three-class metrics average over three. Higher binary scores do not establish better performance at the three-class task. Neither task classifies every possible arrhythmia, and annotated reference R peaks are still used.','',
      '## Fixed protocol','',
      '- Both durations start each patient from the same saved DS1 base weights, including BN statistics. No DS1 retraining or base reselection occurred for ten minutes.',
      '- Five minutes: first four minutes for temporary training, minute four to five for validation; select epoch by fixed-label validation macro F1; discard that model and reload/refit the base on all first five minutes.',
      '- Ten minutes: first eight minutes for temporary training, minute eight to ten for validation; select epoch by the same rule; discard that model and reload/refit the base on all first ten minutes.',
      '- Both use a 50-epoch selection cap, earliest tie, all layers/BN trainable, Adam 0.0001, batch 64, unweighted categorical cross-entropy and no N undersampling. The larger dataset and independently selected epochs can change optimizer-update counts; this is not a compute-matched comparison.',
      '- Test after ten minutes only. Purge targets whose centered waveform plus a conservative 100-ms FIR support guard or pre/post-RR endpoints cross a partition boundary. Past unlabeled RR history continues. Post-RR still requires the next R peak.',
      '- The five-minute models are preserved and their stored predictions are matched by record ID and original 360-Hz sample index. All later-test metrics are recomputed after matching. No test-based threshold, epoch or LR tuning.',
      '- Supervised personalization requires labeled adaptation beats. Single seed 1070, previously exposed DS2; this remains exploratory known-patient evaluation rather than the paper\'s ten-run inter-patient protocol.','',
      '## Adaptation and common-test counts','',
      '| Task / class order | First 5 minutes | First 10 minutes | Common post-10-minute test |',
      '|---|---|---|---|']
    for task,r in summary.items():lines.append(f"| {task}: {' / '.join(r['classes'])} | {' / '.join(map(str,r['adaptation_counts_5min']))} | {' / '.join(map(str,r['adaptation_counts_10min']))} | {' / '.join(map(str,r['test_counts']))} |")
    lines+=['','## Primary duration comparison','',
      '| Task | Adaptation | Test beats | Accuracy | Balanced accuracy | Macro F1 | Weighted F1 | MCC |',
      '|---|---|---:|---:|---:|---:|---:|---:|']
    for task,r in summary.items():
        for label in ['DS1_base','5min','10min']:
            m=r[label];lines.append(f"| {task} | {label} | {m['examples']:,} | {m['accuracy_percent']:.2f}% | {m['balanced_accuracy_percent']:.2f}% | {m['macro_f1_percent']:.2f}% | {m['weighted_f1_percent']:.2f}% | {m['MCC']:.4f} |")
        d=r['change_10min_minus_5min'];lines.append(f"| {task} change | 10min minus 5min | Same targets | {d['accuracy_percent']:+.2f} pp | {d['balanced_accuracy_percent']:+.2f} pp | {d['macro_f1_percent']:+.2f} pp | {d['weighted_f1_percent']:+.2f} pp | {d['MCC']:+.4f} |")
    lines+=['','## Class metrics on the common test','',
      '| Task | Class | Support | 5min precision | 5min recall | 5min F1 | 10min precision | 10min recall | 10min F1 |',
      '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for task,r in summary.items():
        for c in r['classes']:
            a=r['5min']['per_class'][c];b=r['10min']['per_class'][c]
            lines.append(f"| {task} | {c} | {a['support']:,} | {a['precision_percent']:.2f}% | {a['recall_percent']:.2f}% | {a['f1_percent']:.2f}% | {b['precision_percent']:.2f}% | {b['recall_percent']:.2f}% | {b['f1_percent']:.2f}% |")
    lines+=['','Average precision, one-vs-rest ROC AUC, weighted F1, macro precision/recall, Cohen kappa, cross-entropy and confusion matrices are available in duration_comparison.json and per_class_metrics.csv. AP is the non-interpolated ranking metric; classification uses unchanged softmax argmax. Per-record CSV leaves unsupported class F1 blank; fixed-label per-record macro F1 includes zero for missing classes, while per-record balanced accuracy averages true-supported recalls. All pooled task test sets contain every task class.','',
      '## Record coverage and same-subject exception','',
      'Full-DS1 pretraining includes record 201, whose subject also supplies DS2 record 202. This pretraining overlap is explicitly retained to follow the requested full-DS1 protocol. Sensitivity results excluding 202 are reported for both durations.','']
    for task,r in summary.items():
        change=r['per_record_macro_F1_changes'];cohort=r['all_class_adaptation_and_test_cohort']
        lines.append(f"- {task}: per-record macro F1 improved for {change['improved']} records, declined for {change['declined']}, tied for {change['unchanged']}. This is descriptive, not a reason to retain only improved records.")
        lines.append(f"  Single-class adaptation records: 5min {r['single_class_adaptation_records']['5min']}; 10min {r['single_class_adaptation_records']['10min']}. Persistent L/R can make literal binary non-N dominate a record; personalization can include learning that dominant label.")
        for label in ['5min','10min']:
            m=r['excluding_record202'][label];lines.append(f"  Excluding202 {label}: BA {m['balanced_accuracy_percent']:.2f}%, macro F1 {m['macro_f1_percent']:.2f}% ({m['examples']:,} test beats).")
        lines.append(f"  Shared all-class first5min/first10min/test coverage cohort: {cohort['records']} ({cohort['examples']:,} beats).")
        for label in ['5min','10min']:
            m=cohort[label];lines.append(f"  Coverage cohort {label}: BA {m['balanced_accuracy_percent']:.2f}%, macro F1 {m['macro_f1_percent']:.2f}%. Label-based cohort does not replace all-record results.")
    lines+=['','## Earlier five-minute scores on their original longer test tails','',
      'These use the post-five-minute test population and must not be subtracted from the new post-ten-minute scores to estimate the benefit of more adaptation.','',
      '| Task | Original test beats | Accuracy | Balanced accuracy | Macro F1 |','|---|---:|---:|---:|---:|']
    for task,r in summary.items():
        m=r['historical_5min_original_post5min_test'];lines.append(f"| {task} | {m['examples']:,} | {m['accuracy_percent']:.2f}% | {m['balanced_accuracy_percent']:.2f}% | {m['macro_f1_percent']:.2f}% |")
    lines+=['','## Artifacts and reproduction','',
      'The package contains both DS1 bases, all 44 new personalized models, full selection histories, frozen selections, paired 5/10-minute predictions, record/class CSV tables, source code and verification hashes. Earlier five-minute models and full-tail evidence remain in the original five-minute package; the paired five-minute predictions needed for this comparison are included here. Raw/prepared ECG arrays and Python environments are not duplicated.',
      'In the existing project with the prior five-minute study and Step4/5 plus Step6/7 inputs, run:','',
      '```cmd','python work\\model6_ten_minute_transfer.py prepare --task ternary','python work\\model6_ten_minute_transfer.py reuse-base --task ternary',
      'python work\\model6_ten_minute_transfer.py prepare --task binary','python work\\model6_ten_minute_transfer.py reuse-base --task binary',
      'python work\\model6_ten_minute_transfer.py adapt --task ternary','python work\\model6_ten_minute_transfer.py adapt --task binary',
      'python work\\report_model6_ten_minute_transfer.py','```','']
    (OUT/'README.md').write_text('\n'.join(lines),encoding='utf-8')
    shutil.copyfile(OUT/'README.md',ROOT/'outputs/model6_5_vs_10_minute_comparison.md')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(12,4.6),layout='constrained')
    for ax,(task,r) in zip(axes,summary.items()):
        labels=['Balanced accuracy','Macro F1']+r['classes'];x=np.arange(len(labels));w=.36
        for offset,label,color in [(-w/2,'5min','#64748b'),(w/2,'10min','#007f86')]:
            m=r[label];values=[m['balanced_accuracy_percent'],m['macro_f1_percent']]+[m['per_class'][c]['f1_percent'] for c in r['classes']]
            bars=ax.bar(x+offset,values,w,label=label,color=color);ax.bar_label(bars,fmt='%.1f',fontsize=7,padding=2)
        ax.set_xticks(x,labels,rotation=18,ha='right',fontsize=8);ax.set_ylim(0,108);ax.set_ylabel('Score (%)');ax.grid(axis='y',alpha=.15)
        ax.set_title(f"{task.capitalize()}: same {r['10min']['examples']:,} post-10min targets");ax.legend(fontsize=8,loc='lower left')
    fig.savefig(OUT/'duration_comparison.png',dpi=150);plt.close(fig)
    review=ROOT/'outputs/model6_review_log.md';text=review.read_text(encoding='utf-8');marker='## Protocol qualifications to preserve in reporting';heading='## Ten-minute adaptation and matched five-minute comparison'
    if heading in text:
        before,rest=text.split(heading,1);_,after=rest.split(marker,1);text=before+marker+after
    section=[heading,'',
      'R42: user requested comparing three-class versus literal N/non-N tasks and increasing supervised DS2 adaptation from first5 to first10 minutes. Reused the byte-identical full-DS1 base per task. New44 record models use first8min temporary training and next2min validation, max50 epochs, macroF1 earliest tie; reload base and refit all10min for selected epochs. Adam0.0001, batch64, all layers/BN, unweighted; no undersampling or test-based tuning. Larger adaptation sets can increase update counts; this is not compute-matched.',
      'All duration comparisons use identical post10min held-out beat identities within each task. The five-minute predictions were aligned by record and original sample index; older post5min scores are reported separately. Whole waveform/FIR guard and pre/post-RR boundary purging is preserved. Prior DS2 exposure and full-DS1 201/202 same-subject overlap remain disclosed.','']
    for task,r in summary.items():
        section.append(f"{task}: first10min adaptation counts {r['adaptation_counts_10min']}; common post10min test counts {r['test_counts']}.")
        for label in ['5min','10min']:
            m=r[label];fs=', '.join(f"{c} F1 {m['per_class'][c]['f1_percent']:.2f}%" for c in r['classes'])
            section.append(f"{task} {label}: accuracy {m['accuracy_percent']:.2f}%, BA {m['balanced_accuracy_percent']:.2f}%, macroF1 {m['macro_f1_percent']:.2f}%; {fs}.")
    section+=['','The binary label space includes L/R/e/j and F/Q as non-N, whereas AAMI three-class N includes L/R/e/j and excludes F/Q targets. Therefore higher binary aggregate scores do not prove better three-class classification. Single-seed known-patient evaluation; no claim of paper-protocol reproduction. Per-record outcomes, class coverage, same-subject exclusion sensitivity and all model/partition checks are retained.',
      'Evidence: model6_ten_minute_transfer/README.md, duration_comparison.json, per_record_duration_comparison.csv, per_class_metrics.csv, verification.json, split/base manifests and all frozen native models/predictions.','']
    text=text.replace(marker,'\n'.join(section)+'\n'+marker)
    text='\n'.join('Last updated: 22 November 2026 (IST). Current checkpoint: 5-versus-10-minute supervised DS2 personalization compared on identical post10min targets for three-class and literal N/non-N tasks. Full-DS1 bases and prior results preserved; 44 new ten-minute adapted models verified. Single-seed exploratory results; paper ten-run inter-patient result remains unreplicated.' if s.startswith('Last updated:') else s for s in text.splitlines())+'\n'
    review.write_text(text,encoding='utf-8')
    package=ROOT/'outputs/model6_ten_minute_transfer_package';package.mkdir(exist_ok=True)
    for task in ['ternary','binary']:shutil.copytree(OUT/task,package/task,ignore=shutil.ignore_patterns('inputs','*.pending.keras','*.tmp'),dirs_exist_ok=True)
    for name in ['README.md','duration_comparison.json','per_record_duration_comparison.csv','per_class_metrics.csv','verification.json','runtime_environment.json','duration_comparison.png']:shutil.copyfile(OUT/name,package/name)
    shutil.copyfile(review,package/'model6_review_log.md');(package/'work').mkdir(exist_ok=True)
    for name in ['model6_five_minute_transfer.py','model6_ten_minute_transfer.py','report_model6_ten_minute_transfer.py','model6_sampling_study.py','model6_architecture.py','build_model6_keras.py','compare_model6_checkpoints.py','train_model6_step9.py','model6_prepare_steps4_5.py','model6_prepare_steps6_7.py']:
        shutil.copyfile(ROOT/'work'/name,package/'work'/name)
    assets=package/'reference_assets';assets.mkdir(exist_ok=True)
    for task in ['ternary','binary']:
        for name in ['plan.json','split_manifest.json','summary.json']:shutil.copyfile(OLD/task/name,assets/(task+'_5min_'+name))
    shutil.copyfile(ROOT/'outputs/model6_steps1_3/paper_record_splits.json',assets/'paper_record_splits.json')
    checks=[{'file':p.relative_to(package).as_posix(),'bytes':p.stat().st_size,'sha256':digest(p)} for p in sorted(package.rglob('*')) if p.is_file() and p!=package/'checkpoint_sha256.json']
    write(package/'checkpoint_sha256.json',checks)
    archive=ROOT/'outputs/model6_ten_minute_transfer.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(package.rglob('*')):
            if p.is_file():z.write(p,arcname='model6_ten_minute_transfer/'+p.relative_to(package).as_posix())
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        import hashlib
        assert all(hashlib.sha256(z.read('model6_ten_minute_transfer/'+r['file'])).hexdigest()==r['sha256'] for r in checks)
    print(json.dumps({'archive':str(archive),'bytes':archive.stat().st_size,'comparison':{t:{k:r[k] for k in ['5min','10min','change_10min_minus_5min']} for t,r in summary.items()}},indent=2))

if __name__=='__main__':main()
