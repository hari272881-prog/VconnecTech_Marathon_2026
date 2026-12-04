"""Verify and package fresh shared-model random-beat intra-patient experiments."""
from pathlib import Path
import csv,json,shutil,zipfile,hashlib,sys,platform,importlib.metadata
import numpy as np
from model6_pooled_intrapatient import ROOT,OUT,load,read,write,digest,ORDER,CLASS,names,score
from report_model6_ten_minute_transfer import metrics

def main():
    manifest=read(OUT/'split_manifest.json');plan=read(OUT/'split_plan.json');assignment=load(OUT/'shared_split_assignments.npz')
    summary={};classrows=[];recordrows=[];checks=[];data={}
    for task in ['ternary','binary']:
        data[task]={s:load(OUT/task/'inputs'/f'{s}.npz') for s in ['train','validation','test']}
        sets={s:set(zip(d['record_ids'].tolist(),d['original_samples_360'].tolist())) for s,d in data[task].items()}
        for a,b in [('train','validation'),('train','test'),('validation','test')]:assert not (sets[a]&sets[b])
        assert len(set.union(*sets.values()))==sum(len(v) for v in sets.values())
        assert all(len(np.unique(d['record_ids']))==44 for d in data[task].values())
        folder=OUT/task/'run';result=read(folder/'results.json');frozen=read(folder/'frozen_selection.json');history=read(folder/'history.json');config=read(folder/'run_config.json')
        assert config['previous_model_weights_used'] is False and not config['test_loaded']
        assert config['plan_sha256']==frozen['plan_sha256']==digest(OUT/'split_plan.json')
        assert config['training_input_sha256']==digest(OUT/task/'inputs/train.npz')
        assert config['validation_input_sha256']==digest(OUT/task/'inputs/validation.npz')
        assert config['source_sha256']==digest(ROOT/'work/model6_pooled_intrapatient.py')
        assert result['epochs_completed']==len(history)==100 and result['save_reload_verified']
        assert not frozen['test_used_for_selection'] and not result['test_used_for_selection']
        best=int(np.argmax([h['validation']['macro_f1_percent'] for h in history]))+1
        assert best==frozen['selected']['epoch']==result['selected']['epoch']
        assert digest(folder/'best_macro_f1.keras')==frozen['model_sha256']==result['model_sha256']
        training=data[task]['train'];templates=load(folder/'training_only_templates.npz')
        for i,symbol in enumerate(ORDER):
            mask=training['subtypes']==symbol
            if not mask.any():mask=np.isin(training['subtypes'],[s for s in ORDER if CLASS[s]==CLASS[symbol]])
            mean=training['morphology'][mask,:,0].astype('float64').mean(0) if mask.any() else np.zeros(64)
            assert np.array_equal(templates['conv1d_kernel'][:,0,i],mean[16:48].astype('float32'))
        d=load(folder/'test_predictions.npz');test=data[task]['test']
        for k in ['labels','record_ids','original_samples_360','subtypes']:assert np.array_equal(d[k],test[k])
        assert np.isfinite(d['probabilities']).all() and np.allclose(d['probabilities'].sum(1),1,atol=1e-6)
        m=metrics(d['labels'],d['probabilities'],task)
        for k in ['accuracy_percent','balanced_accuracy_percent','macro_f1_percent']:assert abs(m[k]-result['test'][k])<1e-10
        for c,v in m['per_class'].items():classrows.append({'task':task,'class':c,**v})
        per=[]
        for rec in np.unique(d['record_ids']):
            mask=d['record_ids']==rec;r=score(d['labels'][mask],d['probabilities'][mask],task)
            support=np.bincount(d['labels'][mask],minlength=len(names(task)))
            row={'task':task,'record':int(rec),'test_examples':int(mask.sum()),**{k:r[k] for k in ['accuracy_percent','balanced_accuracy_percent','macro_f1_percent','MCC']}}
            for i,c in enumerate(names(task)):
                row[c+'_test_support']=int(support[i]);row[c+'_F1_percent']=r['per_class'][c]['f1_percent'] if support[i] else ''
            per.append({'record':int(rec),'test':r});recordrows.append(row)
        summary[task]={'classes':names(task),'split_counts':{s:manifest['tasks'][task][s]['class_counts'] for s in ['train','validation','test']},
          'selected_epoch':best,'epochs_completed':100,'test':m,'per_record':per,'parameters':config['parameters'],
          'model_sha256':result['model_sha256'],'elapsed_seconds':result['elapsed_seconds']}
        checks.append({'task':task,'44_records_in_each_partition':True,'target_identities_disjoint':True,
          'templates_independently_recomputed_from_training_only':True,'no_previous_trained_weights':True,
          '100_complete_epochs':True,'validation_macroF1_earliest_tie_verified':True,'model_hash_and_native_reload_verified':True,
          'test_predictions_identity_and_metrics_verified':True,'all_probabilities_finite_normalized':True})
    # Verify that each target shared by both label spaces has the same split and features.
    for s in ['train','validation','test']:
        a=data['ternary'][s];b=data['binary'][s];keep=np.isin(b['subtypes'],ORDER)
        for k in ['record_ids','original_samples_360','subtypes','morphology','rr_features']:assert np.array_equal(a[k],b[k][keep])
        assert np.array_equal(b['labels'],b['subtypes']!='N')
        assert np.array_equal(a['labels'],[CLASS[str(symbol)] for symbol in a['subtypes']])
    write(OUT/'summary.json',summary);write(OUT/'verification.json',{'checks':checks,'shared_beat_assignment_and_features_verified':True,
      'label_mappings_verified':True,'temporal_purging_performed':False,'random_beat_context_sharing_disclosed':True})
    for filename,rows in [('per_class_metrics.csv',classrows),('per_record_results.csv',recordrows)]:
        fields=list(dict.fromkeys(k for row in rows for k in row))
        with (OUT/filename).open('w',newline='',encoding='utf-8') as f:w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
    write(OUT/'runtime_environment.json',{'python':sys.version,'python_executable':sys.executable,'platform':platform.platform(),
      'packages':{n:importlib.metadata.version(n) for n in ['tensorflow','keras','numpy','scipy','scikit-learn','matplotlib']},
      'seed':1070,'intra_op_threads':3,'inter_op_threads':2,'deterministic_ops':True,
      'source_sha256':{p.name:digest(p) for p in [ROOT/'work/model6_pooled_intrapatient.py',Path(__file__)]}})
    lines=['# Pooled intra-patient Model 6: three-class and literal N/non-N','',
      'User requested an additional intra-patient experiment after supervised DS1-to-DS2 personalization. This report uses one shared model per task, trained from scratch on pooled DS1+DS2 beats. All 44 selected recordings contribute distinct target beats to training, validation and test. These are different test populations and training tasks from the previous first-5/10-minute transfer experiments.','',
      '## Exact protocol','',
      '- Data: the same 44 MIT-BIH records selected by the paper; records 102/104/107/217 remain excluded. Original DS1/DS2 roles are deliberately replaced by a within-record beat split. Record 201/202 same-subject identity remains; patient independence is not the goal here.',
      '- Split seed 1070. Shuffle targets separately within each record and original beat subtype. Allocate floor(80%) to training, with a minimum of one; floor(10%) to validation; all remaining targets to test. Therefore totals are approximately 80/10/10, with integer rounding. A singleton subtype in a record is training-only. All shared beat identities have identical assignments in both tasks; F/Q are filtered only for the three-class task.',
      '- Three-class labels: AAMI N={N,L,R,e,j}; SVEB={A,S,J,a}; VEB={E,V}. Binary labels: literal N only versus every other beat annotation, including L/R/e/j and F/Q. Non-beat rhythm/event markers are excluded. Q is unclassifiable, so non-N is not equivalent to confirmed clinical abnormality.',
      '- Fresh weights for each task; no previous trained checkpoint or DS1 base is reused. The 11 morphology templates are averaged from this task\'s training subtype examples only. Missing subtype uses its training AAMI superclass mean; an entirely absent superclass uses zeros. These are initial trainable convolution filters, not fixed filters.',
      '- Preserve previous morphology/RR conventions: 128 Hz, 64 samples, midpoint clipping/edge padding, per-beat min-max [-1,1], unscaled backward difference; four RR ratios normalized by past 80/400 interval means. Database R annotations remain in use.',
      '- Train 100 finite-dataset epochs, Adam initially 0.001, batch 512, categorical cross-entropy, no class weights/undersampling. ReduceLROnPlateau on validation loss: factor 0.5, patience 5, min_delta 1e-4, min_lr 1e-6. Early stopping disabled for a common 100-epoch search budget.',
      '- Select the highest validation macro-F1 checkpoint, earliest tie. Freeze saved model hash and selection before loading held-out test labels in the training process. Reload native .keras and verify validation score; compute test metrics with unchanged softmax argmax.','',
      '## Split counts','',
      '| Task / class order | Training | Validation | Test |','|---|---|---|---|']
    for task,r in summary.items():lines.append(f"| {task}: {' / '.join(r['classes'])} | {' / '.join(map(str,r['split_counts']['train']))} | {' / '.join(map(str,r['split_counts']['validation']))} | {' / '.join(map(str,r['split_counts']['test']))} |")
    lines+=['','## Pooled held-out metrics','',
      '| Task | Test examples | Accuracy | Balanced accuracy | Macro F1 | Weighted F1 | MCC | Selected epoch |',
      '|---|---:|---:|---:|---:|---:|---:|---:|']
    for task,r in summary.items():
        m=r['test'];lines.append(f"| {task} | {m['examples']:,} | {m['accuracy_percent']:.2f}% | {m['balanced_accuracy_percent']:.2f}% | {m['macro_f1_percent']:.2f}% | {m['weighted_f1_percent']:.2f}% | {m['MCC']:.4f} | {r['selected_epoch']} |")
    lines+=['','## Class metrics','',
      '| Task | Class | Support | Precision | Recall | F1 | Average precision | ROC AUC |',
      '|---|---|---:|---:|---:|---:|---:|---:|']
    for task,r in summary.items():
        for c,m in r['test']['per_class'].items():lines.append(f"| {task} | {c} | {m['support']:,} | {m['precision_percent']:.2f}% | {m['recall_percent']:.2f}% | {m['f1_percent']:.2f}% | {m['average_precision_percent']:.2f}% | {m['ROC_AUC_percent']:.2f}% |")
    lines+=['','Balanced accuracy is mean class recall; macro F1 is the unweighted mean class F1. They are different metrics. AP is non-interpolated one-versus-rest average precision, not a changed class threshold. Confusion matrices, macro precision/recall, weighted F1, MCC, Cohen kappa and cross-entropy are stored in summary.json. Per-record metrics and class counts are in per_record_results.csv; unsupported class F1 cells are blank.','',
      '## Interpretation and limitations','',
      'This is a known-patient random-beat interpolation benchmark. Distinct target identities are disjoint, but patients and nearby signal/RR context can appear across partitions; there is no temporal block purging. No validation/test labels fit the templates or model gradients, but this does not make the benchmark patient-independent or remove correlated context. Chronological future-record testing is a different experiment.',
      'The three-class and binary tasks retain their different label definitions. Binary non-N includes L/R/e/j, which are in AAMI N for the three-class model, and includes F/Q targets absent from the three-class task. Their aggregate metrics should not be treated as a direct ranking for the same clinical question.',
      'The test population differs from both original DS1-to-DS2 evaluation and first-5/10-minute adaptation studies. Do not subtract scores across those experiments to claim a controlled improvement. The existing dataset has been used in earlier explicitly authorized studies; this is exploratory single-seed evaluation, not a pristine external benchmark or clinical validation.',
      'Grouping L/R/e/j into AAMI N does not establish that a patient is healthy. Literal non-N likewise does not measure danger or treatment need. The model predicts annotation categories.','',
      '## Reproduction and evidence','',
      'The package contains split assignments and group counts, training-only template arrays/manifests, initial and selected native models, every validation epoch, frozen selections, held-out predictions, pooled/class/record metrics, code and verification hashes. Prepared ECG arrays and Python environments are not duplicated. Use the original project with its Step4/5 resampled_records and project TensorFlow environment.','',
      '```cmd','python work\\model6_pooled_intrapatient.py prepare','python work\\model6_pooled_intrapatient.py train --task ternary','python work\\model6_pooled_intrapatient.py train --task binary','python work\\report_model6_pooled_intrapatient.py','```','',
      'Nonempty prepared/run directories are preserved; reruns require an explicit new output location or preservation of incomplete evidence.','']
    (OUT/'README.md').write_text('\n'.join(lines),encoding='utf-8');shutil.copyfile(OUT/'README.md',ROOT/'outputs/model6_pooled_intrapatient_report.md')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(11.5,4.7),layout='constrained')
    for ax,(task,r) in zip(axes,summary.items()):
        m=r['test'];labels=['Accuracy','Balanced accuracy','Macro F1']+r['classes'];values=[m['accuracy_percent'],m['balanced_accuracy_percent'],m['macro_f1_percent']]+[m['per_class'][c]['f1_percent'] for c in r['classes']]
        bars=ax.bar(range(len(labels)),values,color=['#64748b']*3+['#007f86']*len(r['classes']));ax.bar_label(bars,fmt='%.2f',fontsize=7,padding=2)
        ax.set_xticks(range(len(labels)),labels,rotation=20,ha='right',fontsize=8);ax.set_ylim(0,108);ax.set_ylabel('Score (%)');ax.grid(axis='y',alpha=.15);ax.set_title(f"{task.capitalize()}: {m['examples']:,} random held-out beats")
    fig.savefig(OUT/'pooled_intrapatient_metrics.png',dpi=150);plt.close(fig)
    review=ROOT/'outputs/model6_review_log.md';text=review.read_text(encoding='utf-8');heading='## Fresh pooled intra-patient random-beat benchmark';marker='## Protocol qualifications to preserve in reporting'
    if heading in text:
        before,rest=text.split(heading,1);_,after=rest.split(marker,1);text=before+marker+after
    section=[heading,'',
      'R43: user requested intra-patient metrics for both tasks. Interpreted and stated as one fresh shared model per task on all44 selected DS1+DS2 records, approximate80/10/10 shuffled within record/subtype. Every record participates in all partitions; singleton strata train-only. Same raw beat assignment across label spaces; three-class excludes F/Q after assignment. Templates use training labels/examples only; no previous learned weights. Adam0.001, batch512, unweighted CE,100 epochs, existing loss-based LR reduction; validation-macroF1 earliest-tie checkpoint frozen before test access.',
      'Targets are disjoint but patients and neighboring ECG/RR context are shared; no temporal purging. This is interpolation, not chronological transfer, unseen-patient generalization or paper-protocol reproduction. All prior datasets/results remain preserved; previous test exposure is disclosed.','']
    for task,r in summary.items():
        m=r['test'];f=', '.join(f"{c} F1 {m['per_class'][c]['f1_percent']:.2f}%" for c in r['classes'])
        section.append(f"{task}: train/validation/test counts {r['split_counts']}; selected epoch {r['selected_epoch']}/100; test accuracy {m['accuracy_percent']:.2f}%, BA {m['balanced_accuracy_percent']:.2f}%, macroF1 {m['macro_f1_percent']:.2f}%; {f}.")
    section+=['','Binary is literal N/non-N, including L/R/e/j/F/Q; three-class AAMI N includes L/R/e/j. Neither target means healthy/dangerous. Fresh train-only templates, source/input/model hashes, disjoint target identities, shared cross-task split/features and recomputed test metrics were verified.',
      'Evidence: model6_pooled_intrapatient/README.md, split_plan.json, shared_split_assignments.npz, split_manifest.json, summary.json, per-class/per-record CSVs, verification.json, both initial/selected native models and histories.','']
    text=text.replace(marker,'\n'.join(section)+'\n'+marker)
    text='\n'.join('Last updated: 22 November 2026 (IST). Current checkpoint: fresh pooled intra-patient three-class and literal N/non-N benchmarks completed with training-only templates and within-record random80/10/10 target splits. Prior chronological adaptation and inter-patient results preserved. Single-seed exploratory interpolation; paper ten-run result remains unreplicated.' if s.startswith('Last updated:') else s for s in text.splitlines())+'\n';review.write_text(text,encoding='utf-8')
    package=ROOT/'outputs/model6_pooled_intrapatient_package';package.mkdir(exist_ok=True)
    for task in ['ternary','binary']:shutil.copytree(OUT/task,package/task,ignore=shutil.ignore_patterns('inputs','*.tmp','*.pending.keras'),dirs_exist_ok=True)
    for name in ['README.md','summary.json','per_class_metrics.csv','per_record_results.csv','verification.json','runtime_environment.json','pooled_intrapatient_metrics.png','split_plan.json','split_manifest.json','shared_split_assignments.npz']:shutil.copyfile(OUT/name,package/name)
    shutil.copyfile(review,package/'model6_review_log.md');(package/'work').mkdir(exist_ok=True)
    for name in ['model6_pooled_intrapatient.py','report_model6_pooled_intrapatient.py','model6_five_minute_transfer.py','report_model6_ten_minute_transfer.py','model6_sampling_study.py','model6_architecture.py','build_model6_keras.py','compare_model6_checkpoints.py','train_model6_step9.py','model6_prepare_steps4_5.py','model6_prepare_steps6_7.py']:
        shutil.copyfile(ROOT/'work'/name,package/'work'/name)
    shutil.copyfile(ROOT/'outputs/model6_steps1_3/paper_record_splits.json',package/'paper_record_splits.json')
    hashes=[{'file':p.relative_to(package).as_posix(),'bytes':p.stat().st_size,'sha256':digest(p)} for p in sorted(package.rglob('*')) if p.is_file() and p!=package/'checkpoint_sha256.json'];write(package/'checkpoint_sha256.json',hashes)
    archive=ROOT/'outputs/model6_pooled_intrapatient.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(package.rglob('*')):
            if p.is_file():z.write(p,arcname='model6_pooled_intrapatient/'+p.relative_to(package).as_posix())
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        assert all(hashlib.sha256(z.read('model6_pooled_intrapatient/'+r['file'])).hexdigest()==r['sha256'] for r in hashes)
    print(json.dumps({'archive':str(archive),'bytes':archive.stat().st_size,'results':{t:{'selected_epoch':r['selected_epoch'],'test':r['test']} for t,r in summary.items()}},indent=2))

if __name__=='__main__':main()
