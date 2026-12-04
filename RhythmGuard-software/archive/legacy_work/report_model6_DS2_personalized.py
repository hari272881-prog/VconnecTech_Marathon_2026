"""Report fresh DS2 known-record models separately from held-out DS2 baselines."""
from pathlib import Path
from importlib.metadata import version
import csv
import json
import hashlib
import shutil
import zipfile
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from model6_sampling_study import ROOT,read,write,digest
from model6_checkpoint_metrics import metrics

OUT=ROOT/'outputs/model6_DS2_personalized'
manifest=read(OUT/'split_manifest.json');plan=read(OUT/'plan.json')
expected=read(ROOT/'outputs/model6_steps1_3/paper_record_splits.json')['DS2']
assert sorted(r['record'] for r in manifest['records'])==sorted(expected)
covered_ids=[r['record'] for r in manifest['records'] if r['all_three_classes_in_every_partition']]
prob=[];labels=[];records=[];samples=[];per_record=[]
for info in manifest['records']:
    rec=info['record'];folder=OUT/'runs'/f'record{rec}'
    result=read(folder/'test_results.json');fit=read(folder/'fit_summary.json');frozen=read(folder/'frozen_selection.json')
    assert result['dataset']=='DS2' and not result['selection_used_test']
    assert frozen['selection_used_test'] is False and digest(folder/'best_macro_f1.keras')==frozen['sha256']
    assert fit['reload_verified'] and fit['final_optimizer_updates']==1000
    with np.load(folder/'test_predictions.npz') as z:
        assert np.all(z['record_ids']==rec)
        prob.append(z['probabilities']);labels.append(z['labels']);records.append(z['record_ids']);samples.append(z['original_samples_360'])
    m=result['test'];per_record.append({'record':rec,'training_class_counts':result['training_class_counts'],
       'validation_class_counts':result['validation_class_counts'],'test_class_counts':[m['per_class'][c]['support'] for c in ['N','SVEB','VEB']],
       'selected_block':fit['selected']['block'],'selected_updates':fit['selected']['updates'],'test':m,
       'all3_in_every_partition':rec in covered_ids})
p=np.concatenate(prob);y=np.concatenate(labels);rec=np.concatenate(records);sample=np.concatenate(samples)
assert len(y)==10141 and np.bincount(y,minlength=3).tolist()==[9208,350,583]
pooled=metrics(y,p)
np.savez_compressed(OUT/'pooled_personalized_test_predictions.npz',probabilities=p,labels=y,record_ids=rec,original_samples_360=sample)
with np.load(OUT/'runs/shared/test_predictions.npz') as z:shared={k:z[k] for k in z.files}
shared_frozen=read(OUT/'runs/shared/frozen_selection.json')
assert digest(OUT/'runs/shared/best_macro_f1.keras')==shared_frozen['sha256']
assert read(OUT/'runs/shared/fit_summary.json')['final_optimizer_updates']==5000
lookup={(int(r),int(t)):i for i,(r,t) in enumerate(zip(shared['record_ids'],shared['original_samples_360']))}
idx=np.array([lookup[(int(r),int(t))] for r,t in zip(rec,sample)])
assert np.array_equal(shared['labels'][idx],y)
shared_all=metrics(shared['labels'],shared['probabilities'])
eligible=np.isin(rec,covered_ids)
covered=metrics(y[eligible],p[eligible]);shared_covered=metrics(y[eligible],shared['probabilities'][idx[eligible]])
coverage={};patient_class_means={}
for i,c in enumerate(['N','SVEB','VEB']):
    coverage[c]={'training_covered_records':[r['record'] for r in per_record if r['training_class_counts'][i]>0],
                 'test_covered_records':[r['record'] for r in per_record if r['test_class_counts'][i]>0],
                 'test_present_but_training_absent':[r['record'] for r in per_record if r['test_class_counts'][i]>0 and r['training_class_counts'][i]==0]}
    supported=[r for r in per_record if r['test_class_counts'][i]>0]
    patient_class_means[c]={'records':len(supported),'mean_F1_percent':float(np.mean([r['test']['per_class'][c]['f1_percent'] for r in supported]))}
sv_support=sorted([{'record':r['record'],'SVEB_test_examples':r['test_class_counts'][1]} for r in per_record],key=lambda r:r['SVEB_test_examples'],reverse=True)
summary={'dataset':'DS2 known-patient chronological partitions; not held-out inter-patient DS2',
   'seed':1070,'personalized_models':22,'test_examples':len(y),'class_counts':[9208,350,583],
   'personalized_pooled':pooled,'shared_intra_patient':shared_all,
   'covered_subset_records':covered_ids,'covered_subset_examples':int(eligible.sum()),
   'covered_subset_personalized':covered,'covered_subset_shared':shared_covered,
   'class_coverage':coverage,'per_record_supported_class_F1_means':patient_class_means,
   'SVEB_test_support_by_record':sv_support,'per_record':per_record,'selection_used_test':False}
write(OUT/'summary.json',summary)
write(OUT/'runtime_environment.json',{'packages':{name:version(name) for name in ['tensorflow','keras','numpy','scikit-learn','scipy']},
       'seed':1070,'threads_per_worker':2,'worker_count':3,'source_input_sha256':digest(ROOT/'outputs/model6_steps6_7/model_inputs/test.npz')})
with (OUT/'per_record_results.csv').open('w',newline='',encoding='utf-8') as stream:
    fields=['record','train_N','train_SVEB','train_VEB','val_N','val_SVEB','val_VEB','test_N','test_SVEB','test_VEB',
            'selected_block','accuracy_percent','balanced_accuracy_supported_classes_percent','fixed_3class_macro_f1_percent','N_F1','SVEB_F1','VEB_F1']
    writer=csv.DictWriter(stream,fields);writer.writeheader()
    for r in per_record:
        m=r['test'];row={'record':r['record'],'selected_block':r['selected_block'],'accuracy_percent':m['accuracy_percent'],
             'balanced_accuracy_supported_classes_percent':m['balanced_accuracy_supported_classes_percent'],
             'fixed_3class_macro_f1_percent':m['macro_f1_percent']}
        for prefix,key in [('train','training_class_counts'),('val','validation_class_counts'),('test','test_class_counts')]:
            for i,c in enumerate(['N','SVEB','VEB']):row[prefix+'_'+c]=r[key][i]
        for c in ['N','SVEB','VEB']:row[c+'_F1']=m['per_class'][c]['f1_percent'] if m['per_class'][c]['support'] else None
        writer.writerow(row)

lines=['# DS2 patient-specific experiment','',
'This experiment uses DS2 for training/validation/testing within each record, following the user\'s explicit request. It is a known-patient chronological experiment, not the previous DS1-to-held-out-DS2 inter-patient evaluation. Earlier model files and results remain preserved.','',
'## Protocol','',
'- All 22 DS2 records: '+', '.join(map(str,expected))+'.',
'- First60% recording time trains, next20% validates, last20% tests.',
'- Beats whose waveform or adjacent pre/post-RR context crosses a partition boundary are removed. Boundary checks also confirm a conservative resampling-support margin.',
'- Past unlabeled RR history can carry across boundaries, as in streaming use. No future labels enter training or template computation.',
'- One fresh model per record; no previous DS1 or DS2 trained model weights are reused.',
'- Templates use the model\'s training portion only. Missing subtypes fall back to the training super-class mean; classes absent from training start with zero templates.',
'- Original Model6 architecture (1,267 parameters), existing min-max/difference preprocessing, no class weights or N undersampling.',
'- Personal models: 100 reporting blocks x10 updates =1,000 updates; shared control: 100 x50 =5,000 updates. Both retain the previous Adam/LR schedule and batch512.',
'- Checkpoint: highest validation macro F1 over fixed N/SVEB/VEB labels; earliest ties. Selected model hashes are frozen before loading held-out tail files.',
'- One initialization/shuffle seed1070. This is not a ten-run paper average.','',
'## Class counts after boundary purging','',
'| Partition | N | SVEB | VEB | Total |','|---|---:|---:|---:|---:|']
for name,counts in manifest['pooled_class_counts'].items():lines.append(f"| {name} | {counts[0]:,} | {counts[1]:,} | {counts[2]:,} | {sum(counts):,} |")
lines+=['','## Held-out later20% results','',
'Scores are computed from pooled predictions across all22 record-specific models, rather than averaging F1 scores from single-class records. The shared control uses exactly the same held-out beat identities.','',
'| Model / cohort | Accuracy | Balanced accuracy | Macro F1 | N F1 | SVEB F1 | VEB F1 |',
'|---|---:|---:|---:|---:|---:|---:|']
for label,m in [('Separate per-record models, all22',pooled),('Shared intra-patient control, same test beats',shared_all),
                ('Separate models, all-class coverage subset',covered),('Shared control, same all-class subset',shared_covered)]:
    lines.append(f"| {label} | {m['accuracy_percent']:.2f}% | {m['balanced_accuracy_percent']:.2f}% | {m['macro_f1_percent']:.2f}% | {m['N_f1_percent']:.2f}% | {m['SVEB_f1_percent']:.2f}% | {m['VEB_f1_percent']:.2f}% |")
lines+=['',f"The support-defined all-class subset comprises records {covered_ids}, {int(eligible.sum()):,} test beats. It was identified by label coverage, not model performance. It must not replace the all-record result.",'',
'## Coverage and interpretation','']
for c in ['N','SVEB','VEB']:
    info=coverage[c];pm=patient_class_means[c]
    lines.append(f"- {c}: {len(info['training_covered_records'])} records contain training examples; {len(info['test_covered_records'])} contain test examples. Test-present/train-absent records: {info['test_present_but_training_absent']}. Mean per-record F1 over test-supported records: {pm['mean_F1_percent']:.2f}% ({pm['records']} records).")
top=sv_support[0]
lines+=['',f"SVEB concentration: record {top['record']} supplies {top['SVEB_test_examples']} of350 test SVEB beats ({100*top['SVEB_test_examples']/350:.2f}%). Pooled class F1 and the per-record supported-class F1 mean answer different questions; both are retained.",
'Per-record raw fixed-three-class macro F1 includes zeros for absent classes. Unsupported per-class F1 cells are blank in the CSV. Per-record balanced accuracy uses the explicitly supported-class field. Primary pooled results contain all three classes and use ordinary mean recall.',
'Known-patient scores cannot establish performance on new patients. The per-record and shared controls also use different per-model update budgets, so this is not a compute-matched causal study of personalization alone.',
'No change to the paper-reproduction protocol is inferred from these results. The original amplitude-normalization assumptions and annotation-based R peaks remain in use.','',
'## Artifacts and reproduction','',
'summary.json contains pooled and per-record metrics, confusion matrices and coverage. per_record_results.csv lists every record and its train/validation/test support. runs/ contains selected native .keras models, histories, templates and held-out predictions. split_manifest.json and boundary_checks.json document the partitions.',
'In a fresh original-project copy containing the prepared Step6/7 inputs, run:','',
'```cmd',
'python work\\model6_personalized_study.py prepare --dataset DS2',
'python work\\model6_personalized_study.py train --dataset DS2',
'python work\\report_model6_DS2_personalized.py',
'```','',
'Completed model results are preserved; incomplete nonempty directories require explicit preservation before restart. Full input arrays and Python environments are not duplicated in the package.','']
(OUT/'README.md').write_text('\n'.join(lines),encoding='utf-8')

fig,axes=plt.subplots(1,2,figsize=(12,4.5),layout='constrained')
names=['N','SVEB','VEB'];x=np.arange(3);width=.35
for offset,m,label,color in [(-width/2,pooled,'Per-record','#007f86'),(width/2,shared_all,'Shared intra-patient','#d97706')]:
    axes[0].bar(x+offset,[m[c+'_f1_percent'] for c in names],width,label=label,color=color)
axes[0].set_xticks(x,names);axes[0].set(title='DS2 known-patient held-out class F1',ylabel='F1 (%)',ylim=(0,100));axes[0].legend(fontsize=8)
for offset,m,label,color in [(-width/2,pooled,'Per-record','#007f86'),(width/2,shared_all,'Shared intra-patient','#d97706')]:
    axes[1].bar(np.arange(3)+offset,[m[k] for k in ['accuracy_percent','balanced_accuracy_percent','macro_f1_percent']],width,label=label,color=color)
axes[1].set_xticks(x,['Accuracy','Balanced accuracy','Macro F1']);axes[1].set(title='Same later20% test beats: 10,141',ylabel='Score (%)',ylim=(0,100))
for ax in axes:ax.grid(axis='y',alpha=.15)
fig.savefig(OUT/'DS2_personalized_comparison.png',dpi=150);plt.close(fig)

review=ROOT/'outputs/model6_review_log.md';text=review.read_text(encoding='utf-8')
heading='## DS2 patient-specific chronological experiment';marker='## Protocol qualifications to preserve in reporting'
if heading in text:
    before,rest=text.split(heading,1);_,after=rest.split(marker,1);text=before+marker+after
section=[heading,'',
'User explicitly authorized patient-specific training on DS2. All22 records were split chronologically60/20/20 with waveform/pre-post-RR boundary purging; this repurposes DS2 as a known-patient training/validation/test dataset and is distinct from the prior inter-patient held-out DS2 evaluation.',
'Twenty-two fresh individual models and one shared intra-patient control were trained. All template fitting used training portions only; no previous trained weights were reused. Seed1070, no weighting or undersampling, existing min-max/difference inputs, Model6 topology and Adam/LR schedule. Per-record budget1000 updates; shared budget5000. Validation macro F1 alone selected checkpoints before held-out tail evaluation.','',
'Counts N/SVEB/VEB: train26,268/1,052/1,928; validation8,665/432/700; held-out test9,208/350/583 (10,141 total).','',
f"Separate-model pooled test: accuracy {pooled['accuracy_percent']:.2f}%, balanced accuracy {pooled['balanced_accuracy_percent']:.2f}%, macro F1 {pooled['macro_f1_percent']:.2f}%, N F1 {pooled['N_f1_percent']:.2f}%, SVEB F1 {pooled['SVEB_f1_percent']:.2f}%, VEB F1 {pooled['VEB_f1_percent']:.2f}%.",
f"Shared intra-patient control on identical test beats: accuracy {shared_all['accuracy_percent']:.2f}%, balanced accuracy {shared_all['balanced_accuracy_percent']:.2f}%, macro F1 {shared_all['macro_f1_percent']:.2f}%, N F1 {shared_all['N_f1_percent']:.2f}%, SVEB F1 {shared_all['SVEB_f1_percent']:.2f}%, VEB F1 {shared_all['VEB_f1_percent']:.2f}%.",
f"All-class coverage subset {covered_ids} ({int(eligible.sum())} test beats) reported separately. Record{top['record']} contributes{top['SVEB_test_examples']}/350 test SVEB examples; per-record support and class-specific F1 means are also reported to expose concentration.",
'R40: this experiment is not a paper DS1-to-DS2 reproduction or evidence of unseen-patient generalization. Different update budgets, missing-class coverage, single-seed scope and original preprocessing assumptions remain explicit. All older runs and test results are preserved.',
'Evidence: model6_DS2_personalized/README.md, summary.json, per_record_results.csv, plan.json, split_manifest.json, boundary_checks.json, per-model frozen selections/templates, native models and stored predictions.','']
text=text.replace(marker,'\n'.join(section)+'\n'+marker)
text='\n'.join('Last updated: 22 November 2026 (IST). Current checkpoint: original baseline and prior exploratory studies preserved. Fresh DS2 known-patient chronological study completed with22 personalized models and a shared control. DS2 training in this study is explicitly separate from the earlier inter-patient held-out evaluation; the paper\'s ten-run fixed-protocol result remains unreplicated.' if line.startswith('Last updated:') else line for line in text.splitlines())+'\n'
review.write_text(text,encoding='utf-8')

package=ROOT/'outputs/model6_DS2_personalized_package';package.mkdir(exist_ok=True)
for p0 in OUT.iterdir():
    if p0.name in ['inputs','report_build.log']:continue
    if p0.is_dir():shutil.copytree(p0,package/p0.name,dirs_exist_ok=True,ignore=shutil.ignore_patterns('*.tmp','*.pending.keras'))
    else:shutil.copyfile(p0,package/p0.name)
(package/'work').mkdir(exist_ok=True)
for name in ['model6_personalized_study.py','model6_sampling_study.py','report_model6_DS2_personalized.py','train_model6_step9.py',
             'model6_architecture.py','model6_checkpoint_metrics.py','build_model6_keras.py','compare_model6_checkpoints.py']:
    shutil.copyfile(ROOT/'work'/name,package/'work'/name)
shutil.copyfile(review,package/'model6_review_log.md')
checks=[]
for p0 in sorted(package.rglob('*')):
    if p0.is_file() and p0.name!='checkpoint_sha256.json':checks.append({'file':p0.relative_to(package).as_posix(),'bytes':p0.stat().st_size,'sha256':digest(p0)})
write(package/'checkpoint_sha256.json',checks)
archive=ROOT/'outputs/model6_DS2_personalized.zip'
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
    for p0 in sorted(package.rglob('*')):
        if p0.is_file():z.write(p0,arcname='model6_DS2_personalized/'+p0.relative_to(package).as_posix())
with zipfile.ZipFile(archive) as z:assert z.testzip() is None
print(json.dumps({'pooled_personalized':pooled,'shared_intra_patient':shared_all,'coverage':coverage,'archive':str(archive),'bytes':archive.stat().st_size},indent=2))
