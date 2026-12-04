"""Report split/count evidence and distinct sampling/personalization experiments."""
from pathlib import Path
import csv
import hashlib
import json
import shutil
import zipfile
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from model6_sampling_study import ROOT,OUT,read,write,digest
from model6_checkpoint_metrics import metrics

sampling=read(OUT/'sampling_DS2_results.json')
assert sampling['selection_used_DS2'] is False
assert sampling['selection_manifest_sha256']==digest(OUT/'sampling_frozen_selection.json')
summary=[]
for arm in ['all_N','N_1234','N_149']:
    rows=[r for r in sampling['results'] if r['arm']==arm]
    assert len(rows)==3
    keys=['accuracy_percent','balanced_accuracy_percent','macro_f1_percent','SVEB_f1_percent','VEB_f1_percent','MCC']
    item={'arm':arm,'training_class_counts':rows[0]['class_counts'],'seeds':[r['seed'] for r in rows],
          'selected_blocks':[r['selected']['block'] for r in rows],
          'DS2':{key:{'mean':float(np.mean([r['DS2'][key] for r in rows])),
                      'sample_std':float(np.std([r['DS2'][key] for r in rows],ddof=1))} for key in keys}}
    for cls in ['N','SVEB','VEB']:
        for key in ['precision_percent','recall_percent','f1_percent']:
            item['DS2'][cls+'_'+key]={'mean':float(np.mean([r['DS2']['per_class'][cls][key] for r in rows])),
                                     'sample_std':float(np.std([r['DS2']['per_class'][cls][key] for r in rows],ddof=1))}
    summary.append(item)
write(OUT/'sampling_summary.json',summary)

personal=OUT/'personalized';split=read(personal/'split_manifest.json')
all3=[r['record'] for r in split['records'] if r['all_three_classes_in_every_partition']]
prob=[];labels=[];records=[];times=[];per_record=[]
for r in split['records']:
    rec=r['record'];folder=personal/'runs'/f'record{rec}'
    result=read(folder/'test_results.json');frozen=read(folder/'frozen_selection.json')
    assert not result['selection_used_test'] and not result['DS2_used']
    assert digest(folder/'best_macro_f1.keras')==frozen['sha256']
    with np.load(folder/'test_predictions.npz') as z:
        assert np.all(z['record_ids']==rec)
        prob.append(z['probabilities']);labels.append(z['labels']);records.append(z['record_ids']);times.append(z['original_samples_360'])
    per_record.append({'record':rec,'train_counts':result['training_class_counts'],'validation_counts':result['validation_class_counts'],
                       'test':result['test'],'all3_partitions':rec in all3})
p=np.concatenate(prob);y=np.concatenate(labels);rec=np.concatenate(records);t=np.concatenate(times)
assert len(y)==10156 and np.bincount(y,minlength=3).tolist()==[9003,281,872]
pooled=metrics(y,p);eligible=np.isin(rec,all3)
covered=metrics(y[eligible],p[eligible])
with np.load(personal/'runs/shared/test_predictions.npz') as z:shared={k:z[k] for k in z.files}
lookup={(int(r),int(sample)):i for i,(r,sample) in enumerate(zip(shared['record_ids'],shared['original_samples_360']))}
indices=np.array([lookup[(int(r),int(sample))] for r,sample in zip(rec,t)])
assert np.array_equal(shared['labels'][indices],y)
shared_all=metrics(shared['labels'],shared['probabilities'])
shared_covered=metrics(y[eligible],shared['probabilities'][indices[eligible]])
coverage={}
for cls,i in [('N',0),('SVEB',1),('VEB',2)]:
    absent=[r['record'] for r in split['records'] if r['partitions'][0]['class_counts'][i]==0 and r['partitions'][2]['class_counts'][i]>0]
    coverage[cls]={'test_class_present_but_training_class_absent_records':absent}
personal_summary={'test_population':'chronological held-out tails of 22 DS1 records; not DS2',
                  'test_examples':len(y),'all3_record_ids':all3,'all3_subset_examples':int(eligible.sum()),
                  'separate_models_pooled':pooled,'shared_intra_patient':shared_all,
                  'all3_subset_separate_models':covered,'all3_subset_shared_model':shared_covered,
                  'coverage':coverage,'per_record':per_record,'models':22,'seed':1070}
write(OUT/'personalized_summary.json',personal_summary)
cross_record=read(personal/'cross_record_201_202_results.json')
assert cross_record['selection_used_record202'] is False
np.savez_compressed(personal/'pooled_test_predictions.npz',probabilities=p,labels=y,record_ids=rec,original_samples_360=t)

counts=read(OUT/'paper_and_implementation_counts.json')
lines=['# Model 6: split/count audit, normal-beat sampling and patient-specific tests','',
'These are separate experiments. Sampling retains the original record-based train/validation split and evaluates on DS2. Personalized and shared intra-patient models use chronological held-out tails within DS1 records; their test population differs from DS2. No result is presented as an exact reproduction of the paper.','',
'## What the paper reports','',
'Table 2 reports full DS1: N=45,866; SVEB=944; VEB=3,788; F=415; Q=8; total=51,021. For three-class Model 6, dropping F/Q leaves 50,598. Section 5.3 divides DS1 again: records below 200 train weights, other DS1 records validate. The separate inner-split class counts are not published.','',
'The paper discusses undersampling as background, but Section 5.1 describes its chosen imbalance method as class weighting. Table 4 marks Model 6 class weighting NOT SET. It does not report a reduced-N sampling rule or sampled N count. Therefore there is no documented basis to assert that the authors trained Model 6 on an undersampled N set. Their actual unpublished implementation cannot be reconstructed from that absence alone.','',
'| Population | N | SVEB | VEB | Three-class total |','|---|---:|---:|---:|---:|']
for label,c in [('Paper full DS1 pool',counts['DS1']),('Derived strict training, before endpoint exclusions',counts['train']),('Derived validation, before endpoint exclusions',counts['validation'])]:
    lines.append(f"| {label} | {c['N']:,} | {c['SVEB']:,} | {c['VEB']:,} | {c['N']+c['SVEB']+c['VEB']:,} |")
for key,label in [('train','Our processed weight-training set'),('validation','Our processed validation set')]:
    c=counts['processed'][key];lines.append(f"| {label} | {c[0]:,} | {c[1]:,} | {c[2]:,} | {sum(c):,} |")
lines+=['',
'The derived inner counts come from our matching annotation export and the explicit record rule. They are not additional counts printed by the author. In particular, 944 SVEB is the full DS1 pool; only 149 fall in the strict inner-training records. Section 6.1 also mentions more than 50k training examples, leaving final fitting scope ambiguous; an all-DS1 weight refit must not be assumed as fact.','',
'## Normal-beat reduction: matched-update comparison','',
'Only unique normal training examples were reduced. Every arm retains all 149 SVEB and 1,234 VEB examples; no class weights are applied. Selection is a fixed random subset per seed. Initial all-DS1 templates are held unchanged across sampling arms, including their previously disclosed validation participation.',
'All conditions receive 5,000 optimizer updates (100 reporting blocks x50 updates) with full batches of 512 drawn by repeating and reshuffling the selected set. Reporting blocks are not full-data epochs for undersampled conditions. Holding updates fixed avoids giving smaller datasets less optimization, but means minority examples are revisited more often. This is a modified training recipe, not a sampling policy stated in the paper.',
'The matched-update all-N control is rerun rather than substituting an older baseline with different batching. Checkpoints maximize validation macro F1. All nine selections are frozen before their DS2 evaluation. DS2 had already been examined in the earlier user-authorized checkpoint study, so these are exploratory benchmark results, not a fresh untouched final test.','',
'| Training counts N / SVEB / VEB | DS2 accuracy | Balanced accuracy | Macro F1 | N F1 | SVEB F1 | VEB F1 |',
'|---|---:|---:|---:|---:|---:|---:|']
for s in summary:
    m=s['DS2'];lines.append(f"| {' / '.join(map(str,s['training_class_counts']))} | {m['accuracy_percent']['mean']:.2f}% | {m['balanced_accuracy_percent']['mean']:.2f}% | {m['macro_f1_percent']['mean']:.2f}% | {m['N_f1_percent']['mean']:.2f}% | {m['SVEB_f1_percent']['mean']:.2f}% | {m['VEB_f1_percent']['mean']:.2f}% |")
lines+=['',
'Values are means across seeds 1070/1071/1072. Sampling_summary.json includes sample SD, precision/recall, selected blocks and exact counts. DS2 support is unchanged: N=44,218; SVEB=1,836; VEB=3,219; total=49,273.',
'Neither reduced-N arm is fully balanced: N=149 makes N and SVEB equal, while VEB remains 1,234. The N=1,234 arm balances N with VEB, while SVEB remains 149.','',
'The N=149 arm improves minority recall and balanced accuracy, but SVEB precision remains low and accuracy decreases. Report both precision and recall rather than treating recovered SVEB detection as a complete solution.',
f"N=149 mean SVEB precision={summary[2]['DS2']['SVEB_precision_percent']['mean']:.2f}%, recall={summary[2]['DS2']['SVEB_recall_percent']['mean']:.2f}%. This supports class balance as a contributor; it neither proves the author used N undersampling nor resolves the remaining performance gap.",'',
'## Patient-specific and shared intra-patient controls','',
'For each of all 22 DS1 records, the first 60% of recording time trains, the next 20% validates, and the last 20% tests. Beats whose complete waveform or adjacent pre/post-RR context crosses a boundary are purged. Past unlabeled RR history may continue across boundaries, as in streaming use; no future labels enter training or template fitting.',
'Separate personalized models are trained fresh per record, using only that record\'s training examples for templates. A missing subtype uses its training super-class mean; a missing class uses zero initial templates. No global pretrained weights or DS2 records are reused. One additional shared intra-patient model uses the same 22 records and exactly the same chronological partitions, with templates built only from its training portions.',
'Per-record models receive 1,000 updates each; the shared model receives 5,000. Architecture, original per-beat min-max/difference convention, unweighted loss and Adam/LR settings match the declared experiment. This is not a compute-matched causal comparison of personalization alone.',
'Pooled counts N / SVEB / VEB: training=27,576 / 546 / 2,226; validation=9,164 / 116 / 684; held-out test=9,003 / 281 / 872. Test size=10,156. These are known-record chronological tests, not the paper\'s inter-patient DS2 test.','',
'| Model / test cohort | Accuracy | Balanced accuracy | Macro F1 | N F1 | SVEB F1 | VEB F1 |',
'|---|---:|---:|---:|---:|---:|---:|']
for label,m in [('Separate per-record models, pooled all22',pooled),('Shared intra-patient model, same all22 tails',shared_all),('Separate models, all-class coverage subset',covered),('Shared model, same all-class subset',shared_covered)]:
    lines.append(f"| {label} | {m['accuracy_percent']:.2f}% | {m['balanced_accuracy_percent']:.2f}% | {m['macro_f1_percent']:.2f}% | {m['N_f1_percent']:.2f}% | {m['SVEB_f1_percent']:.2f}% | {m['VEB_f1_percent']:.2f}% |")
lines+=['',
f"The all-class coverage subset was defined from partition label counts, not model performance: records {all3}, {int(eligible.sum()):,} test beats. Minority counts are small in some individual records, so these subset results should not be generalized to all patients.",
'Record 207 has SVEB in its test portion but no training SVEB; record 230 similarly has a test VEB without any training VEB. Such coverage failures remain in the pooled all-record result. Missing classes must not be treated as successfully learned.',
'Individual per-record raw fixed-three-class macro recall/F1 can include zero for absent classes; balanced_accuracy_supported_classes_percent explicitly averages recall only over supported true classes. Pooled results above have all three classes and use ordinary three-class balanced accuracy.','',
'## Same-person cross-record case: 201 to 202','',
'PhysioNet identifies records 201 and 202 as the same person. The already-frozen personalized record-201 model (first60% training, middle20% validation) was evaluated without retraining on the retained record-202 examples. This pair was selected from the known subject identity, not by choosing a high-scoring test pair. It is one known-person case, not an unseen-patient result.',
f"Test examples={cross_record['test_examples']}; class counts N/SVEB/VEB={cross_record['class_counts']}. Accuracy={cross_record['metrics']['accuracy_percent']:.2f}%; balanced accuracy={cross_record['metrics']['balanced_accuracy_percent']:.2f}%; macro F1={cross_record['metrics']['macro_f1_percent']:.2f}%; SVEB F1={cross_record['metrics']['SVEB_f1_percent']:.2f}%; VEB F1={cross_record['metrics']['VEB_f1_percent']:.2f}%.",'',
'## Scope and evidence','',
'The paper\'s 79-template alternative is a patient-record-specific template bank inside a shared classifier. It is not the same experiment as training one independent model per record here.',
'All original baselines and their DS2 comparison remain preserved. These alternatives do not establish that the author undersampled N or used an intra-patient split. The ten-run paper aggregate remains unreplicated.',
'To reproduce, use the original project layout and existing Step6/7 inputs/templates. Run model6_sampling_study.py prepare, all-sampling, freeze-sampling, test-sampling; model6_personalized_study.py prepare and train; test_model6_same_patient_pair.py; then this report script. Existing completed test results are protected against silent overwrite.','',
'Sources: uploaded paper Table 2, Sections 5.1/5.2/5.3/6.1, Table 4; local dataset_audit.json; frozen plans/selections, model hashes, split manifests, per-run histories and stored predictions.','']
(OUT/'README.md').write_text('\n'.join(lines),encoding='utf-8')

fig,axes=plt.subplots(1,2,figsize=(12,4.5),layout='constrained')
x=np.arange(3);width=.25
for offset,key,label,color in [(-width,'balanced_accuracy_percent','Balanced accuracy','#007f86'),(0,'macro_f1_percent','Macro F1','#d97706'),(width,'SVEB_f1_percent','SVEB F1','#9f1239')]:
    axes[0].bar(x+offset,[s['DS2'][key]['mean'] for s in summary],width,label=label,color=color,
                yerr=[s['DS2'][key]['sample_std'] for s in summary],capsize=2)
axes[0].set_xticks(x,['All N','N=1,234','N=149']);axes[0].set(title='Inter-patient sampling study: DS2',ylabel='Mean score (%); error bars = sample SD',ylim=(0,100));axes[0].legend(fontsize=8)
for offset,key,label,color in [(-width,'balanced_accuracy_percent','Balanced accuracy','#007f86'),(0,'macro_f1_percent','Macro F1','#d97706'),(width,'SVEB_f1_percent','SVEB F1','#9f1239')]:
    axes[1].bar(np.arange(2)+offset,[m[key] for m in [pooled,shared_all]],width,label=label,color=color)
axes[1].set_xticks([0,1],['Per-record models','Shared intra-patient']);axes[1].set(title='Different test population: DS1 chronological tails',ylabel='Score (%)',ylim=(0,100))
for ax in axes:ax.grid(axis='y',alpha=.15)
fig.savefig(OUT/'sampling_and_personalized.png',dpi=150);plt.close(fig)

review=ROOT/'outputs/model6_review_log.md';text=review.read_text(encoding='utf-8')
heading='## Training-count audit, normal undersampling and patient-specific study'
marker='## Protocol qualifications to preserve in reporting'
if heading in text:
    before,rest=text.split(heading,1);_,after=rest.split(marker,1);text=before+marker+after
section=[heading,'',
'User requested rechecking the paper split/class counts, trying fewer normal training beats, and trying patient-specific classification. Full DS1 counts are 45,866 N /944 SVEB /3,788 VEB; the strict Section 5.3 inner-training rule yields 23,932 /149 /1,234 in our matching raw annotation export, then 23,908 /149 /1,234 after endpoint exclusions. Inner counts are derived, not separately published. No N-undersampling rule is reported; Section 5.1 selects class weighting for relevant variants, while Table 4 Model 6 has no class weights. Final all-DS1 weight-fitting scope remains unresolved.','',
'Nine sampling runs used three seeds and fixed 5,000-update budgets. Only N was reduced, with templates/architecture/LR/loss held fixed. Blocks are 50 updates, not full dataset passes. Validation macro F1 selected checkpoints; hashes/selections were frozen before DS2 evaluation. Prior DS2 exposure is disclosed.','',
'| N / SVEB / VEB gradient-training counts | DS2 balanced accuracy | DS2 macro F1 | DS2 SVEB F1 | DS2 VEB F1 |',
'|---|---:|---:|---:|---:|']
for s in summary:
    m=s['DS2'];section.append(f"| {'/'.join(map(str,s['training_class_counts']))} | {m['balanced_accuracy_percent']['mean']:.2f}% | {m['macro_f1_percent']['mean']:.2f}% | {m['SVEB_f1_percent']['mean']:.2f}% | {m['VEB_f1_percent']['mean']:.2f}% |")
section+=['',
f"Patient-specific: 22 independent fresh per-record models and one shared intra-patient control used chronological 60/20/20 DS1 partitions with waveform/pre/post-RR boundary purging and training-only templates. The pooled held-out DS1 tail contains 10,156 examples (9,003 N /281 SVEB /872 VEB); it differs from DS2. Personal models use 1,000 updates each; shared model 5,000. No test-based checkpoint selection.",
f"Separate-model pooled test: balanced accuracy {pooled['balanced_accuracy_percent']:.2f}%, macro F1 {pooled['macro_f1_percent']:.2f}%, SVEB F1 {pooled['SVEB_f1_percent']:.2f}%, VEB F1 {pooled['VEB_f1_percent']:.2f}%.",
f"Shared intra-patient model on identical test tails: balanced accuracy {shared_all['balanced_accuracy_percent']:.2f}%, macro F1 {shared_all['macro_f1_percent']:.2f}%, SVEB F1 {shared_all['SVEB_f1_percent']:.2f}%, VEB F1 {shared_all['VEB_f1_percent']:.2f}%.",
f"Single known-person cross-record case, frozen model trained on record201 first60% and selected on its middle20%, tested on record202: {cross_record['test_examples']} retained examples, balanced accuracy {cross_record['metrics']['balanced_accuracy_percent']:.2f}%, macro F1 {cross_record['metrics']['macro_f1_percent']:.2f}%, SVEB F1 {cross_record['metrics']['SVEB_f1_percent']:.2f}%, VEB F1 {cross_record['metrics']['VEB_f1_percent']:.2f}%. This is not a separate-patient test.",
f"Only records {all3} have all3 classes in every partition; the support-defined subset is reported separately. Record 207 test SVEB is absent from its training portion, and record 230 has unseen training-class VEB in its test portion. Do not inflate personal scores by silently dropping these cases or treating absent classes as learned.",
'R38: training-count/sampling ambiguity reviewed; reduced-N methods are explicitly alternative experiments, not established author methods. R39: personalized/intra-patient results are known-record tests on a different population, not a reproduction of the inter-patient DS2 claim. Historical baselines and paper-protocol qualification remain preserved.',
'Evidence: model6_sampling_patient_study/README.md, paper_and_implementation_counts.json, sampling_summary.json, sampling_frozen_selection.json, sampling_DS2_results.json, personalized_summary.json, per-record split/template manifests and saved native models/predictions.','']
text=text.replace(marker,'\n'.join(section)+'\n'+marker);review.write_text(text,encoding='utf-8')
text=review.read_text(encoding='utf-8')
text='\n'.join('Last updated: 22 November 2026 (IST). Current checkpoint: original Model 6 baseline preserved; checkpoint-metric comparison, nine matched-update sampling runs, 22 personalized models, a shared intra-patient control, and a known-subject 201-to-202 case completed. Authorized exploratory DS2 evaluations are complete; the paper\'s ten-run fixed-protocol result remains unreplicated.' if line.startswith('Last updated:') else line for line in text.splitlines())+'\n'
review.write_text(text,encoding='utf-8')

package=ROOT/'outputs/model6_sampling_patient_package';package.mkdir(exist_ok=True)
for p0 in OUT.iterdir():
    if p0.name.endswith('report_build.log'):continue
    target=package/p0.name
    if p0.is_dir():
        # Prepared input arrays are reproducible from the original project; do not duplicate them.
        shutil.copytree(p0,target,dirs_exist_ok=True,ignore=shutil.ignore_patterns('inputs','*.tmp','*.pending.keras'))
    else:shutil.copyfile(p0,target)
(package/'work').mkdir(exist_ok=True)
for name in ['model6_sampling_study.py','model6_personalized_study.py','test_model6_same_patient_pair.py','report_model6_sampling_patient.py','train_model6_step9.py',
             'model6_checkpoint_metrics.py','compare_model6_checkpoints.py','model6_architecture.py','build_model6_keras.py']:
    shutil.copyfile(ROOT/'work'/name,package/'work'/name)
shutil.copyfile(review,package/'model6_review_log.md')
fingerprints=[]
for p0 in sorted(package.rglob('*')):
    if p0.is_file() and p0.name!='checkpoint_sha256.json':
        fingerprints.append({'file':p0.relative_to(package).as_posix(),'bytes':p0.stat().st_size,'sha256':digest(p0)})
write(package/'checkpoint_sha256.json',fingerprints)
archive=ROOT/'outputs/model6_sampling_patient_study.zip'
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
    for p0 in sorted(package.rglob('*')):
        if p0.is_file():z.write(p0,arcname='model6_sampling_patient_study/'+p0.relative_to(package).as_posix())
with zipfile.ZipFile(archive) as z:assert z.testzip() is None
print(json.dumps({'sampling':summary,'personalized_pooled':pooled,'shared_intra_patient':shared_all,
                  'archive':str(archive),'bytes':archive.stat().st_size},indent=2))
