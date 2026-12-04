"""Summarize frozen validation selectors and their authorized DS2 evaluation."""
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
from model6_checkpoint_metrics import CRITERIA

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/model6_checkpoint_comparison'
def read(path):return json.loads(path.read_text())
evaluation=read(OUT/'DS2_evaluation.json');plan=read(OUT/'experiment_plan.json')
assert evaluation['selection_changed_after_DS2'] is False
assert evaluation['frozen_manifest_sha256']==hashlib.sha256((OUT/'frozen_selection_manifest.json').read_bytes()).hexdigest()
keys=['accuracy_percent','balanced_accuracy_percent','macro_f1_percent','SVEB_f1_percent','VEB_f1_percent',
      'minority_mean_f1_percent','MCC','cohen_kappa','weighted_f1_percent','SVEB_AP_percent','VEB_AP_percent','minority_mean_AP_percent','crossentropy_loss']
summary=[]
for name in CRITERIA:
    rows=[r for r in evaluation['results'] if r['criterion']==name]
    assert len(rows)==3 and sorted(r['seed'] for r in rows)==[1070,1071,1072]
    item={'criterion':name,'seeds':[r['seed'] for r in rows],'selected_epochs':[r['epoch'] for r in rows],
          'uninformative_all_zero_runs':sum(r['uninformative_all_zero'] for r in rows)}
    for subset in ['validation','DS2']:
        item[subset]={key:{'mean':float(np.mean([r[subset][key] for r in rows])),
                            'sample_std':float(np.std([r[subset][key] for r in rows],ddof=1))} for key in keys}
    summary.append(item)
write={'summary':summary,'primary_criterion':'macro_f1','DS2_examples':evaluation['DS2_examples'],
       'unique_checkpoints_evaluated':evaluation['unique_checkpoints_evaluated'],
       'selection_used_test':False,'seeds':plan['seeds'],'epochs':plan['epochs']}
(OUT/'comparison_summary.json').write_text(json.dumps(write,indent=2)+'\n')
with (OUT/'checkpoint_comparison.csv').open('w',newline='',encoding='utf-8') as stream:
    fields=['criterion','seed','epoch','uninformative_all_zero']+['validation_'+key for key in keys]+['DS2_'+key for key in keys]
    writer=csv.DictWriter(stream,fields);writer.writeheader()
    for r in evaluation['results']:
        row={key:r[key] for key in fields[:4]}
        for subset in ['validation','DS2']:
            row.update({subset+'_'+key:r[subset][key] for key in keys})
        writer.writerow(row)

names=list(CRITERIA);y=np.arange(len(names));height=.35
labels=['Validation loss','Accuracy','Balanced accuracy','Macro F1','SVEB F1','VEB F1','Mean minority F1','MCC','Mean minority AP']
fig,axes=plt.subplots(1,2,figsize=(13,6),layout='constrained',sharey=True)
for ax,key,title in zip(axes,['balanced_accuracy_percent','macro_f1_percent'],['Balanced accuracy','Macro F1']):
    for offset,subset,color in [(-height/2,'validation','#007f86'),(height/2,'DS2','#d97706')]:
        ax.barh(y+offset,[s[subset][key]['mean'] for s in summary],height,color=color,label=subset,
                xerr=[s[subset][key]['sample_std'] for s in summary],capsize=2)
    ax.set(title=title,xlabel='Mean score (%); error bars = sample SD',xlim=(0,100))
    ax.grid(axis='x',alpha=.15);ax.legend(fontsize=8)
axes[0].set_yticks(y,labels);axes[0].invert_yaxis()
fig.suptitle('Checkpoint selection uses validation only; DS2 evaluated after selections were frozen')
fig.savefig(OUT/'checkpoint_metric_comparison.png',dpi=150);plt.close(fig)

lines=['# Model 6 checkpoint metric comparison','',
'User explicitly authorized checkpoint-metric comparison and DS2 testing. All checkpoint choices were frozen using validation data before DS2 inputs were loaded. There was no DS2-guided retraining, threshold adjustment, checkpoint reselection or preprocessing change.','',
'## Protocol','',
'Three shared training trajectories used seeds 1070, 1071 and 1072. Each ran 100 epochs with unchanged Model 6 architecture, original min-max preprocessing, no class weighting, Adam 0.001, batch 512 and the original validation-loss-based learning-rate schedule.',
'Early stopping was disabled for this comparison, allowing all nine selectors access to the same 100 epochs. This differs from the original loss-stopped 25/33/35-epoch baselines. Results are conditional on the shared loss-based LR schedule; they do not compare independently optimized training schedules.',
'At each epoch, nine validation scores independently saved checkpoints. Strict improvement was required; ties kept the earliest epoch. Three-class argmax decisions were fixed. The primary selection rule was declared as validation macro F1 before DS2 evaluation.',
'The original baselines remain preserved. All-DS1 template initialization includes validation labels, and the record-201/202 same-subject qualification still applies. These are three exploratory repetitions rather than the paper\'s ten-run aggregate.','',
'## Criteria','',
'| Criterion | Direction / definition |','|---|---|',
'| Validation loss | Minimum unweighted categorical cross-entropy |',
'| Accuracy | Maximum overall fraction correct |',
'| Balanced accuracy | Maximum mean of N/SVEB/VEB recalls |',
'| Macro F1 | Maximum mean of N/SVEB/VEB F1 scores |',
'| SVEB F1 | Maximum one-vs-rest SVEB F1 |',
'| VEB F1 | Maximum one-vs-rest VEB F1 |',
'| Mean minority F1 | Maximum mean of SVEB F1 and VEB F1 |',
'| MCC | Maximum multiclass Matthews correlation coefficient |',
'| Mean minority AP | Maximum mean of one-vs-rest SVEB and VEB average precision |','',
'Average precision is non-interpolated AP from class probabilities, not trapezoidal PR-AUC. It evaluates score ranking without changing argmax decisions. Weighted F1 and Cohen kappa are also reported in the CSV/JSON, along with per-class precision/recall and confusion matrices. MCC/kappa range from -1 to 1; F1/accuracy/AP are reported as percentages.','',
'## DS2 results: means over three seeds','',
'| Validation selection rule | Accuracy | Balanced accuracy | Macro F1 | SVEB F1 | VEB F1 | MCC |',
'|---|---:|---:|---:|---:|---:|---:|']
for s in summary:
    d=s['DS2'];lines.append(f"| {s['criterion']} | {d['accuracy_percent']['mean']:.2f}% | {d['balanced_accuracy_percent']['mean']:.2f}% | {d['macro_f1_percent']['mean']:.2f}% | {d['SVEB_f1_percent']['mean']:.2f}% | {d['VEB_f1_percent']['mean']:.2f}% | {d['MCC']['mean']:.3f} |")
lines+=['','## Validation results and selected epochs','',
'| Rule | Epochs for seeds 1070 / 1071 / 1072 | Mean val balanced accuracy | Mean val macro F1 | All-zero selector runs |',
'|---|---|---:|---:|---:|']
for s in summary:
    lines.append(f"| {s['criterion']} | {' / '.join(map(str,s['selected_epochs']))} | {s['validation']['balanced_accuracy_percent']['mean']:.2f}% | {s['validation']['macro_f1_percent']['mean']:.2f}% | {s['uninformative_all_zero_runs']} |")
lines+=['',
'An all-zero selector is uninformative: the earliest epoch wins by the declared tie rule, but there is no evidence it optimizes that minority class usefully. Do not present such a checkpoint as a successful minority-class model.',
'Rules can select the same epoch/model. DS2 was evaluated once per unique seed/epoch checkpoint, and identical selections share the same result.','',
f"DS2 retained examples: {evaluation['DS2_examples']:,}; class counts N={evaluation['class_counts'][0]:,}, SVEB={evaluation['class_counts'][1]:,}, VEB={evaluation['class_counts'][2]:,}. This applies our previously documented RR endpoint exclusions; it differs from the paper's raw annotation totals.",
f"Unique selected checkpoints evaluated: {evaluation['unique_checkpoints_evaluated']}; total rule/seed comparisons: {len(evaluation['results'])}.",'',
'![Checkpoint metric comparison](checkpoint_metric_comparison.png)','',
'## Interpretation','',
'Use validation results and the predeclared primary macro-F1 rule when discussing model choice. DS2 results describe held-out behavior of already selected models; they must not be used to tune this experiment after the fact. Specialized minority-only F1 selectors can sacrifice other classes, while overall accuracy and weighted F1 can conceal minority failures.',
'The paper\'s Model 6 DS2 aggregate was accuracy 98.18%, balanced accuracy / average sensitivity 91.90%, macro F1 92.17%. A change of checkpoint rule alone is not evidence of reproducing those numbers. The original implementation assumptions and validation-template qualification remain open.','',
'## Files','',
'- experiment_plan.json: rules declared before training/testing.',
'- frozen_selection_manifest.json: selected epochs and model hashes, frozen before loading DS2.',
'- comparison_summary.json / checkpoint_comparison.csv: aggregate and per-seed metrics, including sample SD.',
'- DS2_evaluation.json / DS2_predictions: all evaluated test predictions, labels and record/sample identities.',
'- runs/seed*/best_*.keras: complete selected models, including optimizer state.',
'- runs/seed*/epoch_history.json: every validation epoch with per-class metrics and confusion matrices.',
'- work/: updated scripts and necessary architecture/metric helpers.','',
'## Reproducing the comparison','',
'The scripts expect the original project layout, prepared Step 6-7 train/validation/test inputs and matched-filter templates, and the Step 1-3 split manifest. Raw ECG data and Python environments are not duplicated in this package. Use the recorded TensorFlow environment.',
'In a fresh project copy containing those prerequisites, run the following in order. Existing completed test results are protected against silent overwrite.','',
'```cmd',
'python work\\compare_model6_checkpoints.py prepare',
'python work\\compare_model6_checkpoints.py all-train',
'python work\\compare_model6_checkpoints.py freeze',
'python work\\compare_model6_checkpoints.py test',
'python work\\report_model6_checkpoint_comparison.py',
'```','',
'Metric references: [F1](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.f1_score.html), [MCC](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.matthews_corrcoef.html), [average precision](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html). The installed runtime uses scikit-learn 1.7.2, recorded separately.','']
(OUT/'README.md').write_text('\n'.join(lines),encoding='utf-8')
primary=next(s for s in summary if s['criterion']=='macro_f1')
loss_rule=next(s for s in summary if s['criterion']=='validation_loss')
findings=['## Observed outcome','',
f"The predeclared macro-F1 selector achieves mean DS2 balanced accuracy {primary['DS2']['balanced_accuracy_percent']['mean']:.2f}% versus {loss_rule['DS2']['balanced_accuracy_percent']['mean']:.2f}% for validation-loss selection, a difference of {primary['DS2']['balanced_accuracy_percent']['mean']-loss_rule['DS2']['balanced_accuracy_percent']['mean']:.2f} percentage points. Its mean DS2 macro F1 is {primary['DS2']['macro_f1_percent']['mean']:.2f}% versus {loss_rule['DS2']['macro_f1_percent']['mean']:.2f}%.",
f"Its mean DS2 SVEB F1 remains only {primary['DS2']['SVEB_f1_percent']['mean']:.2f}%, while mean VEB F1 is {primary['DS2']['VEB_f1_percent']['mean']:.2f}%. Checkpoint choice improves the normal/VEB tradeoff but does not establish useful SVEB detection.",
'The specialized SVEB-F1 selector has two all-zero validation trajectories and one early minority-heavy selection. Its earliest tied checkpoints are uninformative; the rule sacrifices overall performance and VEB detection in this experiment.',
'Results across three seeds are descriptive; small differences between several selection rules should not be treated as statistically established superiority. The primary macro-F1 rule stays predeclared, rather than being replaced by whichever rule has the largest DS2 score.','']
report=(OUT/'README.md').read_text(encoding='utf-8')
report=report.replace('## Files','\n'.join(findings)+'\n## Files')
(OUT/'README.md').write_text(report,encoding='utf-8')
review=ROOT/'outputs/model6_review_log.md';text=review.read_text(encoding='utf-8')
heading='## Validation checkpoint comparison and authorized DS2 testing'
marker='## Protocol qualifications to preserve in reporting'
if heading in text:
    before,rest=text.split(heading,1);_,after=rest.split(marker,1);text=before+marker+after
section=[heading,'',
'User explicitly requested comparing checkpoint metrics and testing those selections on DS2. Three shared 100-epoch runs were completed using seeds 1070/1071/1072 and nine validation-only selection rules. All selected epochs/model hashes were frozen before loading DS2. No test-guided tuning, threshold selection, retraining or checkpoint reselection occurred.','',
'Architecture, min-max preprocessing, MF initialization convention, no class weights, Adam settings, batch 512 and loss-based LR scheduling were held fixed. Early stopping was disabled so every metric had the same epoch budget. This is a controlled exploratory comparison, not the unchanged original early-stopped protocol. Validation macro F1 was declared the primary rule before testing.','',
'| Selection rule | Epochs 1070/1071/1072 | DS2 accuracy | DS2 balanced accuracy | DS2 macro F1 | DS2 SVEB F1 | DS2 VEB F1 |',
'|---|---|---:|---:|---:|---:|---:|']
for s in summary:
    d=s['DS2'];section.append(f"| {s['criterion']} | {'/'.join(map(str,s['selected_epochs']))} | {d['accuracy_percent']['mean']:.2f}% | {d['balanced_accuracy_percent']['mean']:.2f}% | {d['macro_f1_percent']['mean']:.2f}% | {d['SVEB_f1_percent']['mean']:.2f}% | {d['VEB_f1_percent']['mean']:.2f}% |")
section+=['',
'Values are means over three seeds; sample SD and all per-run confusion matrices/precision/recall are in comparison_summary.json and DS2_evaluation.json. MCC, weighted F1, Cohen kappa and class-specific average precision are also reported. Average precision is a ranking metric, not a new class-decision threshold.',
f"Retained DS2 size: {evaluation['DS2_examples']:,} (N=44,218; SVEB=1,836; VEB=3,219). There were {len(evaluation['results'])} selector/seed combinations and {evaluation['unique_checkpoints_evaluated']} unique selected models; duplicate epoch selections share one DS2 evaluation.",
'Ties keep the earliest epoch. Any selector that stays zero throughout its run is explicitly marked uninformative_all_zero. Do not interpret an earliest tied SVEB-F1 checkpoint as a successful minority classifier.',
'R37: checkpoint criteria now compared on validation and DS2 under frozen rules. The paper still does not disclose its criterion; our comparison does not resolve author-equivalence. R25: three exploratory seeds were tested; the paper\'s ten-run fixed-protocol average remains unreplicated.',
f"Predeclared macro-F1 selection: DS2 balanced accuracy {primary['DS2']['balanced_accuracy_percent']['mean']:.2f}%, macro F1 {primary['DS2']['macro_f1_percent']['mean']:.2f}%, SVEB F1 {primary['DS2']['SVEB_f1_percent']['mean']:.2f}%, VEB F1 {primary['DS2']['VEB_f1_percent']['mean']:.2f}% (means over three seeds). Its balanced-accuracy gain versus loss selection is {primary['DS2']['balanced_accuracy_percent']['mean']-loss_rule['DS2']['balanced_accuracy_percent']['mean']:.2f} percentage points. This improves the normal/VEB tradeoff but does not resolve SVEB failure.",
'The previous statements that DS2 was not evaluated describe earlier checkpoints only. DS2 has now been observed for this user-authorized comparison; future experiments must preserve this exposure history.',
'All-DS1 initialization/validation-label participation and the same-subject 201/202 validation-test exception remain applicable. No claim of strictly patient-independent development/testing is introduced.',
'Evidence: model6_checkpoint_comparison/experiment_plan.json, frozen_selection_manifest.json, DS2_evaluation.json, comparison_summary.json, checkpoint_comparison.csv, saved native models and per-epoch validation histories.','']
text=text.replace(marker,'\n'.join(section)+'\n'+marker)
text=text.replace('Step 10 / DS2 evaluation has not started; ten-run repetition remains incomplete.',
                  'User-authorized exploratory DS2 evaluation is complete for nine validation checkpoint rules over three 100-epoch runs; the paper\'s ten-run protocol remains incomplete.')
review.write_text(text,encoding='utf-8')

# Separate checkpoint package; original baseline and earlier packages stay intact.
package=ROOT/'outputs/model6_checkpoint_comparison_package';package.mkdir(exist_ok=True)
for p in OUT.iterdir():
    target=package/p.name
    if p.is_dir():shutil.copytree(p,target,dirs_exist_ok=True,ignore=shutil.ignore_patterns('*.tmp','*.pending.keras'))
    elif p.is_file():shutil.copyfile(p,target)
(package/'work').mkdir(exist_ok=True)
for name in ['compare_model6_checkpoints.py','report_model6_checkpoint_comparison.py','model6_checkpoint_metrics.py',
             'train_model6_step9.py','model6_architecture.py','build_model6_keras.py','model6_training_diagnostics.py']:
    shutil.copyfile(ROOT/'work'/name,package/'work'/name)
shutil.copyfile(review,package/'model6_review_log.md')
(package/'protocol').mkdir(exist_ok=True)
shutil.copyfile(ROOT/'outputs/model6_steps1_3/paper_record_splits.json',package/'protocol/paper_record_splits.json')
original=read(ROOT/'outputs/model6_step9/run_seed1070/training_summary.json')
assert hashlib.sha256((ROOT/'outputs/model6_step9/run_seed1070/model6_trained.keras').read_bytes()).hexdigest()==original['trained_model_sha256']
fingerprints=[]
for p in sorted(package.rglob('*')):
    if p.is_file() and p.name!='checkpoint_sha256.json':
        fingerprints.append({'file':p.relative_to(package).as_posix(),'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()})
(package/'checkpoint_sha256.json').write_text(json.dumps(fingerprints,indent=2)+'\n')
archive=ROOT/'outputs/model6_checkpoint_comparison.zip'
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
    for p in sorted(package.rglob('*')):
        if p.is_file():z.write(p,arcname='model6_checkpoint_comparison/'+p.relative_to(package).as_posix())
with zipfile.ZipFile(archive) as z:assert z.testzip() is None
print(json.dumps(write,indent=2))
print('Archive:',archive,'bytes',archive.stat().st_size)
