"""Report existing development experiments and package reproducible evidence."""
from pathlib import Path
import hashlib
import json
import shutil
import zipfile
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from train_model6_step9 import classification_metrics

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/model6_development_diagnostics'
def read(path):return json.loads(path.read_text())
rows=[]
for path in sorted((OUT/'runs').glob('*/training_summary.json')):
    s=read(path);c=read(path.parent/'run_config.json')
    assert not s['DS2_loaded'] and not s['test_metrics_computed']
    assert s['trained_save_reload_passed'] and s['model_parameter_count']==1267
    rows.append({'name':c['experiment_label'],'seed':c['seed'],'initialization_seed':c['initialization']['seed'],
        'initial_dense_sha256':c['initial_dense_sha256'],'epochs':s['epochs_run'],'selected_epoch':s['best_epoch'],
        'seconds':s['elapsed_training_seconds'],'train':s['train'],'validation':s.get('validation'),
        'directory':str(path.parent.relative_to(ROOT))})
assert any(r['name']=='sanity' for r in rows)
assert all(len({r['initial_dense_sha256'] for r in rows if r['seed']==seed})==1 for seed in set(r['seed'] for r in rows))
assert len({r['initial_dense_sha256'] for r in rows})==len(set(r['seed'] for r in rows))
baseline=next(r for r in rows if r['name']=='baseline' and r['seed']==1070)
original=read(ROOT/'outputs/model6_step9/run_seed1070/training_summary.json')
assert hashlib.sha256((ROOT/'outputs/model6_step9/run_seed1070/model6_trained.keras').read_bytes()).hexdigest()==original['trained_model_sha256']
replay={k:baseline['validation'][k]-original['validation'][k] for k in ['accuracy_percent','macro_recall_percent','macro_f1_percent']}
same_epoch=baseline['selected_epoch']==original['best_epoch']

rrpath=OUT/'runs/rr_episode_reset_seed1070/validation_predictions.npz'
basepath=OUT/'runs/baseline_seed1070/validation_predictions.npz'
with np.load(rrpath) as z:rr={k:z[k] for k in z.files}
with np.load(basepath) as z:b={k:z[k] for k in z.files}
lookup={(int(rec),int(sample)):i for i,(rec,sample) in enumerate(zip(b['record_ids'],b['original_samples_360']))}
indices=np.array([lookup[(int(rec),int(sample))] for rec,sample in zip(rr['record_ids'],rr['original_samples_360'])])
assert np.array_equal(b['labels'][indices],rr['labels'])
matched={'baseline_on_RR_retained_examples':classification_metrics(b['labels'][indices],b['probabilities'][indices]),
         'RR_revision_same_examples':classification_metrics(rr['labels'],rr['probabilities']),
         'note':'Same example identities, but RR features and checkpoint-selection validation population differ.'}
stats=[]
for name in sorted(set(r['name'] for r in rows)-{'sanity'}):
    selected=[r for r in rows if r['name']==name]
    vals=np.array([r['validation']['balanced_accuracy_percent'] for r in selected])
    stats.append({'name':name,'runs':len(vals),'seeds':[r['seed'] for r in selected],
                  'mean_validation_balanced_accuracy_percent':float(vals.mean()),
                  'sample_std_percentage_points':float(vals.std(ddof=1)) if len(vals)>1 else None,
                  'min':float(vals.min()),'max':float(vals.max())})
results={'DS2_evaluated':False,'runs':rows,'seed_summary':stats,'instrumented_seed1070_vs_original':{
    'metric_differences_percentage_points':replay,'same_selected_epoch':same_epoch},'RR_matched_subset':matched,
    'baseline_original_model_sha256':hashlib.sha256((ROOT/'outputs/model6_step9/run_seed1070/model6_trained.keras').read_bytes()).hexdigest()}
(OUT/'comparison_results.json').write_text(json.dumps(results,indent=2)+'\n')

fig,axes=plt.subplots(1,2,figsize=(12,4.5),layout='constrained')
for name in ['baseline','rr_episode_reset','zscore','fixed_window','no_amplitude_normalization']:
    h=read(OUT/'runs'/f'{name}_seed1070'/'history.json')
    x=np.arange(1,len(h['loss'])+1)
    axes[0].plot(x,100*np.asarray(h['val_balanced_accuracy']),label=name)
    axes[1].plot(x,100*np.asarray(h['val_SVEB_recall']),label=name)
axes[0].set(title='Validation balanced accuracy during fitting',xlabel='Epoch',ylabel='Balanced accuracy (%)',ylim=(0,100))
axes[1].set(title='Validation SVEB recall during fitting',xlabel='Epoch',ylabel='SVEB recall (%)',ylim=(-2,100))
axes[1].text(.5,.5,'SVEB recall remained 0%\nin all five seed-1070 conditions',transform=axes[1].transAxes,ha='center',va='center')
for ax in axes:ax.axvline(5,color='#475569',ls='--',lw=1)
for ax in axes:ax.grid(alpha=.2)
axes[0].legend(fontsize=7)
fig.suptitle('Development-only comparisons, seed 1070; checkpoints still selected by validation loss')
fig.savefig(OUT/'development_class_metrics.png',dpi=150);plt.close(fig)

sanity=next(r for r in rows if r['name']=='sanity')
lines=['# Model 6 development diagnostics','',
'These experiments were authorized after the second implementation audit. Original Step 9 files are preserved. DS2 was not loaded or evaluated. These are exploratory development results, not reproduction of the paper\'s ten-run DS2 average.','',
'## Engineering changes','',
'- Fresh dense initial weights are rebuilt for each initialization seed; template initialization stays fixed within each preprocessing condition.',
'- Every epoch logs inference-mode training/validation balanced accuracy, macro F1, and N/SVEB/VEB recall, plus confusion matrices.',
'- Checkpoint selection for full runs remains the raw minimum validation loss. Adam, class weights (none), architecture, batch 512, LR schedule and stopping settings remain unchanged.',
'- A transient Windows progress-file lock interrupted one early sanity attempt. That partial directory was preserved. Atomic JSON replacement now retries transient PermissionError; the successful restart is the reported diagnostic.','',
'## Training-only sanity check','',
f"Selected 32 unique training beats per class (96 total), with seed 1070. Templates use only those beats, using the selected super-class mean when a subtype is absent. No validation examples or labels participate in this diagnostic. Ran {sanity['epochs']} epochs; selected the final epoch under the declared training-only rule.",
f"Training balanced accuracy: **{sanity['train']['balanced_accuracy_percent']:.2f}%**. SVEB recall: **{sanity['train']['per_class']['SVEB']['recall_percent']:.2f}%**. No held-out performance claim follows from this overfit diagnostic.",
'The declared early-stop target was >=99% training balanced accuracy and >=99% SVEB recall after epoch 100. Reaching the epoch cap below that target must be reported honestly; learning SVEB does not establish perfect memorization.','',
'## Full development runs','',
'Each condition changes one preprocessing factor relative to the baseline. Morphology changes include recomputing matched templates with the same convention. The RR condition keeps morphology/templates fixed but removes targets adjacent to annotated invalid intervals and resets RR history after these intervals.','',
'| Condition | Seed | Epochs | Selected epoch | Val accuracy | Val balanced accuracy | Val macro F1 | SVEB recall | VEB recall |',
'|---|---:|---:|---:|---:|---:|---:|---:|---:|']
for r in rows:
    if r['validation'] is None:continue
    m=r['validation']
    lines.append(f"| {r['name']} | {r['seed']} | {r['epochs']} | {r['selected_epoch']} | {m['accuracy_percent']:.2f}% | {m['balanced_accuracy_percent']:.2f}% | {m['macro_f1_percent']:.2f}% | {m['per_class']['SVEB']['recall_percent']:.2f}% | {m['per_class']['VEB']['recall_percent']:.2f}% |")
lines+=['','![Per-epoch development metrics](development_class_metrics.png)','',
'## Seed sensitivity','',
'Follow-up repetitions were chosen using the rule recorded in experiment_plan.json before fitting: compare the strongest changed condition with baseline on two additional seeds only if its initial validation balanced accuracy gain is at least 5 percentage points. Otherwise repeat baseline alone. These are exploratory runs; three seeds do not replace the paper\'s ten-run evaluation.','',
'| Condition | Runs | Mean val balanced accuracy | Sample SD | Range |','|---|---:|---:|---:|---:|']
for s in stats:
    sd='not estimated' if s['sample_std_percentage_points'] is None else f"{s['sample_std_percentage_points']:.2f} pp"
    lines.append(f"| {s['name']} | {s['runs']} | {s['mean_validation_balanced_accuracy_percent']:.2f}% | {sd} | {s['min']:.2f}–{s['max']:.2f}% |")
lines+=['','## RR comparison on matching examples','',
f"Baseline balanced accuracy restricted to the RR condition's retained validation examples: {matched['baseline_on_RR_retained_examples']['balanced_accuracy_percent']:.2f}%.",
f"RR revision on those same example identities: {matched['RR_revision_same_examples']['balanced_accuracy_percent']:.2f}%.",
'The revised condition drops 11 validation targets (10 N, 1 VEB); all 794 SVEB targets remain. Training data are exactly unchanged. RR feature changes and the changed validation-loss selection population remain qualifications.','',
'## Evidence and interpretation limits','',
f"Instrumented seed-1070 replay versus original baseline: selected-epoch match={same_epoch}; metric differences in percentage points={replay}.",
'Checks verify initialization seed behavior, fixed templates across seeds, correct balanced-accuracy arithmetic, and that epoch metric logging does not mutate model weights or BN statistics. Saved trained models pass save/reload checks.',
'All-DS1 template initialization still includes validation labels, matching the documented baseline interpretation. These comparisons therefore remain development experiments with that qualification. Missing author preprocessing/callback details remain unresolved. A better development score is not proof of author-equivalent preprocessing.',
'Original baseline: validation balanced accuracy 43.48%, SVEB recall 0%. Paper Model 6: DS2 average sensitivity / balanced accuracy 91.90%, a different evaluation population and ten-run aggregate.','',
'## Findings and next decision','',
'The small training-only diagnostic learned 31 of 32 SVEB examples. No selected full-development checkpoint predicted SVEB correctly. The full-data failure persists across three fresh initializations. The four single-factor preprocessing comparisons produced no meaningful balanced-accuracy improvement at their predefined loss-selected checkpoints; they are not adopted as a new baseline.',
'Later seed-1070 epochs had better balanced accuracy through VEB changes, but SVEB recall remained zero throughout all five conditions. Changing checkpoint selection alone cannot be claimed to solve the SVEB failure.',
'These findings make imbalance and the unresolved fitting/stopping protocol higher-priority hypotheses. They do not prove one cause or disprove the paper. A useful next approved experiment is a separately labeled class-weighted comparison with the same architecture, with its weighting formula declared as an assumption. This would be Model 2-style rather than unweighted Model 6. No such class-weighted experiment was run here.',
'The paper\'s ten-run final evaluation remains deferred: a development protocol has not been settled, and seven exploratory full runs across multiple conditions are not seven repetitions of one fixed final protocol.','',
'## Reproduce','',
'Run from the original project root using its TensorFlow environment:','',
'```cmd',
'python work\\model6_development_experiments.py prepare',
'python work\\model6_development_experiments.py sanity',
'python work\\model6_development_experiments.py controlled',
'python work\\model6_development_experiments.py followup',
'python work\\report_model6_development.py',
'```','',
'The supplied sources use the original project folder layout and local dataset location. Derived input arrays can be regenerated; full datasets and Python environments are not included in the checkpoint. Completed runs are skipped; incomplete nonempty run directories require explicit preservation before restarting.','']
(OUT/'README.md').write_text('\n'.join(lines),encoding='utf-8')
review=ROOT/'outputs/model6_review_log.md'
text=review.read_text(encoding='utf-8')
heading='## Execution of approved development diagnostics'
marker='## Protocol qualifications to preserve in reporting'
if heading in text:
    before,rest=text.split(heading,1);_,after=rest.split(marker,1);text=before+marker+after
section=[heading,'',
'User authorized the recommended diagnostics. Fresh initialization and per-epoch class metrics are now implemented and checked. The original baseline and its stored model hash are unchanged; the instrumented seed-1070 control reproduces all original selected-checkpoint metrics exactly. No DS2 inputs were loaded or evaluated.','',
f"Training-only sanity diagnostic: 96 unique training examples (32 per class), {sanity['epochs']} epochs, balanced accuracy {sanity['train']['balanced_accuracy_percent']:.2f}%, SVEB recall {sanity['train']['per_class']['SVEB']['recall_percent']:.2f}% (31/32). This falls just below the declared >=99% target; it demonstrates learning, not perfect memorization or generalization.",'',
'| Development condition | Seed | Epochs | Selected epoch | Validation balanced accuracy | SVEB recall |',
'|---|---:|---:|---:|---:|---:|']
for r in rows:
    if r['validation'] is not None:
        section.append(f"| {r['name']} | {r['seed']} | {r['epochs']} | {r['selected_epoch']} | {r['validation']['balanced_accuracy_percent']:.2f}% | {r['validation']['per_class']['SVEB']['recall_percent']:.2f}% |")
bs=next(s for s in stats if s['name']=='baseline')
section+=['',f"Three baseline seeds: mean validation balanced accuracy {bs['mean_validation_balanced_accuracy_percent']:.2f}%, sample SD {bs['sample_std_percentage_points']:.2f} percentage points. These are three exploratory development runs, not the paper's ten-run DS2 aggregate.",'',
'R32: resolved for future fresh runs; --seed defaults the initialization seed and shuffle/runtime seed, with a separate --initialization-seed override. Explicit --initial-model mode remains a documented fixed-weight replay option. R33: resolved for new runs; per-epoch inference metrics/confusion matrices are saved without changing model or BN weights.',
'R28: episode-reset alternative executed independently. Intervals spanning !/[ /] markers are invalidated, adjacent targets omitted, and RR moving history restarted after each invalid interval. Eleven validation targets are removed (10 N, 1 VEB); training inputs are exactly unchanged. No arbitrary threshold clipping or entire-record deletion was used. Matched-subset comparison confirms negligible gain. This alternate condition is not adopted as the author-equivalent baseline.',
'R35: none of z-score scaling, no amplitude scaling, full fixed windows or RR episode-reset handling fixed the seed-1070 SVEB failure. Their effects remain single-seed exploratory findings, not proof that these choices never matter.',
'One rapid sanity run was interrupted by a transient Windows progress-file PermissionError. Partial evidence was preserved and the experiment restarted after adding bounded retries to atomic JSON replacement. Executed descriptive-metadata corrections are recorded in metadata_corrections.json; model results were not edited.',
'All full runs retain Model 6 architecture, unweighted categorical cross-entropy, Adam 0.001, batch 512, original LR/early-stopping settings and raw minimum-val_loss selection. Changed morphology conventions also change matched templates consistently. All-DS1 initialization still includes validation labels.',
'No preprocessing variant was adopted based on these results. Next proposed comparison: class weighting as a separately labeled Model 2-style experiment, with author-unspecified weighting formula disclosed. Fitting scope and author callback/normalization details remain unresolved. Ten-run final evaluation remains pending until protocol selection is settled.',
'Evidence: model6_development_diagnostics/experiment_plan.json, comparison_results.json, prepared_variants.json, change_checks/checks.json, per-run configs, histories, per_epoch_class_metrics.json, predictions and native .keras models.','']
text=text.replace(marker,'\n'.join(section)+'\n'+marker)
text=text.replace('Last updated: 22 November 2026 (IST). Current processing checkpoint: Steps 1-8 complete; Step 9 first baseline trained and saved.',
                  'Last updated: 22 November 2026 (IST). Current processing checkpoint: Steps 1-8 complete; Step 9 first baseline preserved, followed by approved development diagnostics (one sanity experiment and seven full development runs).')
review.write_text(text,encoding='utf-8')
print(json.dumps({'runs':len(rows),'summary':stats,'report':str(OUT/'README.md')},indent=2))
