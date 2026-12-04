"""Report and package the completed, unchanged Step 9 baseline."""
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

run=Path('outputs/model6_step9/run_seed1070')
s=json.loads((run/'training_summary.json').read_text())
c=json.loads((run/'run_config.json').read_text())
h=json.loads((run/'history.json').read_text())
assert s['completed'] and not s['DS2_loaded'] and not s['test_metrics_computed']
assert s['trained_save_reload_passed'] and s['model_parameter_count']==1267
assert s['best_epoch']==int(np.argmin(h['val_loss']))+1
with zipfile.ZipFile(run/'model6_trained.keras') as z:assert z.testzip() is None

epochs=np.arange(1,s['epochs_run']+1)
fig,axes=plt.subplots(1,3,figsize=(15,4.5),layout='constrained')
axes[0].plot(epochs,h['loss'],label='Training batches',color='#007f86')
axes[0].plot(epochs,h['val_loss'],label='Validation',color='#d97706')
axes[0].set(title='Categorical cross-entropy',xlabel='Epoch',ylabel='Loss')
axes[1].plot(epochs,100*np.asarray(h['accuracy']),label='Training batches',color='#007f86')
axes[1].plot(epochs,100*np.asarray(h['val_accuracy']),label='Validation',color='#d97706')
axes[1].set(title='Accuracy during fitting',xlabel='Epoch',ylabel='Accuracy (%)')
axes[2].step(epochs,h['learning_rate_used'],where='post',color='#7c3aed')
axes[2].set(title='Learning rate used',xlabel='Epoch',ylabel='Learning rate',yscale='log')
for ax in axes:
    ax.axvline(s['best_epoch'],color='#9f1239',ls='--',lw=1,label='Selected epoch')
    ax.grid(alpha=.15)
axes[0].legend(fontsize=8);axes[1].legend(fontsize=8);axes[2].legend(fontsize=8)
fig.suptitle('Step 9 baseline: seed 1070; checkpoint chosen by lowest validation loss',fontsize=14)
fig.savefig(run/'training_curves.png',dpi=150);plt.close(fig)

cm=np.asarray(s['validation']['confusion_matrix_true_rows_predicted_columns'])
normalized=cm/cm.sum(axis=1,keepdims=True)*100
fig,axes=plt.subplots(1,2,figsize=(10,4.5),layout='constrained')
for ax,values,title,percent in [(axes[0],cm,'Validation counts',False),(axes[1],normalized,'Validation recall by true class',True)]:
    ax.imshow(values,cmap='Blues',vmin=0,vmax=100 if percent else float(cm.max()))
    ax.set_xticks(range(3),['N','SVEB','VEB']);ax.set_yticks(range(3),['N','SVEB','VEB'])
    ax.set(title=title,xlabel='Predicted class',ylabel='True class')
    for i in range(3):
        for j in range(3):
            label=f'{values[i,j]:.1f}%' if percent else f'{values[i,j]:,}'
            threshold=50 if percent else cm.max()/2
            ax.text(j,i,label,ha='center',va='center',color='white' if values[i,j]>threshold else '#0f172a')
fig.suptitle(f"Selected epoch {s['best_epoch']}: minority-class performance needs review",fontsize=12)
fig.savefig(run/'validation_confusion_matrix.png',dpi=150);plt.close(fig)

review=Path('outputs/model6_review_log.md');text=review.read_text(encoding='utf-8')
text=text.replace('Current processing checkpoint: Steps 1-8 completed, including native TensorFlow/Keras execution and .keras save/reload. Step 9 has not started.',
                  'Current processing checkpoint: Steps 1-8 complete; Step 9 first baseline trained and saved. Validation minority-class performance is poor and requires review. Step 10 / DS2 evaluation has not started; ten-run repetition remains incomplete.')
reductions=[i+1 for i,(used,nxt) in enumerate(zip(h['learning_rate_used'],h['learning_rate_next'])) if nxt<used*(1-1e-6)]
updates={
'R21':f"| R21 | Step 9: learning-rate schedule | Exact adaptive schedule is not supplied. | Executed ReduceLROnPlateau: val_loss, factor 0.5, patience 5, min_delta 1e-4, cooldown 0, minimum 1e-6. Reductions occurred after epochs {', '.join(map(str,reductions))}; the last reduction was followed by stopping. These are our documented settings. |",
'R22':f"| R22 | Step 9: early stopping | Monitor, patience, min_delta and checkpoint details are unspecified. | Executed val_loss, patience 20, min_delta 1e-4, restore_best_weights=True. Stopped after {s['epochs_run']} epochs. Saved checkpoint with the raw minimum val_loss was selected explicitly: epoch {s['best_epoch']}. |",
'R23':"| R23 | Step 9: optimizer and randomness | Full optimizer/default/randomness details are not reported. | Executed Adam 0.001, beta1=0.9, beta2=0.999, epsilon=1e-7; no clipping or weight decay. One runtime/shuffle seed 1070; dense initialization already fixed at NumPy seed 1070. Deterministic ops; four intra-op/two inter-op CPU threads. Exact environment and configuration saved. |",
'R24':"| R24 | Steps 9-10: final fitting scope | Paper mentions more than 50k training examples while its Section 5.3 inner-training split has about 25k target examples. Final all-DS1 refit is not clearly described. | First baseline follows the explicit split: 25,291 weight-training and 25,264 validation examples; no all-DS1 weight refit. Poor validation results make this ambiguity a priority to review; it is not proof of the cause. |",
'R25':"| R25 | Step 10: ten-run reporting | The paper averages ten repetitions, without complete per-run details. | One Step 9 baseline is complete. Nine further repetitions and DS2 evaluation remain deferred. Do not describe this single validation run as the paper's ten-run test result. |"
}
lines=[]
for line in text.splitlines():
    if line.startswith('| R31 |'):continue
    changed=False
    for key,row in updates.items():
        if line.startswith('| '+key+' |'):
            lines.append(row);changed=True
            if key=='R25':lines.append(f"| R31 | Baseline minority-class failure | Step 9 seed 1070 predicts no SVEB examples on either training or validation; validation VEB recall is {s['validation']['per_class']['VEB']['recall_percent']:.2f}%. | Baseline validation accuracy {s['validation']['accuracy_percent']:.2f}% and macro F1 {s['validation']['macro_f1_percent']:.2f}%. Training contains only 149 SVEB targets and no class weighting, as Model 6 specifies. Review class imbalance, checkpoint policy and unspecified preprocessing/training-scope details before proceeding to final test. Cause not established; no post-result retuning or DS2 evaluation performed. |")
            break
    if not changed:lines.append(line)
text='\n'.join(lines)+'\n'
text=text.replace('Review before training. Flagging threshold is diagnostic only, not a physiological diagnosis or a filtering rule.',
                  'Step 9 baseline deliberately preserved these inputs unchanged; handling remains an open protocol review item. Flagging threshold is diagnostic only, not a filtering rule.')
text=text.replace('Executed; review pending before training. See the explicit paper-versus-implementation comparison below and 8,735 fixed-window references.',
                  'Executed in the Step 9 baseline; author-equivalence remains open. See the paper-versus-implementation comparison below and 8,735 fixed-window references.')
marker='## Protocol qualifications to preserve in reporting'
section=f'''## Step 9 baseline result and review checkpoint

One baseline was trained with seed 1070 and the previously documented preprocessing/settings. No RR clipping, additional record/beat exclusions, oversampling, or class weights were introduced after observing the results. Model 6 was compiled with categorical cross-entropy and Adam; Conv1D remained trainable.

Training stopped after {s['epochs_run']} epochs. The selected checkpoint is epoch {s['best_epoch']}, the lowest validation loss ({s['lowest_logged_validation_loss']:.6f}). Later epochs had higher accuracy but higher validation loss; selection was not changed retrospectively. Training took {s['elapsed_training_seconds']:.2f} seconds on the recorded CPU runtime.

The selected checkpoint has training accuracy {s['train']['accuracy_percent']:.2f}% and validation accuracy {s['validation']['accuracy_percent']:.2f}%. Validation macro F1 is {s['validation']['macro_f1_percent']:.2f}%. SVEB recall is 0% on both subsets, so the overall accuracy must not be presented as successful arrhythmia reproduction. Validation VEB recall is {s['validation']['per_class']['VEB']['recall_percent']:.2f}%.

The training set contains 149 SVEB examples (about 0.59%), versus 794 in validation. This is a plausible contributor to the failure but has not been isolated experimentally. Unreported normalization/padding conventions, final fitting scope, BN dynamics and early-stopping/checkpoint choices are also unresolved; do not assert any one as the proven cause.

DS2 inputs were not loaded by the training program, no DS2 metrics were computed, and no final-test-guided changes were made. The paper's 98.18% result is a DS2 test metric from its reported experiment; our current validation result is not a direct like-for-like comparison. Nine further repetitions and Step 10 testing remain unperformed. Preserve this baseline and review the failure before consuming the final test set.

'''
if '## Step 9 baseline result and review checkpoint' in text:
    before,rest=text.split('## Step 9 baseline result and review checkpoint',1)
    _,after=rest.split(marker,1)
    text=before+marker+after
text=text.replace(marker,section+marker)
history=f"| 2026-11-22 | Step 9 first baseline complete | Trained seed 1070 for {s['epochs_run']} epochs; selected epoch {s['best_epoch']} by validation loss. Saved/reloaded trained model. Validation accuracy {s['validation']['accuracy_percent']:.2f}%, macro F1 {s['validation']['macro_f1_percent']:.2f}%, SVEB recall 0%. | Minority-class failure open for review. No DS2 evaluation; remaining repetitions deferred. |"
text='\n'.join(line for line in text.splitlines() if not line.startswith('| 2026-11-22 | Step 9 first baseline complete |'))+'\n'
before,after=text.split('## References',1)
text=before.rstrip()+'\n'+history+'\n\n## References'+after
review.write_text(text,encoding='utf-8')
shutil.copyfile(review,run/'model6_review_log.md')

report=['# Model 6: Step 9 first training baseline', '',
'**Status:** one baseline trained and saved. Its minority-class performance is poor. Step 10 / DS2 evaluation and the remaining nine paper repetitions have not been performed.', '',
'## Training settings', '',
'| Setting | Executed value |','|---|---|',
'| Runtime / shuffle seed | 1070 |', '| Training / validation examples | 25,291 / 25,264 |',
'| Optimizer | Adam; initial learning rate 0.001; beta1 0.9; beta2 0.999; epsilon 1e-7 |',
'| Loss | Categorical cross-entropy on one-hot labels; no label smoothing |',
'| Batch size | 512; last partial batch retained |', '| Epoch limit | 500 |',
'| Class/sample weights, oversampling | None |',
'| LR callback | ReduceLROnPlateau on val_loss; factor 0.5; patience 5; min_delta 1e-4; minimum 1e-6 |',
'| Early stopping | val_loss; patience 20; min_delta 1e-4; restore best weights |',
'| Saved checkpoint selection | Smallest observed validation loss; no DS2 selection |',
'| Morphology / RR / templates | Unchanged from Steps 6-8, including long annotation gaps and all-DS1 template initialization |', '',
'The paper supplies the main optimizer, loss, batch size, epoch cap and Model 6 no-weighting choice. Detailed callback settings, randomness and preprocessing assumptions are documented implementation choices.', '',
'## Actual run', '',
f"- Epochs run: **{s['epochs_run']}**; selected checkpoint: **epoch {s['best_epoch']}**.",
f"- Lowest validation loss: **{s['lowest_logged_validation_loss']:.6f}**.",
f"- Training wall time: **{s['elapsed_training_seconds']:.2f} seconds**, about {s['mean_epoch_seconds']:.2f} seconds per epoch including initial tracing.",
f"- Optimizer updates during fitting: {s['total_optimizer_updates_during_fit']}; the selected checkpoint contains {s['selected_model_optimizer_updates']} updates.",
'- Training ceased after 20 epochs without a qualifying validation-loss improvement. Later higher validation accuracy was not used to replace the predefined loss-based selection policy.', '',
'![Training curves](run_seed1070/training_curves.png)', '',
'## Selected model results', '',
'These metrics were recomputed in inference mode using the selected checkpoint. Training accuracy here differs from the online, changing-weight batch accuracy recorded during fitting.', '',
'| Subset | Accuracy | Macro precision | Macro recall | Macro F1 |','|---|---:|---:|---:|---:|']
for subset in ['train','validation']:
    m=s[subset];report.append(f"| {subset} | {m['accuracy_percent']:.2f}% | {m['macro_precision_percent']:.2f}% | {m['macro_recall_percent']:.2f}% | {m['macro_f1_percent']:.2f}% |")
report += ['', 'Validation per-class results:', '',
'| Class | True examples | Predicted examples | Precision | Recall | F1 |','|---|---:|---:|---:|---:|---:|']
for name,m in s['validation']['per_class'].items():
    report.append(f"| {name} | {m['support']:,} | {m['predicted_count']:,} | {m['precision_percent']:.2f}% | {m['recall_percent']:.2f}% | {m['f1_percent']:.2f}% |")
report += ['', '**The selected model predicts no SVEB examples.** Its training SVEB recall is also zero. Thus 89.47% overall validation accuracy is not evidence of successful minority-class classification. The VEB recall is also weak.', '',
'![Validation confusion matrix](run_seed1070/validation_confusion_matrix.png)', '',
'## What is established and what is not', '',
'Established: native training executes; weights and BN statistics changed; the 1,267-parameter model remains structurally correct; the selected checkpoint can be saved and reloaded with matching outputs; dataset counts and split assignment checks passed.', '',
'Not established: reproduction of the paper\'s classification performance. The paper\'s 98.18% is a DS2 test result, whereas this report contains development-set metrics from one run. No DS2 file was loaded by the training code.', '',
'Potential issues to review, without claiming a proven cause:', '',
'1. Only 149 training SVEB examples versus 23,908 normal examples; Model 6 explicitly disables class weighting.',
'2. The selected validation-loss checkpoint is early (epoch 5); the learning-rate and early-stopping details are author-unspecified.',
'3. Per-beat min-max normalization, derivative conventions and midpoint clipping are our documented choices.',
'4. The paper\'s more-than-50k training-set discussion and its roughly-25k strict inner-training split need careful interpretation; no final all-DS1 refit was assumed.',
'5. Record 207 long eligible-annotation gaps were preserved; their effect is not isolated. All-DS1 template initialization means validation participates in initialization, as previously disclosed.', '',
'No post-result hyperparameter or preprocessing changes have been made. Review these items before Step 10 final testing. Nine further repetitions remain pending.', '',
'## Files', '',
'- `run_seed1070/model6_trained.keras`: selected, trained native Keras model including optimizer state.',
'- `run_seed1070/best_validation.keras`: the validation-loss checkpoint selected by the predefined rule.',
'- `run_seed1070/training_summary.json`, `run_config.json`: results, exact settings, environment and source fingerprints.',
'- `run_seed1070/history.csv`, `history.json`: every epoch, losses, accuracies and learning rates.',
'- `run_seed1070/train_predictions.npz`, `validation_predictions.npz`: predictions and anonymized source record/sample references for development diagnostics.',
'- `src/train_model6_step9.py`: the actual training program. It opens only train.npz and validation.npz.',
'- `model6_review_log.md`: latest assumptions, protocol qualifications and the new R31 minority-class failure item.', '',
'## Reproduce this baseline from the extracted package directory', '',
'Use the already prepared TensorFlow 2.20.0 project environment and the Step 6-7 input folder. Example for Windows Command Prompt:', '',
'```cmd',
'"C:\\Users\\hari2\\Documents\\Codex\\2026-11-22\\new-chat-2\\work\\model6_tf_env\\Scripts\\python.exe" src\\train_model6_step9.py --inputs "C:\\Users\\hari2\\Documents\\Codex\\2026-11-22\\new-chat-2\\outputs\\model6_steps6_7\\model_inputs" --initial-model step8\\native_tensorflow_check\\model6_untrained.keras --splits protocol\\paper_record_splits.json --output new_run_seed1070',
'```', '',
'A nonempty output directory is rejected to preserve prior evidence. The --seed argument controls runtime/shuffling; the supplied initial model already fixes the dense initialization. Different full repetitions require deliberately rebuilding the initial dense weights as well as setting their run seeds.', '',
'Sources: [paper](https://www.mdpi.com/1424-8220/23/3/1365), [Keras EarlyStopping](https://keras.io/api/callbacks/early_stopping/), [Keras ReduceLROnPlateau](https://keras.io/api/callbacks/reduce_lr_on_plateau/), [Keras Adam](https://keras.io/api/optimizers/adam/).', '']
root=Path('outputs/model6_through_step9')
shutil.copytree('outputs/model6_through_step8',root,dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
shutil.copytree(run,root/'run_seed1070',dirs_exist_ok=True)
(root/'protocol').mkdir(exist_ok=True)
shutil.copyfile('outputs/model6_steps1_3/paper_record_splits.json',root/'protocol/paper_record_splits.json')
shutil.copyfile('work/train_model6_step9.py',root/'src/train_model6_step9.py')
shutil.copyfile(review,root/'model6_review_log.md')
(root/'README.md').write_text('\n'.join(report),encoding='utf-8')
(Path('outputs/model6_step9')/'README.md').write_text('\n'.join(report),encoding='utf-8')
fingerprints=[]
for f in sorted(root.rglob('*')):
    if f.is_file() and f.name!='checkpoint_sha256.json':
        with f.open('rb') as stream:checksum=hashlib.file_digest(stream,'sha256').hexdigest()
        fingerprints.append({'file':f.relative_to(root).as_posix(),'sha256':checksum,'bytes':f.stat().st_size})
(root/'checkpoint_sha256.json').write_text(json.dumps(fingerprints,indent=2)+'\n')
archive=Path('outputs/model6_step9.zip')
with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as z:
    for f in sorted(root.rglob('*')):
        if f.is_file():z.write(f,arcname=root.name+'/'+f.relative_to(root).as_posix())
with zipfile.ZipFile(archive) as z:assert z.testzip() is None
print(json.dumps({'archive':str(archive.resolve()),'bytes':archive.stat().st_size,'files':len(fingerprints)+1,
                  'validation_accuracy':s['validation']['accuracy_percent'],'validation_macro_f1':s['validation']['macro_f1_percent'],
                  'SVEB_validation_recall':s['validation']['per_class']['SVEB']['recall_percent'],'DS2_evaluated':False},indent=2))
