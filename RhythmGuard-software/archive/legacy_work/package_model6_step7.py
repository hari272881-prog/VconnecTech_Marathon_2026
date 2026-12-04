"""Validate outputs, update the review log, and package code and Step 6-7 data."""
from pathlib import Path
from collections import Counter
import hashlib
import json
import shutil
import zipfile
import numpy as np
import pandas as pd

out=Path('outputs/model6_steps6_7');prior=Path('outputs/model6_steps4_5')
code=Path('outputs/model6_code_through_step7');(code/'src').mkdir(parents=True,exist_ok=True)
s6=json.loads((out/'step6_summary.json').read_text());s7=json.loads((out/'step7_summary.json').read_text())
splits=json.loads((prior/'previous_checkpoint/paper_record_splits.json').read_text())
quality=[];saved_verified=0
for subset,stats in s6['subsets'].items():
    with np.load(out/'model_inputs'/f'{subset}.npz',allow_pickle=False) as z:
        assert z['morphology'].shape==tuple(stats['morphology_shape'])
        assert z['rr_features'].shape==tuple(stats['rr_shape'])
        assert np.isfinite(z['morphology']).all() and np.isfinite(z['rr_features']).all()
        assert np.all(z['morphology'][:,0,0]==0)
        diff=np.diff(z['segments_normalized'].astype(np.float64),axis=1,prepend=z['segments_normalized'][:,:1])
        assert np.allclose(diff,z['morphology'][:,:,0],rtol=2e-5,atol=2e-7)
        pp=z['pre_post_seconds'];mu=z['local_global_means_seconds']
        expected=np.column_stack([pp[:,0]/mu[:,0],pp[:,1]/mu[:,0],pp[:,0]/mu[:,1],pp[:,1]/mu[:,1]])
        assert np.allclose(expected,z['rr_features'][:,:,0],rtol=1e-6,atol=1e-7)
        for idx in np.flatnonzero(np.max(pp,axis=1)>5):
            rec=int(z['record_ids'][idx]);bi=int(z['beat_timeline_indices'][idx])
            with np.load(prior/'resampled_records'/f'{rec}.npz',allow_pickle=False) as data:
                all_samples=data['original_annotation_samples'];all_symbols=data['annotation_symbols']
                peaks=all_samples[data['is_beat']]
                for side,which,start,stop in [('pre',0,peaks[bi-1],peaks[bi]),('post',1,peaks[bi],peaks[bi+1])]:
                    if pp[idx,which]<=5:continue
                    between=(all_samples>start)&(all_samples<stop)
                    markers=dict(sorted(Counter(all_symbols[between]).items()))
                    quality.append({'subset':subset,'row':int(idx),'record':rec,'subtype':str(z['subtypes'][idx]),
                                    'side':side,'interval_seconds':float(pp[idx,which]),'start_sample':int(start),
                                    'stop_sample':int(stop),'intervening_annotations':json.dumps(markers)})
        saved_verified+=len(z['labels'])
assert saved_verified==99828
pd.DataFrame(quality).to_csv(out/'rr_intervals_for_review.csv',index=False)
with np.load(out/'matched_filter_templates.npz',allow_pickle=False) as z:
    assert z['conv1d_kernel'].shape==(32,1,11) and np.isfinite(z['conv1d_kernel']).all()
    assert np.array_equal(z['conv1d_kernel'][:,0,:].T,z['mean_derivative_64'][:,16:48])
    assert int(z['counts'].sum())==50555
    assert np.array_equal(z['conv1d_bias'],np.zeros(11))
assert set(r for t in s7['templates'] for r in t['records']) <= set(splits['DS1'])
assert not set(r for t in s7['templates'] for r in t['records']) & set(splits['DS2'])
checks={'saved_examples_verified':saved_verified,'derivative_checks_passed':True,'rr_ratios_checked_from_saved_intervals':True,
        'template_shape_orientation_crop_verified':True,'template_source_is_DS1_only':True,
        'interval_review_threshold_seconds':5,'flagged_input_interval_occurrences':len(quality),
        'note':'The >5 second threshold only flags annotation gaps for review; it does not remove or clip data.'}
(out/'saved_data_checks.json').write_text(json.dumps(checks,indent=2)+'\n')

review=Path('outputs/model6_review_log.md')
text=review.read_text(encoding='utf-8')
text=text.replace('Current processing checkpoint: Steps 1-5 completed; Step 6 has not started.','Current processing checkpoint: Steps 1-7 completed; Step 8 has not started.')
updates={
'R06':'| R06 | Short-beat clipping | The paper says short segments are edge-padded without defining their boundaries. | Midpoint clipping followed by edge-repeat padding; mapped annotation stays at index 32. Used in Steps 6-7. | Executed; review pending before training. See the explicit paper-versus-implementation comparison below and 8,735 fixed-window references. |',
'R08':'| R08 | First/last beat retention | Signal-boundary and missing-RR policies are unspecified. | Step 5 kept 99,915 candidates. Step 6 removed 87 targets lacking pre/post RR, leaving 99,828. | Executed; review pending. Every removal is recorded in dropped_examples.csv; counts differ from paper annotation totals. |',
'R09':'| R09 | Amplitude normalization | Normalization formula and scope are not specified. | Executed: per-beat min-max scaling to [-1,1] after padding; a range <=1e-12 maps to zeros. No fitted cross-record statistics. | Author-equivalence unresolved. This is an explicit baseline assumption; raw segments are preserved and code supports none/zscore alternatives. |',
'R10':'| R10 | Discrete derivative | Stencil and boundary handling are not specified. | Executed: d[0]=0, d[k]=z[k]-z[k-1], retaining 64 samples. | Review pending; author method not established. |',
'R11':'| R11 | Derivative scaling | Division by the sampling period is not specified. | Executed unscaled differences; no multiplication by 128. | Review pending; same convention used for inputs and templates. |',
'R12':'| R12 | Processing order | Exact order is incomplete. | Executed: resample -> segment/edge-pad -> per-beat normalization -> difference -> mean by subtype -> central crop. | Review pending; order can affect normalization and padding artefacts. |',
'R13':'| R13 | RR definitions/order | Exact vector order is not supplied. | Executed: [pre/local, post/local, pre/global, post/global]. | Review pending; same order in all splits. |',
'R14':'| R14 | Moving-average indexing | Inclusion of current pre-RR is not explicit. | Executed: last min(i,80) and min(i,400) completed intervals through pre_i, excluding post_i. | Review pending. An indexed formula and worked example are included in the Step 6-7 report. |',
'R15':'| R15 | RR startup and record ends | Startup/end handling is not defined. | Executed: average available past intervals; discard targets without pre/post RR; no RR clipping. | Review pending. Dropped train=24, validation=19, test=44; all removals logged. |',
'R16':'| R16 | RR beat timeline | Exact accepted annotation subset is not fully specified. | Executed: all AAMI beat symbols before target filtering, including F/Q; original 360 Hz timestamps; no history crosses records. | Review pending, particularly annotation gaps noted in R28. |',
'R17':'| R17 | Template sequence, crop and bias | Full normalization/order and initial bias details are not provided. | Executed means of normalized derivative inputs, then [16:48] crop; zeros for 11 convolution biases. | Review pending. Kernel shape (32,1,11); no time reversal for Conv1D cross-correlation. |',
'R18':'| R18 | Template scope versus validation | The paper describes all-DS1 templates while reserving some DS1 records for validation. | Executed all-DS1 initialization using the 50,555 RR-eligible train+validation examples. DS2 excluded. | Protocol qualification: validation labels participate. Removing 43 DS1 endpoint targets before template fitting is our additional implementation choice. Four subtype templates rely entirely on validation. |'
}
lines=[]
for line in text.splitlines():
    replaced=False
    for key,row in updates.items():
        if line.startswith('| '+key+' |'):
            lines.append(row);replaced=True
            if key=='R16':lines.append('| R28 | Long gaps in eligible annotations | The paper does not specify handling of flutter/non-beat episodes or long gaps when constructing RR inputs. | Record 207 includes a 100.022-second eligible-annotation gap and RR ratios over 100. Inputs remain unchanged; intervals >5 seconds are flagged with intervening annotation markers. | Review before training. Flagging threshold is diagnostic only, not a physiological diagnosis or a filtering rule. |')
            break
    if not replaced:lines.append(line)
text='\n'.join(lines)+'\n'
text=text.replace('## Step 6: review before constructing model inputs','## Step 6: implemented baseline choices requiring review')
text=text.replace('All-DS1 template extraction would nevertheless let record 201 contribute to initial convolution weights.','All-DS1 template extraction now lets record 201 contribute to initial convolution weights.')
comparison='''## Edge-padding comparison: paper versus this implementation

The paper's Section 3 states that heartbeat segments shorter than 0.5 seconds are edge-padded. It does not provide the precise clipping boundaries, allocation of padding between the two sides, boundary rounding, or record-end policy. Our output is a documented interpretation of that description, not a verified copy of unpublished author code.

| Aspect | What the paper establishes | What we executed | Review status |
|---|---|---|---|
| Target length | 0.5 seconds, 64 samples at 128 Hz | Exactly 64 samples | Matches the stated target |
| Beat alignment | Centred on annotated R-peak | Requested [R-32,R+32), annotation at index 32 | Even-length endpoint convention is our choice |
| Short-beat treatment | Edge-padding is stated | Restrict available signal to midpoints between neighbouring beat annotations | Midpoint clipping is not explicitly stated in the paper |
| Neighbour set | Exact set not fully described | All AAMI beat annotations, including F/Q, before retaining target classes | Our documented choice |
| Midpoint rounding | Not specified | Ceil of each midpoint, with a half-open copied interval | Our documented choice |
| Values used to fill | Edge-padding terminology is used; no implementation shown | Repeat the first available sample on the left and the last available sample on the right | Consistent interpretation of edge-padding; exact author implementation unverified |
| Padding on each side | Not specified | Add only missing samples on each side, keeping the annotation at index 32 | Our documented choice |
| Beginning/end of recording | Not specified | Restrict to available recording; repeat its edge values | Our documented choice |
| RR handling | Pre/post RR are used; endpoint policy omitted | Step 6 removes targets without a pre/post RR | Additional assumption, distinct from waveform padding |

For example, a 48-sample available interval with the annotation at index 24 receives eight edge-repeat samples on each side, giving 64 samples and moving the annotation to index 32. We do not stretch the waveform to fill the window.

**Two different boundary operations:** `padtype='line'` extends the continuous record for the resampling FIR filter. `mode='edge'` repeats values when constructing a heartbeat window. These are separate operations.

The Step 5 comparison, before RR endpoint exclusions:

| Subset | Any padded window | Record-edge padding | Values changed by midpoint clipping versus fixed-window reference |
|---|---:|---:|---:|
| Training | 365 | 6 | 359 |
| Validation | 3,927 | 4 | 3,923 |
| Test | 4,467 | 14 | 4,453 |
| Total | 8,759 | 24 | 8,735 |

The 8,735 changed examples have fixed-window references in the Step 4-5 checkpoint. This enables a later controlled comparison without changing the original dataset. Padding choice must be decided from the protocol and development data before final DS2 evaluation.

'''
text=text.replace('## Protocol qualifications to preserve in reporting',comparison+'## Protocol qualifications to preserve in reporting')
text=text.replace('| 2026-11-22 | After Step 5 | Created this running log from the actual settings and outputs; separated author-specified facts, inferred choices, executed assumptions, and future proposals. | Open. No new processing step run. |',
'''| 2026-11-22 | After Step 5 | Created this running log from the actual settings and outputs; separated author-specified facts, inferred choices, executed assumptions, and future proposals. | Original entry: open; no new processing step had run at creation. |
| 2026-11-22 | After Step 7 | User authorized Steps 6-7; added explicit padding comparison, implemented min-max/difference/RR conventions, logged endpoint removals, built 11 DS1 templates, and added long-annotation-gap review item R28. | Implemented assumptions remain open for review; model building/training not started. |''')
review.write_text(text,encoding='utf-8')
shutil.copyfile(review,out/'model6_review_log.md');shutil.copyfile(review,code/'model6_review_log.md')

for file in ['model6_audit.py','model6_prepare_steps4_5.py','model6_prepare_steps6_7.py']:
    shutil.copyfile(Path('work')/file,code/'src'/file)
shutil.copyfile('work/run_until_step7.py',code/'run_until_step7.py')
shutil.copyfile(prior/'requirements_steps4_5.txt',code/'requirements.txt')
shutil.copyfile(prior/'environment.json',code/'environment.json')
(code/'reference_settings').mkdir(exist_ok=True)
for f in ['paper_record_splits.json','model6_reproduction_settings.json']:
    shutil.copyfile(prior/'previous_checkpoint'/f,code/'reference_settings'/f)
shutil.copyfile(out/'step6_summary.json',code/'reference_settings/step6_executed.json')
shutil.copyfile(out/'step7_summary.json',code/'reference_settings/step7_executed.json')

report=['# Model 6: Steps 6 and 7', '', 'Completed through Step 7. No model has been built or trained. These outputs use explicitly documented assumptions for details not supplied by the paper.', '',
'## Step 6: two model inputs', '',
'Each padded 64-sample heartbeat is independently mapped to [-1,1]:', '',
'`z[k] = 2 * (x[k] - min(x)) / (max(x) - min(x)) - 1`', '',
'A flat segment (range <= 1e-12) maps to zeros; no flat segments occurred. This formula is our baseline choice, not an author-specified formula. No statistics are fitted across patients. The code exposes `--normalization minmax`, `none`, and `zscore`; current output uses minmax.', '',
'The morphology input is `d[0]=0`, `d[k]=z[k]-z[k-1]`, without multiplying by 128. It has shape `(examples,64,1)`.', '',
'For annotated beat times t_i, let Delta_i=t_i-t_(i-1). At an interior beat i:', '',
'- pre = Delta_i; post = Delta_(i+1).',
'- local = mean of Delta_(max(1,i-79)) through Delta_i: at most 80 completed intervals.',
'- global = mean of Delta_(max(1,i-399)) through Delta_i: at most 400 completed intervals.',
'- RR vector = [pre/local, post/local, pre/global, post/global], shape `(examples,4,1)`.', '',
'The means include the current pre interval and exclude the following interval. They use available history at startup. Original annotation timestamps (sample/360) are retained for timing; history resets for every record. Valid beat annotations including F/Q remain in the timeline before selecting the N/SVEB/VEB targets.', '',
'The first and last eligible beat of each record lack one RR interval; affected target examples are removed and logged:', '',
'| Subset | Before | Dropped | Retained | N | SVEB | VEB |','|---|---:|---:|---:|---:|---:|---:|']
for subset,d in s6['subsets'].items():
    c=d['class_counts'];report.append(f"| {subset} | {d['before']:,} | {d['dropped']} | {d['after']:,} | {c['N']:,} | {c['SVEB']:,} | {c['VEB']:,} |")
worked=json.loads((out/'rr_worked_example.json').read_text())
report += ['', f"Total retained: **{saved_verified:,}**. The 87 removed examples comprise 83 N, two VEB and two SVEB targets. All removals are listed by record, original position and reason in `dropped_examples.csv`.", '',
f"Worked example from record {worked['record']}: pre={worked['pre_seconds']:.6f}s, post={worked['post_seconds']:.6f}s, local={worked['local_mean_seconds']:.6f}s, global={worked['global_mean_seconds']:.6f}s. Features={', '.join(f'{v:.6f}' for v in worked['features'])}.", '',
'**Long-annotation-gap review:** Record 207 contains a 100.022-second gap between eligible beat annotations across a flutter-marked region. It produces normalized RR ratios over 100. No synthetic beat locations, clipping, or additional exclusions were introduced. `rr_intervals_for_review.csv` flags intervals over five seconds and lists the intervening annotation markers. Five seconds is only an inspection threshold, not a medical criterion or a training exclusion. Decide handling before training; see R28 in the review log.', '',
'![Step 6 inputs](step6_example.png)', '', '## Step 7: matched-filter initialization', '',
'Following the stated all-DS1 template procedure, use the 50,555 retained train+validation examples. Average the normalized derivative waveforms separately for each of the 11 original beat subtypes. Retain the 64-sample averages for inspection, then crop samples [16:48] to obtain a 32-sample template per subtype.', '',
'The Conv1D initialization shape is `(32,1,11)`: kernel length 32, one input channel, 11 output filters. Templates are used directly as correlation kernels, with no time reversal. The 11 bias values are initialized to zero. These are initial weights for a later trainable Conv1D layer, not trained classifier weights.', '',
'| Filter | Subtype | Class | Examples | Train contribution | Validation contribution |','|---:|---|---|---:|---:|---:|']
for t in s7['templates']:
    report.append(f"| {t['filter_index']} | {t['subtype']} | {t['class']} | {t['count']:,} | {t['train_examples']:,} | {t['validation_examples']:,} |")
report += ['', 'DS2 never contributes to the templates. Four templates (e, S, a, E) use validation examples exclusively because those subtypes are absent from the strict training subset. This follows the all-DS1 initialization scope but means validation is involved in initialization. Template fitting after RR eligibility exclusions is an additional implementation convention; the paper does not fully specify this ordering.', '',
'![Matched-filter templates](matched_filter_templates.png)', '', '## Verification', '',
'- Synthetic tests cover flat-beat normalization, derivative boundaries, unequal RR intervals, the 80/400 moving-average indexing, and exclusion of future intervals from the means.',
f'- All {saved_verified:,} saved examples were reloaded and checked for dimensions and finite values; saved derivatives and RR ratios agree with their saved source values.',
'- All 11 template counts are positive. Their source records are DS1 only, and their count sum is 50,555.',
'- The saved kernel orientation and central crop agree exactly. The mean derivative agrees numerically with the derivative of the mean normalized signal.', '',
'## Output files', '',
'- `model_inputs/train.npz`, `validation.npz`, `test.npz`: morphology, RR inputs, labels, normalized signals and provenance.',
'- `matched_filter_templates.npz`: 64/32-sample templates, Conv1D kernel/bias initialization, subtype order and counts.',
'- `template_manifest.csv`, `template_source_examples.csv`: exact template sources, including split contributions.',
'- `input_manifest.csv`, `dropped_examples.csv`, `rr_intervals_for_review.csv`: input traceability and review items.',
'- `step6_summary.json`, `step7_summary.json`, `algorithm_checks.json`, `saved_data_checks.json`: exact settings and checks.',
'- `model6_review_log.md`: updated comparison of the paper with our implementation and the remaining open choices.', '',
'## Load outputs', '', '```python', 'import numpy as np',
'inputs = np.load("model_inputs/train.npz", allow_pickle=False)',
'X_shape = inputs["morphology"]     # (25291, 64, 1)',
'X_rr = inputs["rr_features"]      # (25291, 4, 1)',
'y = inputs["labels"]             # 0=N, 1=SVEB, 2=VEB',
'weights = np.load("matched_filter_templates.npz", allow_pickle=False)',
'kernel = weights["conv1d_kernel"] # (32, 1, 11)',
'bias = weights["conv1d_bias"]     # (11,)', '```', '',
'Step 8 remains unstarted. Dataset preprocessing and initial templates do not establish the paper\'s reported classification accuracy.', '',
'Sources: [paper Sections 3, 4.2, 5.2 and 5.3](https://www.mdpi.com/1424-8220/23/3/1365). Author-unspecified choices are explicitly marked in the review log.', '']
(out/'README.md').write_text('\n'.join(report),encoding='utf-8')
code_readme='''# Model 6 processing code through Step 7

This package contains the complete dataset audit, record splits, resampling, segmentation, derivative/RR feature extraction, and matched-filter initialization code executed so far. It does not build or train the classifier.

## Files

- `src/model6_audit.py`: Steps 1-3. Read-only source audit and split/configuration outputs.
- `src/model6_prepare_steps4_5.py`: Steps 4-5. Polyphase resampling, annotation alignment, edge-padded segments and plots.
- `src/model6_prepare_steps6_7.py`: Steps 6-7. Per-beat normalization, derivative/RR inputs, matched-filter templates and plots.
- `run_until_step7.py`: runs these stages in order and stops after Step 7.
- `model6_review_log.md`: paper-versus-implementation comparison, decisions and unresolved issues.
- `reference_settings/`: original paper settings and the exact Step 6-7 choices executed.
- `STEP6_7_REPORT.md`: measured results and verification summary.

## Environment

The actual run used the installed Anaconda Python 3.13.5 environment. Exact package versions are in `requirements.txt` and `environment.json`. In a suitable Python environment, install the requirements if needed:

```powershell
python -m pip install -r requirements.txt
```

## Reproduce from the original dataset

Run from the extracted code-package directory. Choose a new output directory outside the dataset:

```powershell
python run_until_step7.py --dataset 'C:\\Users\\hari2\\OneDrive\\Documents\\Final_year_project_B.Tech\\Dataset\\New_MIT_BIH_dataset' --output 'C:\\workspace\\model6_reproduction_step7' --normalization minmax --plots
```

Existing nonempty output directories are rejected. No source dataset files are modified. The dataset itself is not included in this code archive.

`minmax` is the current baseline assumption for the unspecified normalization formula. `none` and `zscore` are alternative configurable preprocessing modes, not additional experiments already performed or author-specified settings. Keep any comparison within the development protocol; final test data must not select the preprocessing mode.

## Current conventions to review

The baseline uses midpoint-clipped edge-padded beats, per-beat min-max normalization to [-1,1], an unscaled backward difference with a zero first value, past-only 80/400 RR means including the current pre interval, removal of targets missing pre/post RR, and all-DS1 template initialization after those removals. Templates therefore use validation labels; DS2 is excluded.

Record 207 has large RR values across a long eligible-annotation gap. Review R28 before training. No RR clipping or synthetic beat insertion has been applied.

Model building is Step 8 and training is Step 9; both remain unstarted.
'''
(code/'README.md').write_text(code_readme,encoding='utf-8')
shutil.copyfile(out/'README.md',code/'STEP6_7_REPORT.md')
for name in ['step6_example.png','matched_filter_templates.png','rr_intervals_for_review.csv','dropped_examples.csv']:
    shutil.copyfile(out/name,code/name)
# Include only our implementation, not private file-transfer helpers.
for folder,archive in [(code,Path('outputs/model6_code_through_step7.zip')),(out,Path('outputs/model6_steps6_7.zip'))]:
    fingerprints=[]
    for f in sorted(folder.rglob('*')):
        if f.is_file() and f.name!='checkpoint_sha256.json':
            with f.open('rb') as h:digest=hashlib.file_digest(h,'sha256').hexdigest()
            fingerprints.append({'file':f.relative_to(folder).as_posix(),'sha256':digest,'bytes':f.stat().st_size})
    (folder/'checkpoint_sha256.json').write_text(json.dumps(fingerprints,indent=2)+'\n')
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for f in sorted(folder.rglob('*')):
            if f.is_file():z.write(f,arcname=folder.name+'/'+f.relative_to(folder).as_posix())
    with zipfile.ZipFile(archive) as z:assert z.testzip() is None
    print(json.dumps({'archive':str(archive.resolve()),'bytes':archive.stat().st_size,'files':len(fingerprints)+1}))
print(json.dumps({'saved_examples_verified':saved_verified,'long_interval_flags':len(quality),'largest_gap':max(quality,key=lambda x:x['interval_seconds'])},indent=2))
