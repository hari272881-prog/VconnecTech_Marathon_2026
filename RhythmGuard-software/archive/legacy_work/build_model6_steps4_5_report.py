"""Validate and package the completed Steps 4-5 checkpoint."""
from pathlib import Path
import hashlib
import json
import shutil
import zipfile
import numpy as np
import matplotlib

out=Path('outputs/model6_steps4_5')
prior=Path('outputs/model6_steps1_3')
source_path=json.loads((prior/'dataset_audit.json').read_text())['dataset_path']
summary4=json.loads((out/'step4_summary.json').read_text())
summary5=json.loads((out/'step5_summary.json').read_text())
checks=json.loads((out/'algorithm_checks.json').read_text())
splits=json.loads((prior/'paper_record_splits.json').read_text())
assert summary4['completed'] and summary5['completed']
verified=0
for subset,stats in summary5['subsets'].items():
    with np.load(out/'heartbeat_segments'/f'{subset}.npz',allow_pickle=False) as d:
        assert d['segments_raw'].shape==(stats['beats'],64)
        assert d['segments_raw'].dtype==np.float32 and np.isfinite(d['segments_raw']).all()
        assert set(d['record_ids'])==set(splits[subset])
        for r in splits[subset]:
            mask=d['record_ids']==r
            with np.load(out/'resampled_records'/f'{r}.npz',allow_pickle=False) as source:
                signal=source['signal']
                assert np.array_equal(d['segments_raw'][mask,32],signal[d['samples_128'][mask]])
        verified+=stats['beats']
assert verified==99915
save_checks={'all_saved_segments_verified':verified,'shape_width':64,'dtype':'float32','all_values_finite':True,
             'all_r_annotations_at_index32':True,'record_assignments_match_step3':True,'no_target_beat_dropped_in_step5':True,
             'note':'RR first/last-beat availability is intentionally deferred to Step 6.'}
(out/'saved_data_checks.json').write_text(json.dumps(save_checks,indent=2)+'\n')
checkpoint=out/'previous_checkpoint';checkpoint.mkdir(exist_ok=True)
for name in ['dataset_audit.json','model6_reproduction_settings.json','paper_record_splits.json','record_manifest.csv','source_file_sha256.json']:
    shutil.copyfile(prior/name,checkpoint/name)
shutil.copyfile('work/model6_prepare_steps4_5.py',out/'model6_prepare_steps4_5.py')
settings=json.loads((prior/'model6_reproduction_settings.json').read_text())
choices=settings['implementation_choices_and_open_items']
choices['resampling']={'choice':summary4['resampling'],'status':'executed and checked in Step 4; method is an implementation choice'}
choices['r_peak_alignment']={'choice':summary4['annotation_mapping'],'status':'executed; original sample positions retained for future RR features'}
choices['segment_boundary']={'choice':summary5['segment_rule'],'status':summary5['rule_status']}
settings['completed_steps']=[1,2,3,4,5]
settings['not_started_steps']=[6,7,8,9,10,11,12]
settings['patient_overlap_clarification']={'weight_training_vs_test':'No shared patient from records 201/202; neither record is in weight-training.',
                                        'validation_vs_test':'Record 201 is validation; record 202 is test; same subject.',
                                        'template_initialization':'The recorded paper-literal all-DS1 scope would include 201; no templates fitted yet.'}
(out/'model6_settings_after_step5.json').write_text(json.dumps(settings,indent=2)+'\n')
env=summary4['environment'];env['matplotlib']=matplotlib.__version__
(out/'environment.json').write_text(json.dumps(env,indent=2)+'\n')
(out/'requirements_steps4_5.txt').write_text('\n'.join(f'{name}=={env[name]}' for name in ['numpy','pandas','scipy','matplotlib'])+'\n')
lines=['# Model 6 reproduction: Steps 4 and 5', '',
       'Status: all 44 selected MLII records have been resampled and all 99,915 three-class candidate beats have been extracted. Step 6 has not started. The original dataset is unchanged.', '',
       '## Step 4: Resampling and annotation alignment', '',
       'The original waveform contains 360 samples each second. We created a 128-sample-per-second version of the same recording. This changes the sampling grid, not the duration or the heartbeat identity.', '',
       '- Selected MLII by name in every record, including record 114 where it is the second channel.',
       '- Verified SHA-256 fingerprints of all 132 source files read against the Step 1 checkpoint.',
       '- Applied SciPy polyphase resampling with a rational factor of 16/45, a Kaiser-window FIR antialias filter (beta 5.0), and line extension at record edges.',
       '- Computed in float64 and saved the resampled signal as float32. This is storage precision, not neural-network quantization.',
       '- Each 650,000-sample record produces 231,112 resampled samples. The final fractional output interval is a consequence of integer array lengths.',
       '- Preserved all original annotation samples and symbols. New sample positions are `(old_sample * 16 + 22) // 45`, which rounds to the nearest 128 Hz sample.',
       '- Original sample positions are retained so later RR calculations can use the original 360 Hz timestamps instead of rounded timestamps.', '',
       f"Maximum annotation rounding error: **{summary4['max_rounding_error_ms']:.5f} ms**, below half of one 128 Hz sample (3.90625 ms). A peak at sample 3,600 in the original signal maps to sample 1,280: both represent 10 seconds.", '',
       'The paper specifies 128 Hz but not the exact resampling function, filter window, or edge extension. These settings are explicit reproduction choices. The antialias filter is required by downsampling; no additional baseline-removal, notch-filtering, or learned normalization was applied.', '',
       '## Step 5: Heartbeat windows and class labels', '',
       'Each saved example contains 64 raw ECG samples at 128 Hz, representing a 0.5-second window. The mapped annotation is at array index 32 (the 33rd stored sample). It is an annotated beat location, not a promise that this value is the largest positive waveform amplitude.', '',
       'The starting requested window is `[R-32, R+32)`. Its sample timestamps run from -250 ms to +242.1875 ms relative to the mapped annotation. The half-open window covers 0.5 seconds on the sampling grid.', '',
       '**Short-beat boundary assumption:** The paper says short segments are edge-padded but does not define their clipping boundaries. We restrict each window to the midpoints between its preceding/current/following annotated beats, as well as the recording boundaries. Missing samples are filled by repeating the nearest available edge value. The annotation remains at index 32; signals are not stretched. This midpoint rule is our documented interpretation, not a verified copy of the author\'s implementation.', '',
       'To keep this choice reviewable, the checkpoint also stores the simple fixed-window version for every example whose values differ under midpoint clipping. Unchanged windows need no duplicate copy. A fixed-window dataset can be recovered from the saved primary segments by replacing only the listed rows with their fixed-window reference values.', '',
       'All AAMI beat types, including F and Q, remain in the annotation timeline when finding neighbouring beats. The final saved labels retain only N, SVEB, and VEB. Rhythm markers, noise markers, and other non-beat annotations are excluded from the beat timeline.', '',
       '| Class ID | Output class | Original symbols |', '|---:|---|---|',
       '| 0 | N | N, L, R, e, j |', '| 1 | SVEB | A, S, J, a |', '| 2 | VEB | E, V |', '',
       '| Subset | Records | N | SVEB | VEB | Total | Raw array shape |', '|---|---:|---:|---:|---:|---:|---|']
for subset,d in summary5['subsets'].items():
    c=d['class_counts'];lines.append(f"| {subset} | {d['records']} | {c['N']:,} | {c['SVEB']:,} | {c['VEB']:,} | {d['beats']:,} | ({d['beats']}, 64) |")
lines += ['', 'No target beats have been dropped at this stage. Step 6 may remove record-end examples if both pre/post RR intervals are unavailable; those removals must be counted separately.', '',
          '| Subset | Windows with any edge padding | Record-boundary padding | Windows changed from fixed-window values |','|---|---:|---:|---:|']
for subset,d in summary5['subsets'].items():
    lines.append(f"| {subset} | {d['padded_beats']:,} | {d['record_boundary_padded_beats']:,} | {d['beats_changed_from_fixed_window']:,} |")
lines += ['', '## Verification', '',
          f"- All {verified:,} saved segments were loaded back and checked for width 64, float32 dtype, finite samples, and the correct record assignment.",
          '- Every stored segment\'s sample at index 32 exactly matches the resampled waveform at its mapped annotation.',
          '- Per-record and per-class counts match the audited primary annotations.',
          '- Synthetic edge cases check record-start/end padding and midpoint clipping.',
          f"- A 10 Hz sinusoid retains a gain of {checks['low_frequency_gain']:.6f}; a 100 Hz input is attenuated by {checks['high_frequency_100hz_attenuation_db']:.2f} dB, checking antialias behaviour.",
          '- An impulse at 9 seconds remains aligned to 9 seconds after resampling.', '',
          '![Resampling and heartbeat examples](step4_5_examples.png)', '',
          '![Padding comparison](padding_example.png)', '',
          '## Files', '',
          '- `resampled_records/RECORD.npz`: the 128 Hz MLII waveform, original and mapped annotation samples, symbols, and beat masks.',
          '- `resampled_records/RECORD_annotation_alignment.csv`: human-readable annotation alignment and timing errors.',
          '- `heartbeat_segments/train.npz`, `validation.npz`, `test.npz`: raw segments, integer labels, original subtypes, record IDs, timestamps, and padding metadata.',
          '- `heartbeat_segments/SUBSET_fixed_window_reference.npz`: only the changed rows and their un-clipped fixed-window values.',
          '- `beat_manifest.csv`: one traceable row per saved example, including the original annotation, output row, split, copied boundaries, and padding counts.',
          '- `step4_summary.json`, `step5_summary.json`, and `saved_data_checks.json`: processing decisions, counts, and verification results.',
          '- `model6_settings_after_step5.json`: updated settings, with unresolved normalization and future choices still marked.',
          '- `previous_checkpoint/`: the Step 1-3 specifications and provenance needed to rerun the program.',
          '- `model6_prepare_steps4_5.py`, `requirements_steps4_5.txt`, `environment.json`: processing code and exact environment versions.', '',
          'Load a subset without allowing pickled Python objects:', '',
          '```python', 'import numpy as np', 'data = np.load("heartbeat_segments/train.npz", allow_pickle=False)',
          'raw_segments = data["segments_raw"]  # (25315, 64)',
          'labels = data["labels"]              # 0=N, 1=SVEB, 2=VEB',
          '# These are raw waveform windows, not yet derivative/RR model inputs.', '```', '',
          'To reproduce the outputs from the extracted checkpoint directory (using a Python environment with the recorded dependencies):', '',
          '```powershell',
          'python model6_prepare_steps4_5.py --stage selftest --output rerun',
          f"python model6_prepare_steps4_5.py --stage 4 --source '{source_path}' --prior previous_checkpoint --output rerun",
          'python model6_prepare_steps4_5.py --stage 5 --prior previous_checkpoint --output rerun',
          'python model6_prepare_steps4_5.py --stage plots --output rerun', '```', '',
          'Output directories must be outside the original dataset. The original CSV/JSON dataset is needed to rerun Step 4 and generate the original-vs-resampled plot. It is not duplicated inside this checkpoint.', '',
          '## What remains for Step 6?', '',
          'Compute the first-derivative morphology input and four normalized RR features. Amplitude normalization remains an explicit unresolved paper detail. No derivative features, RR features, templates, model weights, or training results have been generated.', '',
          'The split is unchanged: 201 is validation and 202 is test. They are the same subject, but neither is in the strict weight-training subset. The previously documented all-DS1 template procedure remains a separate initialization qualification for Step 7.', '',
          '## Sources', '',
          '- [Paper Section 3](https://www.mdpi.com/1424-8220/23/3/1365): MLII, 128 Hz, 64-sample windows, short-beat edge padding, and class mapping.',
          '- [SciPy resample_poly documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.resample_poly.html): polyphase FIR antialias resampling and boundary extension.', '']
(out/'README.md').write_text('\n'.join(lines),encoding='utf-8')
fingerprints=[]
for file in sorted(out.rglob('*')):
    if file.is_file() and file.name!='checkpoint_sha256.json':
        with file.open('rb') as f:digest=hashlib.file_digest(f,'sha256').hexdigest()
        fingerprints.append({'file':file.relative_to(out).as_posix(),'size_bytes':file.stat().st_size,'sha256':digest})
(out/'checkpoint_sha256.json').write_text(json.dumps(fingerprints,indent=2)+'\n')
bundle=out.parent/'model6_steps4_5.zip'
with zipfile.ZipFile(bundle,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
    for f in sorted(out.rglob('*')):
        if f.is_file():z.write(f,arcname='model6_steps4_5/'+f.relative_to(out).as_posix())
with zipfile.ZipFile(bundle) as z:assert z.testzip() is None
print(json.dumps({'archive':str(bundle.resolve()),'bytes':bundle.stat().st_size,'MiB':bundle.stat().st_size/1024**2,'file_count':len(fingerprints)+1,'verified_segments':verified,'subsets':summary5['subsets']},indent=2))
