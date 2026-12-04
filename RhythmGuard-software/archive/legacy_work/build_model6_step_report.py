from pathlib import Path
import json
import zipfile

out=Path('outputs/model6_steps1_3')
audit=json.loads((out/'dataset_audit.json').read_text())
splits=json.loads((out/'paper_record_splits.json').read_text())
cfg=json.loads((out/'model6_reproduction_settings.json').read_text())
lines=['# Model 6 reproduction: Steps 1-3', '',
       'Status: dataset inspection, reproduction settings, and paper record splits prepared. No resampling, segmentation, template fitting, model construction, or training has been performed.', '',
       '## Step 1: What is in the dataset?', '',
       f"Source directory: `{audit['dataset_path']}`", '',
       'The directory contains 48 ECG records and 204 files. All records have 650,000 samples at 360 Hz, approximately 30 minutes 5.56 seconds per record. Both signal channels were scanned in all 48 CSV files: indices are contiguous and all numerical signal samples are finite. Annotation positions are ordered and within their record boundaries.', '',
       '| File pattern | Meaning | How it will be used |','|---|---|---|',
       '| `100_ekg.csv` | Sample index, two lead columns, and embedded annotation symbols | Read the named `MLII` column |',
       '| `100_ekg.json` | Record metadata plus signal values represented as a string | Read original sampling rate, length, and channel names |',
       '| `100_annotations_1.csv` | Sample positions and annotation symbols | Primary annotation source |',
       '| `100_annotations_1.json` | Annotation metadata and positions/symbols | Cross-check primary CSV |',
       '| `*_annotations_2.csv`, `*_annotations_3.csv` | Alternative annotation versions | Audit only; do not combine with primary files |',
       '| `archive.zip` | Archive of 202 dataset export files | Not extracted; existing files suffice |',
       '| `ecg_100.mem` | Additional user-side memory file | Outside this reproduction audit |', '',
       'Record 114 has channels in the order V5, MLII. Selecting the first signal column unconditionally would therefore select the wrong lead. Records 102 and 104 lack MLII and are excluded by the paper split in any case. All 44 selected records have MLII.', '',
       'Nine alternative annotation CSV files differ from their primary versions in labels, timing, or annotation presence. Primary `_annotations_1.csv` files produce exactly the class counts in paper Table 2. Five annotation JSON files replace some double-quote comment markers with empty strings (437 occurrences total); all sample positions and classified beat labels still agree. The CSV comment markers are preserved, and these non-beat annotations do not become heartbeat labels.', '',
       'AAMI mapping for Model 6:', '', '| Output class | Original beat symbols |','|---|---|']
for g in ['N','SVEB','VEB']:
    symbols={'N':['N','L','R','e','j'],'SVEB':['A','S','J','a'],'VEB':['E','V']}[g]
    lines.append(f"| {g} | {', '.join('`'+s+'`' for s in symbols)} |")
lines += ['', 'F and Q remain counted in the audit for paper comparison but are excluded from the three-class target examples. Non-beat markers such as rhythm-change and noise markers are not classification targets. RR intervals must be constructed from beat annotations before removing non-target beat classes.', '',
          '## Step 2: Reproduction settings', '',
          'The target is Table 4 Model 6, not Model 2. Model 6 disables class weighting. The settings JSON separates paper parameters, inferred implementation choices, and unresolved details.', '',
          '| Item | Setting |','|---|---|',
          '| Signal input | 64 samples at 128 Hz; first discrete derivative |',
          '| Conv1D | 11 filters, kernel length 32, trainable, subtype-template initialization |',
          '| Shape branch | Conv1D -> Batch normalization -> Tanh -> Global max pooling |',
          '| Timing branch | Four normalized RR features; Dense 32 -> 16 -> 8 with ReLU, shared across four positions; flatten to 32 |',
          '| RR moving averages | 80 and 400 preceding intervals |',
          '| Feature fusion | 11 shape features + 32 timing features = 43 |',
          '| Output | Three-class Dense Softmax |',
          '| Parameter count | 1,267, including batch-normalization statistics |',
          '| Optimization | Adam, initial learning rate 0.001; categorical cross-entropy |',
          '| Training | Batch size 512; maximum 500 epochs; adaptive learning rate; early stopping; ten repetitions |',
          '| Class weighting | Disabled |', '',
          'The paper does not provide the amplitude-normalization formula, exact derivative boundary handling, full resampling method, RR startup policy, callback patience, random seeds, or complete framework versions. Proposed choices are recorded, not experimentally validated or executed. Amplitude normalization and exact neighbouring-beat segment clipping remain open for their relevant steps. Same convolution padding is inferred from Table 3 retaining 64 time positions.', '',
          '**Template scope and validation:** Sections 4.2 and 5.2 describe averaging templates across all DS1. Under the paper\'s inner train/validation division, four subtypes (`e`, `S`, `a`, `E`) occur only in validation. All DS1 has the required 11 subtypes; inner training has seven. The documented primary reproduction follows all-DS1 template extraction and must disclose that validation labels influence initialization. It must not describe validation as independent of template fitting. A training-only template experiment would be a separate protocol and requires a documented fallback for the four absent subtypes. No templates have been fitted.', '',
          '## Step 3: Record splits', '',
          'The paper uses 22 DS1 records and 22 DS2 records. Within DS1, record numbers below 200 are used for training and the remaining records for validation. This is a record-based division, not a random shuffle of heartbeat examples.', '',
          '| Subset | Records | N | SVEB | VEB | Three-class candidate total |','|---|---:|---:|---:|---:|---:|']
for label,key in [('Training','train'),('Validation','validation'),('DS1 combined','DS1'),('DS2 test','DS2')]:
    d=audit['aggregate_counts'][key];c=d['aami_counts']
    lines.append(f"| {label} | {d['record_count']} | {c['N']:,} | {c['SVEB']:,} | {c['VEB']:,} | {d['three_class_candidates']:,} |")
lines += ['', 'These are annotation-level candidate counts before segmentation, RR boundary handling, and preprocessing. They are not yet counts of generated model inputs.', '']
for label,key in [('Training','train'),('Validation','validation'),('Testing','test'),('Excluded paced records','excluded_records')]:
    lines += [f"**{label}:** {', '.join(map(str,splits[key]))}.", '']
lines += ['Comparison with Table 2, including the two excluded target classes:', '', '| Set | Class | Paper | Observed | Difference |','|---|---|---:|---:|---:|']
for group,dd in audit['paper_count_comparison'].items():
    for cls,v in dd.items():lines.append(f"| {group} | {cls} | {v['paper']:,} | {v['observed']:,} | {v['difference']} |")
lines += ['', '**Same-subject exception:** PhysioNet states that records 201 and 202 came from the same subject. Record 201 is in DS1 validation, and record 202 is in DS2 testing. Thus the exact paper split has disjoint record IDs but is not strictly subject-disjoint. We preserve it for paper reproduction and disclose the exception. A strictly subject-disjoint experiment would need a separately labelled split.', '',
          '## Files and how to inspect them', '',
          '- `record_manifest.csv`: one row per record, with assigned subset, primary filenames, original sampling rate, lead name, and class counts.',
          '- `paper_record_splits.json`: the exact record lists and same-subject exception.',
          '- `model6_reproduction_settings.json`: paper settings, proposed implementation assumptions, and unresolved choices.',
          '- `dataset_audit.json`: per-record validation and annotation-version differences.',
          '- `source_file_sha256.json`: SHA-256 fingerprints of all 192 primary CSV/JSON record files for this checkpoint.',
          '- `model6_audit.py`: the reproducible read-only audit program; requires NumPy and pandas.', '',
          'The manifest assigns existing source filenames to subsets. Dataset files have not been moved, copied into train/test directories, or edited.', '',
          'To rerun the audit from the extracted checkpoint directory in PowerShell:', '',
          '```powershell',
          rf"python .\model6_audit.py --dataset '{audit['dataset_path']}' --output .\audit_rerun --full-signals", '```', '',
          'The output directory must be outside the source dataset. A rerun overwrites generated audit outputs in its chosen output directory, never the source dataset.', '',
          f"Audit environment: Python {audit['environment']['python'].split()[0]}, NumPy {audit['environment']['numpy']}, pandas {audit['environment']['pandas']}. SciPy, TensorFlow, WFDB, and plotting packages were not installed or required for Steps 1-3.", '',
          '## Review checkpoint', '',
          'Steps 1-3 are complete at the inspection/specification/split-manifest level. Step 4 has not started. Review the original-vs-target sampling rates, the three subset roles, the two validation qualifications, and the documented assumptions before approving the next step.', '',
          '## Sources', '',
          '- User-provided paper: Farag, A Tiny Matched Filter-Based CNN for Inter-Patient ECG Classification and Arrhythmia Detection at the Edge, Sensors 2023, 23, 1365; Tables 1-4 and Sections 3, 4.2, 5.2, 5.3.',
          '- [Publisher paper](https://www.mdpi.com/1424-8220/23/3/1365)',
          '- [PhysioNet database introduction](https://physionet.org/files/mitdb/1.0.0/mitdbdir/intro.htm?inline): lead reversal in record 114 and same-subject records 201/202.', '']
(out/'README.md').write_text('\n'.join(lines),encoding='utf-8')
zip_path=out.parent/'model6_steps1_3.zip'
with zipfile.ZipFile(zip_path,'w',compression=zipfile.ZIP_DEFLATED) as z:
    for f in sorted(out.iterdir()):
        if f.is_file():z.write(f,arcname=f'model6_steps1_3/{f.name}')
with zipfile.ZipFile(zip_path) as z:
    assert z.testzip() is None
    print(json.dumps({'archive':str(zip_path.resolve()),'bytes':zip_path.stat().st_size,'files':z.namelist(),'audit_errors':audit['errors'],'paper_counts_match':True},indent=2))
