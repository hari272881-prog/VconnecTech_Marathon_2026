"""Add verification tools/docs without changing saved training results or model bytes."""
from pathlib import Path
import csv,json,shutil,zipfile,hashlib
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/model6_binary_global_sampling';PACKAGE=ROOT/'outputs/model6_binary_global_sampling_package'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
before={p.relative_to(PACKAGE).as_posix():sha(p) for p in PACKAGE.rglob('*.keras')}
rows=[];studies=[]
for seed in [1070,1071,1072]:
    with np.load(OUT/'runs'/f'full_N_seed{seed}'/'pooled_test_predictions.npz',allow_pickle=False) as z:
        syms=z['subtypes'];pred=z['probabilities'].argmax(1);studies.append({s:float(100*np.mean(pred[syms==s]==(s!='N'))) for s in np.unique(syms)})
        if not rows:counts={s:int(np.sum(syms==s)) for s in np.unique(syms)}
for symbol,count in counts.items():
    values=[s[symbol] for s in studies];rows.append({'annotation':str(symbol),'test_examples':count,'correct_binary_label_recall_mean_percent':float(np.mean(values)),'sample_sd_percent':float(np.std(values,ddof=1)),'is_subtype_F1':False})
csvfile=ROOT/'outputs/model6_full_N_beat_type_detection.csv'
with csvfile.open('w',newline='',encoding='utf-8') as f:
    writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
shutil.copyfile(csvfile,OUT/csvfile.name);shutil.copyfile(csvfile,PACKAGE/csvfile.name)
guide=ROOT/'outputs/model6_how_to_check_code.md'
for dest in [OUT/'HOW_TO_CHECK_CODE.md',PACKAGE/'HOW_TO_CHECK_CODE.md']:shutil.copyfile(guide,dest)
for name in ['verify_model6_full_N.py','model6_prepare_steps4_5.py','model6_prepare_steps6_7.py','model6_ten_minute_transfer.py']:
    shutil.copyfile(ROOT/'work'/name,PACKAGE/'work'/name)
examples=PACKAGE/'verification_examples';examples.mkdir(exist_ok=True)
for name in ['model6_full_N_saved_metric_verification.log','model6_full_N_native_verification.log']:shutil.copyfile(ROOT/'outputs'/name,examples/name)
review=ROOT/'outputs/model6_review_log.md';text=review.read_text(encoding='utf-8')
heading='## Independent full-N verification and annotation-type audit'
marker='## Five global N-sampling configurations with patient-specific binary adaptation'
assert heading not in text
section='''## Independent full-N verification and annotation-type audit

R45: user requested beat-wise F1 and instructions for checking code independently. The current binary model has only N/non-N output classes; its mean class F1 values are N97.6811±0.4075% and nonN93.4260±1.0482% across seeds1070/1071/1072. It cannot output separate annotation-subtype F1 values. Instead, annotation-conditioned correct binary-label recall was computed with counts: L2752/99.6972%, R2256/94.4001%, A1244/77.5188%, a43/55.8140%, J51/4.5752%, j207/0.3221%, V2118/98.2688%, E1/0%, F210/74.4444%, Q5/73.3333%; N24434/98.5212%. No e or S examples occur in this post10min test set. Very small E/Q support precludes a reliable subtype estimate. High pooled nonN F1 hides poor J/j detection; this limitation remains open, not silently resolved by the aggregate score.

Added verify_model6_full_N.py, using independent scikit-learn metric calls, to check the three full-N runs, saved model hashes, literal labels and target identities without retraining. All three seeds reproduced the published comparison means. Optional native inference was additionally exercised for seed1070 record100 (1of22 records for that seed); this does not claim a new independent native rerun of every model. Native save/reload checks for all models remain documented in the original training study. Added a stepwise PowerShell guide, source-reading map and annotated-type detection CSV. No training settings, saved weights, class thresholds or existing experiment metrics were changed.

Evidence: model6_how_to_check_code.md, model6_full_N_beat_type_detection.csv, work/verify_model6_full_N.py and verification_examples in the updated model6_binary_global_sampling package.

'''
assert marker in text;text=text.replace(marker,section+marker)
review.write_text(text,encoding='utf-8');shutil.copyfile(review,PACKAGE/'model6_review_log.md')
readme=PACKAGE/'README.md';r=readme.read_text(encoding='utf-8');r+='\n## Checking this code yourself\n\nRead HOW_TO_CHECK_CODE.md. The package now includes work/verify_model6_full_N.py, which can verify saved full-N results without raw ECG inputs or retraining. Annotation-type detection recall and its limitations are in model6_full_N_beat_type_detection.csv; these are not subtype F1 scores.\n';readme.write_text(r,encoding='utf-8')
assert all(sha(PACKAGE/p)==h for p,h in before.items()),'Native model bytes changed unexpectedly.'
manifest=[{'file':p.relative_to(PACKAGE).as_posix(),'bytes':p.stat().st_size,'sha256':sha(p)} for p in sorted(PACKAGE.rglob('*')) if p.is_file() and p!=PACKAGE/'checkpoint_sha256.json']
(PACKAGE/'checkpoint_sha256.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
archive=ROOT/'outputs/model6_binary_global_sampling.zip'
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
    for p in sorted(PACKAGE.rglob('*')):
        if p.is_file():z.write(p,'model6_binary_global_sampling/'+p.relative_to(PACKAGE).as_posix())
with zipfile.ZipFile(archive) as z:
    assert z.testzip() is None
    assert all(hashlib.sha256(z.read('model6_binary_global_sampling/'+v['file'])).hexdigest()==v['sha256'] for v in manifest)
print(json.dumps({'archive_bytes':archive.stat().st_size,'verified_files':len(manifest),'unchanged_native_models':len(before),'guide':str(guide),'beat_type_detection':rows},indent=2))
