"""Finalize the existing Step 8 checkpoint after successful native Keras checks."""
from pathlib import Path
import hashlib
import importlib.metadata
import json
import platform
import shutil
import sys
import zipfile

out=Path('outputs/model6_step8');native=out/'native_tensorflow_check'
project=Path('outputs/model6_through_step8')
result=json.loads((native/'native_tensorflow_checks.json').read_text())
assert result['tensorflow_version']=='2.20.0' and result['save_reload_passed']
assert result['total_parameters']==1267 and result['trainable_parameters']==1245 and result['nontrainable_parameters']==22
assert result['optimizer_steps']==0 and not result['training_performed'] and not result['DS2_loaded']
with zipfile.ZipFile(native/'model6_untrained.keras') as z:
    assert {'config.json','metadata.json','model.weights.h5'}<=set(z.namelist())
    assert z.testzip() is None
runtime={'python':sys.version,'python_executable':sys.executable,'tensorflow':importlib.metadata.version('tensorflow'),
         'keras':importlib.metadata.version('keras'),'numpy':importlib.metadata.version('numpy'),'platform':platform.platform()}
(native/'environment.json').write_text(json.dumps(runtime,indent=2)+'\n')
checks=json.loads((out/'reference_checks.json').read_text())
checks['native_tensorflow_runtime']='passed: TensorFlow 2.20.0 / Keras '+runtime['keras']
checks['primary_keras_model_saved']=True
checks['native_tensorflow_forward_max_abs_difference']=result['numpy_max_abs_difference']
checks['native_keras_save_reload_passed']=True
(out/'reference_checks.json').write_text(json.dumps(checks,indent=2)+'\n')
spec=json.loads((out/'architecture_spec.json').read_text())
spec['status']='Step 8 complete: native TensorFlow/Keras execution, parameter counts, reference comparison and .keras save/reload passed.'
spec['runtime_verification']='Native TensorFlow and independent NumPy/PyTorch references verified; no training.'
(out/'architecture_spec.json').write_text(json.dumps(spec,indent=2)+'\n')

review=Path('outputs/model6_review_log.md');text=review.read_text(encoding='utf-8')
text=text.replace('Current processing checkpoint: Steps 1-7 completed. Step 8 architecture source and independent forward checks are ready; native TensorFlow execution/save-reload is blocked. Step 9 has not started.',
                  'Current processing checkpoint: Steps 1-8 completed, including native TensorFlow/Keras execution and .keras save/reload. Step 9 has not started.')
rows={
'R19':'| R19 | Convolution padding and bias | Length 64 implies same padding; even-kernel alignment is not explicitly documented. | Kernel 32, zero SAME padding 15 left/16 right, stride/dilation 1, bias enabled; Step 7 templates loaded directly. | Native TensorFlow forward and independent references passed. Author-equivalence remains a documented inference; convolution padding differs from heartbeat edge-repeat padding. |',
'R20':f"| R20 | Batch normalization and layer defaults | Full constructor defaults and framework versions are unspecified. | BN axis=-1, epsilon=0.001, momentum=0.99, gamma=1, beta=0, moving mean=0 and variance=1; TensorFlow 2.20.0 / Keras {runtime['keras']}. | Native counts verified: 1,267 total, 1,245 trainable, 22 BN statistics. Author-default equivalence remains a review item. |",
'R29':f"| R29 | Native framework verification | Original runtime was missing TensorFlow and managed download attempts failed. | Resolved: user installed TensorFlow 2.20.0 into the project environment. Native forward output matches NumPy within {result['numpy_max_abs_difference']:.9g}; untrained .keras save/reload passed. | Software/runtime blocker CLOSED. No training, optimizer updates or DS2 loading occurred. Native environment is recorded in the checkpoint. |"
}
text='\n'.join(next((row for key,row in rows.items() if line.startswith('| '+key+' |')),line) for line in text.splitlines())+'\n'
old="The primary source is TensorFlow/Keras, matching the paper's framework. It has not been run in native TensorFlow because the package is missing and downloads fail DNS resolution in this execution environment. An independent NumPy and PyTorch implementation has executed successfully with identical initialization arrays. This is a reference verification, not a framework switch for the primary training pipeline."
new=f"The primary TensorFlow/Keras implementation has now executed successfully in TensorFlow 2.20.0 / Keras {runtime['keras']}. Its output matches the independent NumPy reference within {result['numpy_max_abs_difference']:.9g}. The untrained model was saved as model6_untrained.keras and reloaded with matching output. The earlier missing-package/download blocker is resolved; the historical entry below records the earlier state."
text=text.replace(old,new)
text=text.replace('Native TensorFlow forward equivalence and untrained .keras save/reload remain pending before training. R28\'s long eligible-annotation-gap policy and earlier preprocessing assumptions also remain open for review.',
                  'Native TensorFlow forward equivalence and untrained .keras save/reload have passed. R28\'s long eligible-annotation-gap policy and earlier preprocessing assumptions remain open for review before training.')
history=f"| 2026-11-22 | Step 8 native verification complete | User installed TensorFlow 2.20.0. Verified parameter counts, native output/reference difference {result['numpy_max_abs_difference']:.9g}, unchanged weights, and untrained .keras save/reload. | Runtime blocker closed; Steps 1-8 complete. Step 9 not started. |"
before,after=text.split('## References',1)
if history not in before:before=before.rstrip()+'\n'+history+'\n\n'
text=before+'## References'+after
review.write_text(text,encoding='utf-8')
shutil.copyfile(review,out/'model6_review_log.md');shutil.copyfile(review,project/'model6_review_log.md')

readme=(project/'README.md').read_text(encoding='utf-8')
replacements={
'**Status:** architecture source and independent forward verification are ready. Native TensorFlow execution and untrained model save/reload remain blocked because TensorFlow is absent and package downloads fail DNS resolution. Step 9 has not started.':
f"**Status: Step 8 complete.** Native TensorFlow 2.20.0 / Keras {runtime['keras']} construction, parameter counts, forward comparison and untrained .keras save/reload have passed. Step 9 has not started.",
'The primary implementation is `src/build_model6_keras.py`, using TensorFlow/Keras as in the paper. The separately executed NumPy/PyTorch implementation is an independent inference reference. It does not replace the primary training framework.':
'The primary implementation is `src/build_model6_keras.py`, using TensorFlow/Keras as in the paper. Both native execution and the separate NumPy/PyTorch inference reference have passed their checks.',
'- Primary Keras source was syntax-checked. It was not imported/executed under TensorFlow because that dependency is unavailable. No native .keras file has been produced.':
f"- Native TensorFlow forward output differs from NumPy by at most **{result['numpy_max_abs_difference']:.9g}**. All model weights remain unchanged; untrained .keras save/reload passed. Native counts are 1,267 total / 1,245 trainable / 22 moving statistics.",
'## Finish native TensorFlow verification when installation is available':'## Re-run native TensorFlow verification',
'The second command must pass the 1,267/1,245/22 parameter checks and NumPy forward comparison, then save/reload `model6_untrained.keras`. A successful future run creates `native_tensorflow_checks.json`; its absence in this checkpoint means native validation has not occurred.':
'These commands reproduce checks already passed in this checkpoint. The actual saved model and measured checks are included under `step8/native_tensorflow_check/`.',
'The package installation was attempted in a workspace-isolated environment, not globally. No TensorFlow packages were installed because the download was unavailable.':
'After the earlier managed download attempts failed, the user installed TensorFlow successfully into the separate project environment. The native check was then executed there; exact Python/package versions are in `step8/native_tensorflow_check/environment.json`.',
'Complete native TensorFlow verification and review the already logged normalization, short-beat padding, RR startup/end conventions, all-DS1 template initialization and R28 long annotation gaps. This checkpoint makes no classification-accuracy claim.':
'Native TensorFlow verification is complete. Review the already logged normalization, short-beat padding, RR startup/end conventions, all-DS1 template initialization and R28 long annotation gaps before training. This untrained checkpoint makes no classification-accuracy claim.'
}
for a,b in replacements.items():readme=readme.replace(a,b)
if '- `step8/native_tensorflow_check/model6_untrained.keras`' not in readme:
    readme=readme.replace('- `step8/architecture_spec.json`, `layer_summary.csv`, `reference_checks.json`: architecture and measured checks.',
'''- `step8/architecture_spec.json`, `layer_summary.csv`, `reference_checks.json`: architecture and measured checks.
- `step8/native_tensorflow_check/model6_untrained.keras`: the actual native Keras model, not trained.
- `step8/native_tensorflow_check/model6_architecture.json`, `native_tensorflow_checks.json`, `environment.json`: native serialization, measured validation and runtime versions.''')
(project/'README.md').write_text(readme,encoding='utf-8');(out/'README.md').write_text(readme,encoding='utf-8')
for name in ['reference_checks.json','architecture_spec.json']:
    shutil.copyfile(out/name,project/'step8'/name)
shutil.copytree(native,project/'step8/native_tensorflow_check',dirs_exist_ok=True)
# Keep the nested historical README aligned with the main status if one exists.
if (project/'step8/README.md').exists():shutil.copyfile(project/'README.md',project/'step8/README.md')
fingerprints=[]
for f in sorted(project.rglob('*')):
    if f.is_file() and f.name!='checkpoint_sha256.json' and '__pycache__' not in f.parts and f.suffix!='.pyc':
        digest_builder=hashlib.sha256()
        with f.open('rb') as stream:
            for block in iter(lambda:stream.read(1024*1024),b''):digest_builder.update(block)
        digest=digest_builder.hexdigest()
        fingerprints.append({'file':f.relative_to(project).as_posix(),'sha256':digest,'bytes':f.stat().st_size})
(project/'checkpoint_sha256.json').write_text(json.dumps(fingerprints,indent=2)+'\n')
archive=Path('outputs/model6_step8.zip')
with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as z:
    for f in sorted(project.rglob('*')):
        if f.is_file() and '__pycache__' not in f.parts and f.suffix!='.pyc':
            z.write(f,arcname=project.name+'/'+f.relative_to(project).as_posix())
with zipfile.ZipFile(archive) as z:
    assert z.testzip() is None
    assert any(name.endswith('/model6_untrained.keras') for name in z.namelist())
print(json.dumps({'archive':str(archive.resolve()),'bytes':archive.stat().st_size,'native_checks':result,'runtime':runtime,'stage8_complete':True,'stage9_started':False},indent=2))
