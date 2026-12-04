"""Package the architecture checkpoint and state native-runtime limits explicitly."""
from pathlib import Path
import ast
import hashlib
import json
import shutil
import zipfile
import numpy as np
from model6_architecture import numpy_forward,initialize_weights

out=Path('outputs/model6_step8')
checks=json.loads((out/'reference_checks.json').read_text())
spec=json.loads((out/'architecture_spec.json').read_text())
with np.load(out/'initial_weights.npz',allow_pickle=False) as z:w={k:z[k] for k in z.files}
with np.load('outputs/model6_steps6_7/matched_filter_templates.npz',allow_pickle=False) as t:
    assert np.array_equal(w['conv_kernel'],t['conv1d_kernel'])
    assert np.array_equal(w['conv_bias'],t['conv1d_bias'])
regenerated=initialize_weights(Path('outputs/model6_steps6_7/matched_filter_templates.npz'))
assert all(np.array_equal(w[k],regenerated[k]) for k in w)
with np.load('outputs/model6_steps6_7/model_inputs/train.npz',allow_pickle=False) as z:
    x=z['morphology'][:8];r=z['rr_features'][:8]
probabilities,layers=numpy_forward(x,r,w)
np.savez_compressed(out/'verification_examples.npz',morphology=x,rr_features=r,initial_probabilities=probabilities,
                    source_split=np.asarray('train'),source_rows=np.arange(8,dtype=np.int32))
# Each RR position uses the same weights without mixing positions before flattening.
r_changed=r.copy();r_changed[:,2,0]+=.25
_,changed=numpy_forward(x,r_changed,w)
for name in ['rr_dense1','rr_dense2','rr_dense3']:
    assert np.array_equal(layers[name][:,[0,1,3],:],changed[name][:,[0,1,3],:])
checks['template_initialization_exact_match']=True
checks['rr_positions_remain_independent_before_flatten']=True
checks['weight_npz_round_trip_passed']=True
checks['seeded_initialization_repeatable']=True
checks['native_tensorflow_runtime']='blocked: TensorFlow unavailable; package download URL DNS resolution failed'
checks['primary_keras_model_saved']=False
(out/'reference_checks.json').write_text(json.dumps(checks,indent=2)+'\n')
spec['status']='Architecture source implemented and reference verified; native TensorFlow execution and .keras save/reload pending.'
(out/'architecture_spec.json').write_text(json.dumps(spec,indent=2)+'\n')

review=Path('outputs/model6_review_log.md')
text=review.read_text(encoding='utf-8')
text=text.replace('Current processing checkpoint: Steps 1-7 completed; Step 8 has not started.',
                  'Current processing checkpoint: Steps 1-7 completed. Step 8 architecture source and independent forward checks are ready; native TensorFlow execution/save-reload is blocked. Step 9 has not started.')
rows={
'R19':'| R19 | Convolution padding and bias | Length 64 implies same padding; even-kernel alignment is not explicitly documented. | Implemented kernel 32 with zero padding 15 left/16 right, stride/dilation 1, bias enabled; template weights loaded directly. | Independent NumPy/PyTorch reference checked; native Keras check pending. This convolution padding is distinct from heartbeat edge-repeat padding. |',
'R20':'| R20 | Batch normalization and layer defaults | Epsilon, momentum, initializers and exact framework versions are unspecified. | Explicit BN axis=-1, epsilon=0.001, momentum=0.99, gamma=1, beta=0, moving mean=0 and variance=1. Dense initialization is tracked in R30. | Architecture counts: 1,267 total, 1,245 trainable, 22 BN statistics. Native TensorFlow execution is blocked; see R29. |'
}
result=[]
for line in text.splitlines():
    if line.startswith('| R29 |') or line.startswith('| R30 |'):
        continue
    updated=False
    for key,value in rows.items():
        if line.startswith('| '+key+' |'):
            result.append(value);updated=True
            if key=='R20':
                result.append('| R29 | Native framework verification | Paper uses TensorFlow/Keras; no TensorFlow installation exists in the checked Windows Python environments. | Primary Keras builder written. Independent NumPy/PyTorch inference agrees within 4.3e-7 and gradients are connected without updates. Package download failed DNS lookup; native .keras creation and save/reload remain pending. | Do not claim native TensorFlow verification or call Step 8 fully complete. The existing neuralset environment was used for the independent reference after an OpenMP conflict in the base environment; no unsafe duplicate-runtime override was used. |')
                result.append('| R30 | Dense initial weights and seed | The paper does not provide random seeds or exact dense-layer draws. | Explicit NumPy default_rng(1070), Glorot-uniform dense kernels, zero biases; arrays are supplied as constants to the primary builder for reproducible checks. | Our reproducibility convention. It uses the standard Glorot distribution but does not claim the author\'s exact random initialization. |')
            break
    if not updated:result.append(line)
text='\n'.join(result)+'\n'
text=text.replace('## Steps 7-8: templates and architecture\n\n| ID | Topic | What needs review | Current position |\n|---|---|---|---|',
                  '## Steps 7-8: templates and architecture\n\n| ID | Topic | What is unspecified | Current implementation | Review status |\n|---|---|---|---|---|')
if '## Step 8 architecture checkpoint' in text:
    before,rest=text.split('## Step 8 architecture checkpoint',1)
    _,after=rest.split('## Protocol qualifications to preserve in reporting',1)
    text=before+'## Protocol qualifications to preserve in reporting'+after
text=text.replace('## Protocol qualifications to preserve in reporting',
'''## Step 8 architecture checkpoint

The primary source is TensorFlow/Keras, matching the paper's framework. It has not been run in native TensorFlow because the package is missing and downloads fail DNS resolution in this execution environment. An independent NumPy and PyTorch implementation has executed successfully with identical initialization arrays. This is a reference verification, not a framework switch for the primary training pipeline.

The RR Dense layers operate on the last axis of shape (batch,4,1), preserving four positions through units 32,16,8 and flattening only afterward. Flattening the four RR values before Dense 32 would produce a different model and parameter count.

There are three distinct padding operations: linear extension at record edges for resampling; edge-repeat padding of short heartbeat segments; and zero-valued SAME padding inside Conv1D. Their roles and settings must remain separate.

Checks passed: exact template loading; 1,267 total parameters; 1,245 trainable parameters; 22 moving-statistic values; intermediate shapes; synthetic and eight training-example forward passes; finite Softmax outputs summing to one; independent RR-position processing; gradient connectivity; and unchanged initial parameters/statistics. No optimizer steps, fitted BN updates, epochs, accuracy evaluation, or DS2 loading occurred.

Native TensorFlow forward equivalence and untrained .keras save/reload remain pending before training. R28's long eligible-annotation-gap policy and earlier preprocessing assumptions also remain open for review.

## Protocol qualifications to preserve in reporting''')
history='| 2026-11-22 | Step 8 source/reference checkpoint | Implemented the primary Keras architecture and deterministic initial weights; independently verified inference and gradient connectivity. TensorFlow package download is unavailable due to DNS failure. | Native TensorFlow forward and save/reload pending; no training started. |'
text='\n'.join(line for line in text.splitlines() if not line.startswith('| 2026-11-22 | Step 8 source/reference checkpoint |'))+'\n'
before,after=text.split('## References',1)
text=before.rstrip()+'\n'+history+'\n\n## References'+after
review.write_text(text,encoding='utf-8')

project=Path('outputs/model6_through_step8');(project/'src').mkdir(parents=True,exist_ok=True)
(project/'step8').mkdir(exist_ok=True)
for name in ['model6_audit.py','model6_prepare_steps4_5.py','model6_prepare_steps6_7.py','model6_architecture.py','build_model6_keras.py']:
    source=Path('work')/name;ast.parse(source.read_text());shutil.copyfile(source,project/'src'/name)
shutil.copyfile('work/run_until_step7.py',project/'run_until_step7.py')
shutil.copyfile(review,project/'model6_review_log.md')
shutil.copyfile(review,out/'model6_review_log.md')
for file in out.iterdir():
    if file.is_file() and file.name!='model6_review_log.md':shutil.copyfile(file,project/'step8'/file.name)
shutil.copyfile('outputs/model6_steps6_7/matched_filter_templates.npz',project/'step8/matched_filter_templates.npz')
(project/'tensorflow_requirements.txt').write_text('tensorflow==2.20.0\n')
(project/'reference_requirements.txt').write_text('numpy==1.26.4\ntorch==2.3.1\n')
shutil.copyfile('outputs/model6_code_through_step7/requirements.txt',project/'preprocessing_requirements.txt')
sources={'paper':'https://www.mdpi.com/1424-8220/23/3/1365',
         'keras_conv1d':'https://keras.io/api/layers/convolution_layers/convolution1d/',
         'keras_dense':'https://keras.io/api/layers/core_layers/dense/',
         'keras_batch_norm':'https://keras.io/api/layers/normalization_layers/batch_normalization/'}
(project/'sources.json').write_text(json.dumps(sources,indent=2)+'\n')
max_error=max(v for values in checks['numpy_vs_torch_max_abs_errors'].values() for v in values.values())
report=['# Model 6: Step 8 architecture checkpoint', '',
'**Status:** architecture source and independent forward verification are ready. Native TensorFlow execution and untrained model save/reload remain blocked because TensorFlow is absent and package downloads fail DNS resolution. Step 9 has not started.', '',
'The primary implementation is `src/build_model6_keras.py`, using TensorFlow/Keras as in the paper. The separately executed NumPy/PyTorch implementation is an independent inference reference. It does not replace the primary training framework.', '',
'## Architecture', '',
'| Branch / layer | Output shape, excluding batch | Parameters |', '|---|---|---:|',
'| Morphology input | 64 x 1 | 0 |', '| Conv1D: 11 filters, kernel 32 | 64 x 11 | 363 |',
'| Batch normalization | 64 x 11 | 44 |', '| Tanh | 64 x 11 | 0 |', '| Global max pooling | 11 | 0 |',
'| RR input | 4 x 1 | 0 |', '| Shared Dense 32 + ReLU | 4 x 32 | 64 |',
'| Shared Dense 16 + ReLU | 4 x 16 | 528 |', '| Shared Dense 8 + ReLU | 4 x 8 | 136 |',
'| Flatten RR branch | 32 | 0 |', '| Concatenate morphology then RR | 43 | 0 |',
'| Dense 3 + Softmax | 3 | 132 |', '| **Total** | | **1,267** |', '',
'There are **1,245 trainable values** and **22 non-trainable BN statistics**. Model 6 keeps Conv1D trainable. Batch normalization has trainable gamma/beta and moving mean/variance; its defaults are explicitly fixed as assumptions because the paper does not state all constructor values.', '',
'```mermaid', 'flowchart TD',
'    A["Morphology: 64 x 1"] --> B["Conv1D: 64 x 11"]',
'    B --> C["Batch normalization and Tanh"]',
'    C --> D["Global max pooling: 11"]',
'    E["RR input: 4 x 1"] --> F["Shared Dense 32, 16, 8"]',
'    F --> G["Flatten: 32"]',
'    D --> H["Concatenate: 43"]',
'    G --> H',
'    H --> I["Dense Softmax: N, SVEB, VEB"]', '```', '',
'## Initialization and framework conventions', '',
'- The Conv1D kernel and bias match the Step 7 template arrays exactly. Kernel shape is (32,1,11), with no time reversal.',
'- SAME padding for kernel length 32 is represented explicitly as 15 zeros on the left and 16 on the right in the reference. This is convolution padding, separate from heartbeat edge-repeat padding.',
'- BN axis=-1, epsilon=0.001, momentum=0.99, trainable gamma=1 and beta=0; initial moving mean=0 and variance=1.',
'- Dense kernels use explicit NumPy default_rng(1070) Glorot-uniform draws and zero biases. The Keras source loads these exact arrays, making comparison deterministic across frameworks. This is not the author\'s published random seed.',
'- RR Dense layers share weights over the four input positions. Flattening before Dense 32 would implement a different architecture.',
'- The 43 features are concatenated in morphology-first, RR-second order. Output order is N, SVEB, VEB.', '',
'## Checks actually executed', '',
f'- All intermediate layers agree between NumPy float64 calculations and PyTorch float32 within a largest absolute difference of **{max_error:.9g}**.',
'- Cases include batches of 1 and 7 synthetic examples, zero morphology with unit RR values, and eight retained training examples. DS2 was not loaded.',
'- Output probabilities are finite, nonnegative and sum to one. They are initial outputs, not an accuracy result.',
'- Every trainable tensor has a connected finite gradient. No optimizer was constructed, no update was applied, and all arrays and BN running statistics remained unchanged.',
'- Parameter counts, exact template loading, initialization repeatability, portable-weight round-trip, and independent processing of RR positions before flattening were checked.',
'- Primary Keras source was syntax-checked. It was not imported/executed under TensorFlow because that dependency is unavailable. No native .keras file has been produced.', '',
'Reference environment: existing neuralset Python 3.11, NumPy 1.26.4, PyTorch 2.3.1+cpu. Preprocessing used the previously documented Anaconda environment. An OpenMP conflict in the base environment was resolved by selecting the existing dedicated environment, without setting a duplicate-runtime override.', '',
'## Files', '',
'- `src/build_model6_keras.py`: primary native model builder, forward check, and untrained .keras save/reload check. Never calls fit().',
'- `src/model6_architecture.py`: portable initial weights, independent NumPy/PyTorch reference and structural checks.',
'- `src/model6_audit.py` and the Step 4-7 preparation scripts: all earlier processing code.',
'- `step8/initial_weights.npz`: explicit initial arrays, not trained weights.',
'- `step8/verification_examples.npz`: eight training examples and their initial reference outputs, so native checks need no full dataset copy.',
'- `step8/architecture_spec.json`, `layer_summary.csv`, `reference_checks.json`: architecture and measured checks.',
'- `model6_review_log.md`: latest working review log including the padding comparison, R28 gap review, R29 runtime blocker and R30 initialization convention.', '',
'## Finish native TensorFlow verification when installation is available', '',
'Run from the extracted package directory in a Python 3.10-3.13 environment with TensorFlow 2.20.0 installed:', '',
'```powershell', 'python -m pip install -r tensorflow_requirements.txt',
'python src/build_model6_keras.py --weights step8/initial_weights.npz --inputs step8/verification_examples.npz --output native_tensorflow_check', '```', '',
'The second command must pass the 1,267/1,245/22 parameter checks and NumPy forward comparison, then save/reload `model6_untrained.keras`. A successful future run creates `native_tensorflow_checks.json`; its absence in this checkpoint means native validation has not occurred.', '',
'The package installation was attempted in a workspace-isolated environment, not globally. No TensorFlow packages were installed because the download was unavailable.', '',
'## Re-run independent checks', '',
'Use the reference environment listed above or another compatible PyTorch environment:', '',
'```powershell',
'python src/model6_architecture.py --templates step8/matched_filter_templates.npz --inputs step8/verification_examples.npz --output reference_rerun', '```', '',
'To rerun Steps 1-7 from the original dataset, use `run_until_step7.py --help` and a new output directory, as documented in the previous checkpoint. Processing dependencies are in `preprocessing_requirements.txt`.', '',
'## Before training', '',
'Complete native TensorFlow verification and review the already logged normalization, short-beat padding, RR startup/end conventions, all-DS1 template initialization and R28 long annotation gaps. This checkpoint makes no classification-accuracy claim.', '',
'Sources: [paper](https://www.mdpi.com/1424-8220/23/3/1365), [Keras Conv1D](https://keras.io/api/layers/convolution_layers/convolution1d/), [Keras Dense](https://keras.io/api/layers/core_layers/dense/), [Keras BN](https://keras.io/api/layers/normalization_layers/batch_normalization/).', '']
(project/'README.md').write_text('\n'.join(report),encoding='utf-8')
(out/'README.md').write_text('\n'.join(report),encoding='utf-8')
fingerprints=[]
for file in sorted(project.rglob('*')):
    if file.is_file() and file.name!='checkpoint_sha256.json' and '__pycache__' not in file.parts and file.suffix!='.pyc':
        with file.open('rb') as f:digest=hashlib.file_digest(f,'sha256').hexdigest()
        fingerprints.append({'file':file.relative_to(project).as_posix(),'sha256':digest,'bytes':file.stat().st_size})
(project/'checkpoint_sha256.json').write_text(json.dumps(fingerprints,indent=2)+'\n')
archive=Path('outputs/model6_step8.zip')
with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as z:
    for f in sorted(project.rglob('*')):
        if f.is_file() and '__pycache__' not in f.parts and f.suffix!='.pyc':z.write(f,arcname=project.name+'/'+f.relative_to(project).as_posix())
with zipfile.ZipFile(archive) as z:assert z.testzip() is None
print(json.dumps({'archive':str(archive.resolve()),'bytes':archive.stat().st_size,'files':len(fingerprints)+1,
                  'native_tensorflow_verified':False,'reference_verified':True,'max_layer_difference':max_error,'training_performed':False},indent=2))
