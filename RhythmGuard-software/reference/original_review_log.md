# Model 6 reproduction: assumptions and review log

Last updated:23November2026(IST). Current checkpoint:completed3seed five-minute original baseline verified;changed-record-split comparison interrupted at29/63patient fits by automatic telemetry review. No changed-split winner claimed. Prior original/one-hot studies preserved. See R47.

Paper: Mohammed M. Farag, *A Tiny Matched Filter-Based CNN for Inter-Patient ECG Classification and Arrhythmia Detection at the Edge*, Sensors 2023, 23, 1365. Target: Table 4 Model 6.

## Purpose and update rule

This is the running record of details that the paper does not fully specify, choices inferred from its tables, and methodological qualifications that must remain visible. An implemented choice is not proof that the authors used that choice. Numerical checks validate our implementation, not equivalence to unpublished author code.

After each approved step, update the relevant entries with the chosen setting, reason, evidence, affected outputs, and review outcome. Preserve previous decisions and their reasons if a choice changes. Do not tune unresolved choices on DS2 test performance. Step authorization does not by itself close a scientific review item.

Status terms:

- **Executed; review pending:** used in the current checkpoint, but the author's exact method is not established.
- **Proposed; not executed:** recorded as a possible implementation setting; still open.
- **Unresolved:** no method has been selected or run.
- **Inferred:** supported by architecture dimensions/parameter counts, but not explicitly specified in full.
- **Protocol qualification:** an issue in interpreting the published procedure, rather than a missing implementation parameter.

## What is explicitly specified and should remain fixed for the baseline

The paper specifies MLII input; resampling to 128 Hz; R-annotation-centred 0.5-second/64-sample heartbeat segments; edge-padding short segments; three Model 6 outputs (N, SVEB, VEB); derivative input; 32-sample trainable template-initialized convolution kernels; no class weighting for Model 6; the architecture in Table 3; Adam with initial learning rate 0.001; categorical cross-entropy; batch size 512; maximum 500 epochs; adaptive learning rate and early stopping; ten experiment repetitions; and the record divisions in Table 2 and Section 5.3.

The details below must not be presented as additional facts supplied by the paper.

## Steps 1-5: executed choices requiring review

| ID | Topic | What is missing or incomplete in the paper | Current implementation | Status / review action |
|---|---|---|---|---|
| R01 | Dataset export and annotation version | The exact local CSV/JSON export and annotation revision are not identified. | Select MLII by name; use `*_annotations_1.csv`; take sampling metadata from JSON. All paper Table 2 class counts match. Alternative annotation files are not merged. | Executed; review pending. Preserve the source fingerprints and version choice. Matching counts do not prove sample-by-sample identity to the author's data. |
| R02 | Resampling algorithm | The paper states 128 Hz but does not name its resampling function or algorithm. | SciPy 1.15.3 `resample_poly`, ratio 16/45, applied to the continuous record before segmentation. | Executed; review pending. Keep this as the documented baseline; compare an alternative only if justified before test evaluation. |
| R03 | Antialias filter | Filter design, coefficients, transition band, and boundary handling are not provided for resampling. | SciPy Kaiser-window FIR, beta 5.0, with `padtype='line'`. The function compensates its filter delay for offline alignment. No separate ECG denoising filter was added. | Executed; review pending. The finite filter attenuates rather than perfectly eliminates out-of-band content. Offline alignment is not a zero-latency causal hardware implementation. |
| R04 | Annotation remapping | Rounding and sub-sample alignment conventions after resampling are not given. | `new_index = (old_index * 16 + 22) // 45`, nearest-integer rounding. Keep original 360 Hz indices for later RR calculations. No amplitude-based re-detection or re-centering. | Executed; review pending. Observed maximum rounding error is 3.81944 ms. Retain this distinction when comparing annotated positions to waveform maxima. |
| R05 | Even-length window centring | A 64-sample window has no unique middle sample; exact left/right endpoints are not given. | Request `[R-32, R+32)`, placing the mapped annotation at index 32. Relative sample timestamps range from -250 to +242.1875 ms. | Executed; review pending. Maintain the convention consistently across signals, derivatives, and templates. |
| R06 | Short-beat clipping | The paper says short segments are edge-padded without defining their boundaries. | Midpoint clipping followed by edge-repeat padding; mapped annotation stays at index 32. Used in Steps 6-7. | Executed in the Step 9 baseline; author-equivalence remains open. See the paper-versus-implementation comparison below and 8,735 fixed-window references. |
| R07 | Array precision | The precision used throughout source preprocessing and segment storage is not stated. | Resample in float64; store waveforms and segments in float32; retain original indices as integers. This is not neural-network weight quantization. | Executed; review pending. Exact numerical precision changes should be logged if made later. |
| R08 | First/last beat retention | Signal-boundary and missing-RR policies are unspecified. | Step 5 kept 99,915 candidates. Step 6 removed 87 targets lacking pre/post RR, leaving 99,828. | Executed; review pending. Every removal is recorded in dropped_examples.csv; counts differ from paper annotation totals. |

## Step 6: implemented baseline choices requiring review

| ID | Topic | Missing detail | Current position | Required review |
|---|---|---|---|---|
| R09 | Amplitude normalization | Normalization formula and scope are not specified. | Executed: per-beat min-max scaling to [-1,1] after padding; a range <=1e-12 maps to zeros. No fitted cross-record statistics. | Author-equivalence unresolved. This is an explicit baseline assumption; raw segments are preserved and code supports none/zscore alternatives. |
| R10 | Discrete derivative | Stencil and boundary handling are not specified. | Executed: d[0]=0, d[k]=z[k]-z[k-1], retaining 64 samples. | Review pending; author method not established. |
| R11 | Derivative scaling | Division by the sampling period is not specified. | Executed unscaled differences; no multiplication by 128. | Review pending; same convention used for inputs and templates. |
| R12 | Processing order | Exact order is incomplete. | Executed: resample -> segment/edge-pad -> per-beat normalization -> difference -> mean by subtype -> central crop. | Review pending; order can affect normalization and padding artefacts. |
| R13 | RR definitions/order | Exact vector order is not supplied. | Executed: [pre/local, post/local, pre/global, post/global]. | Review pending; same order in all splits. |
| R14 | Moving-average indexing | Inclusion of current pre-RR is not explicit. | Executed: last min(i,80) and min(i,400) completed intervals through pre_i, excluding post_i. | Review pending. An indexed formula and worked example are included in the Step 6-7 report. |
| R15 | RR startup and record ends | Startup/end handling is not defined. | Executed: average available past intervals; discard targets without pre/post RR; no RR clipping. | Review pending. Dropped train=24, validation=19, test=44; all removals logged. |
| R16 | RR beat timeline | Exact accepted annotation subset is not fully specified. | Executed: all AAMI beat symbols before target filtering, including F/Q; original 360 Hz timestamps; no history crosses records. | Review pending, particularly annotation gaps noted in R28. |
| R28 | Long gaps in eligible annotations | The paper does not specify handling of flutter/non-beat episodes or long gaps when constructing RR inputs. | Record 207 includes a 100.022-second eligible-annotation gap and RR ratios over 100. Inputs remain unchanged; intervals >5 seconds are flagged with intervening annotation markers. | Step 9 baseline deliberately preserved these inputs unchanged; handling remains an open protocol review item. Flagging threshold is diagnostic only, not a filtering rule. |

## Steps 7-8: templates and architecture

| ID | Topic | What is unspecified | Current implementation | Review status |
|---|---|---|---|---|
| R17 | Template sequence, crop and bias | Full normalization/order and initial bias details are not provided. | Executed means of normalized derivative inputs, then [16:48] crop; zeros for 11 convolution biases. | Review pending. Kernel shape (32,1,11); no time reversal for Conv1D cross-correlation. |
| R18 | Template scope versus validation | The paper describes all-DS1 templates while reserving some DS1 records for validation. | Executed all-DS1 initialization using the 50,555 RR-eligible train+validation examples. DS2 excluded. | Protocol qualification: validation labels participate. Removing 43 DS1 endpoint targets before template fitting is our additional implementation choice. Four subtype templates rely entirely on validation. |
| R19 | Convolution padding and bias | Length 64 implies same padding; even-kernel alignment is not explicitly documented. | Kernel 32, zero SAME padding 15 left/16 right, stride/dilation 1, bias enabled; Step 7 templates loaded directly. | Native TensorFlow forward and independent references passed. Author-equivalence remains a documented inference; convolution padding differs from heartbeat edge-repeat padding. |
| R20 | Batch normalization and layer defaults | Full constructor defaults and framework versions are unspecified. | BN axis=-1, epsilon=0.001, momentum=0.99, gamma=1, beta=0, moving mean=0 and variance=1; TensorFlow 2.20.0 / Keras 3.12.4. | Native counts verified: 1,267 total, 1,245 trainable, 22 BN statistics. Author-default equivalence remains a review item. |
| R29 | Native framework verification | Original runtime was missing TensorFlow and managed download attempts failed. | Resolved: user installed TensorFlow 2.20.0 into the project environment. Native forward output matches NumPy within 6.26822486e-08; untrained .keras save/reload passed. | Software/runtime blocker CLOSED. No training, optimizer updates or DS2 loading occurred. Native environment is recorded in the checkpoint. |
| R30 | Dense initial weights and seed | The paper does not provide random seeds or exact dense-layer draws. | Explicit NumPy default_rng(1070), Glorot-uniform dense kernels, zero biases; arrays are supplied as constants to the primary builder for reproducible checks. | Our reproducibility convention. It uses the standard Glorot distribution but does not claim the author's exact random initialization. |

## Steps 9-12: training, evaluation, and deployment

| ID | Review stage | Missing detail / concern | Current position |
|---|---|---|---|
| R21 | Step 9: learning-rate schedule | Exact adaptive schedule is not supplied. | Executed ReduceLROnPlateau: val_loss, factor 0.5, patience 5, min_delta 1e-4, cooldown 0, minimum 1e-6. Reductions occurred after epochs 10, 15, 20, 25; the last reduction was followed by stopping. These are our documented settings. |
| R22 | Step 9: early stopping | Monitor, patience, min_delta and checkpoint details are unspecified. | Executed val_loss, patience 20, min_delta 1e-4, restore_best_weights=True. Stopped after 25 epochs. Saved checkpoint with the raw minimum val_loss was selected explicitly: epoch 5. |
| R23 | Step 9: optimizer and randomness | Full optimizer/default/randomness details are not reported. | Executed Adam 0.001, beta1=0.9, beta2=0.999, epsilon=1e-7; no clipping or weight decay. One runtime/shuffle seed 1070; dense initialization already fixed at NumPy seed 1070. Deterministic ops; four intra-op/two inter-op CPU threads. Exact environment and configuration saved. |
| R24 | Steps 9-10: final fitting scope | Paper mentions more than 50k training examples while its Section 5.3 inner-training split has about 25k target examples. Final all-DS1 refit is not clearly described. | First baseline follows the explicit split: 25,291 weight-training and 25,264 validation examples; no all-DS1 weight refit. Poor validation results make this ambiguity a priority to review; it is not proof of the cause. |
| R25 | Step 10: ten-run reporting | The paper averages ten repetitions, without complete per-run details. | One Step 9 baseline is complete. Nine further repetitions and DS2 evaluation remain deferred. Do not describe this single validation run as the paper's ten-run test result. |
| R31 | Baseline minority-class failure | Step 9 seed 1070 predicts no SVEB examples on either training or validation; validation VEB recall is 30.89%. | Baseline validation accuracy 89.47% and macro F1 46.38%. Training contains only 149 SVEB targets and no class weighting, as Model 6 specifies. Review class imbalance, checkpoint policy and unspecified preprocessing/training-scope details before proceeding to final test. Cause not established; no post-result retuning or DS2 evaluation performed. |
| R26 | Step 11: noise/generalization experiments | The precise random noise realizations, seeds, and all preprocessing/annotation decisions for additional databases are not fully specified. | Deferred until that step; re-read the relevant experiment sections before implementing them. |
| R27 | Step 12: Model 6 deployment evidence | Section 6.2 benchmarks Models 1-3 at the edge; those measured model sizes and inference times are not direct Model 6 benchmarks. | Measure Model 6 on the selected target. Choose and log calibration data, quantization settings, pruning schedule, runtime, and timing scope before comparing results. |

## Edge-padding comparison: paper versus this implementation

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

## Step 8 architecture checkpoint

The primary TensorFlow/Keras implementation has now executed successfully in TensorFlow 2.20.0 / Keras 3.12.4. Its output matches the independent NumPy reference within 6.26822486e-08. The untrained model was saved as model6_untrained.keras and reloaded with matching output. The earlier missing-package/download blocker is resolved; the historical entry below records the earlier state.

The RR Dense layers operate on the last axis of shape (batch,4,1), preserving four positions through units 32,16,8 and flattening only afterward. Flattening the four RR values before Dense 32 would produce a different model and parameter count.

There are three distinct padding operations: linear extension at record edges for resampling; edge-repeat padding of short heartbeat segments; and zero-valued SAME padding inside Conv1D. Their roles and settings must remain separate.

Checks passed: exact template loading; 1,267 total parameters; 1,245 trainable parameters; 22 moving-statistic values; intermediate shapes; synthetic and eight training-example forward passes; finite Softmax outputs summing to one; independent RR-position processing; gradient connectivity; and unchanged initial parameters/statistics. No optimizer steps, fitted BN updates, epochs, accuracy evaluation, or DS2 loading occurred.

Native TensorFlow forward equivalence and untrained .keras save/reload have passed. R28's long eligible-annotation-gap policy and earlier preprocessing assumptions remain open for review before training.

## Step 9 baseline result and review checkpoint

One baseline was trained with seed 1070 and the previously documented preprocessing/settings. No RR clipping, additional record/beat exclusions, oversampling, or class weights were introduced after observing the results. Model 6 was compiled with categorical cross-entropy and Adam; Conv1D remained trainable.

Training stopped after 25 epochs. The selected checkpoint is epoch 5, the lowest validation loss (0.366075). Later epochs had higher accuracy but higher validation loss; selection was not changed retrospectively. Training took 21.80 seconds on the recorded CPU runtime.

The selected checkpoint has training accuracy 98.41% and validation accuracy 89.47%. Validation macro F1 is 46.38%. SVEB recall is 0% on both subsets, so the overall accuracy must not be presented as successful arrhythmia reproduction. Validation VEB recall is 30.89%.

The training set contains 149 SVEB examples (about 0.59%), versus 794 in validation. This is a plausible contributor to the failure but has not been isolated experimentally. Unreported normalization/padding conventions, final fitting scope, BN dynamics and early-stopping/checkpoint choices are also unresolved; do not assert any one as the proven cause.

DS2 inputs were not loaded by the training program, no DS2 metrics were computed, and no final-test-guided changes were made. The paper's 98.18% result is a DS2 test metric from its reported experiment; our current validation result is not a direct like-for-like comparison. Nine further repetitions and Step 10 testing remain unperformed. Preserve this baseline and review the failure before consuming the final test set.

## Paper-versus-baseline audit after Step 9

Audit date: 22 November 2026 (IST). Evidence: uploaded paper Sections 5.3 and 6.1, Tables 2-4; current run_config.json and training_summary.json; balanced accuracy independently recomputed from the saved training and validation predictions. This audit changes documentation only. No model weights, preprocessing, training decisions, or DS2 predictions were changed or computed.

### Checkpoint selection and epoch count

The paper states an early-stopping callback, but does not specify its monitored quantity, patience, minimum improvement, best-weight restoration, or the rule/file format used to save/select a checkpoint. Its TensorFlow/TFLite export description does not resolve which training epoch was selected. Do not attribute our ModelCheckpoint settings or .keras format to the authors.

Our implementation saves the model whenever raw validation loss achieves a new minimum, explicitly reloads that saved minimum after fitting, and exports model6_trained.keras. The selected checkpoint is epoch 5, validation loss 0.3660745918750763. It is not selected by validation accuracy, balanced accuracy, or DS2 performance. EarlyStopping separately uses val_loss, patience=20, min_delta=1e-4, restore_best_weights=True. ModelCheckpoint uses raw improvements, so explicit reloading ensures the saved global minimum is selected despite the early-stopping improvement threshold.

| Quantity | Paper | Current Step 9 baseline |
|---|---|---|
| Configured maximum epochs | 500 | 500 |
| Actual training duration in epochs | Section 6.1 says runs did not exceed 100; exact Model 6 count is not reported | 25 |
| Selected checkpoint epoch | Not reported | 5 |
| Batch size | 512 | 512 |
| Repetitions | Ten per variant, averaged | One completed; nine deferred |

### Balanced accuracy and evaluation scope

For the three-class task, ordinary unadjusted balanced accuracy equals mean class recall: (recall_N + recall_SVEB + recall_VEB)/3. The paper labels this quantity average sensitivity (SEN); its Table 4 Model 6 recalls yield (99.10 + 81.60 + 95.00)/3 = 91.90%. This is derived from rounded published values, not a new evaluation of author predictions.

| Evaluation | Accuracy (%) | Balanced accuracy / macro recall (%) | Macro F1 (%) |
|---|---:|---:|---:|
| Paper Model 6, DS2 testing, reported ten-run aggregate | 98.18 | 91.90 | 92.17 |
| Our selected epoch-5 checkpoint, weight-training subset | 98.41 | 59.91 | 62.50 |
| Our selected epoch-5 checkpoint, validation subset | 89.47 | 43.48 | 46.38 |
| Our DS2 testing | Not evaluated | Not evaluated | Not evaluated |

Our validation recalls are N=99.53458660339479%, SVEB=0%, VEB=30.892717306186373%, giving balanced accuracy 43.475767969860385%. Training balanced accuracy is 59.90798330390755%. No SVEB predictions occur in either subset. The published test aggregate and our single-run validation result are different protocols/subsets and cannot be used as a direct reproduction comparison. Paper training balanced accuracy is not recoverable from its training accuracy and average F1 alone.

### Inter-patient qualification

The protocol uses record-based DS1/DS2 division and an inner record-based training/validation split. Record 201 is validation, 202 is testing, and 200 is testing. PhysioNet identifies 201/202 as the same subject. Neither 201 nor 202 enters our gradient-training subset, so that pair is not a strict weight-training/test overlap. It is a validation/test subject overlap. Moreover, all-DS1 template initialization includes record 201 and its labels. Therefore the complete initialization/development procedure is not strictly subject-disjoint from testing, even though the explicit gradient-training subset excludes this subject. Our implementation follows this published protocol qualification; it is not introduced by a random beat split.

### Differences and unverified choices to prioritize

| Item | Current choice or difference | Audit conclusion |
|---|---|---|
| Checkpoint / stopping / LR schedule | val_loss checkpoint; stopping patience 20; LR halving after 5 plateau epochs | Exact author callbacks are unreported; high-priority unresolved choices, not confirmed deviations |
| Amplitude scaling | Per-beat min-max to [-1,1], after padding | Author formula/scope not supplied; R09 remains open |
| Beat boundaries and edge padding | Clip at neighboring annotation midpoints, then repeat edges | Short-beat edge padding is stated; midpoint clipping and precise endpoints are our interpretation (R05-R06) |
| Resampling | SciPy polyphase 16/45, Kaiser beta 5, linear record-edge extension | 128 Hz matches; exact author resampling/filter choices are unreported (R02-R04) |
| Differentiation | Backward difference, initial zero, no factor of 128 | Stencil/boundary/scaling remain unverified (R10-R12) |
| RR construction | Available startup history; include current completed interval; no record crossing; retain long eligible-annotation gaps | Exact indexing/gap policy not supplied; record 207 has a 100.022-second gap (R13-R16/R28) |
| Retained examples | Drop 87 targets without pre/post RR; templates exclude 43 DS1 endpoints | Published annotation totals precede this extra retention policy; our resulting counts differ (R08/R15/R18) |
| Weight-training scope | 25,291 inner-training targets | Follows explicit Section 5.3 split. Section 6.1 also mentions >50k training examples; an all-DS1 final refit is not clearly described and must not be assumed (R24) |
| Initialization / framework defaults | NumPy-seeded Glorot dense arrays, TF 2.20/Keras 3.12, explicit BN settings | Distribution/architecture are consistent; exact author seeds/defaults/runtime are unknown (R20/R23/R30) |
| Repeated evaluation | One run; validation reported; DS2 untouched | Confirmed incomplete replication of the ten-run test reporting protocol (R25) |

The checked architecture matches the Model 6 dimensions and counts: derivative input, eleven trainable 32-sample template kernels, RR branch, three outputs, 1,267 total parameters and 1,245 trainable parameters. Initial Adam learning rate 0.001, categorical cross-entropy, batch 512, and no class weights match the stated Model 6 setup. Matching these facts does not resolve the preprocessing/callback ambiguities or reproduce the published performance. The poor SVEB result has no experimentally established single cause; adding class weights would change the Model 6 baseline and must be labeled as a separate experiment.

## Second implementation audit: 22 November 2026

This user-requested audit was read-only. It independently reconstructed all 25,291 training and 25,264 validation examples using original annotation CSVs and the saved continuous resampled signals. It did not rerun the original resampler, train a model, recalibrate BN, select another checkpoint, or load DS2 model inputs.

| Check | Result |
|---|---|
| Original annotation positions, subtype labels, class mappings and row ordering | All 50,555 development examples agree |
| Windows independently reconstructed by clipped-index sampling | Exact agreement with saved float32 segments |
| Normalization and derivatives independently reconstructed | Exact float32 derivative agreement |
| RR recomputed using direct interval slices, without production prefix-sum code | Float32 agreement; maximum absolute error train 8.603e-08, validation 3.778e-06 |
| Eleven initial templates independently averaged and cropped | Exact agreement |
| Architecture, trainable convolution and RR Dense axis | Correct: 1,267 total / 1,245 trainable; first RR kernel (1,32) |
| Reloaded selected versus exported model | Every weight tensor agrees |
| Native inference on all training/validation examples | Stored probabilities reproduced exactly; maximum difference zero |
| Confusion matrices, balanced accuracy and loss | Recomputed successfully; validation balanced accuracy 43.47576797% |
| Checkpoint epoch and original model-file hashes | Epoch 5 is raw minimum validation loss; .keras files unchanged |

The audit initially computed cross-entropy using clipped exported probabilities, giving validation loss 0.3302742839. Keras retains pre-softmax logits and evaluates a stable loss, avoiding this undercount on extreme predictions. Independent log-sum-exp computation gives 0.3660745862, matching the saved 0.3660745919. This was an assumption in the new audit, not a production loss bug.

### Confirmed limitations and priority concerns

1. **R32: repeated-run initialization.** The training script's --seed controls runtime/shuffle randomness but always loads the same initial-model file. Changing this argument alone does not vary dense initial weights. This does not invalidate the recorded seed-1070 single baseline. Before independent-initialization repetitions, rebuild each initial model with its run seed and record initialization/shuffle seeds and model hashes. The paper's exact randomness protocol is unknown.
2. **R33: per-epoch minority metrics.** Current history contains loss and overall accuracy, not per-class recall, balanced accuracy or macro F1. Later-epoch SVEB learning cannot be inferred from overall accuracy. Add these development metrics before the next approved run; keep checkpoint selection explicit.
3. **R28: RR gap impact.** Seven validation examples have a maximum normalized RR feature above 10; together they contribute 10.5976% of total validation cross-entropy at epoch 5. No training examples exceed this diagnostic threshold. Record 207 has maximum ratio 102.0454; its 1,858 examples contribute 18.9643% of total validation loss. This makes annotated invalid-episode boundary handling a priority. Threshold 10 is exploratory, not an adopted filter. Review a rule that avoids constructing ordinary RR intervals across annotated flutter/non-beat episodes and explicitly resets history/eligibility. Do not arbitrarily clip values, synthesize peaks or delete the entire record. Author handling remains unknown; any revision is a separate experiment.
4. **R34: BN dynamics.** Epoch-5 moving variances are approximately 1.39 to 8.71 times current full-training convolution variances. Moving estimates lag evolving weights; this is not by itself a coding error. Investigate train/inference behavior before changing momentum or recalibrating BN.
5. **R18: template eligibility coupling.** Templates exclude 43 DS1 endpoint examples because they lack RR features, although morphology averaging itself does not require RR. This retention difference is confirmed, but its effect on performance is not established. Review separately from other preprocessing changes.

No confirmed computational error was found in the checked baseline labels, intended preprocessing formulas, tensor wiring, saved checkpoint, inference or metrics. This does not establish author-equivalence for unreported assumptions or identify the cause of the performance gap.

### Paper reliability assessment

The paper is a Sensors 2023 journal article, DOI 10.3390/s23031365, PubMed record 36772404. Publication/indexing establish provenance, not independent confirmation of numerical results. Model 6 dimensions and aggregate metrics are internally coherent. It is a reasonable research starting point, with substantial reproducibility limitations: unspecified preprocessing/callbacks, validation labels in initialization, 201/202 subject overlap, and ambiguous final fitting scope.

A concrete Table 4 inconsistency occurs outside Model 6: Model 7 class precisions 99.06, 69.72 and 94.53 average to 87.77%, whereas the table prints 78.77%. Ten-run averaging cannot explain this difference because averaging is linear. This is an apparent reporting error, not proof that Model 6's results are fabricated. The abstract also combines aggregate metrics from Model 6 with minority-class recalls from Model 1; do not describe those as one model's results.

The paper identifies public datasets but does not provide the exact author training implementation. A third-party reproduction was found at https://github.com/octavianmm/ecg-arrhythmia-tflite-repro ; its best reported result uses an additional SVEB cascade, so it is not independent confirmation of unmodified Model 6. No external code was imported. Searches did not identify an explicit correction/retraction notice, but some publisher/PMC pages restricted access; this is not an exhaustive status guarantee.

### Recommended next sequence (not executed)

1. Preserve the baseline. Prepare fresh per-run initialization and per-epoch class-metric logging, keeping Model 6 architecture and no-class-weight baseline explicit.
2. After user approval, run a small balanced training-only overfit diagnostic to test whether the full pipeline can learn SVEB. This is a diagnostic, not a paper replication result or replacement sampling protocol.
3. Review RR episode boundaries, then compare one justified preprocessing choice at a time on development data, including normalization and window boundaries. Declare hypotheses and selection rules before runs.
4. Complete independent repetitions after the protocol is fixed; evaluate DS2 only at the approved final testing step.

Intermediate evidence: outputs/model6_second_audit/audit_results.json and work/audit_model6_after_step9.py. No original baseline training source or model file was changed.

## Execution of approved development diagnostics

User authorized the recommended diagnostics. Fresh initialization and per-epoch class metrics are now implemented and checked. The original baseline and its stored model hash are unchanged; the instrumented seed-1070 control reproduces all original selected-checkpoint metrics exactly. No DS2 inputs were loaded or evaluated.

Training-only sanity diagnostic: 96 unique training examples (32 per class), 1000 epochs, balanced accuracy 98.96%, SVEB recall 96.88% (31/32). This falls just below the declared >=99% target; it demonstrates learning, not perfect memorization or generalization.

| Development condition | Seed | Epochs | Selected epoch | Validation balanced accuracy | SVEB recall |
|---|---:|---:|---:|---:|---:|
| baseline | 1070 | 25 | 5 | 43.48% | 0.00% |
| baseline | 1071 | 33 | 13 | 44.41% | 0.00% |
| baseline | 1072 | 35 | 15 | 45.38% | 0.00% |
| fixed_window | 1070 | 25 | 5 | 43.46% | 0.00% |
| no_amplitude_normalization | 1070 | 25 | 5 | 42.09% | 0.00% |
| rr_episode_reset | 1070 | 25 | 5 | 43.54% | 0.00% |
| zscore | 1070 | 25 | 5 | 42.19% | 0.00% |

Three baseline seeds: mean validation balanced accuracy 44.42%, sample SD 0.95 percentage points. These are three exploratory development runs, not the paper's ten-run DS2 aggregate.

R32: resolved for future fresh runs; --seed defaults the initialization seed and shuffle/runtime seed, with a separate --initialization-seed override. Explicit --initial-model mode remains a documented fixed-weight replay option. R33: resolved for new runs; per-epoch inference metrics/confusion matrices are saved without changing model or BN weights.
R28: episode-reset alternative executed independently. Intervals spanning !/[ /] markers are invalidated, adjacent targets omitted, and RR moving history restarted after each invalid interval. Eleven validation targets are removed (10 N, 1 VEB); training inputs are exactly unchanged. No arbitrary threshold clipping or entire-record deletion was used. Matched-subset comparison confirms negligible gain. This alternate condition is not adopted as the author-equivalent baseline.
R35: none of z-score scaling, no amplitude scaling, full fixed windows or RR episode-reset handling fixed the seed-1070 SVEB failure. Their effects remain single-seed exploratory findings, not proof that these choices never matter.
One rapid sanity run was interrupted by a transient Windows progress-file PermissionError. Partial evidence was preserved and the experiment restarted after adding bounded retries to atomic JSON replacement. Executed descriptive-metadata corrections are recorded in metadata_corrections.json; model results were not edited.
All full runs retain Model 6 architecture, unweighted categorical cross-entropy, Adam 0.001, batch 512, original LR/early-stopping settings and raw minimum-val_loss selection. Changed morphology conventions also change matched templates consistently. All-DS1 initialization still includes validation labels.
No preprocessing variant was adopted based on these results. Next proposed comparison: class weighting as a separately labeled Model 2-style experiment, with author-unspecified weighting formula disclosed. Fitting scope and author callback/normalization details remain unresolved. Ten-run final evaluation remains pending until protocol selection is settled.
Evidence: model6_development_diagnostics/experiment_plan.json, comparison_results.json, prepared_variants.json, change_checks/checks.json, per-run configs, histories, per_epoch_class_metrics.json, predictions and native .keras models.

## Normalization investigation: references 5 and 7

User requested checking the earlier papers to resolve amplitude normalization. This was a literature/documentation review only: no preprocessing, model weights, training or DS2 evaluation changed.

| Source / operation | Established finding | Implication |
|---|---|---|
| Current ECG paper, Section 3 | Past local/global RR means use 80/400 intervals to normalize pre/post RR; no explicit ECG amplitude-scaling formula is supplied | Four ratios are a strongly supported reconstruction; ordering, startup and precise indexing remain choices |
| Current ECG paper, Sections 4.2/5.2 | Templates average DS1 subtype segments; derivative uses a discrete difference operator; BN follows convolution | Neither differentiation nor internal BN establishes per-beat min-max input scaling |
| Current ECG paper, Section 6.1 | Reports normalization/differentiation/mean timings of 953/510/51 ms in discussing template computation | Supports an unresolved normalization operation; does not identify its operand, formula, scope or order |
| Reference 5, STFT ECG paper, Section III | Describes 128-Hz 64-sample segments and RR normalized by sampling frequency; does not give a per-beat amplitude-scaling formula there | It does not supply the missing min-max/z-score rule; its RR convention is not the later dynamic-mean convention |
| Reference 7, HAR paper, Sections 3 and 4.2 | Synthetic examples enter directly; multivariate HAR uses BN before GaussianNoise | This in-network sensor normalization does not establish external per-beat ECG scaling |

Sources: [Reference 5 author-paper full text](https://www.researchgate.net/publication/363314496_A_Self-Contained_STFT_CNN_for_ECG_Classification_and_Arrhythmia_Detection_at_the_Edge), DOI 10.1109/ACCESS.2022.3204703, Section III, journal p. 94473; [Reference 7 full text](https://pmc.ncbi.nlm.nih.gov/articles/PMC9607232/), DOI 10.3390/s22208060, Sections 3.1.2, 4.2 and 4.3. IEEE direct PDF access was restricted; reference 5 was read from the author-paper copy on ResearchGate, not a secondary summary.

### R09/R12 conclusion and reproduction labeling

Per-beat min-max [-1,1] in our original baseline is an added implementation assumption. The earlier references do not close this item. Omitting external amplitude scaling is a conservative reading of the main ECG methods text, but the unexplained timing entry prevents claiming that omission as the author's proven operation. Likewise, averaging segments is specified, but claiming the segments were definitely unscaled, or that any normalization was definitely before/after averaging, goes beyond the supplied method.

The previously completed no_amplitude_normalization condition already differentiates raw padded segments and builds templates from their raw differences. It scored 42.0941871% validation balanced accuracy versus 43.4757680% for the min-max control at seed 1070; both selected epoch 5 after 25 epochs and had 0% SVEB recall. Thus omitting our amplitude scaling did not resolve the observed failure in that controlled run. This is an empirical result, not permission to call min-max author-specified because it scored slightly higher. All existing results retain their recorded normalization labels; no baseline was changed during this review.

### Causality and amplitude qualifications

The RR moving means use past completed intervals. Post-RR for beat i depends on the next R peak, so the complete four-feature vector is available only afterward. A streaming implementation can delay classification; it is not an immediate decision at beat i. The 400-slot buffer refers to RR history rather than every buffer needed by the complete pipeline.

Absence of external amplitude scaling can create sensitivity to amplitude variation, but it does not establish a measured generalization defect. The network also contains BN and trainable weights, and differentiation removes a constant offset; neither operation guarantees per-beat amplitude invariance. Treat the claimed weak point as a hypothesis, not an established cause of the paper/reproduction discrepancy.

### R22: additional checkpoint clue from reference 7

The HAR experiments in Section 4.3 explicitly save the best validation-accuracy model. Its synthetic setup in Section 3.1.2 instead describes early stopping tied to validation loss. These are different tasks/settings. They provide a reason to investigate checkpoint policy, but not proof of the current ECG paper's undocumented rule. Our val_loss checkpoint remains an implementation choice; no checkpoint reselection or new experiment was performed here.

## Validation checkpoint comparison and authorized DS2 testing

User explicitly requested comparing checkpoint metrics and testing those selections on DS2. Three shared 100-epoch runs were completed using seeds 1070/1071/1072 and nine validation-only selection rules. All selected epochs/model hashes were frozen before loading DS2. No test-guided tuning, threshold selection, retraining or checkpoint reselection occurred.

Architecture, min-max preprocessing, MF initialization convention, no class weights, Adam settings, batch 512 and loss-based LR scheduling were held fixed. Early stopping was disabled so every metric had the same epoch budget. This is a controlled exploratory comparison, not the unchanged original early-stopped protocol. Validation macro F1 was declared the primary rule before testing.

| Selection rule | Epochs 1070/1071/1072 | DS2 accuracy | DS2 balanced accuracy | DS2 macro F1 | DS2 SVEB F1 | DS2 VEB F1 |
|---|---|---:|---:|---:|---:|---:|
| validation_loss | 5/13/15 | 93.06% | 50.88% | 53.23% | 0.00% | 63.01% |
| accuracy | 31/16/23 | 94.05% | 58.69% | 57.63% | 0.00% | 75.58% |
| balanced_accuracy | 36/55/91 | 93.81% | 59.49% | 56.88% | 0.00% | 73.26% |
| macro_f1 | 36/18/46 | 93.98% | 59.42% | 57.56% | 0.14% | 75.24% |
| SVEB_f1 | 1/1/1 | 62.22% | 33.55% | 22.67% | 2.53% | 0.00% |
| VEB_f1 | 33/18/46 | 93.98% | 59.41% | 57.56% | 0.14% | 75.22% |
| minority_mean_f1 | 33/18/46 | 93.98% | 59.41% | 57.56% | 0.14% | 75.22% |
| MCC | 37/55/91 | 93.81% | 59.48% | 56.87% | 0.00% | 73.25% |
| minority_mean_AP | 4/100/11 | 90.99% | 42.37% | 40.48% | 0.00% | 25.83% |

Values are means over three seeds; sample SD and all per-run confusion matrices/precision/recall are in comparison_summary.json and DS2_evaluation.json. MCC, weighted F1, Cohen kappa and class-specific average precision are also reported. Average precision is a ranking metric, not a new class-decision threshold.
Retained DS2 size: 49,273 (N=44,218; SVEB=1,836; VEB=3,219). There were 27 selector/seed combinations and 19 unique selected models; duplicate epoch selections share one DS2 evaluation.
Ties keep the earliest epoch. Any selector that stays zero throughout its run is explicitly marked uninformative_all_zero. Do not interpret an earliest tied SVEB-F1 checkpoint as a successful minority classifier.
R37: checkpoint criteria now compared on validation and DS2 under frozen rules. The paper still does not disclose its criterion; our comparison does not resolve author-equivalence. R25: three exploratory seeds were tested; the paper's ten-run fixed-protocol average remains unreplicated.
Predeclared macro-F1 selection: DS2 balanced accuracy 59.42%, macro F1 57.56%, SVEB F1 0.14%, VEB F1 75.24% (means over three seeds). Its balanced-accuracy gain versus loss selection is 8.54 percentage points. This improves the normal/VEB tradeoff but does not resolve SVEB failure.
The previous statements that DS2 was not evaluated describe earlier checkpoints only. DS2 has now been observed for this user-authorized comparison; future experiments must preserve this exposure history.
All-DS1 initialization/validation-label participation and the same-subject 201/202 validation-test exception remain applicable. No claim of strictly patient-independent development/testing is introduced.
Evidence: model6_checkpoint_comparison/experiment_plan.json, frozen_selection_manifest.json, DS2_evaluation.json, comparison_summary.json, checkpoint_comparison.csv, saved native models and per-epoch validation histories.

## Training-count audit, normal undersampling and patient-specific study

User requested rechecking the paper split/class counts, trying fewer normal training beats, and trying patient-specific classification. Full DS1 counts are 45,866 N /944 SVEB /3,788 VEB; the strict Section 5.3 inner-training rule yields 23,932 /149 /1,234 in our matching raw annotation export, then 23,908 /149 /1,234 after endpoint exclusions. Inner counts are derived, not separately published. No N-undersampling rule is reported; Section 5.1 selects class weighting for relevant variants, while Table 4 Model 6 has no class weights. Final all-DS1 weight-fitting scope remains unresolved.

Nine sampling runs used three seeds and fixed 5,000-update budgets. Only N was reduced, with templates/architecture/LR/loss held fixed. Blocks are 50 updates, not full dataset passes. Validation macro F1 selected checkpoints; hashes/selections were frozen before DS2 evaluation. Prior DS2 exposure is disclosed.

| N / SVEB / VEB gradient-training counts | DS2 balanced accuracy | DS2 macro F1 | DS2 SVEB F1 | DS2 VEB F1 |
|---|---:|---:|---:|---:|
| 23908/149/1234 | 59.48% | 56.31% | 0.00% | 71.49% |
| 1234/149/1234 | 67.78% | 60.50% | 19.62% | 64.87% |
| 149/149/1234 | 79.72% | 65.96% | 32.56% | 71.43% |

Patient-specific: 22 independent fresh per-record models and one shared intra-patient control used chronological 60/20/20 DS1 partitions with waveform/pre/post-RR boundary purging and training-only templates. The pooled held-out DS1 tail contains 10,156 examples (9,003 N /281 SVEB /872 VEB); it differs from DS2. Personal models use 1,000 updates each; shared model 5,000. No test-based checkpoint selection.
Separate-model pooled test: balanced accuracy 76.37%, macro F1 83.71%, SVEB F1 61.69%, VEB F1 91.07%.
Shared intra-patient model on identical test tails: balanced accuracy 78.79%, macro F1 81.30%, SVEB F1 53.33%, VEB F1 91.35%.
Single known-person cross-record case, frozen model trained on record201 first60% and selected on its middle20%, tested on record202: 2133 retained examples, balanced accuracy 70.37%, macro F1 74.76%, SVEB F1 28.12%, VEB F1 97.30%. This is not a separate-patient test.
Only records [118, 201, 205, 223] have all3 classes in every partition; the support-defined subset is reported separately. Record 207 test SVEB is absent from its training portion, and record 230 has unseen training-class VEB in its test portion. Do not inflate personal scores by silently dropping these cases or treating absent classes as learned.
R38: training-count/sampling ambiguity reviewed; reduced-N methods are explicitly alternative experiments, not established author methods. R39: personalized/intra-patient results are known-record tests on a different population, not a reproduction of the inter-patient DS2 claim. Historical baselines and paper-protocol qualification remain preserved.
Evidence: model6_sampling_patient_study/README.md, paper_and_implementation_counts.json, sampling_summary.json, sampling_frozen_selection.json, sampling_DS2_results.json, personalized_summary.json, per-record split/template manifests and saved native models/predictions.

## Full-DS1 base and first-five-minute DS2 fine-tuning

User changed the requested DS2 protocol from fresh60/20/20 patient models to full-DS1 pretraining and adaptation on only the first five minutes of each DS2 record. Completed earlier models are preserved; their scores are not substituted for this requested experiment. The user additionally requested literal N versus all other beat annotations.

R40: train/validation duration selection is DS1-only, followed by a fresh all-DS1 refit. Every DS2 record starts from identical full-DS1 weights. Select local epochs within the first5min (first4min train, next1min validation; max50, macroF1, earliest tie), then reload the base and refit all5min for the selected duration. Adam0.0001, batch64, all layers/BN trainable, no class weights/undersampling. Freeze before evaluating the remaining record; purge waveform/FIR/RR boundary crossings. Record201 is now gradient-trained, so DS2 record202 has direct same-subject pretraining overlap; excluding202 sensitivity is reported.
R41: binary labels are literal N versus non-N, including L/R/e/j and F/Q/other beat annotations. This differs from AAMI N/SVEB/VEB and changes the output head from3 to2 classes (1267 to1223 parameters); otherwise the Model6 feature architecture is unchanged. Binary DS1 selection uses its own validation-macroF1 trajectory. Q/non-N must not be equated with a confirmed clinical abnormality.

ternary: fullDS1 counts [45824, 943, 3788]; base refit 36 epochs; first5min adaptation [7295, 228, 530]; later test [36886, 1606, 2685].
ternary base: accuracy 97.61%, balanced accuracy 86.18%, macroF1 89.63%; N_AAMI F1 98.75%, SVEB F1 77.84%, VEB F1 92.29%.
ternary adapted: accuracy 97.97%, balanced accuracy 87.69%, macroF1 90.92%; N_AAMI F1 98.94%, SVEB F1 79.18%, VEB F1 94.65%.
binary: fullDS1 counts [38067, 12910]; base refit 14 epochs; first5min adaptation [5924, 2229]; later test [30457, 11014].
binary base: accuracy 79.76%, balanced accuracy 66.09%, macroF1 68.30%; N_only F1 87.36%, non_N F1 49.23%.
binary adapted: accuracy 96.90%, balanced accuracy 94.67%, macroF1 95.91%; N_only F1 97.92%, non_N F1 93.90%.

Both are single-seed exploratory patient-specific experiments on previously exposed DS2; neither reproduces the paper’s untouched inter-patient ten-run benchmark. Existing amplitude-normalization assumptions and annotated R positions remain. All22 paired base/adapted test predictions, native save/reload checks and validation-only selections were verified. Evidence: model6_five_minute_transfer/README.md, summary.json, per_record_results.csv, verification.json, both task manifests, frozen base plans and per-record model files.

## Ten-minute adaptation and matched five-minute comparison

R42: user requested comparing three-class versus literal N/non-N tasks and increasing supervised DS2 adaptation from first5 to first10 minutes. Reused the byte-identical full-DS1 base per task. New44 record models use first8min temporary training and next2min validation, max50 epochs, macroF1 earliest tie; reload base and refit all10min for selected epochs. Adam0.0001, batch64, all layers/BN, unweighted; no undersampling or test-based tuning. Larger adaptation sets can increase update counts; this is not compute-matched.
All duration comparisons use identical post10min held-out beat identities within each task. The five-minute predictions were aligned by record and original sample index; older post5min scores are reported separately. Whole waveform/FIR guard and pre/post-RR boundary purging is preserved. Prior DS2 exposure and full-DS1 201/202 same-subject overlap remain disclosed.

ternary: first10min adaptation counts [14530, 497, 1097]; common post10min test counts [29649, 1338, 2119].
ternary 5min: accuracy 97.76%, BA 86.54%, macroF1 89.96%; N_AAMI F1 98.84%, SVEB F1 76.69%, VEB F1 94.35%.
ternary 10min: accuracy 98.19%, BA 88.63%, macroF1 91.67%; N_AAMI F1 99.06%, SVEB F1 79.26%, VEB F1 96.70%.
binary: first10min adaptation counts [11947, 4356]; common post10min test counts [24434, 8887].
binary 5min: accuracy 96.71%, BA 94.40%, macroF1 95.67%; N_only F1 97.79%, non_N F1 93.55%.
binary 10min: accuracy 97.20%, BA 95.33%, macroF1 96.34%; N_only F1 98.11%, non_N F1 94.56%.

The binary label space includes L/R/e/j and F/Q as non-N, whereas AAMI three-class N includes L/R/e/j and excludes F/Q targets. Therefore higher binary aggregate scores do not prove better three-class classification. Single-seed known-patient evaluation; no claim of paper-protocol reproduction. Per-record outcomes, class coverage, same-subject exclusion sensitivity and all model/partition checks are retained.
Evidence: model6_ten_minute_transfer/README.md, duration_comparison.json, per_record_duration_comparison.csv, per_class_metrics.csv, verification.json, split/base manifests and all frozen native models/predictions.

## Fresh pooled intra-patient random-beat benchmark

R43: user requested intra-patient metrics for both tasks. Interpreted and stated as one fresh shared model per task on all44 selected DS1+DS2 records, approximate80/10/10 shuffled within record/subtype. Every record participates in all partitions; singleton strata train-only. Same raw beat assignment across label spaces; three-class excludes F/Q after assignment. Templates use training labels/examples only; no previous learned weights. Adam0.001, batch512, unweighted CE,100 epochs, existing loss-based LR reduction; validation-macroF1 earliest-tie checkpoint frozen before test access.
Targets are disjoint but patients and neighboring ECG/RR context are shared; no temporal purging. This is interpolation, not chronological transfer, unseen-patient generalization or paper-protocol reproduction. All prior datasets/results remain preserved; previous test exposure is disclosed.

ternary: train/validation/test counts {'train': [72015, 2210, 5596], 'validation': [8981, 265, 688], 'test': [9046, 304, 723]}; selected epoch 86/100; test accuracy 98.98%, BA 93.26%, macroF1 94.59%; N_AAMI F1 99.48%, SVEB F1 86.60%, VEB F1 97.71%.
binary: train/validation/test counts {'train': [59569, 20899], 'validation': [7430, 2581], 'test': [7479, 2687]}; selected epoch 100/100; test accuracy 97.71%, BA 96.79%, macroF1 97.04%; N_only F1 98.45%, non_N F1 95.63%.

Binary is literal N/non-N, including L/R/e/j/F/Q; three-class AAMI N includes L/R/e/j. Neither target means healthy/dangerous. Fresh train-only templates, source/input/model hashes, disjoint target identities, shared cross-task split/features and recomputed test metrics were verified.
Evidence: model6_pooled_intrapatient/README.md, split_plan.json, shared_split_assignments.npz, split_manifest.json, summary.json, per-class/per-record CSVs, verification.json, both initial/selected native models and histories.

## Original and one-hot morphology options in the same pipeline

R46: user requested preserving original and adding the one-hot concept from the uploaded746nW ASIC/TNN paper. SectionIII-C/Fig5 uses50samples and10amplitude levels, one active level per sample. We apply10levels to the same64sample128Hz0.5sec raw ECG windows, retain the RR branch, and compare with original derivative morphology. This is an encoding-inspired alternative, not a500-5-3 TNN/ADL/ASIC reproduction. The output labels were already one-hot in both models. Bin boundaries floor/local-minmax, clipping maximum to9, low-to-high indices and constant-to-bin0 are disclosed assumptions.
Original three full-N global models and66 patient adaptations preserved byte-for-byte. New option uses3seeds, sameDS1full counts38067N/12910nonN,1400globalupdates, same first8min/next2min selection then full10min adaptation, same33321 post10min targets and identical RR/labels/IDs. Raw source windows reconstruct all original derivative inputs exactly. Mean one-hot DS1 templates and10input channels increase parameters1223to4391; capacity and raw-versus-derivative representation both differ, so no isolated quantization-only causal claim. Float weights throughout; no hardware power/speed claim.

original: accuracy 96.57±0.59%, BA 94.87±0.40%, macroF1 95.55±0.73%, N F1 97.68%, nonN F1 93.43%.
onehot: accuracy 96.32±0.26%, BA 94.19±0.25%, macroF1 95.19±0.32%, N F1 97.52%, nonN F1 92.85%.

Annotation-conditioned recall, J/j limitations, per-seed differences and same-subject202 sensitivity are retained. No test-based threshold/global model selection; patient duration remains validation-only. Prior DS2 exposure and original normalization assumptions remain open.
Evidence: model6_original_vs_onehot/README.md, plan.json, encoding_audit.json, comparison_summary.json, annotation_detection.csv, verification.json, both option model folders and source pipeline.

## Independent full-N verification and annotation-type audit

R45: user requested beat-wise F1 and instructions for checking code independently. The current binary model has only N/non-N output classes; its mean class F1 values are N97.6811±0.4075% and nonN93.4260±1.0482% across seeds1070/1071/1072. It cannot output separate annotation-subtype F1 values. Instead, annotation-conditioned correct binary-label recall was computed with counts: L2752/99.6972%, R2256/94.4001%, A1244/77.5188%, a43/55.8140%, J51/4.5752%, j207/0.3221%, V2118/98.2688%, E1/0%, F210/74.4444%, Q5/73.3333%; N24434/98.5212%. No e or S examples occur in this post10min test set. Very small E/Q support precludes a reliable subtype estimate. High pooled nonN F1 hides poor J/j detection; this limitation remains open, not silently resolved by the aggregate score.

Added verify_model6_full_N.py, using independent scikit-learn metric calls, to check the three full-N runs, saved model hashes, literal labels and target identities without retraining. All three seeds reproduced the published comparison means. Optional native inference was additionally exercised for seed1070 record100 (1of22 records for that seed); this does not claim a new independent native rerun of every model. Native save/reload checks for all models remain documented in the original training study. Added a stepwise PowerShell guide, source-reading map and annotated-type detection CSV. No training settings, saved weights, class thresholds or existing experiment metrics were changed.

Evidence: model6_how_to_check_code.md, model6_full_N_beat_type_detection.csv, work/verify_model6_full_N.py and verification_examples in the updated model6_binary_global_sampling package.

## Five global N-sampling configurations with patient-specific binary adaptation

R44: user requested different runs, N reduction in global training, five-model comparison and a graph, preserving the patient-specific binary focus. Five DS1 N counts38067/25820/19365/12910/6455; nonN12910 fixed; nested without-replacement N subsets per seeds1070/1071/1072. Recomputed selected-data templates exclude discarded N. Fresh global models each receive1400 full-batch512 Adam0.001 updates; no weights or test-based checkpoint selection. Native-Keras one-step equivalence checks validate the traced trainer. Every global arm/seed undergoes22 independent first10min patient adaptations, with first8min/next2min validation-macroF1 selection followed by base reload/full10min refit. All local beats retained, Adam0.0001 batch64. Test33321 fixed post10min targets (24434 N/8887 nonN).
All330 personalized models and15 globals are verified. Means and sample SD over3seeds, global-versus-personalized metrics, per-seed/per-record details and excluding202 sensitivity retained. Fresh full-N control differs from the historical finite-batch baseline; that historical result is not substituted. No claim of untouched DS2 or paper ten-run replication.
An automatic approval review blocked one worker action over an untrusted telemetry connection with unspecified potential payload. Workers were stopped and partial outputs preserved. Continuation uses an explicit offline guard denying CPython IPv4/IPv6 socket creation and DNS before ML imports, verified by guard checks. Source versions and audit logs are retained; arithmetic training settings remain unchanged.

Full N: N38067/nonN12910, patient-specific accuracy 96.57±0.59%, BA 94.87±0.40%, macroF1 95.55±0.73%, nonN F1 93.43±1.05%.
2:1: N25820/nonN12910, patient-specific accuracy 96.11±0.40%, BA 94.64±0.40%, macroF1 94.99±0.50%, nonN F1 92.62±0.72%.
1.5:1: N19365/nonN12910, patient-specific accuracy 96.02±0.11%, BA 94.87±0.08%, macroF1 94.91±0.13%, nonN F1 92.53±0.18%.
1:1: N12910/nonN12910, patient-specific accuracy 96.07±0.35%, BA 95.11±0.26%, macroF1 95.00±0.43%, nonN F1 92.67±0.61%.
0.5:1: N6455/nonN12910, patient-specific accuracy 95.23±0.32%, BA 95.14±0.10%, macroF1 94.05±0.37%, nonN F1 91.40±0.50%.

Highest observed test mean macroF1 arm: Full N; test ranking is descriptive, not independent final selection. Training-subset changes affect templates and gradients; equal updates cause different effective dataset passes. Same-subject201/202 and prior normalization assumptions remain.
Evidence: model6_binary_global_sampling/README.md, plan.json, comparison_summary.json, comparison.csv, per_seed_metrics.csv, per_record_metrics.csv, verification.json, source_versions, offline guard checks/audits, every frozen global/personalized model and prediction file.

## Protocol qualifications to preserve in reporting

These are not all missing parameters; they are distinctions needed to describe the experiment accurately.

1. Record 201 is DS1 validation; record 202 is DS2 testing. PhysioNet identifies them as the same subject. Neither is in the explicit Section 5.3 weight-training subset. Therefore the same-subject overlap is validation/test, not strict weight-training/test.
2. All-DS1 template extraction now lets record 201 contribute to initial convolution weights. Gradient training, initialization, and validation must be described separately.
3. Current processing uses database annotations, not a newly implemented R-peak detector. Live detector performance is outside the current checkpoint.
4. A centred waveform, post-RR features, and short-beat right-boundary handling require future signal information. Offline resampling is also delay-compensated. Sub-millisecond model computation is not total end-to-end live decision latency.
5. DS2 may be inspected for structural integrity and counts, but must not guide normalization choices, padding choices, model selection, or training hyperparameters.

## Sampling implementation currently executed

```python
signal_128 = scipy.signal.resample_poly(
    signal_360.astype(np.float64),
    up=16,
    down=45,
    window=("kaiser", 5.0),
    padtype="line",
)
mapped_annotation = (original_annotation * 16 + 22) // 45
```

The sample interval changes from 2.77778 ms to 7.8125 ms. Conceptually the rational-rate converter interpolates by 16, low-pass filters, and decimates by 45; its polyphase implementation avoids constructing a wasteful explicit intermediate sequence. The new Nyquist frequency is 64 Hz, so antialias attenuation is necessary when reducing a signal whose original acquisition bandwidth extends above 64 Hz.

Verification already performed: source fingerprints match Step 1; all 44 selected MLII records processed; annotation rounding below half a new sample; 10 Hz sinusoid gain 1.000445; 100 Hz sinusoid attenuation -71.05 dB; a 9-second impulse remains at 9 seconds; all 99,915 saved segments checked for finite values, correct shape and assignment, and the mapped annotation at index 32. These checks do not establish that the authors used our resampling or padding code.

## Review history

| Date | Checkpoint | Change / decision | Review outcome |
|---|---|---|---|
| 2026-11-22 | After Step 5 | Created this running log from the actual settings and outputs; separated author-specified facts, inferred choices, executed assumptions, and future proposals. | Original entry: open; no new processing step had run at creation. |
| 2026-11-22 | After Step 7 | User authorized Steps 6-7; added explicit padding comparison, implemented min-max/difference/RR conventions, logged endpoint removals, built 11 DS1 templates, and added long-annotation-gap review item R28. | Implemented assumptions remain open for review; model building/training not started. |
| 2026-11-22 | Step 8 source/reference checkpoint | Implemented the primary Keras architecture and deterministic initial weights; independently verified inference and gradient connectivity. TensorFlow package download is unavailable due to DNS failure. | Native TensorFlow forward and save/reload pending; no training started. |
| 2026-11-22 | Step 8 native verification complete | User installed TensorFlow 2.20.0. Verified parameter counts, native output/reference difference 6.26822486e-08, unchanged weights, and untrained .keras save/reload. | Runtime blocker closed; Steps 1-8 complete. Step 9 not started. |
| 2026-11-22 | Step 9 first baseline complete | Trained seed 1070 for 25 epochs; selected epoch 5 by validation loss. Saved/reloaded trained model. Validation accuracy 89.47%, macro F1 46.38%, SVEB recall 0%. | Minority-class failure open for review. No DS2 evaluation; remaining repetitions deferred. |
| 2026-11-22 | User-requested paper comparison | Verified unknown author checkpoint settings, 500-epoch cap versus <=100 observed, derived paper balanced accuracy 91.90%, recomputed our train/validation balanced accuracy 59.91%/43.48%, and prioritized differences. | Documentation-only audit; no retraining, checkpoint reselection, or DS2 evaluation. |

## References

- [Publisher paper](https://www.mdpi.com/1424-8220/23/3/1365): Sections 3, 4.2, 5.2, 5.3, 6.1, 6.2; Tables 2-4.
- [SciPy resample_poly documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.resample_poly.html): rational polyphase resampling, FIR antialias filtering, and boundary options. The actual run used SciPy 1.15.3, recorded in the checkpoint.
- [PhysioNet database introduction](https://physionet.org/content/mitdb/1.0.0/mitdbdir/intro.htm): same-subject records 201/202 and channel reversal in record 114.
- [Balanced accuracy definition](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.balanced_accuracy_score.html): unadjusted multiclass balanced accuracy is mean per-class recall.
- Current local evidence: `model6_steps4_5/step4_summary.json`, `algorithm_checks.json`, `step5_summary.json`, `saved_data_checks.json`, and `model6_settings_after_step5.json`.
