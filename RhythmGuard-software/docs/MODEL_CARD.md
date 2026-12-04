# Model card

**Version:** completed original-split, full-DS1, five-minute adaptation, binary Model 6-derived software baseline. Configuration ID: `binary_original_fullDS1_5min_v1`.

**Purpose:** student research on offline ECG beat processing and software preparation for later hardware work. No clinical use is established.

**Inputs:** 64 derivative morphology samples and four RR ratios per beat. Annotation-based R peaks and post-RR are required. **Outputs:** two softmax scores, literal annotation N versus other retained beat symbols.

**Network:** Conv1D 11 filters × kernel 32, SAME padding, batch normalization (epsilon 0.001, momentum 0.99), tanh, global max pooling. RR Dense 1→32→16→8 is applied with shared weights at four positions, then flattened to 32. Concatenate with 11 morphology features; Dense 43→2 with softmax. Total stored state: 1,223 values, comprising 1,201 trainable parameters and 22 BN running statistics.

**Data/protocol:** MIT-BIH MLII, 360→128 Hz, 22 DS1 training records, 22 DS2 patient-adaptation/test records. Full DS1: 38,067 N and 12,910 non-N. Held-out time after five minutes: 30,457 N and 11,014 non-N per seed. Configured seeds are 1070, 1071 and 1072. See the fixed lists in `configs/baseline_5min.json` and [data conventions](DATA.md).

**Saved results:** accuracy 96.70±0.43%, balanced accuracy 95.00±0.24%, macro F1 95.71±0.52%, reported as mean±sample SD over three seeds. Computation is pooled over records separately for each seed. See the report for per-class/per-record details and weak rare-annotation detection.

**Limitations:** supervised known-patient adaptation; exploratory DS2 exposure; records 201 and 202 share a subject; annotated peaks; future post-RR; poor J/j detection; tiny supports for some annotations; one historical dataset and only three seeds. Literal non-N includes AAMI-normal subclasses and unclassifiable beats. Scores have not been calibrated as patient risk. Software evaluation supplies no hardware measurements.

**Provenance:** trained Keras checkpoints and saved predictions come from the supplied current-best project bundle. New command wrappers, NumPy exports, documentation and reports were added for portability. Original scripts remain in the archive. The incomplete record-swap experiment and superseded three-class/ten-minute variants are not the default result.
