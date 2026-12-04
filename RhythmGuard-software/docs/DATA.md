# Input data and preprocessing

Raw ECG is not included. Use the existing project export of the MIT-BIH Arrhythmia Database. Dataset information and attribution: https://physionet.org/content/mitdb/1.0.0/ . Preserve the dataset's applicable terms and attribution when obtaining or sharing it. This package does not implement a direct WFDB download/conversion command.

## Raw export schema

Place all three files for each configured record directly in one directory. Example for record 100:

| Filename | Required contents |
|---|---|
| `100_ekg.csv` | Header with `MLII`; one numeric MLII signal value per row; other columns ignored |
| `100_ekg.json` | JSON object with `fs: 360`, `sig_name` containing `MLII`, and `sig_len` matching CSV row count |
| `100_annotations_1.csv` | Header `index,annotation_symbol`; index is the zero-based original 360 Hz sample |

Example metadata: `{"fs":360,"sig_name":["MLII","V5"],"sig_len":650000}`. Use the actual record length, not this illustrative value. Numeric CSV values must be finite. Retained beat indices must strictly increase and map to distinct resampled indices. Supported retained symbols are `N L R e j A S J a E V F Q / f`; non-beat annotation rows are ignored. Symbols are case sensitive.

For a single-record preparation check:

```bash
python run.py prepare --data-dir data/raw --records 100 --out data/processed/record100
```

Subset preparation is usable for input/inference checks but cannot be used for baseline training. The complete export's 44-record lists and per-file SHA-256 fingerprints are in `configs/`. Full preparation checks DS1 counts `[38067,12910]` and DS2 post-five-minute test counts `[30457,11014]`. Full training additionally requires every source file to match the historical export fingerprint. A different CSV serialization can have a different hash even if signal values are equal; that case requires a separately reviewed dataset/version rather than silently claiming the original baseline.

## Exact implemented conventions

1. Select MLII. Resample 360 Hz to 128 Hz using `scipy.signal.resample_poly` on float64 values, factors 16/45, Kaiser window beta 5, and `padtype='line'`; store resampled values as float32. Map annotation index `s` to `(s*16+22)//45`.
2. At each retained annotated beat take `[center-32, center+32)`, clip at the ceiling of neighboring beat midpoints, then repeat the edge values to obtain 64 samples. Neighboring retained beat types also determine RR history.
3. Per window, min–max normalize to [-1,1] in float64. A span at most `1e-12` becomes all zeros. Backward difference: `d[0]=0`, `d[k]=z[k]-z[k-1]`; no sampling-rate multiplier. Store float32 morphology `(B,64,1)`.
4. RR timestamps use original indices divided by 360. For beat i, average the last at most 80 and 400 completed intervals through its pre-RR. The next interval is excluded from the means. Features are `[pre/local, post/local, pre/global, post/global]`, float32 `(B,4,1)`. Drop first/last beats with unavailable pre/post RR; do not join histories across records.
5. Binary label is literal symbol `N` → 0; every other retained symbol → 1. This differs from the AAMI normal superclass: L/R/e/j are non-N here. Q is unclassifiable; a positive label is not a confirmed dangerous arrhythmia.

Post-RR requires the **next beat**. Segments are also annotated-peak centered. This is an offline, annotation-based pipeline with lookahead, even though the RR averaging history uses only completed intervals.

For chronological patient partitions, define `start=min((center128-32)/128-0.1, t-preRR)` and `stop=max((center128+32)/128+0.1, t+postRR)` to guard waveform/filter support and RR endpoints:

| Partition | Exact condition |
|---|---|
| Selection train | start ≥ 0 and stop < 240 s |
| Selection validation | start ≥ 240 s and stop < 300 s |
| Adaptation/refit | start ≥ 0 and stop < 300 s |
| Test | start ≥ 300 s |

Near-boundary beats are intentionally purged. Adaptation includes the selection interval after the duration has been frozen; test predictions are evaluated afterward. The local/global RR history at test time can include earlier beats, as in the preserved pipeline.

## Prepared NPZ schema

Load with `np.load(path, allow_pickle=False)`. No object/pickle arrays are required.

| Array | Shape/type | Meaning |
|---|---|---|
| `morphology` | `(B,64,1)` float32 | Normalized derivative input |
| `rr_features` | `(B,4,1)` float32 | Four positive RR ratios in the stated order |
| `labels` | `(B,)` integer | 0=N, 1=non-N |
| `subtypes` | `(B,)` Unicode | Original annotation symbols |
| `record_ids` | `(B,)` integer | Original record |
| `original_samples_360` | `(B,)` integer | Original annotation sample |
| `samples_128` | `(B,)` integer | Resampled annotation sample |
| `pre_post_seconds` | `(B,2)` float64 | Pre/post RR for partition guarding |

For `predict`, only `morphology`, `rr_features` and `record_ids` are mandatory. Add `labels` for metric computation and `subtypes` for label-rule checks; add sample indices for traceable CSV rows. Every `record_ids` entry must match `--record`. A personalized record-100 checkpoint is not a universal patient model. The `--model` argument may select a new checkpoint of the same architecture; default NumPy inference also needs its sibling `.weights.npz`, created by this trainer.

To export a compatible external binary Keras checkpoint, install the TensorFlow requirements and run `python tools/export_portable_weights.py path/to/model.keras`. The helper refuses to overwrite an existing portable export. It checks native/NumPy agreement on synthetic inputs before saving; this is not real-data accuracy validation.
