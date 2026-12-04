# Presenting and checking output files

Use **one self-contained HTML report for a review**, CSV for exact comparisons, JSON for automation, and PNG for slides. All plots use measured saved predictions; the synthetic demo never receives an accuracy score.

## Review order

1. Open `report.html`. Its banner identifies the evidence as saved predictions rather than a new training run.
2. Show the accuracy, balanced accuracy and macro F1 chart with mean ± sample SD over three seeds.
3. Show all three confusion matrices separately. Rows are true labels; columns are predicted labels.
4. Show annotation-conditioned detection, including poor J/j results. Explain that this is binary detection, not subtype classification.
5. Provide CSV tables and the manifest for anyone who wants to check exact values.

Suggested slide wording: “Five-minute supervised patient adaptation; 22 DS2 records; 41,471 test beats per seed; three-seed mean ± sample SD. Floating-point software results. Metrics recomputed from preserved predictions.”

## Report outputs

| File | Use |
|---|---|
| `report.html` | Offline report; images embedded, no web server needed |
| `summary.md` | Readable summary for GitHub or a document |
| `metrics_summary.csv` | Mean, sample SD and units for each metric |
| `metrics_per_seed.csv` | Nine aggregate metrics for each of three seeds |
| `metrics_per_record.csv` | Metrics and class support for each record and seed |
| `annotation_detection.csv` | Correct binary-label recall conditioned on original beat symbol |
| `predictions_seed1070.csv`, `...1071.csv`, `...1072.csv` | All 41,471 saved test predictions for each seed |
| `summary.json` | Structured verification, metrics and qualifications |
| `confusion_matrices.json` | Exact integer confusion counts, with label order |
| `verification.json` | Integrity/selection/cohort verification outcome |
| `metrics_overview.png` | Three main metrics, suitable for slides |
| `confusion_matrices.png` | Three matrices on a shared count scale |
| `annotation_detection.png` | Beat-symbol support and binary detection |
| `run_manifest.json` | Operation, UTC timestamp, environment, configuration/input hashes and output hashes |

`report --no-predictions` omits the three large prediction CSVs. Reports otherwise use the same evidence. SD is the sample standard deviation (`ddof=1`), not a confidence interval. Percent metrics use 0–100; MCC is unitless. Fixed-label per-record macro scores assign zero recall/F1 to an absent class; always inspect support.

Per-beat report CSV fields:

| Field | Meaning |
|---|---|
| `seed`, `record` | Fit and MIT-BIH record identity |
| `original_sample_360`, `time_seconds` | Annotated beat location in the original signal |
| `annotation`, `true_label` | Original symbol and binary label; literal N=0, other retained symbols=1 |
| `predicted_label` | Argmax of the two scores; an exact tie chooses N |
| `score_N`, `score_non_N` | Softmax scores, not calibrated clinical probabilities |
| `correct` | Whether the binary prediction equals the reference label |
| `prediction_source` | `stored_reference_predictions` |

Do not sum test counts over seeds. Do not call annotation-conditioned recall “J classification F1.” Do not present FPGA latency, power or resource numbers: they have not been measured in this software package.

## New inference outputs

`demo` and `predict` produce `predictions.csv`, `predictions.npz`, `inference.json` and `run_manifest.json`. CSV rows identify the input row, seed, record, class and both scores, plus original sample if supplied. NPZ also preserves labels/subtypes when available. `inference.json` records backend, checkpoint hash and example count. Labeled `predict` inputs receive binary metrics. The synthetic demo instead records agreement with native reference scores and explicitly states that clinical accuracy is not applicable.

## Preparation and training outputs

`prepare` writes `DS1_full.npz`, `records/recordNNN/features.npz`, four chronological DS2 partition NPZs per record, `dataset_counts.csv`, `preparation_manifest.json` and `run_manifest.json`. Source hashes reveal whether the export matches the historical dataset.

`train` writes a fresh `seedNNNN/` directory per requested seed. Each contains a global checkpoint/history and `patients/recordNNN/` with the selection history, frozen epoch decision, personalized checkpoint/portable weights, metrics and predictions. `training_summary.json` aggregates the requested cohort; inspect `training_config.json` to distinguish a full baseline from a development subset. These outputs are **new training evidence**, separate from the saved-result report command. The report command intentionally reads only the fixed bundled baseline.

Outputs use unique run directories by default. A nonempty `--out` directory is refused. Failures after output creation write `error.json` and exit with status 2. Failed or interrupted folders are not valid results; retain them only for diagnosis. A missing final `run_manifest.json` means the command did not finish normally.
