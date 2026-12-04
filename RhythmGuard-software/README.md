# RhythmGuard software

Portable software package for our completed **Model 6-derived, binary ECG + RR, five-minute patient adaptation baseline**. It includes the actual saved models, saved test predictions, runnable inference, preparation/training code, and reports.

**Start here:** install the small dependency set, run `verify`, then open the generated HTML report. A GPU and the ECG dataset are not needed for these commands.

This is our project's binary implementation, not a claim of exact reproduction of every result in the source paper. Raw ECG exports are not included. Full training from raw data has not been rerun with this new portable wrapper; see [validation scope](docs/REPRODUCIBILITY.md).

## 1. Install

Extract this folder. Open a terminal **inside `RhythmGuard-software`**. Use Python **3.12** for the tested setup; the direct dependency pins target Python 3.10–3.12.

Windows PowerShell:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe run.py verify
.venv\Scripts\python.exe run.py demo
.venv\Scripts\python.exe run.py report
```

Linux / macOS:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python run.py verify
.venv/bin/python run.py demo
.venv/bin/python run.py report
```

The commands print their output folder. Open `report.html` from the **report** folder in a browser. Each run gets a new folder under `runs/`; existing outputs are preserved. Installation needs internet access. Verification, demo and reporting run locally after installation.

For the commands below, `python` means the Python executable inside this virtual environment. Activate it if desired, or keep using the full executable path shown above.

## 2. What you can run now

| Command | What it does | Needs raw ECG? | Needs TensorFlow? |
|---|---|---:|---:|
| `python run.py verify` | Checks saved-file hashes, cohort identities, selection metadata, and recomputed metrics | No | No |
| `python run.py report` | Generates an offline HTML report, CSV/JSON tables and PNG figures from saved predictions | No | No |
| `python run.py demo` | Runs real saved-model inference on eight explicitly synthetic feature inputs | No | No |
| `python run.py demo --backend tensorflow` | Runs the same demo through native Keras | No | Yes |
| `python run.py prepare --data-dir PATH` | Prepares our existing CSV/JSON ECG export | Yes | No |
| `python run.py predict --input PATH --record 100` | Runs a selected saved patient model on prepared features | Prepared features | Optional |
| `python run.py train --prepared-dir PATH` | Runs new global training and patient adaptation | Full prepared dataset | Yes |

Use `python run.py --help` or `python run.py predict --help` for arguments. Use `--out outputs/my_new_run` to name an output directory; it must be absent or empty.

The ZIP already includes [an example report](example_outputs/baseline_report/report.html) and [synthetic demo outputs](example_outputs/synthetic_demo/inference.json).

## 3. Expected saved-result verification

| Metric | Mean ± sample SD, three seeds |
|---|---:|
| Accuracy | 96.70 ± 0.43% |
| Balanced accuracy | 95.00 ± 0.24% |
| Macro F1 | 95.71 ± 0.52% |

Each seed evaluates the same **41,471 beats** from 22 DS2 records: 30,457 `N` and 11,014 `non-N`. These are three repeated fits, not an ensemble and not 124,413 independent test beats. `verify` recomputes saved prediction metrics; it does not execute inference on the original ECG cohort.

The labels mean **literal annotation `N` versus other retained beat annotations**. They do not mean “healthy patient versus dangerous arrhythmia.” The model uses annotated R peaks and the next RR interval. Evaluation includes supervised adaptation to each test patient's first five minutes; it is not unseen-patient, fully causal deployment. Records 201 and 202 share a subject, and prior DS2 exposure further limits claims. See [model card](docs/MODEL_CARD.md).

## 4. Optional native TensorFlow

```bash
python -m pip install -r requirements-tensorflow.txt
python run.py demo --backend tensorflow
```

CPU execution is the default; CUDA setup is unnecessary. The native path was tested on Linux x86-64 with Python 3.12, TensorFlow CPU 2.20.0 and Keras 3.12.4. Windows and Apple Silicon installation paths are supplied but have not been freshly tested here. For Intel Macs or unsupported native TensorFlow platforms, use the default NumPy inference/reporting path in a compatible Python environment.

## 5. Prepare your dataset and train

Place the existing export files in `data/raw/` using the schema in [DATA.md](docs/DATA.md). Do not upload the dataset or virtual environment to GitHub.

```bash
python run.py prepare --data-dir data/raw --out data/processed/baseline
python run.py predict --input data/processed/baseline/records/record100/test.npz --record 100 --seed 1070
python run.py train --prepared-dir data/processed/baseline
```

Training requires the full original export with matching source fingerprints and expected counts. For a shorter development run, add `--seeds 1070 --records 100` to `train`; this still performs the 1,400-update global fit and is explicitly a subset run. The full baseline uses three global fits and 66 patient fits. Runtime depends on the laptop; no unmeasured runtime promise is made.

## 6. Folder guide

All paths below are relative to the `RhythmGuard-software` project folder. The package includes the first table's folders. The data, virtual-environment and run folders are created later when you use the software.

### Folders included in the package

| Folder | Purpose in simple words | When you need it |
|---|---|---|
| `src/` | Contains the current software's source code. The Python package is inside `src/rhythmguard/`. | Read or change the current implementation here. Start commands using the root `run.py`. |
| `configs/` | Stores the baseline record lists, training settings, class definitions and original dataset file fingerprints. | Check exactly which experiment and dataset version the software expects. Preserve the fixed baseline settings when verifying its results. |
| `reference/` | Stores the preserved research evidence: trained models, saved predictions, original plans, metrics and integrity records. | Required for checking the saved baseline, generating its report and running the bundled models. |
| `examples/` | Contains eight synthetic feature inputs, expected native model scores and a description of the demo. These are artificial inputs, not patient ECG data. | Used by `python run.py demo`; no dataset download is needed. |
| `example_outputs/` | Contains ready-made examples of the generated report and synthetic inference output. | Open these first to see what successful outputs look like. |
| `docs/` | Contains detailed guides for data format, outputs, reproducibility, the model, GitHub upload and source provenance. | Read these when setting up data, explaining results or preparing the repository. |
| `tests/` | Contains automated checks for preprocessing, metrics, file integrity and inference, plus optional TensorFlow training-engine checks. | Run the test command below to check the installation or a code change. |
| `tools/` | Contains the optional helper that exports a compatible Keras checkpoint to portable NumPy weights. | Use when adding a compatible checkpoint that does not already have a `.weights.npz` export. |
| `locks/` | Records the exact dependency versions installed in the tested Linux Python 3.12 environments. | Inspect for environment auditing or recreating that same platform. Normal installation uses the root requirements files. |
| `validation/` | Contains logs of checks executed while preparing this package. | Review what was actually tested. The summary and limitations are in the root `validation.json`. |
| `archive/` | **Archive means old files kept for reference.** This folder preserves original scripts and earlier experiments so we can trace how the project developed. | Optional background reading. It is not the entry point for running the current software. |

### Important subfolders

| Subfolder | What it contains |
|---|---|
| `src/rhythmguard/` | Current modules for preparation, inference, training, metrics, verification, reports and command handling. |
| `reference/baseline/` | The three global models and 66 personalized models, their portable weights, saved predictions and supporting records. |
| `reference/baseline/seed1070/`, `seed1071/`, `seed1072/` | Separate saved fits for the three random seeds. Each seed evaluates the same test beats. |
| `reference/baseline/seed1070/patients/record100/` | Example patient-specific folder: the personalized record-100 model, selection history and saved results for seed 1070. The other records follow the same layout. |
| `example_outputs/baseline_report/` | Example offline `report.html`, metric tables, saved per-beat prediction CSVs, PNG charts and a run manifest. |
| `example_outputs/synthetic_demo/` | Example synthetic model inference: CSV/NPZ predictions, the inference receipt and a manifest. It is not an ECG accuracy evaluation. |
| `archive/legacy_work/` | The 49 original Python scripts. Some refer to old paths or superseded/incomplete experiments. Do not use them as the current run instructions. |

### Folders created when you run the software

| Folder | Who creates it | Purpose |
|---|---|---|
| `.venv/` | The virtual-environment command in step 1. | Keeps this project's installed Python packages together. Do not upload it to GitHub. |
| `data/raw/` | You create it and place your existing dataset export files inside. | Local input ECG CSV/JSON files. The dataset is not bundled or automatically downloaded. |
| `data/processed/baseline/` | The `prepare --out data/processed/baseline` command in step 5. | Prepared morphology/RR arrays, chronological patient partitions, counts and preparation manifests. |
| `runs/` | Commands without an explicit `--out` path. | Parent folder for your new verification, inference, report and training outputs. Each command creates its own uniquely named subfolder. |
| `runs/<unique-run-name>/` | A successful command run. | That run's files and provenance manifest. A failed run may leave `error.json`; it is not a successful result. |

If you specify `--out`, the new results go to that chosen folder instead of the default `runs/` location. New outputs do not replace the fixed reference results or curated examples. Raw data, prepared data, the virtual environment and new run outputs are excluded by `.gitignore`.

### Main files in the project root

| File | Purpose |
|---|---|
| `run.py` | The entry point for `verify`, `report`, `demo`, `prepare`, `predict` and `train`. |
| `README.md` | This overview, installation steps and folder guide. |
| `requirements.txt` | The small dependency set for verification, reports, NumPy inference and preparation. |
| `requirements-tensorflow.txt` | Extra dependencies for native Keras inference and new training. |
| `validation.json` | Summary of checks performed and work that has not been executed. |
| `SHA256SUMS.txt` | File hashes for this packaged release, used to check file consistency. |
| `LICENSE_NOTE.md` | The team's licensing and attribution decision still needed before public release. |

For normal use, begin with `README.md` and `run.py`. The `archive/` folder can be left alone. To change the current model or pipeline, work in `src/rhythmguard/` and keep new experiment outputs separate.

## 7. Presenting results and checking the installation

For a project review, show `report.html`; use `metrics_summary.csv` for exact tables and the PNGs for slides. Give technical reviewers the per-seed/per-record tables, per-beat predictions and `run_manifest.json`. See [output guide](docs/OUTPUTS.md).

Run core checks:

```bash
python -m unittest discover -s tests -v
```

Native tests are opt-in after installing TensorFlow. On PowerShell run `$env:RHYTHMGUARD_TEST_TF="1"`, then the test command above. On Linux/macOS run `RHYTHMGUARD_TEST_TF=1 python -m unittest discover -s tests -v`. The test receipt is in [validation.json](validation.json).

More: [data format](docs/DATA.md) · [reproducibility](docs/REPRODUCIBILITY.md) · [GitHub steps](docs/GITHUB.md) · [source map](docs/SOURCE_MAP.md) · [license note](LICENSE_NOTE.md).
