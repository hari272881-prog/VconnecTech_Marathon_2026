# What has and has not been reproduced

This package distinguishes three kinds of evidence:

| Level | Evidence | Scope |
|---|---|---|
| Saved-result verification | Recompute metrics from packaged predictions; check hashes, target identities, selection histories and model metadata | Can run immediately without raw ECG or TensorFlow |
| Executed inference | Native Keras vs portable NumPy on eight fixed synthetic inputs for each of all 69 checkpoints; runnable golden demo | Tests model loading and numerical inference, not accuracy on raw ECG |
| New full training | Portable data preparation/global training/local selection/refit code | Requires original raw exports; full end-to-end real-data rerun has not been executed with this wrapper |

`reference/portable_export_checks.json` records all 69 native model/export comparisons, framework versions, checkpoint hashes and maximum score differences. `validation.json` records the new package's actual checks. Historical native training/reload evidence is preserved alongside the original models; historical receipts are not represented as new package executions.

The source bundle did not contain raw ECG or prepared feature arrays for the full cohort. Saved labels and predictions cannot recreate those feature arrays. We therefore do not claim a fresh full-cohort inference pass or a fresh full-training reproduction. Supply the raw export, run preparation, and then complete that validation on the target laptop before claiming it.

## Environment

The new package was checked in a fresh Linux x86-64 Python 3.12 environment. Direct dependency versions are pinned in `requirements*.txt`. The historical run used Windows Python 3.10.20; TensorFlow CPU 2.20.0/Keras 3.12.4 and the numerical package versions are retained. OS, compiler, CPU kernels and dependency resolution can change floating-point details. Seeds and deterministic TensorFlow operations reduce variation; they do not establish bitwise agreement across machines.

`locks/linux-python312-tensorflow.txt` is the actual full dependency snapshot from the clean validation environment. It is an audit/recreation aid for the same platform; use the top-level requirements files for cross-platform installs. The NumPy path uses float64 accumulation and the native model uses float32; comparisons use tolerances, not exact equality.

Native installation references: https://www.tensorflow.org/install/pip and the pinned release's wheel list https://pypi.org/project/tensorflow-cpu/2.20.0/ . Supported native wheels and CPU instruction requirements limit portability; “any laptop” is a goal for compatible environments, not an assertion that every OS/CPU has been tested.

## New trainer protocol

- Global: full DS1, 50,977 retained beats; 1,400 updates; batch 512; Adam 0.001. Seeded finite shuffled permutations repeat and carry the remainder into the next repeat to keep full batches.
- Filter initialization: training-only mean derivative templates for 11 symbols, center 32 samples. Missing template symbols fall back to their AAMI superclass. RR dense initialization is seeded Glorot uniform; the binary head uses seed+1.
- Local duration selection: reset to global checkpoint and a cleared optimizer; Adam 0.0001, batch 64; first four minutes train, minute four to five validate; 50 epochs; maximum validation macro F1 with earliest tie.
- Final local fit: reset global weights, BN state and optimizer again, then train the eligible first five minutes for the selected duration. All layers are trainable. Only then read and score the later test partition.
- Preserve each native model plus a hash-linked portable weight export. New runs never replace the preserved baseline.

The optional native tests compare a training update with Keras `train_on_batch` and check reset behavior on synthetic data. That is a check of the training engine, not a substitute for the full raw-data experiment.

## Claims to avoid

Do not call these strictly independent unseen-patient results: there is supervised DS2 adaptation, prior DS2 exposure during exploration, and a shared subject across records 201/202. Do not claim clinical readiness, live causal ECG inference, FPGA implementation, fixed-point equivalence, ternary weights, measured hardware speed or measured power. Do not use the incomplete swapped-record experiment as a completed competing result. Three seeds describe limited fit variation, not external validation.
