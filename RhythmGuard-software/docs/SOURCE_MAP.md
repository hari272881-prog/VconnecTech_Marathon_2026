# Source map and provenance

The supplied current-best model bundle is the source of `reference/baseline/` and the unchanged scripts under `archive/legacy_work/`. The original five-minute plan and metrics snapshot are retained in `reference/`. Source-file fingerprints and paper record lists come from the earlier steps 1–3 project archive. No dataset is synthesized to replace missing real inputs.

| Portable code | Preserved source/convention |
|---|---|
| `src/rhythmguard/data.py` | `model6_prepare_steps4_5.py`, `model6_prepare_steps6_7.py`, `model6_five_minute_transfer.py`, five-minute partition function |
| `src/rhythmguard/model.py` | NumPy forward pass in `model6_architecture.py`; binary saved checkpoint weights |
| `src/rhythmguard/training.py` | `model6_binary_global_sampling.py`, `model6_sampling_study.py`, `model6_record_swap_5min.py` |
| `src/rhythmguard/metrics.py` | Fixed binary labels and seed aggregation from saved baseline analysis |
| `src/rhythmguard/verification.py` | Current completed original-split artifacts, histories, frozen decisions and stored predictions |
| `src/rhythmguard/reports.py` | New presentation of recomputed preserved prediction metrics |
| `src/rhythmguard/cli.py`, `common.py` | New portable commands, path handling, output/version manifests |

The new training adapter follows the completed **original** option only. Preserving the record-swap script is not a claim that its alternative arm finished. The old three-class model has 1,267 state values; the current binary derivative has 1,223. Do not mix the old checkpoints or old three-class results into the binary report.

Each portable `.weights.npz` records its source Keras SHA-256. `reference/artifact_manifest.json` pins the distributed research artifacts and original script hashes. `reference/portable_export_checks.json` records freshly executed native checks of all 69 binary checkpoints against NumPy on synthetic inputs. Whole-release file hashes are in `SHA256SUMS.txt`.

For academic publication, add the exact bibliographic citation for the Model 6 paper and team authors before release; the title/DOI are not guessed here. The separate FPGA CNN paper discussed for slides is not assumed to be the source of this MIT-BIH binary project's results.
