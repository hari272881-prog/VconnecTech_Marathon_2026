# RhythmGuard five-minute software baseline

Evidence: metrics recomputed from the packaged stored predictions. No new training or inference.

41,471 unique test beats per seed, 22 records, three seeds. This is not an ensemble.

| Metric | Mean ± sample SD |
|---|---:|
| Accuracy | 96.70 ± 0.43% |
| Balanced accuracy | 95.00 ± 0.24% |
| Macro F1 | 95.71 ± 0.52% |
| N F1 | 97.77 ± 0.30% |
| Non-N F1 | 93.64 ± 0.75% |
| Non-N precision | 96.06 ± 1.96% |
| Non-N recall | 91.36 ± 0.54% |
| Weighted F1 | 96.68 ± 0.42% |
| MCC | 0.9148 ± 0.0110 |

## Qualifications

- supervised patient-specific adaptation
- prior DS2 exposure; exploratory evaluation
- DS1 201 and DS2 202 are the same subject
- annotation-based R peaks; post-RR requires the next beat
- poor J/j detection
- float32 software; no FPGA, fixed-point or ternary performance claim
- Annotation detection is binary-label recall, not separate subtype F1.
- No hardware latency, power, resource use or clinical deployment results are supplied.
