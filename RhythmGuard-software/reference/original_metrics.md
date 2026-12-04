# Current verified binary model metrics

Prepared23November2026. Current completed configuration for the requested five-minute protocol:original derivative+RR model,1223parameters,global fullDS1training,literalNvsallotherbeatannotations. All3seeds(1070/1071/1072)and66patient fits completed. This is the current verified baseline; the changed-record-split experiment is incomplete and is not ranked as better or worse.

Global training uses50,977beats(38,067literalN/12,910non-N),1,400full512-beatAdam0.001updates. Patient selection:first4mintraining,min4–5validation,max50epochs,binarymacroF1earliesttie. Reload global model and refit all first5min,Adam0.0001,batch64,all layers/BNtrainable. Test the remainder, with waveform/FIR/RRfeature boundary exclusions.

Test population:41,471beats from22DS2records (30,457literalN/11,014non-N). Numbers below are percentages,mean ± sampleSDover3seeds,pooled patients within each seed; not an ensemble.

| Metric | Completed five-minute baseline |
|---|---:|
| Accuracy | 96.70 ± 0.43% |
| Balanced accuracy | 95.00 ± 0.24% |
| Macro F1 | 95.71 ± 0.52% |
| N F1 | 97.77 ± 0.30% |
| Non-N F1 | 93.64 ± 0.75% |
| Non-N precision | 96.06 ± 1.96% |
| Non-N recall | 91.36 ± 0.54% |
| Weighted F1 | 96.68 ± 0.42% |

MCC:0.9148 ± 0.0110.

## Fair comparison with prior ten-minute results

The entire post5min test set and prior post10min test set differ. For a valid duration comparison, five-minute predictions were aligned by record and original sample to the same33,321post10min test targets used previously:

| Configuration on identical33,321targets | Accuracy | Balanced accuracy | Macro F1 | Non-N F1 |
|---|---:|---:|---:|---:|
| Original,5minadaptation | 96.43 ± 0.48 | 94.72 ± 0.28 | 95.37 ± 0.58 | 93.16 ± 0.82 |
| Original,10minadaptation | 96.57 ± 0.59 | 94.87 ± 0.40 | 95.55 ± 0.73 | 93.43 ± 1.05 |
| One-hot,10minadaptation | 96.32 ± 0.26 | 94.19 ± 0.25 | 95.19 ± 0.32 | 92.85 ± 0.47 |

On this matched test cohort,original10minhas the highest average macroF1among these three completed settings. The requested5minoption remains available and uses less labeled adaptation data. Do not choose a single random seed as the best by inspecting test scores; report the three-seed result.

## Requested alternative split:preserved,unfinished

222and234move into full global training;124is removed from all alternative global gradients and templates. Alternative global data:54,592beats(42,825N/11,767non-N),223j/54J;23global-trainingrecords/21held-outrecords. The three alternative globals completed native trainer/save-reload checks and are preserved. Patient fits completed:{'1070': 8, '1071': 9, '1072': 12};29of63total. No whole-cohort changed-split metric or best-model claim is provided.

When completed,the primary comparison must use the same20common held-out records,with sensitivity excluding202. Full22vs21record scores have different test composition. Moving records after prior test inspection makes this exploratory rather than an unbiased paper-benchmark result. The201/202same-subject exception remains.

Record124five-minute adaptation has250non-Nbeats(237R/13J);tail test has1,365non-Nbeats(1,292R/46V/15J/5j/5F/2A). OneJis purged at the boundary. There are no literalNbeats in124,so high binary j/Jdetection there cannot establish subtype recognition or normal specificity.

## Verification and package

Completed-baseline native model hashes,save/reload results,frozen first-five-minute selections,earliest-tie selection and stored prediction metrics passed. The independent packaged verifier uses only NumPy/sklearn and does not train or connect to services. Both complete baseline and interrupted alternative artifacts are included;incomplete alternative directories are labeled in status.json. Raw/prepared features and machine environment are omitted. Original prior model files are preserved.

```cmd
python work\verify_model6_current_best.py
```

Training/report scripts are included for review but the full alternative report deliberately refuses to run before all six option/seed jobs complete. Resuming training requires the original project preprocessing arrays and resolving the environment telemetry issue first. The isolated launcher skips Python startup hooks and checks CPython IPv4/IPv6socket andDNSdenial;this does not claim coverage of every native networking API.

Automatic approval review repeatedly rejected an unsolicited request to dc.services.visualstudio.com,potentially carrying environment/run metadata. Isolated startup and Python networking denial did not resolve the review rejection. The remaining alternative fits are blocked here; no bypass or further telemetry retry is performed.

Limitations:prior test exposure,supervised known-patient adaptation,annotation-basedRpeaks and postRRlatency,201/202same-subject exception,poorrareJ/jdetection in the original binary study,and only3seeds. Qis labelednon-Nbecause it is notliteralN;unclassifiable does not mean clinically abnormal.
