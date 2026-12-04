"""Persist verified completed-model metrics and honestly marked interrupted swap evidence."""
from pathlib import Path
import json,shutil,zipfile,hashlib
ROOT=Path(__file__).resolve().parents[1]
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    d=read(ROOT/'outputs/model6_current_metrics/snapshot.json');prior=read(ROOT/'outputs/model6_original_vs_onehot/comparison_summary.json');out=ROOT/'outputs/model6_record_swap_5min';plan=read(out/'plan.json')
    status={'original_complete_seeds':[],'changed_split_complete_seeds':[],'changed_split_completed_patient_fits':{},'blocker':'automatic approval review rejected unsolicited dc.services.visualstudio.com telemetry; no further worker retries after isolated-launch rejection','date':'2026-11-23'}
    for seed in plan['seeds']:
        assert (out/'options/original/runs'/f'seed{seed}'/'completed.json').exists();status['original_complete_seeds'].append(seed)
        f=out/'options/swapped/runs'/f'seed{seed}';status['changed_split_completed_patient_fits'][str(seed)]=len(list((f/'patients').glob('record*/results.json')))
        if (f/'completed.json').exists():status['changed_split_complete_seeds'].append(seed)
    (ROOT/'outputs/model6_current_metrics/status.json').write_text(json.dumps(status,indent=2)+'\n')
    def fmt(x):return f"{x['mean']:.2f} ± {x['sample_sd']:.2f}"
    a=d['original5min']['all_post5min']['aggregate']
    lines=['# Current verified binary model metrics','',
      'Prepared23November2026. Current completed configuration for the requested five-minute protocol:original derivative+RR model,1223parameters,global fullDS1training,literalNvsallotherbeatannotations. All3seeds(1070/1071/1072)and66patient fits completed. This is the current verified baseline; the changed-record-split experiment is incomplete and is not ranked as better or worse.','',
      'Global training uses50,977beats(38,067literalN/12,910non-N),1,400full512-beatAdam0.001updates. Patient selection:first4mintraining,min4–5validation,max50epochs,binarymacroF1earliesttie. Reload global model and refit all first5min,Adam0.0001,batch64,all layers/BNtrainable. Test the remainder, with waveform/FIR/RRfeature boundary exclusions.','',
      'Test population:41,471beats from22DS2records (30,457literalN/11,014non-N). Numbers below are percentages,mean ± sampleSDover3seeds,pooled patients within each seed; not an ensemble.','',
      '| Metric | Completed five-minute baseline |','|---|---:|']
    for key,label in [('accuracy_percent','Accuracy'),('balanced_accuracy_percent','Balanced accuracy'),('macro_f1_percent','Macro F1'),('N_F1','N F1'),('non_N_F1','Non-N F1'),('non_N_precision','Non-N precision'),('non_N_recall','Non-N recall'),('weighted_f1_percent','Weighted F1')]:lines.append(f'| {label} | {fmt(a[key])}% |')
    lines+=['',f"MCC:{a['MCC']['mean']:.4f} ± {a['MCC']['sample_sd']:.4f}.",'',
      '## Fair comparison with prior ten-minute results','',
      'The entire post5min test set and prior post10min test set differ. For a valid duration comparison, five-minute predictions were aligned by record and original sample to the same33,321post10min test targets used previously:','',
      '| Configuration on identical33,321targets | Accuracy | Balanced accuracy | Macro F1 | Non-N F1 |','|---|---:|---:|---:|---:|']
    for label,aa in [('Original,5minadaptation',d['original5min']['same_post10min']['aggregate']),('Original,10minadaptation',prior['results']['original']['personalized']),('One-hot,10minadaptation',prior['results']['onehot']['personalized'])]:
        lines.append('| '+label+' | '+' | '.join(fmt(aa[k]) for k in ['accuracy_percent','balanced_accuracy_percent','macro_f1_percent','non_N_F1'])+' |')
    lines+=['','On this matched test cohort,original10minhas the highest average macroF1among these three completed settings. The requested5minoption remains available and uses less labeled adaptation data. Do not choose a single random seed as the best by inspecting test scores; report the three-seed result.','',
      '## Requested alternative split:preserved,unfinished','',
      '222and234move into full global training;124is removed from all alternative global gradients and templates. Alternative global data:54,592beats(42,825N/11,767non-N),223j/54J;23global-trainingrecords/21held-outrecords. The three alternative globals completed native trainer/save-reload checks and are preserved. Patient fits completed:'+str(status['changed_split_completed_patient_fits'])+';29of63total. No whole-cohort changed-split metric or best-model claim is provided.','',
      'When completed,the primary comparison must use the same20common held-out records,with sensitivity excluding202. Full22vs21record scores have different test composition. Moving records after prior test inspection makes this exploratory rather than an unbiased paper-benchmark result. The201/202same-subject exception remains.','',
      'Record124five-minute adaptation has250non-Nbeats(237R/13J);tail test has1,365non-Nbeats(1,292R/46V/15J/5j/5F/2A). OneJis purged at the boundary. There are no literalNbeats in124,so high binary j/Jdetection there cannot establish subtype recognition or normal specificity.','',
      '## Verification and package','',
      'Completed-baseline native model hashes,save/reload results,frozen first-five-minute selections,earliest-tie selection and stored prediction metrics passed. The independent packaged verifier uses only NumPy/sklearn and does not train or connect to services. Both complete baseline and interrupted alternative artifacts are included;incomplete alternative directories are labeled in status.json. Raw/prepared features and machine environment are omitted. Original prior model files are preserved.','',
      '```cmd','python work\\verify_model6_current_best.py','```','',
      'Training/report scripts are included for review but the full alternative report deliberately refuses to run before all six option/seed jobs complete. Resuming training requires the original project preprocessing arrays and resolving the environment telemetry issue first. The isolated launcher skips Python startup hooks and checks CPython IPv4/IPv6socket andDNSdenial;this does not claim coverage of every native networking API.','',
      'Automatic approval review repeatedly rejected an unsolicited request to dc.services.visualstudio.com,potentially carrying environment/run metadata. Isolated startup and Python networking denial did not resolve the review rejection. The remaining alternative fits are blocked here; no bypass or further telemetry retry is performed.','',
      'Limitations:prior test exposure,supervised known-patient adaptation,annotation-basedRpeaks and postRRlatency,201/202same-subject exception,poorrareJ/jdetection in the original binary study,and only3seeds. Qis labelednon-Nbecause it is notliteralN;unclassifiable does not mean clinically abnormal.','']
    report=ROOT/'outputs/model6_current_best_metrics.md';report.write_text('\n'.join(lines),encoding='utf-8')
    review=ROOT/'outputs/model6_review_log.md';text=review.read_text(encoding='utf-8')
    section='## R47. Record swap,five-minute protocol,and interrupted comparison\n\nUser requested222/234global training and124held out,then changed local adaptation to5min. Alternative globals completed at1400updates,with training-only templates excluding124. Three-seed original5mincontrol completed66patient fits:41,471testbeats,accuracy96.7021±0.4275%,BA94.9978±0.2425%,macroF195.7079±0.5237%,non-NF193.6423±0.7498%. Matching the same33,321post10min targets gives5minmacroF195.3708±0.5799%,versus prior10min95.5536±0.7277%;do not compare different test cohorts as a duration gain. Alternative patient fits are only8/9/12of21perseed,29/63total;no full alternative metric or winner is claimed. Automatic approval review repeatedly rejected unsolicited VisualStudio telemetry,including isolated-I-Sworkers with verified CPython networking denial;remaining fits blocked and no further retries performed. Native globals,completed and partial local evidence,code and current-metrics snapshot retained. Record124first5min250allnon-Nbeats(237R/13J),test1365allnon-Nincluding15J/5j;no normal specificity estimate is possible there. Post-hoc split,23vs22global records,changed test cohort,and201/202same-subject exception remain explicit. Full comparison code requires all jobs complete before reporting. Evidence:outputs/model6_current_best_metrics.md,outputs/model6_current_metrics/status.json,outputs/model6_record_swap_5min.\n\n'
    if '## R47.' not in text:text=text.replace('## R46.',section+'## R46.',1)
    first=text.index('Last updated:');end=text.index('\n',first);text=text[:first]+'Last updated:23November2026(IST). Current checkpoint:completed3seed five-minute original baseline verified;changed-record-split comparison interrupted at29/63patient fits by automatic telemetry review. No changed-split winner claimed. Prior original/one-hot studies preserved. See R47.'+text[end:];review.write_text(text,encoding='utf-8')
    pkg=ROOT/'outputs/model6_current_best_package';pkg.mkdir(exist_ok=True);(pkg/'work').mkdir(exist_ok=True)
    for p in (ROOT/'work').glob('*.py'):shutil.copyfile(p,pkg/'work'/p.name)
    shutil.copytree(out,pkg/'outputs/model6_record_swap_5min',dirs_exist_ok=True,ignore=shutil.ignore_patterns('inputs','offline_audits','interrupted','*.log'))
    target=pkg/'outputs/model6_current_metrics';target.mkdir(parents=True,exist_ok=True)
    for name in ['snapshot.json','status.json']:shutil.copyfile(ROOT/'outputs/model6_current_metrics'/name,target/name)
    shutil.copyfile(review,pkg/'model6_review_log.md');shutil.copyfile(report,pkg/'README.md')
    # Baseline verification is self-contained in the archive and does not need source features.
    hashes={p.relative_to(pkg).as_posix():sha(p) for p in pkg.rglob('*') if p.is_file() and p.name!='SHA256SUMS.json'}
    (pkg/'SHA256SUMS.json').write_text(json.dumps(hashes,indent=2)+'\n')
    archive=ROOT/'outputs/model6_current_best.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for p in pkg.rglob('*'):
            if p.is_file():z.write(p,p.relative_to(pkg))
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        for p,h in hashes.items():assert hashlib.sha256(z.read(p)).hexdigest()==h
    print(json.dumps({'report':str(report),'archive_bytes':archive.stat().st_size,'status':status}),flush=True)
if __name__=='__main__':main()
