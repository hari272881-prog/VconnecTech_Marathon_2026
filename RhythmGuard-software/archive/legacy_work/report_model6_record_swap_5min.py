"""Matched three-seed comparison of original and exploratory splits, five-minute adaptation."""
from pathlib import Path
import csv,json,shutil,zipfile,hashlib,platform,importlib.metadata,warnings
from model6_record_swap_5min import ROOT,OUT,OLD,SWAP,SEEDS,PARTS,load,read,write,digest
import numpy as np
from verify_model6_record_swap_5min import verify
from report_model6_ten_minute_transfer import metrics
from report_model6_original_vs_onehot import flat,aggregate,KEYS

def csvwrite(path,rows):
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def pool(folder,records):
    parts=[load(folder/'patients'/f'record{rec}'/'test_predictions.npz') for rec in records]
    return {k:np.concatenate([d[k] for d in parts]) for k in parts[0]}
def fmt(x):return f"{x['mean']:.2f} ± {x['sample_sd']:.2f}"

def main():
    warnings.filterwarnings('ignore')
    checks=verify();plan=read(OUT/'plan.json');common=plan['common_test_records'];rows=[];subrows=[];recordrows=[];audits=[];native_hashes={}
    # Full local feature support and independent global-template checks need project arrays.
    for option in ['original','swapped']:
        training=load(ROOT/'outputs/model6_five_minute_transfer/binary/inputs/DS1_full.npz') if option=='original' else load(SWAP/'inputs/global_train.npz')
        assert set(training['record_ids'])==set(plan['global_training_records'][option])
        if option=='swapped':assert 124 not in training['record_ids']
        from model6_sampling_study import ORDER,CLASS
        expected=[]
        for sym in ORDER:
            mask=training['subtypes']==sym
            if not mask.any():mask=np.isin(training['subtypes'],[s for s in ORDER if CLASS[s]==CLASS[sym]])
            expected.append(training['morphology'][mask,:,0].astype('float64').mean(0)[16:48])
        kernel=np.array(expected,dtype='float32').T[:,None,:]
        for seed in SEEDS:
            folder=OUT/'options'/option/'runs'/f'seed{seed}'
            assert np.array_equal(kernel,load(folder/'training_only_templates.npz')['conv1d_kernel'])
            source=(OLD/'runs'/f'full_N_seed{seed}') if option=='original' else SWAP/'runs'/f'seed{seed}'
            assert digest(folder/'global_DS1.keras')==digest(source/'global_DS1.keras')
            native_hashes[f'{option}/{seed}']={'global':digest(folder/'global_DS1.keras'),'patients':{}}
            for rec in plan['test_records'][option]:
                target=folder/'patients'/f'record{rec}';d=load(target/'test_predictions.npz');expected_d=load(OUT/'inputs/patients'/f'record{rec}'/'test.npz')
                for k in ['labels','subtypes','record_ids','original_samples_360']:assert np.array_equal(d[k],expected_d[k])
                for part in PARTS:
                    a=load(OUT/'inputs/patients'/f'record{rec}'/f'{part}.npz');t=a['original_samples_360']/360
                    start=np.minimum((a['samples_128']-32)/128-.1,t-a['pre_post_seconds'][:,0]);stop=np.maximum((a['samples_128']+32)/128+.1,t+a['pre_post_seconds'][:,1])
                    if part=='test':assert np.all(start>=300)
                    elif part=='adaptation':assert np.all(start>=0) and np.all(stop<300)
                    elif part=='selection_train':assert np.all(start>=0) and np.all(stop<240)
                    else:assert np.all(start>=240) and np.all(stop<300)
                r=read(target/'results.json');m=metrics(d['labels'],d['probabilities'],'binary')
                recordrows.append({'option':option,'seed':seed,'record':rec,'selected_epochs':r['selected_epochs'],'examples':len(d['labels']),**flat(m)})
                native_hashes[f'{option}/{seed}']['patients'][str(rec)]=digest(target/'personalized.keras')
            cohorts={'full':plan['test_records'][option],'common20':common,'common19_excluding202':[r for r in common if r!=202]}
            if option=='swapped':cohorts['record124']=[124]
            for cohort,recs in cohorts.items():
                d=pool(folder,recs)
                for phase,key in [('global','global_probabilities'),('personalized','probabilities')]:
                    rows.append({'option':option,'cohort':cohort,'phase':phase,'seed':seed,'examples':len(d['labels']),**flat(metrics(d['labels'],d[key],'binary'))})
                for sym in ['N','L','R','e','j','A','S','J','a','E','V','F','Q']:
                    mask=d['subtypes']==sym
                    if mask.any():subrows.append({'option':option,'cohort':cohort,'seed':seed,'annotation':sym,'examples':int(mask.sum()),'correct_binary_detection_recall_percent':float(100*np.mean(d['probabilities'][mask].argmax(1)==d['labels'][mask]))})
            audits.append({'option':option,'seed':seed,'global_reused_byte_identically':True,'global_templates_training_only':True,'all_local_feature_support_boundaries_verified':True,'no124global_exposure':option=='swapped'})
    summary={}
    for option,cohort,phase in sorted(set((r['option'],r['cohort'],r['phase']) for r in rows)):
        rr=[r for r in rows if (r['option'],r['cohort'],r['phase'])==(option,cohort,phase)]
        summary[f'{option}/{cohort}/{phase}']={'examples':rr[0]['examples'],'aggregate':aggregate(rr),'per_seed':rr}
    delta={}
    for phase in ['global','personalized']:
        delta[phase]={}
        for k in KEYS:
            ds=[next(r[k] for r in rows if r['option']=='swapped' and r['cohort']=='common20' and r['phase']==phase and r['seed']==seed)-next(r[k] for r in rows if r['option']=='original' and r['cohort']=='common20' and r['phase']==phase and r['seed']==seed) for seed in SEEDS]
            delta[phase][k]={'per_seed':ds,'mean':float(np.mean(ds)),'sample_sd':float(np.std(ds,ddof=1))}
    subtype=[]
    for option,cohort,sym in sorted(set((r['option'],r['cohort'],r['annotation']) for r in subrows)):
        rr=[r for r in subrows if (r['option'],r['cohort'],r['annotation'])==(option,cohort,sym)];vv=[r['correct_binary_detection_recall_percent'] for r in rr]
        subtype.append({'option':option,'cohort':cohort,'annotation':sym,'examples':rr[0]['examples'],'mean':float(np.mean(vv)),'sample_sd':float(np.std(vv,ddof=1))})
    counts={}
    for option in ['original','swapped']:
        selected=[r for r in plan['partitions'] if r['record'] in plan['test_records'][option]]
        counts[option]={p:{'examples':sum(r['partitions'][p]['examples'] for r in selected),'class_counts':np.sum([r['partitions'][p]['class_counts'] for r in selected],axis=0).tolist(),
          'j':sum(r['partitions'][p]['subtype_counts'].get('j',0) for r in selected),'J':sum(r['partitions'][p]['subtype_counts'].get('J',0) for r in selected)} for p in PARTS}
    write(OUT/'comparison_summary.json',{'summary':summary,'paired_common20_differences':delta,'subtype_detection':subtype,'counts':counts})
    write(OUT/'verification.json',{'passed':True,'stored_evidence_checks':checks,'array_checks':audits,'model_hashes':native_hashes})
    csvwrite(OUT/'per_seed_metrics.csv',rows);csvwrite(OUT/'per_record_metrics.csv',recordrows);csvwrite(OUT/'annotation_detection.csv',subtype);csvwrite(OUT/'annotation_detection_per_seed.csv',subrows)
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    keys=['accuracy_percent','balanced_accuracy_percent','macro_f1_percent','non_N_F1'];x=np.arange(4);fig,axes=plt.subplots(1,2,figsize=(12,4.4),sharey=True)
    for ax,phase,title in zip(axes,['global','personalized'],['Before local adaptation','After 5-minute adaptation']):
        for i,(o,label,color) in enumerate([('original','Original split','#63758e'),('swapped','222/234 train;124 test','#00868d')]):
            a=summary[f'{o}/common20/{phase}']['aggregate'];bars=ax.bar(x+(i-.5)*.36,[a[k]['mean'] for k in keys],.36,yerr=[a[k]['sample_sd'] for k in keys],capsize=3,label=label,color=color)
            ax.bar_label(bars,fmt='%.2f',fontsize=8,padding=3)
        ax.set_xticks(x,['Accuracy','Balanced accuracy','Macro F1','Non-N F1'],rotation=15);ax.set_ylim(0,108);ax.set_title(title);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    axes[0].set_ylabel('Percent: mean ± sample SD across 3 seeds');axes[1].legend(loc='lower left',fontsize=8)
    fig.suptitle(f"Same {summary['original/common20/personalized']['examples']:,} test beats from 20 common records")
    fig.tight_layout();fig.savefig(OUT/'comparison.png',dpi=180);fig.savefig(OUT/'comparison.svg');plt.close(fig)
    lines=['# Five-minute patient-specific binary classification: original versus changed record split','',
      'Completed23November2026. Both options use the original1223-parameter derivative+RR model, full-N training, three seeds1070/1071/1072 and the same local adaptation settings. Prior original/one-hot studies remain unchanged.','',
      '## Split and validity','',
      'Alternative:move222and234into global training and124out into the held-out record set. This is a valid explicitly labeled exploratory experiment if whole records are reassigned and all held-out global-gradient/template exposure is removed. It differs from the paper benchmark and was chosen after inspecting prior test results; it cannot establish an unbiased benchmark improvement. No124beat or morphology template enters the alternative global training. Local first-five-minute labeled adaptation is allowed by the requested known-patient protocol. The existing201/202same-subject exception remains; sensitivity excluding202is retained.','',
      '| Property | Original | Changed split |','|---|---|---|',
      '| Global records | 22 | 23 |','| Held-out records | 22 | 21 |','| Global examples | 50,977 | 54,592 |','| Literal N / non-N global examples | 38,067 / 12,910 | 42,825 / 11,767 |','| Global j / J | 16 / 32 | 223 / 54 |',
      '| Parameters | 1,223 | 1,223 |','| Global training budget | 1,400 full512-beat Adam0.001updates | Identical update count |','',
      'Training data size, patient composition and subtype distribution all change. Same updates mean different effective epochs. Both native-verified global models are reused byte-for-byte; no superseded ten-minute personalized weights are reused. All63changed-split and66original-split personal models are newly fitted for five-minute adaptation.','',
      'First4min:temporary training. Minute4–5:validation. Max50epochs, best binary macroF1 with earliest tie. Discard temporary weights, reload unchanged global model, refit all first5min for selected epochs. Adam0.0001,batch64,all layers/BN trainable,no weights or undersampling. Test remaining record after waveform,100msFIRguard and RR endpoint boundary exclusions. R peaks use annotations; post-RR requires the next beat.','',
      'Alternative global records:'+str(plan['global_training_records']['swapped']),
      'Alternative held-out records:'+str(plan['test_records']['swapped']),
      'Common20test records:'+str(common),'',
      '## Primary fair comparison:identical test records and beats','',
      f"Both models predict the same {summary['original/common20/personalized']['examples']:,} test beats. Values are percentages, mean ± sample SD across3seeds; predictions are pooled across records per seed, not ensembled.",'',
      '| Stage / split | Accuracy | Balanced accuracy | Macro F1 | N F1 | Non-N F1 | Non-N precision | Non-N recall |','|---|---:|---:|---:|---:|---:|---:|---:|']
    for phase in ['global','personalized']:
        for option in ['original','swapped']:
            a=summary[f'{option}/common20/{phase}']['aggregate'];lines.append('| '+phase+' / '+option+' | '+' | '.join(fmt(a[k]) for k in ['accuracy_percent','balanced_accuracy_percent','macro_f1_percent','N_F1','non_N_F1','non_N_precision','non_N_recall'])+' |')
    lines+=['','## Full cohorts:composition differs','',
      '| Split / cohort | Test beats | Accuracy | Balanced accuracy | Macro F1 | Non-N F1 |','|---|---:|---:|---:|---:|---:|']
    for option,cohort in [('original','full'),('swapped','full'),('swapped','record124')]:
        r=summary[f'{option}/{cohort}/personalized'];a=r['aggregate'];lines.append(f"| {option}/{cohort} | {r['examples']:,} | "+' | '.join(fmt(a[k]) for k in keys)+' |')
    lines+=['','Do not interpret the difference between full-cohort scores as a controlled improvement:two original test records disappear and124is added. Record124contains NO literalN beats in either adaptation or testing; it is a single-binary-class record. Its balanced accuracy is supported-class non-N recall; fixed-two-label macroF1 includes zero N F1 because N has no support. It cannot establish normal-beat specificity.','',
      '## j/J detection and sample availability','',
      'At record124:196selection-training beats are allR. Validation has52beats (39R/13J). Refit uses250beats (237R/13J). Test has1,365beats (1,292R/46V/15J/5j/5F/2A), all non-N. One additionalJcrosses the5min feature-support boundary and is purged. Thus5min preserves15Jtest beats whereas the superseded10min protocol preserved none. These are correct binary-label detection recalls, not separate j/J classifier F1 scores.','',
      '| Split / cohort | Annotation | Support | Correct binary detection recall |','|---|---|---:|---:|']
    for r in subtype:
        if r['annotation'] in ['j','J'] and r['cohort'] in ['full','record124']:
            lines.append(f"| {r['option']}/{r['cohort']} | {r['annotation']} | {r['examples']} | {r['mean']:.2f} ± {r['sample_sd']:.2f}% |")
    lines+=['','The changed full test cohort has6jand15J; the common20cohort has onejandzeroJ. These small, different populations cannot establish a population-level subtype improvement. All124test examples are non-N, so predicting non-N for everything would also detect every j/Jin this record without distinguishing beat subtypes.','',
      '## Local partition sizes','',
      '| Split | Stage | Examples | N / non-N | j / J |','|---|---|---:|---|---|']
    for option,parts in counts.items():
        for part,r in parts.items():lines.append(f"| {option} | {part} | {r['examples']:,} | {r['class_counts'][0]:,} / {r['class_counts'][1]:,} | {r['j']} / {r['J']} |")
    lines+=['','## Common19excluding202sensitivity','',
      '| Split | Accuracy | Balanced accuracy | Macro F1 |','|---|---:|---:|---:|']
    for o in ['original','swapped']:
        a=summary[f'{o}/common19_excluding202/personalized']['aggregate'];lines.append('| '+o+' | '+' | '.join(fmt(a[k]) for k in keys[:3])+' |')
    change=delta['personalized']['macro_f1_percent'];lines+=['',f"Paired common20macroF1 difference (changed−original):{change['mean']:+.2f}percentage points; sampleSD{change['sample_sd']:.2f}; per-seed differences:{change['per_seed']}. Three seeds do not establish statistical significance.",'',
      '## Verification, execution and limitations','',
      'All135native model hashes(6globals/129personal), saved prediction metrics, native-Keras global trainer checks, save/reload results, earliest-tie validation selection, common test identity, source labels, training-only template reconstruction and waveform/RR boundary support passed. The existing original global and earlier personal model files remain unchanged. Superseded10min local runs are retained separately and not counted here.','',
      'Automatic review stopped two superseded workers over an unsolicited VisualStudio telemetry attempt. The current workers use Python-I-S, bypass startup hooks, deny CPython IPv4/IPv6 sockets and DNS before ML imports, and disable telemetry environment settings. An isolated TensorFlow arithmetic/network-denial check passed. This process-local guard does not claim machine-wide firewall enforcement or coverage of every native networking API.','',
      'Binary labels:literalN=0;all other beat annotations=1, includingL/R/e/j/A/S/J/a/E/V/F/Q. Qis unclassifiable, not proof of pathology. All metrics remain exploratory known-patient results, not clinical validation.','',
      'The package has both options in the same folder, native models, histories, frozen selections, predictions, CSVs, graph, source and review log. Raw/prepared feature arrays are omitted. Stored-evidence verification works after extracting the package; training requires original project preprocessing data.','',
      '```cmd','python work\\verify_model6_record_swap_5min.py','```','']
    report=ROOT/'outputs/model6_record_swap_5min_report.md';report.write_text('\n'.join(lines),encoding='utf-8');shutil.copyfile(report,OUT/'README.md');shutil.copyfile(OUT/'comparison.png',ROOT/'outputs/model6_record_swap_5min_comparison.png')
    write(OUT/'runtime_environment.json',{'python':platform.python_version(),'packages':{k:importlib.metadata.version(k) for k in ['tensorflow','keras','numpy','scipy','scikit-learn','matplotlib']}})
    # Preserve exact initial and resume source revisions without modifying the frozen plan.
    source=(ROOT/'work/model6_record_swap_5min.py').read_text(encoding='utf-8');current=digest(ROOT/'work/model6_record_swap_5min.py');versions=OUT/'source_versions';versions.mkdir(exist_ok=True)
    shutil.copyfile(ROOT/'work/model6_record_swap_5min.py',versions/(current+'.py'))
    block="            if target.exists():\n                import time\n                preserved=folder/'interrupted'/(f'record{rec}_'+str(time.time_ns()))\n                preserved.parent.mkdir(exist_ok=True)\n                assert target.resolve().is_relative_to(ROOT.resolve()) and preserved.resolve().is_relative_to(ROOT.resolve())\n                target.rename(preserved)"
    initial=source.replace(block,"            if target.exists():raise ValueError('Preserve partial patient before resume')")
    assert hashlib.sha256(initial.encode()).hexdigest()==plan['source_sha256']
    (versions/(plan['source_sha256']+'.py')).write_text(initial,encoding='utf-8')
    review=ROOT/'outputs/model6_review_log.md';text=review.read_text(encoding='utf-8');section='## R47. Exploratory record swap with five-minute adaptation\n\nUser moved222/234into global training and124into held-out records, then selected5minlocal adaptation. Completed3seeds for both original and changed splits:6globals reused byte-identically,129fresh patient fits. Primary comparison uses identical20common test records; full-cohort scores and excluding202sensitivity separately retained. Global changed split54,592beats (42,825N/11,767non-N),223j/54J; original50,977beats,16j/32J. Local selection first4min,next1minvalidation; reload and refit first5min. Record124adaptation250beats (237R/13J),test1365allnon-Nbeats including15J/5j; oneJboundary-purged. Changed full test has6j/15J; no literalNin124, so subtype binary recall does not establish subtype recognition or normal specificity. Post-hoc split/changed cohort and training size,201/202same-subject exception,and supervised adaptation remain explicit. Superseded10minpersonal runs not used. All native save/reload/hash/template/ID/boundary/validation checks passed. Automatic-review telemetry interruption resolved for current Python startup path with isolated-I-Slaunch and checked CPython networking denial. See outputs/model6_record_swap_5min_report.md.\n\n'
    if '## R47.' not in text:text=text.replace('## R46.',section+'## R46.',1)
    start=text.index('Last updated:');end=text.index('\n',start)
    text=text[:start]+'Last updated:23November2026(IST). Current checkpoint:five-minute patient-specific original-versus-record-swap comparison completed over3seeds. Both saved options and prior original/one-hot studies preserved. See R47for matched-cohort metrics and qualifications.'+text[end:]
    review.write_text(text,encoding='utf-8')
    pkg=ROOT/'outputs/model6_record_swap_5min_package';pkg.mkdir(exist_ok=True);(pkg/'work').mkdir(exist_ok=True)
    for p in (ROOT/'work').glob('*.py'):shutil.copyfile(p,pkg/'work'/p.name)
    shutil.copytree(OUT,pkg/'outputs/model6_record_swap_5min',dirs_exist_ok=True,ignore=shutil.ignore_patterns('inputs','interrupted','offline_audits','*.log'))
    shutil.copyfile(review,pkg/'model6_review_log.md');shutil.copyfile(report,pkg/'README.md')
    hashes={p.relative_to(pkg).as_posix():digest(p) for p in pkg.rglob('*') if p.is_file() and p.name!='SHA256SUMS.json'};write(pkg/'SHA256SUMS.json',hashes)
    archive=ROOT/'outputs/model6_record_swap_5min.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for p in pkg.rglob('*'):
            if p.is_file():z.write(p,p.relative_to(pkg))
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        for path,h in hashes.items():assert hashlib.sha256(z.read(path)).hexdigest()==h
    print(json.dumps({'common20':{o:summary[f'{o}/common20/personalized'] for o in ['original','swapped']},'full':{o:summary[f'{o}/full/personalized'] for o in ['original','swapped']},'jJ':[r for r in subtype if r['annotation'] in ['j','J'] and r['cohort'] in ['full','record124']],'archive_bytes':archive.stat().st_size}),flush=True)

if __name__=='__main__':main()
