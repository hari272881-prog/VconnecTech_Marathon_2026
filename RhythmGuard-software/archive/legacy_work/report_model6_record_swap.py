"""Verify and report alternative record split; primary comparison shares test records."""
from pathlib import Path
import json,csv,shutil,zipfile,platform,importlib.metadata
import numpy as np
from model6_record_swap import ROOT,OUT,OLD,OLD_INPUTS,SEEDS,PARTS,load,read,write,digest
from report_model6_ten_minute_transfer import metrics

KEYS=['accuracy_percent','balanced_accuracy_percent','macro_f1_percent','N_F1','non_N_F1','non_N_precision','non_N_recall','weighted_f1_percent','MCC']
def flat(m):
    return {**{k:m[k] for k in ['accuracy_percent','balanced_accuracy_percent','macro_f1_percent','weighted_f1_percent','MCC']},
      'N_F1':m['per_class']['N_only']['f1_percent'],'non_N_F1':m['per_class']['non_N']['f1_percent'],
      'non_N_precision':m['per_class']['non_N']['precision_percent'],'non_N_recall':m['per_class']['non_N']['recall_percent']}
def aggregate(rows):return {k:{'mean':float(np.mean([r[k] for r in rows])),'sample_sd':float(np.std([r[k] for r in rows],ddof=1))} for k in KEYS}
def csvwrite(path,rows):
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def pool(folder,records):
    parts=[load(folder/'patients'/f'record{rec}'/'test_predictions.npz') for rec in records]
    return {k:np.concatenate([d[k] for d in parts]) for k in parts[0]}
def value(x):return f"{x['mean']:.2f} ± {x['sample_sd']:.2f}"

def main():
    plan=read(OUT/'plan.json');common=plan['common_test_records'];newrecords=plan['held_out_records']
    oldrecords=read(ROOT/'outputs/model6_steps1_3/paper_record_splits.json')['DS2']
    assert set(plan['global_train_records']).isdisjoint(newrecords)
    full=load(OUT/'inputs/global_train.npz');assert 124 not in full['record_ids'] and {222,234}<=set(full['record_ids'])
    runs=[];rows=[];subrows=[];checks=[];recordrows=[]
    for seed in SEEDS:
        new=OUT/'runs'/f'seed{seed}';old=OLD/'runs'/f'full_N_seed{seed}'
        assert read(new/'completed.json')['personal_models']==21
        assert read(new/'native_Keras_trainer_check.json')['passed']
        globalinfo=read(new/'global_frozen.json');newhash=digest(new/'global_DS1.keras')
        assert globalinfo['updates']==1400 and globalinfo['reload_verified'] and globalinfo['model_sha256']==newhash
        assert globalinfo['used_alternative_test_records'] is False and globalinfo['used_original_DS2_records']==[222,234]
        assert digest(old/'global_DS1.keras')==plan['baseline_hashes'][str(seed)]['global']
        from model6_sampling_study import ORDER,CLASS
        expected=[]
        for s in ORDER:
            mask=full['subtypes']==s
            if not mask.any():mask=np.isin(full['subtypes'],[x for x in ORDER if CLASS[x]==CLASS[s]])
            expected.append(full['morphology'][mask,:,0].astype('float64').mean(0)[16:48])
        assert np.array_equal(np.array(expected,dtype='float32').T[:,None,:],load(new/'training_only_templates.npz')['conv1d_kernel'])
        for rec in oldrecords:
            assert digest(old/'patients'/f'record{rec}'/'personalized.keras')==plan['baseline_hashes'][str(seed)]['patients'][str(rec)]
        for rec in newrecords:
            f=new/'patients'/f'record{rec}';info=read(f/'frozen_selection.json');result=read(f/'results.json');hist=read(f/'selection_history.json')
            assert info['global_sha256']==newhash and info['personalized_sha256']==digest(f/'personalized.keras')
            assert len(hist)==50 and info['selected']['epoch']==int(np.argmax([x['validation']['macro_f1_percent'] for x in hist]))+1
            assert info['plan_sha256']==digest(OUT/'plan.json') and not info['test_used_for_selection'] and result['reload_verified']
            d=load(f/'test_predictions.npz');expected_d=load(OUT/'inputs/patients'/f'record{rec}'/'test.npz')
            for k in ['labels','subtypes','record_ids','original_samples_360']:assert np.array_equal(d[k],expected_d[k])
            for part in PARTS:
                a=load(OUT/'inputs/patients'/f'record{rec}'/f'{part}.npz');t=a['original_samples_360']/360
                start=np.minimum((a['samples_128']-32)/128-.1,t-a['pre_post_seconds'][:,0])
                stop=np.maximum((a['samples_128']+32)/128+.1,t+a['pre_post_seconds'][:,1])
                if part=='test':assert np.all(start>=600)
                elif part=='adaptation':assert np.all(start>=0) and np.all(stop<600)
                elif part=='selection_train':assert np.all(start>=0) and np.all(stop<480)
                else:assert np.all(start>=480) and np.all(stop<600)
                if rec in common:
                    b=load(OLD_INPUTS/f'record{rec}'/f'{part}.npz')
                    for k in a:assert np.array_equal(a[k],b[k])
            val=load(f/'selection_validation_predictions.npz')
            assert abs(metrics(val['labels'],val['probabilities'],'binary')['macro_f1_percent']-info['selected']['macro_f1_percent'])<1e-10
            m=metrics(d['labels'],d['probabilities'],'binary')
            for k in ['accuracy_percent','balanced_accuracy_percent','macro_f1_percent']:assert abs(m[k]-result['test'][k])<1e-10
            recordrows.append({'option':'swapped','seed':seed,'record':rec,'selected_epochs':info['selected']['epoch'],'examples':len(d['labels']),**flat(m)})
        for option,folder,cohorts in [('original',old,{'common20':common,'common19_excluding202':[r for r in common if r!=202],'full22':oldrecords}),
                                       ('swapped',new,{'common20':common,'common19_excluding202':[r for r in common if r!=202],'full21':newrecords,'new_record124':[124]})]:
            for cohort,recs in cohorts.items():
                d=pool(folder,recs)
                for k in ['probabilities','global_probabilities']:assert np.isfinite(d[k]).all() and np.allclose(d[k].sum(1),1,atol=1e-6)
                assert np.array_equal(d['labels'],(d['subtypes']!='N').astype('int8'))
                if cohort=='common20':
                    other=pool(new if option=='original' else old,recs)
                    for k in ['labels','record_ids','original_samples_360','subtypes']:assert np.array_equal(d[k],other[k])
                for phase,key in [('global','global_probabilities'),('personalized','probabilities')]:
                    m=metrics(d['labels'],d[key],'binary');row={'option':option,'cohort':cohort,'phase':phase,'seed':seed,'examples':len(d['labels']),**flat(m)}
                    rows.append(row);runs.append({**row,'metrics':m})
                for sym in ['N','L','R','e','j','A','S','J','a','E','V','F','Q']:
                    mask=d['subtypes']==sym
                    if mask.any():subrows.append({'option':option,'cohort':cohort,'seed':seed,'annotation':sym,'examples':int(mask.sum()),'correct_binary_detection_recall_percent':float(100*np.mean(d['probabilities'][mask].argmax(1)==d['labels'][mask]))})
        checks.append({'seed':seed,'native_Keras_step':True,'global_save_reload':True,'all21_personalized_save_reload':True,'all_old_model_hashes_unchanged':True,
          'training_templates_exclude124':True,'global_train_test_records_disjoint':True,'common20_input_IDs_labels_RR_identical':True,'boundary_support_purges':True,'validation_only_earliest_tie_selection':True})
    summary={}
    for option,cohort,phase in sorted(set((r['option'],r['cohort'],r['phase']) for r in rows)):
        selected=[r for r in rows if (r['option'],r['cohort'],r['phase'])==(option,cohort,phase)]
        summary[f'{option}/{cohort}/{phase}']={'examples':selected[0]['examples'],'aggregate':aggregate(selected),'per_seed':selected}
    paired={}
    for phase in ['global','personalized']:
        paired[phase]={}
        for k in KEYS:
            delta=[next(r[k] for r in rows if r['option']=='swapped' and r['cohort']=='common20' and r['phase']==phase and r['seed']==s)-next(r[k] for r in rows if r['option']=='original' and r['cohort']=='common20' and r['phase']==phase and r['seed']==s) for s in SEEDS]
            paired[phase][k]={'per_seed':delta,'mean':float(np.mean(delta)),'sample_sd':float(np.std(delta,ddof=1))}
    write(OUT/'comparison_summary.json',{'summary':summary,'paired_common20_differences':paired,'runs':runs})
    write(OUT/'verification.json',{'passed':True,'checks':checks})
    csvwrite(OUT/'per_seed_metrics.csv',rows);csvwrite(OUT/'annotation_detection_per_seed.csv',subrows);csvwrite(OUT/'per_record_metrics.csv',recordrows)
    subtype=[]
    for option,cohort,sym in sorted(set((r['option'],r['cohort'],r['annotation']) for r in subrows)):
        rr=[r for r in subrows if (r['option'],r['cohort'],r['annotation'])==(option,cohort,sym)]
        subtype.append({'option':option,'cohort':cohort,'annotation':sym,'examples':rr[0]['examples'],'mean':float(np.mean([r['correct_binary_detection_recall_percent'] for r in rr])),'sample_sd':float(np.std([r['correct_binary_detection_recall_percent'] for r in rr],ddof=1))})
    csvwrite(OUT/'annotation_detection.csv',subtype)
    globaldata=plan['global_data'];tot={part:{'examples':sum(r['partitions'][part]['examples'] for r in plan['partitions']),
      'j':sum(r['partitions'][part]['subtype_counts'].get('j',0) for r in plan['partitions']),
      'J':sum(r['partitions'][part]['subtype_counts'].get('J',0) for r in plan['partitions'])} for part in PARTS}
    write(OUT/'counts.json',{'global_training':globaldata,'local':tot})
    # Primary graph uses identical held-out examples; whole-cohort results deliberately separate.
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    labels=['Accuracy','Balanced accuracy','Macro F1','Non-N F1'];keys=KEYS[:3]+['non_N_F1'];x=np.arange(4)
    fig,axes=plt.subplots(1,2,figsize=(12,4.5),sharey=True)
    for ax,phase,title in zip(axes,['global','personalized'],['Before local adaptation','After 10-minute local adaptation']):
        for i,(option,label,color) in enumerate([('original','Original split','#63758e'),('swapped','222/234 train;124 test','#00868d')]):
            a=summary[f'{option}/common20/{phase}']['aggregate'];bars=ax.bar(x+(i-.5)*.36,[a[k]['mean'] for k in keys],.36,yerr=[a[k]['sample_sd'] for k in keys],capsize=3,label=label,color=color)
            ax.bar_label(bars,fmt='%.2f',fontsize=8,padding=4)
        ax.set_xticks(x,labels,rotation=15);ax.set_ylim(0,108);ax.set_title(title);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    axes[0].set_ylabel('Percent: mean ± sample SD over 3 seeds');axes[1].legend(fontsize=8,loc='lower left')
    fig.suptitle(f"Paired comparison on the same {summary['original/common20/personalized']['examples']:,} test beats (20 records)")
    fig.tight_layout();fig.savefig(OUT/'comparison.png',dpi=180);fig.savefig(OUT/'comparison.svg');plt.close(fig)
    lines=['# Exploratory record swap:222/234 into global training;124 into testing','',
      'The original binary derivative+RR baseline remains unchanged. Three freshly initialized alternative global models and63independent patient models use seeds1070/1071/1072. This is a post-hoc exploratory experiment, not the published paper benchmark or an untouched external confirmation.','',
      '## What is and is not permitted','',
      'Changing the split is valid for an explicitly named alternative experiment if whole records are reassigned before retraining and the held-out records do not enter global gradients, templates, validation or initialization. Here all record124 global examples and templates are removed;222/234 are used only as global-training records, never as alternative test records. No old fitted weights are reused. The 201/202 same-subject exception remains from the original split, so common-record sensitivity excluding202 is also reported. Local first-ten-minute adaptation is supervised known-patient learning and does not constitute unseen-patient testing.','',
      '## Protocol and data','',
      f"Alternative global training:23records,{globaldata['examples']:,}beats ({globaldata['class_counts'][0]:,}N/{globaldata['class_counts'][1]:,}non-N). Original:22records,50,977beats (38,067N/12,910non-N). j:16→223;J:32→54. This changes training size, patient composition and subtype composition, not only j/J exposure.",
      'Both use1223parameters, fresh training-only matched-filter initialization,1400fullbatch512Adam0.001updates, no weights/undersampling. Fixed update count means different effective epoch counts. Each held-out record uses first8min selection training, min8–10validation,50epochs max, macroF1 earliest tie; reload global base and refit all first10min at Adam0.0001,batch64. Waveform,100ms FIR guard and RR endpoints are purged at temporal boundaries. Global checkpoints use the fixed budget, not test metrics.','',
      f"Alternative train records:{plan['global_train_records']}",f"Alternative held-out records:{newrecords}",f"Common20held-out records:{common}",'',
      '| Local stage | Examples | j | J |','|---|---:|---:|---:|']
    for part,d in tot.items():lines.append(f"| {part} | {d['examples']:,} | {d['j']} | {d['J']} |")
    lines+=['','## Primary matched-test comparison','',
      'These metrics pool the same20record tails per seed, then report mean ± sample SD across3seeds. Both predictions are aligned by record and original sample index; this isolates the new training split from test-cohort removal. It does not isolate subtype enrichment from increased training size.','',
      '| Stage / option | Accuracy | Balanced accuracy | Macro F1 | Non-N F1 | Non-N precision | Non-N recall |','|---|---:|---:|---:|---:|---:|---:|']
    for phase in ['global','personalized']:
        for option in ['original','swapped']:
            a=summary[f'{option}/common20/{phase}']['aggregate'];lines.append('| '+phase+' / '+option+' | '+' | '.join(value(a[k]) for k in ['accuracy_percent','balanced_accuracy_percent','macro_f1_percent','non_N_F1','non_N_precision','non_N_recall'])+' |')
    lines+=['','## Full cohorts (different test populations)','',
      '| Option/cohort | Test examples | Accuracy | Balanced accuracy | Macro F1 | Non-N F1 |','|---|---:|---:|---:|---:|---:|']
    for option,cohort in [('original','full22'),('swapped','full21'),('swapped','new_record124')]:
        d=summary[f'{option}/{cohort}/personalized'];a=d['aggregate'];lines.append(f"| {option}/{cohort} | {d['examples']:,} | "+' | '.join(value(a[k]) for k in ['accuracy_percent','balanced_accuracy_percent','macro_f1_percent','non_N_F1'])+' |')
    lines+=['','Record124 tail contains only non-N examples. Its supported-class balanced accuracy equals non-N recall; fixed-two-label macroF1 includes zero N F1 because N has no support. It cannot establish discrimination/specificity for normal beats.','',
      '## j/J interpretation','',
      'Record124 has29J beats, all in the first8minutes. They enter local adaptation; none remains in its test tail. Thus the entire alternative test cohort has ZERO J beats and six j beats:five from124andone from232. A held-out J sensitivity/F1 estimate is not available. The common20cohort has one j and zeroJ. Removing222/234 eliminates207j/51Jfrom the original tail test; adding124adds5j/0J. Do not infer that J detection improved from an aggregate score.','',
      '| Option/cohort | Annotation | Support | Correct binary-label detection recall |','|---|---|---:|---:|']
    for d in subtype:
        if d['annotation'] in ['j','J'] and d['cohort'] in ['full22','full21','new_record124']:
            lines.append(f"| {d['option']}/{d['cohort']} | {d['annotation']} | {d['examples']} | {d['mean']:.2f} ± {d['sample_sd']:.2f}% |")
    lines+=['','## Same-subject sensitivity: common19excluding202','',
      '| Option | Accuracy | Balanced accuracy | Macro F1 |','|---|---:|---:|---:|']
    for option in ['original','swapped']:
        a=summary[f'{option}/common19_excluding202/personalized']['aggregate'];lines.append('| '+option+' | '+' | '.join(value(a[k]) for k in KEYS[:3])+' |')
    delta=paired['personalized'];lines+=['',f"Paired common20 macroF1 difference (swap−original):{delta['macro_f1_percent']['mean']:+.2f}percentage points;sampleSD{delta['macro_f1_percent']['sample_sd']:.2f}. Three seeds do not establish statistical significance.",'',
      '## Verification and files','',
      'Native-Keras one-step equivalence, all native save/reload checks, training-only template reconstruction, all original model hashes, aligned common test IDs, boundary support and earliest-tie validation selection passed. Per-seed, per-record and subtype detection CSVs, frozen selections, histories and predictions are retained. The package includes both original and swapped saved models/results plus source code; raw/prepared feature arrays are omitted. Training commands require the original project data and preprocessing outputs. Stored-evidence verification requires only NumPy/sklearn.','',
      '```cmd','python work\\model6_record_swap.py prepare','python work\\model6_record_swap.py run --seed 1070','python work\\model6_record_swap.py run --seed 1071','python work\\model6_record_swap.py run --seed 1072','python work\\report_model6_record_swap.py','python work\\verify_model6_record_swap.py','```','']
    report=ROOT/'outputs/model6_record_swap_report.md';report.write_text('\n'.join(lines),encoding='utf-8')
    shutil.copyfile(report,OUT/'README.md');shutil.copyfile(OUT/'comparison.png',ROOT/'outputs/model6_record_swap_comparison.png')
    runtime={'python':platform.python_version(),'packages':{k:importlib.metadata.version(k) for k in ['tensorflow','keras','numpy','scipy','scikit-learn','matplotlib']}}
    write(OUT/'runtime_environment.json',runtime)
    review=ROOT/'outputs/model6_review_log.md';text=review.read_text(encoding='utf-8')
    section='## R47. Exploratory record swap after j/J review\n\nUser requested moving222/234into global training and124into testing. Completed3seeds, fresh alternative training-only templates and weights,23global-training/21held-outrecords; original split/models unchanged. Primary comparison uses identical20common test records; full-cohort metrics are separately labeled. The 201/202same-subject exception remains and excluding202sensitivity is reported. Global counts54,592beats (42,825N/11,767non-N),223j/54J. All29Jin124occur in the first8min, so alternative post10min test has zeroJ and only6j; cannot measure held-outJ performance. Post-hoc split chosen after test inspection, changed cohort/training size and supervised local adaptation prevent claims of paper benchmark improvement or untouched patient-independent confirmation. Native-Keras/save-reload/input-ID/template/boundary/hash checks passed. Evidence:outputs/model6_record_swap and model6_record_swap_report.md.\n\n'
    if '## R47.' not in text:text=text.replace('## R46.',section+'## R46.',1)
    text=text.replace('Current checkpoint: original derivative+RR and paper-inspired10level amplitude-onehot+RR options compared in one patient-specific binary pipeline over3seeds. Original models preserved; new encoding/input checks and all saved model predictions verified. Single-seed historical and prior multi-seed results remain preserved; no ASIC/TNN hardware reproduction claimed.',
      'Current checkpoint: exploratory record-swap study completed over3seeds:222/234global training,124held out; same20record paired comparison and excluding202sensitivity retained. Original and one-hot studies preserved. Alternative test has zeroJ; no J-generalization claim is possible. Details in R47.')
    review.write_text(text,encoding='utf-8')
    # Package carries both original and alternative outputs with their original relative paths.
    pkg=ROOT/'outputs/model6_record_swap_package';pkg.mkdir(exist_ok=True);(pkg/'work').mkdir(exist_ok=True)
    for p in (ROOT/'work').glob('*.py'):shutil.copyfile(p,pkg/'work'/p.name)
    shutil.copytree(OUT,pkg/'outputs/model6_record_swap',dirs_exist_ok=True,ignore=shutil.ignore_patterns('inputs','offline_audits','*.log'))
    for seed in SEEDS:
        shutil.copytree(OLD/'runs'/f'full_N_seed{seed}',pkg/'outputs/model6_binary_global_sampling/runs'/f'full_N_seed{seed}',dirs_exist_ok=True,ignore=shutil.ignore_patterns('interrupted'))
    target=pkg/'outputs/model6_steps1_3';target.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/'outputs/model6_steps1_3/paper_record_splits.json',target/'paper_record_splits.json')
    shutil.copyfile(review,pkg/'model6_review_log.md');shutil.copyfile(report,pkg/'README.md')
    hashes={p.relative_to(pkg).as_posix():digest(p) for p in pkg.rglob('*') if p.is_file() and p.name!='SHA256SUMS.json'}
    write(pkg/'SHA256SUMS.json',hashes)
    archive=ROOT/'outputs/model6_record_swap.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for p in pkg.rglob('*'):
            if p.is_file():z.write(p,p.relative_to(pkg))
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        import hashlib
        for path,h in hashes.items():assert hashlib.sha256(z.read(path)).hexdigest()==h
    print(json.dumps({'summary':{k:v['aggregate'] for k,v in summary.items() if k.endswith('common20/personalized')},'counts':tot,'archive_bytes':archive.stat().st_size}),flush=True)

if __name__=='__main__':main()
