"""Read-only prediction verification and a current completed-model metrics snapshot."""
from pathlib import Path
import json,hashlib
ROOT=Path(__file__).resolve().parents[1]
from model6_offline_guard import install
install(ROOT/'outputs/model6_current_metrics/offline_audits')
import numpy as np
from model6_sampling_study import read,write,load,digest
from report_model6_ten_minute_transfer import metrics
from report_model6_original_vs_onehot import flat,aggregate

def main():
    base=ROOT/'outputs/model6_record_swap_5min';plan=read(base/'plan.json');records=plan['test_records']['original'];runs=[];audit=[]
    for seed in [1070,1071,1072]:
        f=base/'options/original/runs'/f'seed{seed}';assert read(f/'completed.json')['personal_models']==22
        assert digest(f/'global_DS1.keras')==plan['source_model_hashes']['original'][str(seed)]
        parts=[]
        for rec in records:
            folder=f/'patients'/f'record{rec}';info=read(folder/'frozen_selection.json');r=read(folder/'results.json');hist=read(folder/'selection_history.json')
            assert info['adaptation_seconds']==300 and info['plan_sha256']==digest(base/'plan.json') and not info['test_used_for_selection']
            assert digest(folder/'personalized.keras')==info['personalized_sha256'] and r['reload_verified']
            assert len(hist)==50 and info['selected']['epoch']==int(np.argmax([x['validation']['macro_f1_percent'] for x in hist]))+1
            d=load(folder/'test_predictions.npz');expected=load(base/'inputs/patients'/f'record{rec}'/'test.npz')
            for k in ['labels','subtypes','record_ids','original_samples_360']:assert np.array_equal(d[k],expected[k])
            assert np.allclose(d['probabilities'].sum(1),1,atol=1e-6)
            parts.append(d)
        d={k:np.concatenate([p[k] for p in parts]) for k in parts[0]}
        m=metrics(d['labels'],d['probabilities'],'binary');runs.append({'seed':seed,'cohort':'all_post5min','examples':len(d['labels']),'counts':np.bincount(d['labels'],minlength=2).tolist(),**flat(m)})
        common=[]
        for rec in records:
            a=load(f/'patients'/f'record{rec}'/'test_predictions.npz');b=load(ROOT/'outputs/model6_binary_global_sampling/runs'/f'full_N_seed{seed}'/'patients'/f'record{rec}'/'test_predictions.npz')
            ix=np.searchsorted(a['original_samples_360'],b['original_samples_360'])
            for k in ['labels','subtypes','record_ids','original_samples_360']:assert np.array_equal(a[k][ix],b[k])
            common.append({k:a[k][ix] for k in a})
        d={k:np.concatenate([p[k] for p in common]) for k in common[0]}
        assert len(d['labels'])==33321
        runs.append({'seed':seed,'cohort':'same_post10min','examples':len(d['labels']),**flat(metrics(d['labels'],d['probabilities'],'binary'))})
        audit.append({'seed':seed,'all22_save_reload_checks':True,'saved_model_hashes':True,'test_IDs':True,'validation_selection':True,'same33321_targets_aligned':True})
    one=read(ROOT/'outputs/model6_original_vs_onehot/comparison_summary.json')
    print('ONEHOT_SUMMARY_KEYS',list(one))
    result={'original5min':{c:{'examples':next(r['examples'] for r in runs if r['cohort']==c),'aggregate':aggregate([r for r in runs if r['cohort']==c])} for c in ['all_post5min','same_post10min']},'per_seed':runs,'verification':audit,
      'swapped_completed_runs':len(list((base/'options/swapped/runs').glob('seed*/completed.json')))}
    out=ROOT/'outputs/model6_current_metrics';out.mkdir(exist_ok=True);write(out/'snapshot.json',result)
    print(json.dumps(result),flush=True)

if __name__=='__main__':main()
