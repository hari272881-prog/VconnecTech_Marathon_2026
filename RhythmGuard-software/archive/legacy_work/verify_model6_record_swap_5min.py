"""Verify packaged five-minute predictions, selections and native model hashes; no training."""
from pathlib import Path
import json,hashlib,warnings
ROOT=Path(__file__).resolve().parents[1]
from model6_offline_guard import install
install(ROOT/'outputs/model6_record_swap_5min/offline_audits')
import numpy as np
from model6_sampling_study import read,load,digest
from model6_five_minute_transfer import score
OUT=ROOT/'outputs/model6_record_swap_5min'

def verify():
    warnings.filterwarnings('ignore',message='A single label was found')
    plan=read(OUT/'plan.json');checks=[]
    for option in ['original','swapped']:
        assert not set(plan['global_training_records'][option])&set(plan['test_records'][option])
        for seed in plan['seeds']:
            folder=OUT/'options'/option/'runs'/f'seed{seed}';done=read(folder/'completed.json')
            assert done['personal_models']==len(plan['test_records'][option]) and done['adaptation_seconds']==300
            gh=digest(folder/'global_DS1.keras');assert gh==plan['source_model_hashes'][option][str(seed)]
            assert read(folder/'global_frozen.json')['reload_verified'] and read(folder/'native_Keras_trainer_check.json')['passed']
            parts=[]
            for rec in plan['test_records'][option]:
                p=folder/'patients'/f'record{rec}';info=read(p/'frozen_selection.json');r=read(p/'results.json');h=read(p/'selection_history.json')
                assert info['global_sha256']==gh and info['plan_sha256']==digest(OUT/'plan.json')
                assert info['adaptation_seconds']==300 and info['selected']['epoch']==int(np.argmax([v['validation']['macro_f1_percent'] for v in h]))+1 and len(h)==50
                assert not info['test_used_for_selection'] and r['reload_verified'] and info['personalized_sha256']==digest(p/'personalized.keras')
                vd=load(p/'selection_validation_predictions.npz');assert abs(score(vd['labels'],vd['probabilities'],'binary')['macro_f1_percent']-info['selected']['macro_f1_percent'])<1e-10
                d=load(p/'test_predictions.npz');assert np.array_equal(d['labels'],(d['subtypes']!='N').astype('int8'))
                assert np.all(d['record_ids']==rec) and np.all(d['original_samples_360']>300*360)
                for k in ['probabilities','global_probabilities']:assert np.isfinite(d[k]).all() and np.allclose(d[k].sum(1),1,atol=1e-6)
                m=score(d['labels'],d['probabilities'],'binary')
                for k in ['accuracy_percent','balanced_accuracy_percent','macro_f1_percent']:assert abs(m[k]-r['test'][k])<1e-10
                parts.append(d)
            pooled={k:np.concatenate([d[k] for d in parts]) for k in parts[0]}
            assert len(np.unique(np.stack([pooled['record_ids'],pooled['original_samples_360']],1),axis=0))==len(pooled['labels'])
            m=score(pooled['labels'],pooled['probabilities'],'binary');checks.append({'option':option,'seed':seed,'examples':len(pooled['labels']),'metrics':m})
    for seed in plan['seeds']:
        for rec in plan['common_test_records']:
            paths=[OUT/'options'/o/'runs'/f'seed{seed}'/'patients'/f'record{rec}'/'test_predictions.npz' for o in ['original','swapped']]
            a,b=map(load,paths)
            for k in ['labels','subtypes','record_ids','original_samples_360']:assert np.array_equal(a[k],b[k])
    return checks

if __name__=='__main__':
    result=verify()
    for o in ['original','swapped']:
        rr=[x['metrics'] for x in result if x['option']==o]
        print(o, {k:round(float(np.mean([x[k] for x in rr])),4) for k in ['accuracy_percent','balanced_accuracy_percent','macro_f1_percent']})
    print('PASS: 6global/129personal model hashes, stored predictions, validation selections and common-record IDs verified. No training performed.')
