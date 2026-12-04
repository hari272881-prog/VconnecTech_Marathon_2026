"""Verify completed original five-minute models in the current metrics package."""
from pathlib import Path
import json,hashlib
import numpy as np
from sklearn.metrics import confusion_matrix,precision_recall_fscore_support
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/model6_record_swap_5min'
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):
    with np.load(p,allow_pickle=False) as z:return {k:z[k] for k in z.files}
def main():
    plan=read(OUT/'plan.json');snapshot=read(ROOT/'outputs/model6_current_metrics/snapshot.json');rows=[]
    for seed in plan['seeds']:
        f=OUT/'options/original/runs'/f'seed{seed}';assert read(f/'completed.json')['personal_models']==22
        assert sha(f/'global_DS1.keras')==plan['source_model_hashes']['original'][str(seed)]
        parts=[]
        for rec in plan['test_records']['original']:
            p=f/'patients'/f'record{rec}';info=read(p/'frozen_selection.json');history=read(p/'selection_history.json')
            assert info['adaptation_seconds']==300 and info['plan_sha256']==sha(OUT/'plan.json') and not info['test_used_for_selection']
            assert info['personalized_sha256']==sha(p/'personalized.keras') and read(p/'results.json')['reload_verified']
            assert info['selected']['epoch']==int(np.argmax([v['validation']['macro_f1_percent'] for v in history]))+1 and len(history)==50
            d=load(p/'test_predictions.npz');assert np.array_equal(d['labels'],(d['subtypes']!='N').astype('int8')) and np.all(d['original_samples_360']>300*360)
            assert np.allclose(d['probabilities'].sum(1),1,atol=1e-6);parts.append(d)
        y=np.concatenate([d['labels'] for d in parts]);pred=np.concatenate([d['probabilities'] for d in parts]).argmax(1)
        cm=confusion_matrix(y,pred,labels=[0,1]);_,recall,f1,sup=precision_recall_fscore_support(y,pred,labels=[0,1],zero_division=0)
        m={'accuracy_percent':float(100*np.trace(cm)/len(y)),'balanced_accuracy_percent':float(100*recall.mean()),'macro_f1_percent':float(100*f1.mean()),'N_F1':float(100*f1[0]),'non_N_F1':float(100*f1[1])}
        expected=next(r for r in snapshot['per_seed'] if r['seed']==seed and r['cohort']=='all_post5min')
        for k,v in m.items():assert abs(v-expected[k])<1e-9
        rows.append(m)
    for k in rows[0]:print(k,round(float(np.mean([r[k] for r in rows])),4))
    print('PASS:3global+66personal native model hashes and completed five-minute prediction metrics verified. Changed-split runs remain incomplete and are not ranked.')
if __name__=='__main__':main()
