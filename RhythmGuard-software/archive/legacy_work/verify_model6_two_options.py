"""Verify stored evidence for either/both encoding options without training or raw ECG."""
from pathlib import Path
import argparse,json,hashlib
ROOT=Path(__file__).resolve().parents[1]
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--option',choices=['original','onehot','both'],default='both');p.add_argument('--study-dir',type=Path);a=p.parse_args()
    study=a.study_dir or (ROOT/'outputs/model6_original_vs_onehot' if (ROOT/'outputs/model6_original_vs_onehot/comparison_summary.json').exists() else ROOT)
    if not (study/'comparison_summary.json').exists():p.error('Point --study-dir to the comparison folder containing options/ and comparison_summary.json.')
    from model6_offline_guard import install
    install(ROOT/'verification_audits')
    import numpy as np
    from sklearn.metrics import accuracy_score,balanced_accuracy_score,f1_score
    def read(path):return json.loads(path.read_text(encoding='utf-8'))
    def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
    summary=read(study/'comparison_summary.json')
    for option in (['original','onehot'] if a.option=='both' else [a.option]):
        values=[]
        for seed in [1070,1071,1072]:
            folder=study/'options'/option/'runs'/f'seed{seed}';g=read(folder/'global_frozen.json');assert sha(folder/'global_DS1.keras')==g['model_sha256']
            with np.load(folder/'pooled_test_predictions.npz',allow_pickle=False) as z:y=z['labels'];probs=z['probabilities'];ids=z['record_ids'];symbols=z['subtypes']
            assert np.bincount(y,minlength=2).tolist()==[24434,8887] and np.allclose(probs.sum(1),1,atol=1e-6)
            assert np.array_equal(y,symbols!='N')
            for rec in np.unique(ids):
                d=folder/'patients'/f'record{rec}';f=read(d/'frozen_selection.json');assert sha(d/'personalized.keras')==f['personalized_sha256']
                assert not f['test_used_for_selection'] and f['global_sha256']==g['model_sha256']
                with np.load(d/'test_predictions.npz',allow_pickle=False) as z:assert np.array_equal(probs[ids==rec],z['probabilities']) and np.array_equal(y[ids==rec],z['labels'])
            pred=probs.argmax(1);v=np.array([100*accuracy_score(y,pred),100*balanced_accuracy_score(y,pred),100*f1_score(y,pred,average='macro'),*list(100*f1_score(y,pred,labels=[0,1],average=None))])
            expected=next(r for r in summary['results'][option]['per_seed'] if r['seed']==seed)['personalized']
            ref=[expected['accuracy_percent'],expected['balanced_accuracy_percent'],expected['macro_f1_percent'],expected['per_class']['N_only']['f1_percent'],expected['per_class']['non_N']['f1_percent']]
            assert np.allclose(v,ref,atol=1e-9,rtol=0);values.append(v)
        values=np.array(values);print(option,'mean +/- sample SD,3 seeds:')
        for label,m,sd in zip(['Accuracy','Balanced accuracy','Macro F1','N F1','Non-N F1'],values.mean(0),values.std(0,ddof=1)):print(f'  {label}: {m:.4f} +/- {sd:.4f}%')
    print('PASS: saved model hashes, literal labels and stored metrics agree. No training or feature regeneration performed.')
if __name__=='__main__':main()
