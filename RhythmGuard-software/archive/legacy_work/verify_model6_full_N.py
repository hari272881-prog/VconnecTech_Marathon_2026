"""Recalculate full-N binary results; optionally rerun saved native models. Never trains."""
from pathlib import Path
import argparse,hashlib,json,sys

ROOT=Path(__file__).resolve().parents[1]

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def read(path):return json.loads(path.read_text(encoding='utf-8'))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--study-dir',type=Path,help='Folder containing runs/ and comparison_summary.json.')
    p.add_argument('--seed',nargs='+',type=int,choices=[1070,1071,1072],default=[1070,1071,1072])
    p.add_argument('--native',action='store_true',help='Also perform inference with saved .keras files; requires prepared patient feature inputs.')
    p.add_argument('--patient-inputs',type=Path,default=ROOT/'outputs/model6_ten_minute_transfer/binary/inputs')
    p.add_argument('--records',nargs='+',type=int,help='Optional subset for native inference only; saved-metric verification still uses every record.')
    a=p.parse_args()
    study=a.study_dir or (ROOT/'outputs/model6_binary_global_sampling' if (ROOT/'outputs/model6_binary_global_sampling/comparison_summary.json').exists() else ROOT)
    if not (study/'comparison_summary.json').exists():p.error('Study folder not found. Pass --study-dir pointing to the extracted model6_binary_global_sampling folder.')
    if a.native and not a.patient_inputs.exists():p.error('Native inference needs original prepared features. Pass --patient-inputs from the original project; these arrays are not duplicated in the ZIP.')
    # No network is needed to verify local ECG results.
    from model6_offline_guard import install
    install(ROOT/'verification_audits')
    import numpy as np
    from sklearn.metrics import accuracy_score,balanced_accuracy_score,f1_score,precision_recall_fscore_support
    def load(path):
        with np.load(path,allow_pickle=False) as z:return {k:z[k] for k in z.files}
    expected=next(x for x in read(study/'comparison_summary.json')['arms'] if x['arm']=='full_N')
    rows=[];subtype_rows=[];support=None
    tf=None
    if a.native:
        import os
        os.environ['TF_CPP_MIN_LOG_LEVEL']='2'
        import tensorflow as tf
        tf.config.threading.set_intra_op_parallelism_threads(2);tf.config.threading.set_inter_op_parallelism_threads(2)
    print('Full-N global model + first-10-minute patient-specific binary fine-tuning')
    print('Seed    Accuracy    BalancedAcc    MacroF1    N_F1    NonN_F1')
    for seed in a.seed:
        folder=study/'runs'/f'full_N_seed{seed}';done=read(folder/'completed.json');global_info=read(folder/'global_frozen.json')
        assert sha(folder/'global_DS1.keras')==global_info['model_sha256']==done['global_sha256']
        assert global_info['class_counts']==[38067,12910] and global_info['updates']==1400
        d=load(folder/'pooled_test_predictions.npz');y=d['labels'];prob=d['probabilities'];pred=prob.argmax(1)
        assert np.bincount(y,minlength=2).tolist()==[24434,8887]
        assert np.array_equal(y,d['subtypes']!='N')
        if a.native and a.records is not None:assert set(a.records).issubset(set(d['record_ids'].tolist())),'Requested native record is absent from this study.'
        assert np.isfinite(prob).all() and np.allclose(prob.sum(1),1,atol=1e-6)
        assert len(np.unique(np.stack([d['record_ids'],d['original_samples_360']],axis=1),axis=0))==33321
        f1=100*f1_score(y,pred,labels=[0,1],average=None,zero_division=0)
        row=np.array([100*accuracy_score(y,pred),100*balanced_accuracy_score(y,pred),100*f1_score(y,pred,average='macro',zero_division=0),f1[0],f1[1]])
        e=next(r for r in expected['per_seed'] if r['seed']==seed)['personalized']
        reference=[e['accuracy_percent'],e['balanced_accuracy_percent'],e['macro_f1_percent'],e['per_class']['N_only']['f1_percent'],e['per_class']['non_N']['f1_percent']]
        assert np.allclose(row,reference,atol=1e-9,rtol=0)
        rows.append(row);print(str(seed)+'    '+'    '.join(f'{v:.4f}' for v in row))
        symbols=np.array(sorted(np.unique(d['subtypes']).tolist()))
        if support is None:support={s:int(np.sum(d['subtypes']==s)) for s in symbols}
        subtype_rows.append({s:float(100*np.mean(pred[d['subtypes']==s]==(s!='N'))) for s in symbols})
        seen=[];native_count=0
        for rec in sorted(np.unique(d['record_ids']).tolist()):
            target=folder/'patients'/f'record{rec}';frozen=read(target/'frozen_selection.json')
            assert sha(target/'personalized.keras')==frozen['personalized_sha256']
            assert frozen['global_sha256']==global_info['model_sha256'] and not frozen['test_used_for_selection']
            local=load(target/'test_predictions.npz');mask=d['record_ids']==rec
            for k in ['labels','subtypes','original_samples_360']:assert np.array_equal(local[k],d[k][mask])
            assert np.array_equal(local['probabilities'],prob[mask]);seen.extend(local['original_samples_360'].tolist())
            if a.native and (a.records is None or rec in a.records):
                features=load(a.patient_inputs/f'record{rec}'/'test.npz')
                assert np.array_equal(features['labels'],local['labels']) and np.array_equal(features['original_samples_360'],local['original_samples_360'])
                model=tf.keras.models.load_model(target/'personalized.keras',compile=False);assert model.count_params()==1223
                infer=tf.function(lambda x,r:model({'morphology':x,'rr_features':r},training=False),
                  input_signature=[tf.TensorSpec([None,64,1],tf.float32),tf.TensorSpec([None,4,1],tf.float32)])
                got=np.concatenate([infer(features['morphology'][j:j+512],features['rr_features'][j:j+512]).numpy() for j in range(0,len(features['labels']),512)])
                assert np.allclose(got,local['probabilities'],atol=2e-6,rtol=2e-6)
                assert np.array_equal(got.argmax(1),local['probabilities'].argmax(1));native_count+=1
                tf.keras.backend.clear_session()
        assert len(seen)==33321
        if a.native:print(f'Native model inference verified for seed {seed}: {native_count}/22 records (selected native scope).')
    values=np.array(rows);mean=values.mean(0);sd=values.std(0,ddof=1) if len(rows)>1 else np.zeros(5)
    print('\nMean +/- sample SD across selected seeds:' if len(rows)>1 else '\nSingle-seed metrics; no between-seed SD estimated:')
    for label,m,s in zip(['Accuracy','Balanced accuracy','Macro F1','N F1','Non-N F1'],mean,sd):print(f'{label}: {m:.4f} +/- {s:.4f}%' if len(rows)>1 else f'{label}: {m:.4f}%')
    print('\nOriginal annotation type: support and correct BINARY-label detection recall (NOT subtype F1)')
    for symbol in support:
        v=np.array([r[symbol] for r in subtype_rows]);s=v.std(ddof=1) if len(v)>1 else 0
        print(f'{symbol}: n={support[symbol]}, correct binary recall={v.mean():.4f} +/- {s:.4f}%' if len(rows)>1 else f'{symbol}: n={support[symbol]}, correct binary recall={v.mean():.4f}%')
    print('\nPASS: selected model hashes, test identities, literal N/non-N labels, probabilities and stored metrics agree. No training performed.')

if __name__=='__main__':main()
