"""Single known-subject cross-record case: frozen record-201 model on record 202."""
import os
from pathlib import Path
import numpy as np
from model6_sampling_study import ROOT,OUT,INPUTS,read,write,digest,configure_tf,predict,load
from model6_checkpoint_metrics import metrics

folder=OUT/'personalized'
model_path=folder/'runs/record201/best_macro_f1.keras'
frozen=read(folder/'runs/record201/frozen_selection.json')
assert digest(model_path)==frozen['sha256']
plan={'case':'records201/202 are the same PhysioNet subject; one case, not an unseen-subject test',
      'training':'first60% of record201 only; training-only templates',
      'selection':'record201 middle20% validation macro F1; model already frozen',
      'test':'all retained record202 examples, no retraining/reselection',
      'model_sha256':frozen['sha256'],'prior_DS2_exposure':True}
write(folder/'cross_record_201_202_plan.json',plan)
if (folder/'cross_record_201_202_results.json').exists():raise ValueError('Case already evaluated; preserve previous result.')
tf=configure_tf(1070,threads=2)
all_test=load(INPUTS/'test.npz');mask=all_test['record_ids']==202
test={k:v[mask] for k,v in all_test.items() if isinstance(v,np.ndarray) and len(v)==len(all_test['labels'])}
assert mask.any()
model=tf.keras.models.load_model(model_path,compile=False);p=predict(model,test)
result={'plan':plan,'test_examples':len(test['labels']),'class_counts':np.bincount(test['labels'],minlength=3).tolist(),
        'metrics':metrics(test['labels'],p),'selection_used_record202':False}
write(folder/'cross_record_201_202_results.json',result)
np.savez_compressed(folder/'cross_record_201_202_predictions.npz',probabilities=p,**{k:test[k] for k in ['labels','record_ids','original_samples_360']})
assert digest(model_path)==frozen['sha256']
print('Known-subject cross-record case:',result['test_examples'],'beats, macro F1',result['metrics']['macro_f1_percent'],flush=True)
