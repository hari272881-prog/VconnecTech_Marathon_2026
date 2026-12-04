"""Checkpoint-comparison metrics on argmax labels and one-vs-rest scores."""
import numpy as np
from sklearn.metrics import matthews_corrcoef,cohen_kappa_score,average_precision_score,f1_score,balanced_accuracy_score
from train_model6_step9 import classification_metrics

CRITERIA={
    'validation_loss':('crossentropy_loss','min'),
    'accuracy':('accuracy_percent','max'),
    'balanced_accuracy':('balanced_accuracy_percent','max'),
    'macro_f1':('macro_f1_percent','max'),
    'SVEB_f1':('SVEB_f1_percent','max'),
    'VEB_f1':('VEB_f1_percent','max'),
    'minority_mean_f1':('minority_mean_f1_percent','max'),
    'MCC':('MCC','max'),
    'minority_mean_AP':('minority_mean_AP_percent','max')}

def metrics(y,p,loss=None):
    y=np.asarray(y);p=np.asarray(p);pred=p.argmax(axis=1)
    result=classification_metrics(y,p)
    result['MCC']=float(matthews_corrcoef(y,pred))
    result['cohen_kappa']=float(cohen_kappa_score(y,pred))
    result['weighted_f1_percent']=100*float(f1_score(y,pred,average='weighted',zero_division=0))
    for i,name in enumerate(['N','SVEB','VEB']):
        result[name+'_f1_percent']=result['per_class'][name]['f1_percent']
        result[name+'_AP_percent']=100*float(average_precision_score(y==i,p[:,i]))
    result['minority_mean_f1_percent']=(result['SVEB_f1_percent']+result['VEB_f1_percent'])/2
    result['minority_mean_AP_percent']=(result['SVEB_AP_percent']+result['VEB_AP_percent'])/2
    result['crossentropy_loss']=None if loss is None else float(loss)
    assert abs(result['balanced_accuracy_percent']/100-balanced_accuracy_score(y,pred))<1e-12
    assert abs(result['macro_f1_percent']/100-f1_score(y,pred,average='macro',zero_division=0))<1e-12
    return result
