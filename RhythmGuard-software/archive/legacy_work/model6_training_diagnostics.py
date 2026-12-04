"""Inference-only epoch diagnostics; keeps standard Keras models portable."""
import numpy as np

def make_class_metrics_callback(data,metrics_function,write_json,output,batch_size=512):
    import tensorflow as tf
    class ClassMetrics(tf.keras.callbacks.Callback):
        def __init__(self):
            super().__init__();self.rows=[]
        def on_train_begin(self,logs=None):
            self.infer=tf.function(lambda batch:self.model(batch,training=False),reduce_retracing=True)
        def on_epoch_end(self,epoch,logs=None):
            logs=logs if logs is not None else {}
            row={'epoch':epoch+1}
            for subset,d in data.items():
                probabilities=[]
                for start in range(0,len(d['labels']),batch_size):
                    batch={key:d[key][start:start+batch_size] for key in ['morphology','rr_features']}
                    probabilities.append(self.infer(batch).numpy())
                m=metrics_function(d['labels'],np.concatenate(probabilities))
                row[subset]=m
                prefix='val' if subset=='validation' else 'train_eval'
                logs[prefix+'_balanced_accuracy']=m['macro_recall_percent']/100
                logs[prefix+'_macro_f1']=m['macro_f1_percent']/100
                for cls,item in m['per_class'].items():logs[prefix+'_'+cls+'_recall']=item['recall_percent']/100
            self.rows.append(row)
            write_json(output/'per_epoch_class_metrics.json',self.rows)
    return ClassMetrics()
