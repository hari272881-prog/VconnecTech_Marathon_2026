"""Build and verify native TensorFlow/Keras Model 6. Never calls fit()."""
from pathlib import Path
import argparse
import json
import numpy as np
from model6_architecture import BN_EPSILON,BN_MOMENTUM,numpy_forward

def build_model(weights):
    import tensorflow as tf
    layers=tf.keras.layers
    constant=tf.keras.initializers.Constant
    x=layers.Input(shape=(64,1),name='morphology',dtype='float32')
    c=layers.Conv1D(11,32,strides=1,padding='same',data_format='channels_last',dilation_rate=1,
                    groups=1,activation=None,use_bias=True,trainable=True,
                    kernel_initializer=constant(weights['conv_kernel']),bias_initializer=constant(weights['conv_bias']),name='conv1d')(x)
    bn=layers.BatchNormalization(axis=-1,momentum=BN_MOMENTUM,epsilon=BN_EPSILON,center=True,scale=True,
                                 gamma_initializer=constant(weights['bn_gamma']),beta_initializer=constant(weights['bn_beta']),
                                 moving_mean_initializer=constant(weights['bn_mean']),moving_variance_initializer=constant(weights['bn_var']),name='batch_norm')(c)
    t=layers.Activation('tanh',name='tanh')(bn)
    morphology=layers.GlobalMaxPooling1D(data_format='channels_last',name='global_max_pool')(t)
    r_input=layers.Input(shape=(4,1),name='rr_features',dtype='float32')
    r=r_input
    for i,units in enumerate([32,16,8],start=1):
        r=layers.Dense(units,activation='relu',use_bias=True,
                       kernel_initializer=constant(weights[f'rr{i}_kernel']),bias_initializer=constant(weights[f'rr{i}_bias']),name=f'rr_dense{i}')(r)
    flat=layers.Flatten(data_format='channels_last',name='rr_flatten')(r)
    fused=layers.Concatenate(axis=-1,name='concatenate')([morphology,flat])
    probabilities=layers.Dense(3,activation='softmax',use_bias=True,kernel_initializer=constant(weights['head_kernel']),
                                bias_initializer=constant(weights['head_bias']),name='class_probabilities')(fused)
    model=tf.keras.Model(inputs={'morphology':x,'rr_features':r_input},outputs=probabilities,name='Model6')
    assert model.count_params()==1267
    assert sum(int(np.prod(v.shape)) for v in model.trainable_weights)==1245
    assert sum(int(np.prod(v.shape)) for v in model.non_trainable_weights)==22
    return model

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--weights',type=Path,required=True)
    p.add_argument('--inputs',type=Path,required=True,help='Step 6 training inputs; DS2 is not needed.')
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    try:import tensorflow as tf
    except ImportError as exc:
        raise SystemExit('Native TensorFlow verification is blocked: TensorFlow is not installed. Install the listed requirements and rerun this command.') from exc
    a.output.mkdir(parents=True,exist_ok=True)
    with np.load(a.weights,allow_pickle=False) as z:w={k:z[k] for k in z.files}
    model=build_model(w)
    with np.load(a.inputs,allow_pickle=False) as z:x=z['morphology'][:8];r=z['rr_features'][:8]
    before=[v.numpy().copy() for v in model.weights]
    got=model({'morphology':x,'rr_features':r},training=False).numpy()
    expected,_=numpy_forward(x,r,w)
    assert np.allclose(got,expected,rtol=3e-5,atol=3e-6)
    assert np.allclose(got.sum(axis=1),1,atol=1e-6)
    assert all(np.array_equal(v.numpy(),b) for v,b in zip(model.weights,before))
    model.save(a.output/'model6_untrained.keras')
    reloaded=tf.keras.models.load_model(a.output/'model6_untrained.keras',compile=False)
    assert np.allclose(reloaded({'morphology':x,'rr_features':r},training=False).numpy(),got,atol=1e-7)
    (a.output/'model6_architecture.json').write_text(model.to_json()+'\n')
    (a.output/'native_tensorflow_checks.json').write_text(json.dumps({'tensorflow_version':tf.__version__,
       'total_parameters':model.count_params(),'trainable_parameters':1245,'nontrainable_parameters':22,
       'numpy_max_abs_difference':float(np.max(np.abs(got-expected))),'save_reload_passed':True,
       'training_performed':False,'optimizer_steps':0,'DS2_loaded':False},indent=2)+'\n')
    model.summary()

if __name__=='__main__':main()
