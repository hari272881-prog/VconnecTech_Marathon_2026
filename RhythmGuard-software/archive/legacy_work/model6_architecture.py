"""Framework-neutral initialization and independently checked inference for Model 6."""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np

BN_EPSILON=0.001
BN_MOMENTUM=0.99
LAYER_SPEC=[
    ('morphology_input',[None,64,1],0),('conv1d',[None,64,11],363),
    ('batch_norm',[None,64,11],44),('tanh',[None,64,11],0),('global_max_pool',[None,11],0),
    ('rr_input',[None,4,1],0),('rr_dense1',[None,4,32],64),('rr_dense2',[None,4,16],528),
    ('rr_dense3',[None,4,8],136),('rr_flatten',[None,32],0),('concatenate',[None,43],0),
    ('class_probabilities',[None,3],132)]

def initialize_weights(templates,seed=1070):
    with np.load(templates,allow_pickle=False) as t:
        kernel=t['conv1d_kernel'].copy();bias=t['conv1d_bias'].copy()
    assert kernel.shape==(32,1,11) and bias.shape==(11,)
    w={'conv_kernel':kernel,'conv_bias':bias,'bn_gamma':np.ones(11,dtype=np.float32),
       'bn_beta':np.zeros(11,dtype=np.float32),'bn_mean':np.zeros(11,dtype=np.float32),
       'bn_var':np.ones(11,dtype=np.float32)}
    rng=np.random.default_rng(seed)
    for name,fan_in,fan_out in [('rr1',1,32),('rr2',32,16),('rr3',16,8),('head',43,3)]:
        limit=np.sqrt(6/(fan_in+fan_out))
        w[name+'_kernel']=rng.uniform(-limit,limit,(fan_in,fan_out)).astype(np.float32)
        w[name+'_bias']=np.zeros(fan_out,dtype=np.float32)
    assert sum(x.size for x in w.values())==1267
    return w

def numpy_forward(morphology,rr,w):
    x=np.asarray(morphology,dtype=np.float64);r=np.asarray(rr,dtype=np.float64)
    if x.ndim!=3 or x.shape[1:]!=(64,1) or r.shape!=(len(x),4,1):
        raise ValueError('Expected morphology (batch,64,1) and RR (batch,4,1)')
    # TensorFlow SAME with even kernel 32: total 31 zeros, 15 left / 16 right.
    padded=np.pad(x[:,:,0],((0,0),(15,16)))
    windows=np.lib.stride_tricks.sliding_window_view(padded,32,axis=1)
    c=np.einsum('btk,kf->btf',windows,w['conv_kernel'][:,0,:])+w['conv_bias']
    bn=(c-w['bn_mean'])/np.sqrt(w['bn_var']+BN_EPSILON)*w['bn_gamma']+w['bn_beta']
    t=np.tanh(bn);pooled=t.max(axis=1)
    intermediate={'conv1d':c,'batch_norm':bn,'tanh':t,'global_max_pool':pooled}
    for i in range(1,4):
        r=np.maximum(r@w[f'rr{i}_kernel']+w[f'rr{i}_bias'],0)
        intermediate[f'rr_dense{i}']=r
    flat=r.reshape(len(r),32);fused=np.concatenate([pooled,flat],axis=1)
    logits=fused@w['head_kernel']+w['head_bias'];e=np.exp(logits-logits.max(axis=1,keepdims=True))
    probabilities=e/e.sum(axis=1,keepdims=True)
    intermediate.update(rr_flatten=flat,concatenate=fused,class_probabilities=probabilities)
    return probabilities,intermediate

def make_torch_reference(w):
    """Inference/gradient-check reference, not the primary training framework."""
    import torch
    from torch import nn
    from torch.nn import functional as F
    class Reference(nn.Module):
        def __init__(self):
            super().__init__()
            self.variables=nn.ParameterDict({k:nn.Parameter(torch.from_numpy(v.copy())) for k,v in w.items() if k not in ['bn_mean','bn_var']})
            self.register_buffer('bn_mean',torch.from_numpy(w['bn_mean'].copy()))
            self.register_buffer('bn_var',torch.from_numpy(w['bn_var'].copy()))
            self.eval()
        def forward(self,x,r,return_layers=False):
            if self.training:raise RuntimeError('This independent reference is inference-only; primary training uses the Keras builder.')
            v=self.variables
            c=F.conv1d(F.pad(x.transpose(1,2),(15,16)),v['conv_kernel'].permute(2,1,0),v['conv_bias']).transpose(1,2)
            bn=(c-self.bn_mean)/torch.sqrt(self.bn_var+BN_EPSILON)*v['bn_gamma']+v['bn_beta']
            t=torch.tanh(bn);pooled=t.amax(dim=1)
            layers={'conv1d':c,'batch_norm':bn,'tanh':t,'global_max_pool':pooled}
            for i in range(1,4):
                r=torch.relu(r@v[f'rr{i}_kernel']+v[f'rr{i}_bias']);layers[f'rr_dense{i}']=r
            flat=r.reshape(len(r),32);fused=torch.cat([pooled,flat],dim=1)
            p=torch.softmax(fused@v['head_kernel']+v['head_bias'],dim=-1)
            layers.update(rr_flatten=flat,concatenate=fused,class_probabilities=p)
            return (p,layers) if return_layers else p
    return Reference()

def check_reference(w,input_file):
    import torch
    model=make_torch_reference(w)
    assert sum(p.numel() for p in model.parameters())==1245
    assert sum(p.numel() for p in model.buffers())==22
    before={k:v.copy() for k,v in w.items()}
    rng=np.random.default_rng(1070)
    batches=[('synthetic_batch1',rng.normal(0,.3,(1,64,1)).astype(np.float32),rng.uniform(.4,2,(1,4,1)).astype(np.float32)),
             ('synthetic_batch7',rng.normal(0,.3,(7,64,1)).astype(np.float32),rng.uniform(.4,2,(7,4,1)).astype(np.float32)),
             ('zeros',np.zeros((2,64,1),dtype=np.float32),np.ones((2,4,1),dtype=np.float32))]
    with np.load(input_file,allow_pickle=False) as d:
        batches.append(('train_examples8',d['morphology'][:8],d['rr_features'][:8]))
    errors={};shape_checks={}
    for name,x,r in batches:
        expected,intermediate=numpy_forward(x,r,w)
        with torch.no_grad():got,actual=model(torch.from_numpy(x),torch.from_numpy(r),True)
        assert np.allclose(got.numpy(),expected,rtol=3e-5,atol=2e-6)
        assert np.allclose(got.numpy().sum(axis=1),1,atol=1e-6) and torch.isfinite(got).all()
        errors[name]={key:float(np.max(np.abs(intermediate[key]-actual[key].numpy()))) for key in intermediate}
        for key in intermediate:assert np.allclose(intermediate[key],actual[key].numpy(),rtol=5e-5,atol=3e-6),key
        shape_checks[name]={key:list(value.shape) for key,value in actual.items()}
    x,r=batches[-1][1:]
    # Backpropagate an arbitrary scalar only to test graph connectivity. No optimizer step, weights or running statistics change.
    p=model(torch.from_numpy(x),torch.from_numpy(r));loss=-torch.log(p[:,0].clamp_min(1e-12)).mean();loss.backward()
    assert all(v.grad is not None and torch.isfinite(v.grad).all() for v in model.parameters())
    for key,value in model.variables.items():assert np.array_equal(value.detach().numpy(),before[key])
    assert np.array_equal(model.bn_mean.numpy(),before['bn_mean']) and np.array_equal(model.bn_var.numpy(),before['bn_var'])
    return {'torch_version':torch.__version__,'numpy_vs_torch_max_abs_errors':errors,'intermediate_shapes':shape_checks,
            'trainable_parameter_count':1245,'nontrainable_statistic_count':22,'total_parameter_count':1267,
            'softmax_checks_passed':True,'gradient_connectivity_passed':True,'weights_and_running_statistics_unchanged':True,
            'optimizer_steps':0,'training_epochs':0,'DS2_loaded':False}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--templates',type=Path,default=Path('outputs/model6_steps6_7/matched_filter_templates.npz'))
    p.add_argument('--inputs',type=Path,default=Path('outputs/model6_steps6_7/model_inputs/train.npz'))
    p.add_argument('--output',type=Path,default=Path('outputs/model6_step8'))
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    w=initialize_weights(a.templates);np.savez_compressed(a.output/'initial_weights.npz',**w)
    checks=check_reference(w,a.inputs)
    spec={'name':'Model6','inputs':{'morphology':[None,64,1],'rr_features':[None,4,1]},
          'layers':[{'name':name,'output_shape':shape,'parameters':count} for name,shape,count in LAYER_SPEC],
          'conv':{'kernel_size':32,'filters':11,'strides':1,'dilation_rate':1,'padding':'same','explicit_reference_padding':[15,16],'use_bias':True,'trainable':True},
          'batch_norm':{'axis':-1,'epsilon':BN_EPSILON,'momentum':BN_MOMENTUM,'center':True,'scale':True},
          'rr_branch':'Dense over last axis independently at four positions with shared weights; flatten only after Dense 8.',
          'feature_fusion_order':['morphology_11','rr_flatten_32'],'class_order':['N','SVEB','VEB'],
          'dense_initialization':'NumPy default_rng(1070), Glorot uniform, zero biases; explicit reproducibility convention, not author seed.',
          'primary_framework':'TensorFlow/Keras','runtime_verification':'Independent NumPy/PyTorch reference passed; native TensorFlow validation pending.',
          'training_performed':False}
    (a.output/'architecture_spec.json').write_text(json.dumps(spec,indent=2)+'\n')
    (a.output/'reference_checks.json').write_text(json.dumps(checks,indent=2)+'\n')
    (a.output/'layer_summary.csv').write_text('layer,output_shape,parameters\n'+'\n'.join(f'{n},"{s}",{c}' for n,s,c in LAYER_SPEC)+'\n')
    print(json.dumps({k:v for k,v in checks.items() if k not in ['intermediate_shapes','numpy_vs_torch_max_abs_errors']},indent=2))
    print('Maximum reference difference:',max(v for b in checks['numpy_vs_torch_max_abs_errors'].values() for v in b.values()))

if __name__=='__main__':main()
