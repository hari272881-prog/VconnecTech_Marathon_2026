"""One pipeline, original derivative input or ASIC-paper-inspired amplitude one-hot input."""
from pathlib import Path
import argparse,sys,json,shutil,math
ROOT=Path(__file__).resolve().parents[1]
from model6_offline_guard import install
AUDIT=install(ROOT/'outputs/model6_original_vs_onehot/offline_audits')
import numpy as np
import model6_binary_global_sampling as core
from model6_prepare_steps4_5 import segment
from model6_prepare_steps6_7 import normalize_segments,backward_difference
from model6_sampling_study import load as base_load,read,write,digest,configure_tf,ORDER,CLASS
from model6_five_minute_transfer import subset

OUT=ROOT/'outputs/model6_original_vs_onehot'
ORIGINAL=ROOT/'outputs/model6_binary_global_sampling'
SOURCE=ROOT/'outputs/model6_five_minute_transfer/binary/inputs/DS1_full.npz'
PATIENTS=ROOT/'outputs/model6_ten_minute_transfer/binary/inputs'
SEEDS=[1070,1071,1072]
PAPER=ROOT/'work/onehot_paper/A_746_nW_ECG_Processor_ASIC_Based_on_Ternary_Neural_Network.pdf'

def load_features(path):
    d=base_load(path)
    if 'morphology' in d:d['morphology']=d['morphology'].astype('float32')
    return d

def amplitude_onehot(raw):
    x=np.asarray(raw,dtype='float64');lo=x.min(1,keepdims=True);span=x.max(1,keepdims=True)-lo
    flat=span[:,0]<=1e-12;fraction=(x-lo)/np.where(span>1e-12,span,1)
    bins=np.clip(np.floor(10*fraction).astype('int16'),0,9);bins[flat]=0
    encoded=np.eye(10,dtype='uint8')[bins]
    assert encoded.shape==(len(x),64,10) and np.all(encoded.sum(2)==1)
    return encoded,bins,flat

def prepare():
    OUT.mkdir(exist_ok=True)
    assert not (OUT/'plan.json').exists(),'Existing comparison preserved.'
    full=base_load(SOURCE);splits=read(ROOT/'outputs/model6_steps1_3/paper_record_splits.json');records=sorted(splits['DS1']+splits['DS2'])
    rawmap={};audits=[]
    for rec in records:
        z=base_load(ROOT/f'outputs/model6_steps4_5/resampled_records/{rec}.npz');rows=np.flatnonzero(z['is_beat'])
        positions=z['original_annotation_samples'][rows];centers=z['annotation_samples_128'][rows];ii=np.arange(1,len(rows)-1)
        raw=np.stack([segment(z['signal'],int(centers[i]),int(centers[i-1]),int(centers[i+1]))[0] for i in ii])
        encoded,bins,flat=amplitude_onehot(raw);normalized,_=normalize_segments(raw,'minmax')
        derivative=backward_difference(normalized).astype('float32')[...,None]
        rawmap[rec]={'samples':positions[ii],'encoded':encoded,'derivative':derivative}
        audits.append({'record':rec,'examples':len(ii),'flat_segments':int(flat.sum()),'bin_counts':np.bincount(bins.ravel(),minlength=10).tolist(),
          'source_resampled_sha256':digest(ROOT/f'outputs/model6_steps4_5/resampled_records/{rec}.npz')})
    def convert(d):
        out={k:v for k,v in d.items()};x=np.empty((len(d['labels']),64,10),dtype='uint8')
        for rec in np.unique(d['record_ids']):
            keep=d['record_ids']==rec;source=rawmap[int(rec)];ix=np.searchsorted(source['samples'],d['original_samples_360'][keep])
            assert np.array_equal(source['samples'][ix],d['original_samples_360'][keep])
            assert np.array_equal(source['derivative'][ix],d['morphology'][keep]),'Raw reconstruction differs from baseline derivative.'
            x[keep]=source['encoded'][ix]
        out['morphology']=x;assert np.all(x.sum(2)==1);return out
    dest=OUT/'prepared/onehot';dest.mkdir(parents=True)
    np.savez_compressed(dest/'DS1_full.npz',**convert(full))
    for rec in splits['DS2']:
        target=dest/'patients'/f'record{rec}';target.mkdir(parents=True)
        for s in ['selection_train','selection_validation','adaptation','test']:
            original=base_load(PATIENTS/f'record{rec}'/f'{s}.npz');np.savez_compressed(target/f'{s}.npz',**convert(original))
    # Edge values and exactly one active bin per sample are explicit conventions.
    test=np.linspace(-1,1,64)[None,:];e,b,_=amplitude_onehot(test);assert b[0,0]==0 and b[0,-1]==9 and np.all(e.sum(2)==1)
    e,b,flat=amplitude_onehot(np.full((1,64),7.));assert flat[0] and np.all(b==0)
    write(OUT/'encoding_audit.json',{'records':audits,'local_minmax_10bins':True,'max_clipped_to_bin9':True,'constant_segment_bin0':True,
      'all_original_derivative_inputs_reconstructed_exactly':True,'all_onehot_rows_sum_to1':True,'bin_edge_and_flat_checks_passed':True})
    plan={'options':{'original':{'input':'64x1 minmax-normalized backward derivative + four RR ratios','parameters':1223,'status':'preserved full-N three-seed results reused'},
      'onehot':{'input':'64x10 one-hot raw ECG amplitude + unchanged four RR ratios','parameters':4391,'status':'new training with same example order and optimization policy'}},
      'paper_source':{'library_file_id':'libfile_89b58028ff908191bb9b0f6a7e1a87f1','DOI':'10.1109/TBCAS.2022.3196059','section':'III-C and Fig5, printed page706; Fig6 on707',
        'method':'per-QRS local amplitude range split into ten levels; exactly one level active per sample; paper uses50samples and500-5-3 TNN'},
      'adaptation_from_paper':'use10amplitude bins but retain original64sample,128Hz,0.5sec windows and CNN+RR topology; no moving-average/R detector/TNN ternarization/decision-logic reproduction',
      'encoding':'q=min(9,max(0,floor(10*(x-min(x))/(max(x)-min(x))))); local per-beat; constant range<=1e-12 ->bin0; input[t,b]=1 iff b=q[t]',
      'templates':'11 DS1 subtype means of encoded input; same central32sample crop and trainable11filters, now10input channels; training-only; no DS2 template fitting',
      'global_data':'fullDS1,38067literalN+12910nonN, same target order and labels as original control; no undersampling/weights',
      'seeds':SEEDS,'global_training':'1400fullbatch512updates Adam0.001, same NumPy permutations and final fixed-budget checkpoint',
      'personalization':'first8min temporary training, next2min validation, max50epochs macroF1 earliest tie; discard temporary model, reload global and refit all10min for chosen duration; Adam0.0001 batch64 all layers',
      'test':'same33321post10min targets24434N+8887nonN with existing waveform/FIR/RR boundary purge; identical test IDs andRR',
      'label_encoding':'both variants already use two-element onehot class labels for categorical CE; new option changes morphology input only',
      'differences_to_interpret':['new representation encodes raw amplitude instead of derivative','4391versus1223params: capacity differs; not isolated quantization-only causal claim','float weights throughout; not hardware746nW replication'],
      'qualifications':['supervised known-patient evaluation','previousDS2exposure','DS1record201/DS2record202same subject','three exploratory seeds, not paper accuracy reproduction'],
      'offline_guard':'all code in this pipeline denies CPython IPv4/IPv6 networking and DNS before ML imports'}
    if PAPER.exists():plan['paper_source']['sha256']=digest(PAPER)
    write(OUT/'plan.json',plan);write(OUT/'input_hashes.json',{'original_DS1_full':digest(SOURCE),'original_plan_sha256':digest(ORIGINAL/'plan.json'),
      'onehot_DS1':digest(dest/'DS1_full.npz'),'source_paper_sha256':digest(PAPER) if PAPER.exists() else None})
    original=OUT/'options/original';(original/'runs').mkdir(parents=True)
    for seed in SEEDS:
        src=ORIGINAL/'runs'/f'full_N_seed{seed}';assert read(src/'completed.json')['personal_models']==22
        shutil.copytree(src,original/'runs'/f'seed{seed}',ignore=shutil.ignore_patterns('interrupted','*.tmp','*.pending.keras'))
        assert digest(src/'global_DS1.keras')==digest(original/'runs'/f'seed{seed}'/'global_DS1.keras')
    for name in ['plan.json','comparison_summary.json']:shutil.copyfile(ORIGINAL/name,original/('source_'+name))
    write(original/'reuse.json',{'source':str(ORIGINAL),'seeds':SEEDS,'original_weights_unchanged':True,'retrained':False})
    print('Prepared both options together; original preserved; onehot64x10 inputs and exact-derivative reconstruction checks passed.',flush=True)

def make_weights(training,seed,folder):
    from model6_architecture import initialize_weights
    w=initialize_weights(ORIGINAL/'runs'/f'full_N_seed{seed}'/'training_only_templates.npz',seed)
    x=training['morphology'].astype('float64');syms=training['subtypes'];kernels=[];info=[]
    for sym in ORDER:
        mask=syms==sym;count=int(mask.sum());method='DS1 training subtype mean'
        if not mask.any():mask=np.isin(syms,[s for s in ORDER if CLASS[s]==CLASS[sym]]);method='DS1 training AAMI superclass mean'
        a=x[mask].mean(0) if mask.any() else np.zeros((64,10));kernels.append(a[16:48]);info.append({'subtype':sym,'examples':count,'method':method})
    kernel=np.stack(kernels,axis=-1).astype('float32');assert kernel.shape==(32,10,11)
    np.savez_compressed(folder/'training_only_templates.npz',conv1d_kernel=kernel,conv1d_bias=np.zeros(11,dtype='float32'))
    write(folder/'template_manifest.json',{'scope':'fullDS1 only, no DS2 examples','representation':'mean onehot occupancy by subtype','templates':info})
    w['conv_kernel']=kernel;return w

def build_onehot(tf,w,seed):
    l=tf.keras.layers;c=tf.keras.initializers.Constant
    x=l.Input((64,10),name='morphology');r=l.Input((4,1),name='rr_features')
    m=l.Conv1D(11,32,padding='same',kernel_initializer=c(w['conv_kernel']),bias_initializer=c(w['conv_bias']),name='conv1d')(x)
    m=l.BatchNormalization(axis=-1,momentum=.99,epsilon=.001,gamma_initializer=c(w['bn_gamma']),beta_initializer=c(w['bn_beta']),
      moving_mean_initializer=c(w['bn_mean']),moving_variance_initializer=c(w['bn_var']),name='batch_norm')(m)
    m=l.Activation('tanh',name='tanh')(m);m=l.GlobalMaxPooling1D(name='global_max_pool')(m);rr=r
    for i,units in enumerate([32,16,8],1):rr=l.Dense(units,activation='relu',kernel_initializer=c(w[f'rr{i}_kernel']),bias_initializer=c(w[f'rr{i}_bias']),name=f'rr_dense{i}')(rr)
    rr=l.Flatten(name='rr_flatten')(rr);fused=l.Concatenate(name='concatenate')([m,rr]);rng=np.random.default_rng(seed+1);lim=np.sqrt(6/45)
    p=l.Dense(2,activation='softmax',kernel_initializer=c(rng.uniform(-lim,lim,(43,2)).astype('float32')),bias_initializer='zeros',name='N_vs_nonN')(fused)
    model=tf.keras.Model({'morphology':x,'rr_features':r},p,name='Model6_onehot');assert model.count_params()==4391
    return model

class Engine(core.Engine):
    def __init__(self,tf,model):
        self.tf=tf;self.model=model;self.optimizer=tf.keras.optimizers.Adam(.001,beta_1=.9,beta_2=.999,epsilon=1e-7);self.optimizer.build(model.trainable_variables)
        @tf.function(input_signature=[tf.TensorSpec([None,64,10],tf.float32),tf.TensorSpec([None,4,1],tf.float32),tf.TensorSpec([None,2],tf.float32)])
        def step(x,r,y):
            with tf.GradientTape() as tape:p=model({'morphology':x,'rr_features':r},training=True);loss=tf.reduce_mean(tf.keras.losses.categorical_crossentropy(y,p))
            self.optimizer.apply_gradients(zip(tape.gradient(loss,model.trainable_variables),model.trainable_variables));return loss
        @tf.function(input_signature=[tf.TensorSpec([None,64,10],tf.float32),tf.TensorSpec([None,4,1],tf.float32)])
        def infer(x,r):return model({'morphology':x,'rr_features':r},training=False)
        self.step=step;self.infer=infer

def trainer_check(tf,engine,w,seed,training,folder):
    native=build_onehot(tf,w,seed);initial=engine.model.get_weights();native.set_weights(initial)
    native.compile(optimizer=tf.keras.optimizers.Adam(.001,beta_1=.9,beta_2=.999,epsilon=1e-7),loss='categorical_crossentropy',jit_compile=False)
    x={k:training[k][:64] for k in ['morphology','rr_features']};y=np.eye(2,dtype='float32')[training['labels'][:64]]
    engine.reset(initial,.001);got=float(engine.step(x['morphology'],x['rr_features'],y).numpy());expected=float(native.train_on_batch(x,y))
    diff=max(float(np.max(np.abs(a-b))) for a,b in zip(engine.model.get_weights(),native.get_weights()))
    assert np.allclose(got,expected,atol=1e-6,rtol=1e-5) and diff<2e-6
    write(folder/'native_Keras_trainer_check.json',{'passed':True,'loss_custom':got,'loss_native':expected,'max_weight_BN_difference':diff});engine.reset(initial,.001)

def run(option,seed):
    if option=='original':
        for s in SEEDS:
            folder=OUT/'options/original/runs'/f'seed{s}';assert digest(folder/'global_DS1.keras')==read(folder/'global_frozen.json')['model_sha256']
        print('Original option preserved and verified; no original model weights were changed.',flush=True);return
    assert option=='onehot';tf=configure_tf(seed,threads=2);folder=OUT/'options/onehot/runs'/f'seed{seed}';folder.mkdir(parents=True,exist_ok=True)
    if (folder/'completed.json').exists():print('Completed onehot run preserved',seed);return
    if any(folder.iterdir()):raise ValueError('Incomplete onehot run exists; preserve explicitly before restart.')
    core.OUT=OUT;core.PATIENTS=OUT/'prepared/onehot/patients';core.load=load_features
    training=load_features(OUT/'prepared/onehot/DS1_full.npz');w=make_weights(training,seed,folder);model=build_onehot(tf,w,seed);engine=Engine(tf,model)
    trainer_check(tf,engine,w,seed,training,folder)
    write(folder/'config.json',{'option':'onehot','seed':seed,'parameters':4391,'plan_sha256':digest(OUT/'plan.json'),'source_sha256':digest(Path(__file__)),'global_data_counts':[38067,12910]})
    base_weights,base_hash=core.global_fit(engine,training,seed,folder)
    records=read(ROOT/'outputs/model6_steps1_3/paper_record_splits.json')['DS2']
    for i,rec in enumerate(records):
        epoch=core.personal_fit(engine,base_weights,base_hash,rec,seed,folder);write(folder/'progress.json',{'phase':'personalization','completed_records':i+1,'record':rec,'selected_epochs':epoch})
        if (i+1)%5==0:print('onehot',seed,'patients',i+1,'/22',flush=True)
    write(folder/'completed.json',{'option':'onehot','seed':seed,'global_updates':1400,'personal_models':22,'global_sha256':base_hash,'test_selection_used':False})
    print('Onehot option completed',seed,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','run','compare']);p.add_argument('--option',choices=['original','onehot','both'],default='both');p.add_argument('--seed',type=int,choices=SEEDS);p.add_argument('--offline',action='store_true');a=p.parse_args()
    if a.stage=='prepare':prepare()
    elif a.stage=='compare':
        from report_model6_original_vs_onehot import main
        main()
    else:
        if not a.offline:p.error('Use --offline for local model execution.')
        if a.option in ['original','both']:run('original',a.seed)
        if a.option in ['onehot','both']:
            for seed in ([a.seed] if a.seed is not None else SEEDS):run('onehot',seed)
