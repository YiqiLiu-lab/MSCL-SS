"""Reviewer-requested water ablations, fixed protocol, seeds 42--46.

Run this file directly. No test-driven tuning. Original results stay unchanged.
The source snapshot and protocol prohibit accidentally mixing versions on resume.
"""
from pathlib import Path
import argparse, contextlib, copy, hashlib, itertools, json, shutil, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
import torch
from scipy.stats import t

HOME=Path(__file__).resolve().parent
ROOT=HOME.parent
OUT=HOME/'results/water_mechanisms_20261203'
CORE=OUT/'source'
sys.path.insert(0,str(CORE if CORE.exists() else HOME/'core'))
from trainer import Windows, train_variant, evaluate, metrics
from model import SequenceBaseline
from multiscale_model import MultiScaleSegmentTransformer
V1=ROOT/'outputs/segment_contrast/runs/agtrup_anchor_tuning_v1/final'
OLD=HOME/'results/water_comparison_five_seeds_20261029'
ANCHORS=HOME/'results/water_joint_five_seeds_20261027'
SEEDS=list(range(42,47))
GROUPS=['full','fixed_segments','single_scale','uniform_fusion','no_seg_cl','no_win_cl',
        'no_scale_cl','no_dynamic','direct_add','no_contrast','no_auxiliary']
LABELS={'full':'MSCL-SS','fixed_segments':'Fixed equal segments','single_scale':'Single medium scale',
 'uniform_fusion':'Uniform scale fusion','no_seg_cl':'w/o segment contrast','no_win_cl':'w/o window contrast',
 'no_scale_cl':'w/o scale contrast','no_dynamic':'w/o dynamic compatibility','direct_add':'Direct residual addition',
 'no_contrast':'w/o all contrast','no_auxiliary':'w/o all auxiliary','current_only':'Current state only',
 'no_joint':'w/o joint fine-tuning'}

def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,obj):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(obj,indent=2,ensure_ascii=False),encoding='utf8')

def data(seed,window=96,smoke=False):
    rec=read(ANCHORS/f'seed_{seed}/anchor.json')
    assert sha(rec['checkpoint'])==rec['sha256']
    ck=torch.load(rec['checkpoint'],weights_only=True,map_location='cpu')
    raw=pd.read_csv(V1/'subset.csv')
    values=raw[ck['features']+[ck['target']]].to_numpy(dtype=np.float32)
    mean=np.asarray(ck['mean'],dtype=np.float32);std=np.asarray(ck['std'],dtype=np.float32)
    np.testing.assert_allclose(values[:31248].mean(0),mean,rtol=1e-6,atol=1e-6)
    np.testing.assert_allclose(values[:31248].std(0),std,rtol=1e-6,atol=1e-6)
    z=(values-mean)/std;x=torch.tensor(z[:,:-1]);y=torch.tensor(z[:,-1])
    tr=Windows(x,y,0,31248,window);tr.ids=np.arange(95,31248)
    te=Windows(x,y,31248,len(raw),window);te.ids=np.arange(31343,len(raw))
    if smoke:tr.ids=tr.ids[np.linspace(0,len(tr)-1,64,dtype=int)]
    info=dict(features=ck['features'],target=ck['target'],mean=ck['mean'],std=ck['std'],
              split_windows=[len(tr),0,len(te)],source=str(V1/'subset.csv'))
    return [tr,None,te],info,rec,ck

def config(seed,group,stage,smoke=False):
    c=read(V1/'full/config.json')
    rec=read(ANCHORS/f'seed_{seed}/anchor.json')
    root=OUT/('smoke_v2' if smoke else 'runs')/f'seed_{seed}'/group
    variant={'fixed_segments':'no_segmentation','no_win_cl':'no_quality',
             'no_contrast':'no_contrast','no_auxiliary':'adaptive_supervised'}.get(group,'full')
    c.update(seed=seed,out=str(root/stage),variants=[variant],relation_trial='dynamic_soft',
        current_anchor_checkpoint=rec['checkpoint'],history_correction_limit=rec['bound'],
        epochs=40 if stage=='history' else 20,patience=100,train_samples_per_epoch=4096,
        train_monitor_samples=1024,threads=1,init_checkpoint=None,
        fit_protocol='20261203: fixed settings; shared current80; history40 frozen +joint20; fixed pretrained residual reference; seeds42-46; final epochs; no test selection.')
    if group=='single_scale':c.update(window=46,multiscale_windows=[46],cross_length_weight=0.)
    if group=='uniform_fusion':c['scale_fusion']='uniform'
    if group=='no_seg_cl':c['contrastive_weight']=0.
    if group=='no_scale_cl':c['cross_length_weight']=0.
    if group=='no_dynamic':c['relation_trial']='residual_soft'
    if group=='direct_add':c['residual_fusion']='direct'
    if group=='no_auxiliary':
        # Keep projection architecture/initialization; variant_spec disables all auxiliary work.
        pass
    if stage=='joint':
        c.update(learning_rate=.0001,trainable_anchor=True,anchor_lr_ratio=.1,anchor_warmup=3,
                 init_checkpoint=str(root/'history'/variant/'model.pt'))
    if smoke:c.update(epochs=6,train_samples_per_epoch=64,aux_start=0,aux_ramp=1)
    return c

def fit(seed,group,smoke=False):
    torch.set_num_threads(1)
    for stage in ['history','joint']:
        c=config(seed,group,stage,smoke);folder=Path(c['out']);folder.mkdir(parents=True,exist_ok=True)
        if (folder/'done.json').exists():
            d=read(folder/'done.json');assert read(folder/'config.json')==c and sha(d['checkpoint'])==d['sha256'];continue
        ds,info,rec,anchor=data(seed,c['window'],smoke)
        save(folder/'config.json',c);start=time.time();print('START',seed,group,stage,flush=True)
        with (folder/'console.log').open('w',encoding='utf8') as log,contextlib.redirect_stdout(log):
            train_variant(c['variants'][0],ds,info,argparse.Namespace(**c),torch.device('cpu'),False,validation_free=True)
        path=folder/c['variants'][0]/'model.pt'
        ck=torch.load(path,map_location='cpu',weights_only=True)
        log=pd.read_json(path.parent/'training.json')
        assert ck['best_epoch']==c['epochs'] and len(log)==c['epochs'] and log.validation_mse.isna().all()
        delta=max(float((v-ck['state_dict']['current_anchor.'+k]).abs().max()) for k,v in anchor['state_dict'].items())
        assert (delta==0) if stage=='history' else (delta>0)
        absent={'no_win_cl':['quality_contrastive_loss'],'no_scale_cl':['cross_length_loss'],
                'single_scale':['cross_length_loss'],'no_contrast':['contrastive_loss','quality_contrastive_loss','cross_length_loss'],
                'no_auxiliary':['contrastive_loss','quality_contrastive_loss','cross_length_loss','reconstruction_loss','alignment_loss']}.get(group,[])
        for k in absent:assert log[k].abs().max()==0,(group,k)
        if group=='full':
            for k in ['quality_contrastive_loss','cross_length_loss']:assert log[k].abs().max()>0,k
        if group=='fixed_segments':assert not ck['adaptive']
        save(folder/'done.json',dict(checkpoint=str(path),sha256=sha(path),seconds=time.time()-start,
            current_parameter_max_change=delta,disabled_losses_verified=absent,final_epoch_verified=True))
        print('DONE',seed,group,stage,round(time.time()-start),flush=True)

def checkpoint(seed,group):
    if group=='current_only':return read(ANCHORS/f'seed_{seed}/anchor.json')
    return read(OUT/'runs'/f'seed_{seed}'/('full' if group=='no_joint' else group)/
                ('history' if group=='no_joint' else 'joint')/'done.json')

def statistics(df,out):
    out.mkdir(parents=True,exist_ok=True);df.to_csv(out/'metrics.csv',index=False)
    summary=df.groupby('method',sort=False)[['RMSE','MAE','R2']].agg(['mean','std'])
    summary.columns=['_'.join(x) for x in summary.columns];summary.to_csv(out/'summary.csv')
    rows=[]
    for metric in ['RMSE','MAE','R2']:
        p=df.pivot(index='seed',columns='method',values=metric)
        for name in p.columns:
            if name=='MSCL-SS':continue
            d=(p[name]-p['MSCL-SS']).to_numpy();se=d.std(ddof=1)/np.sqrt(len(d));q=t.ppf(.975,len(d)-1)
            exact=np.mean([abs(np.mean(d*np.array(s)))>=abs(d.mean())-1e-12 for s in itertools.product([-1,1],repeat=len(d))])
            rows.append(dict(method=name,metric=metric,difference_mean=d.mean(),ci95_low=d.mean()-q*se,
                ci95_high=d.mean()+q*se,exact_signflip_p=exact))
    paired=pd.DataFrame(rows)
    for metric,idx in paired.groupby('metric').groups.items():
        order=paired.loc[idx].sort_values('exact_signflip_p').index;v=paired.loc[order,'exact_signflip_p'].to_numpy()
        paired.loc[order,'holm_p']=np.minimum(1,np.maximum.accumulate(v*np.arange(len(v),0,-1)))
    paired.to_csv(out/'paired_statistics.csv',index=False)
    lines=[r'\begin{table}[t]',r'\centering\footnotesize',r'\caption{Wastewater results over seeds 42--46 (mean $\pm$ standard deviation).}',
           r'\setlength{\tabcolsep}{2pt}',r'\begin{tabular}{lccc}',r'\toprule',r'Method & RMSE & MAE & $R^2$ \\',r'\midrule']
    for name,r in summary.iterrows():
        cells=[f'${r[m+"_mean"]:.4f}\\pm{r[m+"_std"]:.4f}$' for m in ['RMSE','MAE','R2']]
        lines.append(name+' & '+' & '.join(cells)+r' \\')
    lines += [r'\bottomrule',r'\end{tabular}',r'\end{table}']
    (out/'table.tex').write_text('\n'.join(lines),encoding='utf8')
    return summary,paired

def assess():
    groups=['current_only',*GROUPS,'no_joint'];frozen={f'{s}/{g}':checkpoint(s,g) for s in SEEDS for g in groups}
    for r in frozen.values():assert sha(r['checkpoint'])==r['sha256']
    save(OUT/'frozen_checkpoints.json',frozen);rows=[]
    for seed in SEEDS:
        for group in groups:
            ck=torch.load(frozen[f'{seed}/{group}']['checkpoint'],map_location='cpu',weights_only=True)
            cls=SequenceBaseline if group=='current_only' else MultiScaleSegmentTransformer
            net=cls(**ck['model_config']);net.load_state_dict(ck['state_dict'])
            ds,info,_,_=data(seed,ck['model_config']['window'])
            y,p,_,ids=evaluate(net,ds[2],torch.device('cpu'),ck['adaptive'])
            assert np.array_equal(ids,np.arange(31343,44640))
            y=y*info['std'][-1]+info['mean'][-1];p=p*info['std'][-1]+info['mean'][-1]
            dest=OUT/'predictions'/group/f'seed_{seed}.csv';dest.parent.mkdir(parents=True,exist_ok=True)
            pd.DataFrame(dict(row_index=ids,truth=y,prediction=p)).to_csv(dest,index=False)
            rows.append(dict(method=LABELS[group],seed=seed,**metrics(y,p)))
    df=pd.DataFrame(rows);ab,ap=statistics(df,OUT/'ablation')
    # Reuse only audited, unchanged comparator predictions. Never reuse the old full-model row.
    baseline=[];audit={}
    for method in ['SVR','LSTM','Transformer','TCN','GRU','ExtraTrees']:
        for seed in SEEDS:
            src=OLD/method/f'seed_{seed}/predictions.csv';f=pd.read_csv(src)
            ref=pd.read_csv(OUT/'predictions/full'/f'seed_{seed}.csv')
            np.testing.assert_array_equal(f.row_index,ref.row_index);np.testing.assert_allclose(f.truth,ref.truth,atol=1e-6)
            baseline.append(dict(method=method,seed=seed,**metrics(f.truth,f.prediction)))
            audit[f'{method}/{seed}']=dict(predictions=str(src),sha256=sha(src))
    save(OUT/'baseline_reuse.json',audit)
    comp=pd.concat([pd.DataFrame(baseline),df[df.method=='MSCL-SS']],ignore_index=True)
    cs,cp=statistics(comp,OUT/'comparison')
    plot_results(df)
    text='<meta charset="utf-8"><style>body{max-width:1300px;margin:30px auto;font:16px Arial;line-height:1.6}td,th{padding:6px}</style><h1>Wastewater: matched mechanism study</h1>'
    text+='<p>Seeds42–46; current80 + frozen history40 + joint20; dynamic_soft enabled; fixed pretrained residual targets; 13297 common test endpoints. Single-scale uses46 steps and necessarily omits cross-scale CL. Direct addition retains residual regularization. No-joint uses the full history40 checkpoint (different budget).</p>'
    text+='<h2>Method comparison</h2>'+cs.to_html(float_format=lambda x:f'{x:.5f}')+'<h2>Mechanism ablations</h2>'+ab.to_html(float_format=lambda x:f'{x:.5f}')
    text+='<p><a href="figures/predictions_seed42.png">Prediction curves (preselected seed42)</a> | <a href="figures/ablation_rmse.png">Ablation results</a></p>'
    text+='<h2>Paired RMSE differences (variant minus full)</h2>'+ap[ap.metric=='RMSE'].to_html(index=False,float_format=lambda x:f'{x:.5f}')
    text+='<p>CIs quantify seed variation, not uncertainty across independent operating periods. Historical interval and settings were previously explored. Baselines have40epochs, while our staged model has80+40+20; this is not equal compute/HPO. With only five pairs, exact two-sided sign-flip p cannot fall below0.0625. In-sample pretrained residuals are statistical targets, not physical ground truth.</p>'
    (OUT/'report.html').write_text(text,encoding='utf8')
    save(OUT/'verification.json',dict(seeds=SEEDS,ablation_rows=len(df),comparison_rows=len(comp),same_endpoints=True,
        new_full_used_in_both_tables=True,all_frozen_before_test_assessment=True))
    print(cs.to_string());print(ab.to_string())

def plot_results(df):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'Times New Roman','font.size':8,'pdf.fonttype':42})
    dest=OUT/'figures';dest.mkdir(exist_ok=True)
    names=['SVR','LSTM','Transformer','TCN','GRU','ExtraTrees','MSCL-SS']
    frames=[pd.read_csv(OLD/m/'seed_42/predictions.csv') if m!='MSCL-SS' else pd.read_csv(OUT/'predictions/full/seed_42.csv') for m in names]
    lower=min(min(f.truth.min(),f.prediction.min()) for f in frames)
    upper=max(max(f.truth.max(),f.prediction.max()) for f in frames)
    fig,axes=plt.subplots(7,1,figsize=(3.5,9),layout='constrained')
    for i,(ax,m,f) in enumerate(zip(axes,names,frames)):
        xx=np.arange(1,len(f)+1)
        ax.plot(xx,f.truth,color='blue',lw=.45,label='Ground truth')
        ax.plot(xx,f.prediction,color='#ef4439',lw=.45,label=m)
        ax.set(xlim=(1,len(f)),ylim=(lower-.1,upper+.1),title=f'({chr(97+i)})',xlabel='Samples')
        ax.grid(color='#c9cff5',lw=.4);ax.legend(fontsize=6,loc='upper left',framealpha=.95)
        ax.tick_params(labelsize=7)
    for ext in ['png','pdf']:fig.savefig(dest/f'predictions_seed42.{ext}',dpi=450)
    plt.close(fig)
    groups=['MSCL-SS']+[LABELS[g] for g in GROUPS if g!='full']
    pivot=df.pivot(index='method',columns='seed',values='RMSE').loc[groups]
    fig,ax=plt.subplots(figsize=(3.5,3.5),layout='constrained')
    yy=np.arange(len(groups));ax.errorbar(pivot.mean(1),yy,xerr=pivot.std(1,ddof=1),fmt='o',color='#225c91',capsize=2,ms=3)
    for col in pivot:ax.scatter(pivot[col],yy,s=8,alpha=.5,color='#b7583d')
    ax.set(yticks=yy,yticklabels=groups,xlabel='Test RMSE (mean ± SD; dots: seeds)');ax.invert_yaxis();ax.grid(axis='x',alpha=.25)
    ax.tick_params(labelsize=7)
    for ext in ['png','pdf']:fig.savefig(dest/f'ablation_rmse.{ext}',dpi=450)
    plt.close(fig)

def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    sources={p.name:sha(p) for p in (HOME/'core').glob('*.py')}
    protocol=dict(seeds=SEEDS,groups=GROUPS,core_hashes=sources,runner_sha=sha(__file__),
        data_sha=sha(V1/'subset.csv'),training='current80 cached verified; history40x4096 +joint20x4096; final epochs',
        changes_from_old='Enable dynamic_soft; fixed pretrained residual reference also during joint training.',
        single_scale='46 chosen before training; same endpoints/exclusion96; no scale contrast; remaining history auxiliaries operate on46.',
        direct_add='raw residual replaces bound*tanh(raw); residual penalty unchanged; head slope also changes.',
        no_joint='history40 full checkpoint; diagnostic training-budget difference, not architecture ablation')
    if (OUT/'protocol.json').exists():assert read(OUT/'protocol.json')==protocol,'Source/protocol changed: use new output directory'
    else:
        CORE.mkdir(exist_ok=True)
        for p in (HOME/'core').glob('*.py'):shutil.copy2(p,CORE/p.name)
        save(OUT/'protocol.json',protocol)
    cached=read(OLD/'frozen_checkpoints.json')
    for k,r in cached.items():
        if k.startswith('MSCL-SS/'):continue
        assert sha(r['checkpoint'])==r['sha256'],k
    assert read(OLD/'protocol.json')['data_sha']==protocol['data_sha']
    shutil.copy2(OLD/'protocol.json',OUT/'baseline_protocol.json')

def main():
    p=argparse.ArgumentParser();p.add_argument('--job');p.add_argument('--smoke',action='store_true');p.add_argument('--assess',action='store_true');p.add_argument('--workers',type=int,default=3);a=p.parse_args()
    torch.set_num_threads(1)
    if a.job:
        seed,group=a.job.split(':');fit(int(seed),group,a.smoke);return
    prepare()
    if a.assess:assess();return
    jobs=[(42,g) for g in GROUPS] if a.smoke else [(s,g) for s in SEEDS for g in GROUPS]
    def run(job):
        s,g=job;folder=OUT/('smoke_logs' if a.smoke else 'logs');folder.mkdir(exist_ok=True)
        cmd=[sys.executable,str(Path(__file__).resolve()),'--job',f'{s}:{g}']+(['--smoke'] if a.smoke else [])
        with (folder/f'{s}_{g}.log').open('a',encoding='utf8') as log:
            subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True)
    with ThreadPoolExecutor(max_workers=a.workers) as pool:list(pool.map(run,jobs))
    if a.smoke:save(OUT/'smoke_passed.json',dict(groups=GROUPS,stages=['history','joint']));print('SMOKE PASSED')
    else:assess()

if __name__=='__main__':main()
