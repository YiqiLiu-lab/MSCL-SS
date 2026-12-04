"""Extend fixed Table IV configurations to seeds 42--46; no test tuning."""
from pathlib import Path
import argparse, itertools, subprocess, sys, time, shutil
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
import torch
import joblib
from scipy.stats import t
import water_matched_baselines as w
b=w.b
ROOT=b.ROOT
OUT=ROOT/'MSCL_SS/results/water_comparison_five_seeds_20261029'
OLD=w.OUT
JOINT=ROOT/'MSCL_SS/results/water_joint_five_seeds_20261027'
SRC={
 'LSTM':w.RUNS/'agtrup_anchor_tuning_v2/lstm64_control/LSTM',
 'TCN':w.RUNS/'agtrup_anchor_tuning_v2/baselines/TCN',
 'Transformer':w.RUNS/'agtrup_transformer32_control_v1/Transformer'}
METHODS=['SVR','LSTM','Transformer','TCN','GRU','ExtraTrees','MSCL-SS']
SEEDS=list(range(42,47))
sys.path.append(str(ROOT/'Industrial-Time-Series-Soft-Sensor'))

def external(method,seed):
    from models.registry import get_model_package
    c=get_model_package(method).MODEL_CONFIG()
    cfg=b.read(SRC[method]/'config.json');cfg['seed']=seed
    for k,v in cfg.items():setattr(c,k,v)
    c.validate()
    return get_model_package(method).Model(c),cfg

def external_data():
    raw=pd.read_csv(w.DATA)
    a=raw[w.FEATURES+['T1_PO4']].to_numpy(dtype=np.float32)
    mean=a[:w.CUT].mean(0);std=np.maximum(a[:w.CUT].std(0),1e-6)
    z=(a-mean)/std
    return raw,torch.tensor(z[:,:-1]),torch.tensor(z[:,-1]),mean,std

def batches(x,y,ids):
    for start in range(0,len(ids),64):
        block=ids[start:start+64]
        ix=torch.as_tensor(block,dtype=torch.long)
        yield x[ix[:,None]+torch.arange(-95,1)[None,:]],y[ix]

def ext_forward(net,x,flag='train'):
    return net(x_enc=x,x_mark_enc=None,x_dec=None,x_mark_dec=None,batch_y=None,flag=flag).reshape(-1)

def train(method,seed):
    dest=OUT/method/f'seed_{seed}';dest.mkdir(parents=True,exist_ok=True)
    if (dest/'done.json').exists():
        d=b.read(dest/'done.json');assert b.sha(d['checkpoint'])==d['sha256'];return
    b.seed_all(seed);start=time.time();print('START',method,seed,flush=True)
    if method=='ExtraTrees':
        cfg=b.read(OLD/method/'selection.json')['chosen']['config']
        b.fit(method,cfg,seed,w.arrays(w.CUT,0,w.CUT,1),dest);return
    if method=='GRU':
        cfg=dict(dim=64,lr=.0003,dropout=.05)
        net,_=b.make(method,cfg,seed);x,y,ids,mean,std=w.arrays(w.CUT,0,w.CUT,96)
        gen=torch.Generator().manual_seed(seed)
    else:
        net,cfg=external(method,seed);raw,x,y,mean,std=external_data()
        ids=np.arange(95,w.CUT);rng=np.random.default_rng(seed)
    b.save(dest/'config.json',dict(model_config=cfg,epochs=40,samples_per_epoch=4096,batch_size=64,
        learning_rate=.0003,weight_decay=.0005,seed=seed,final_epoch=True,mean=mean.tolist(),std=std.tolist()))
    opt=torch.optim.AdamW(net.parameters(),lr=.0003,weight_decay=.0005);logs=[]
    for epoch in range(1,41):
        net.train();total=0
        if method=='GRU':
            chosen=torch.randperm(len(x),generator=gen)[:4096]
            iterator=((x[ix],y[ix]) for ix in chosen.split(64))
        else:iterator=batches(x,y,rng.choice(ids,4096,replace=False))
        for xb,yb in iterator:
            opt.zero_grad(set_to_none=True)
            p=net(xb) if method=='GRU' else ext_forward(net,xb)
            loss=(p-yb).square().mean();assert torch.isfinite(loss)
            loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True);opt.step()
            total+=loss.item()*len(xb)
        logs.append(dict(epoch=epoch,train_mse=total/4096,seconds=time.time()-start))
        pd.DataFrame(logs).to_csv(dest/'training.csv',index=False)
        if epoch%10==0:print(method,seed,epoch,flush=True)
    path=dest/'model.pt';torch.save(net.state_dict(),path)
    b.save(dest/'done.json',dict(checkpoint=str(path),sha256=b.sha(path),epochs=40,seconds=time.time()-start))
    print('DONE',method,seed,flush=True)

def seed42_path(method):
    if method=='Transformer':return SRC[method]/'test_predictions.csv'
    if method in ['SVR','ExtraTrees','GRU']:return OLD/method/'seed_42/predictions.csv'
    return OLD/method/'predictions.csv'

def assess():
    # Freeze all new checkpoints before accessing their test predictions.
    frozen={f'{m}/{s}':b.read(OUT/m/f'seed_{s}/done.json') for m in METHODS[1:-1] for s in SEEDS[1:]}
    for d in frozen.values():assert b.sha(d['checkpoint'])==d['sha256']
    b.save(OUT/'frozen_checkpoints.json',frozen)
    rows=[];raw=pd.read_csv(w.DATA);ids=np.arange(31343,44640);truth=raw.T1_PO4.iloc[ids].to_numpy()
    for method in METHODS:
        for seed in SEEDS:
            dest=OUT/method/f'seed_{seed}';dest.mkdir(parents=True,exist_ok=True)
            source=None
            if method=='MSCL-SS':source=JOINT/f'seed_{seed}/full/predictions.csv'
            elif method=='SVR' or seed==42:source=seed42_path(method)
            if source is not None:
                frame=pd.read_csv(source);np.testing.assert_array_equal(frame.row_index,ids)
                np.testing.assert_allclose(frame.truth,truth,atol=2e-6,rtol=0)
                pred=frame.prediction.to_numpy();b.save(dest/'reuse.json',dict(source=str(source),sha256=b.sha(source),deterministic=method=='SVR'))
            elif method in ['ExtraTrees','GRU']:
                x,_,actual,mean,std=w.arrays(w.CUT,w.CUT,len(raw),96 if method=='GRU' else 1)
                np.testing.assert_array_equal(actual,ids);d=b.read(dest/'done.json')
                if method=='ExtraTrees':pred=joblib.load(d['checkpoint']).predict(x.numpy())
                else:
                    net,_=b.make(method,dict(dim=64,lr=.0003,dropout=.05),seed)
                    net.load_state_dict(torch.load(d['checkpoint'],weights_only=True));pred=b.predict(net,x)
                pred=pred*std[-1]+mean[-1]
            else:
                net,_=external(method,seed);net.load_state_dict(torch.load(dest/'model.pt',weights_only=True));net.eval()
                _,x,y,mean,std=external_data()
                with torch.no_grad():pred=torch.cat([ext_forward(net,xb,'test') for xb,_ in batches(x,y,ids)]).numpy()*std[-1]+mean[-1]
            assert np.isfinite(pred).all()
            pd.DataFrame(dict(row_index=ids,truth=truth,prediction=pred)).to_csv(dest/'predictions.csv',index=False)
            rows.append(dict(method=method,seed=seed,**b.calc(truth,pred)))
    df=pd.DataFrame(rows);df.to_csv(OUT/'metrics.csv',index=False)
    summary=df.groupby('method')[['rmse','mae','r2']].agg(['mean','std']).reindex(METHODS)
    summary.columns=['_'.join(k) for k in summary.columns];summary.to_csv(OUT/'summary.csv')
    pivot=df.pivot(index='seed',columns='method',values='rmse');ci=[]
    for method in METHODS[:-1]:
        diff=pivot[method]-pivot['MSCL-SS'];half=t.ppf(.975,4)*diff.std(ddof=1)/np.sqrt(5)
        ci.append(dict(method=method,rmse_difference=diff.mean(),ci95_low=diff.mean()-half,ci95_high=diff.mean()+half,full_better_seeds=int((diff>0).sum())))
    ci=pd.DataFrame(ci);ci.to_csv(OUT/'paired_rmse_ci.csv',index=False)
    note='Fixed Table IV settings; seeds42--46; chronological70:30; train-only normalization; 13297 common test endpoints. Neural baselines40 epochs x4096 windows; MSCL-SS current80 +history40 +joint20. No new test tuning. SVR deterministic, repeated metric is not five independent fits. Confidence intervals: paired Student-t across five training seeds, not independent industrial periods; pointwise/unadjusted intervals. Previously explored period and unequal optimization budgets remain limitations.'
    (OUT/'README.txt').write_text(note,encoding='utf8')
    (OUT/'report.html').write_text('<meta charset="utf-8"><style>body{font:16px Arial;max-width:1200px;margin:30px auto}td,th{padding:8px}</style><h1>Wastewater: five-seed comparison</h1><p>'+note+'</p>'+summary.to_html(float_format=lambda x:f'{x:.6f}')+'<h2>Paired RMSE differences: baseline minus MSCL-SS</h2>'+ci.to_html(index=False,float_format=lambda x:f'{x:.6f}')+'<h2>Per-seed RMSE</h2>'+pivot.to_html(float_format=lambda x:f'{x:.6f}'),encoding='utf8')
    lines=[r'\begin{table}[t]',r'\caption{Wastewater comparison over seeds 42--46 (mean $\pm$ standard deviation).}',r'\label{tab:water_comparison}',r'\centering\scriptsize',r'\setlength{\tabcolsep}{3pt}',r'\begin{tabular}{lccc}\toprule',r'Method & RMSE & MAE & $R^2$ \\ \midrule']
    for m in METHODS:
        r=summary.loc[m];lines.append(m+' & '+' & '.join(f'${r[k+"_mean"]:.4f} \\pm {r[k+"_std"]:.4f}$' for k in ['rmse','mae','r2'])+r' \\')
    lines += [r'\bottomrule\end{tabular}',r'\end{table}']
    (OUT/'table.tex').write_text('\n'.join(lines),encoding='utf8')
    print(summary.to_string(),flush=True);print(ci.to_string(index=False),flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--one');p.add_argument('--seed',type=int);p.add_argument('--assess',action='store_true');a=p.parse_args()
    OUT.mkdir(parents=True,exist_ok=True);b.seed_all(42)
    if a.one:train(a.one,a.seed);return
    proto=dict(data_sha=b.sha(w.DATA),script_sha=b.sha(__file__),seeds=SEEDS,methods=METHODS,configs={m:b.read(SRC[m]/'config.json') for m in SRC},
        sources={str(q):b.sha(q) for d in ['models','layers'] for q in (ROOT/'Industrial-Time-Series-Soft-Sensor'/d).rglob('*.py')})
    if (OUT/'protocol.json').exists():assert b.read(OUT/'protocol.json')==proto
    else:b.save(OUT/'protocol.json',proto)
    if not a.assess:
        jobs=list(itertools.product(['LSTM','Transformer','TCN','GRU','ExtraTrees'],SEEDS[1:]))
        def launch(job):
            m,s=job;log=OUT/f'{m}_{s}.log'
            with log.open('w',encoding='utf8') as f:subprocess.run([sys.executable,__file__,'--one',m,'--seed',str(s)],stdout=f,stderr=subprocess.STDOUT,check=True)
        with ThreadPoolExecutor(max_workers=3) as pool:list(pool.map(launch,jobs))
    assess()

if __name__=='__main__':main()
