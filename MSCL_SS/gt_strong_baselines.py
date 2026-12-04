"""GT baselines: chronological inner selection, full outer refit, delayed test.

Run without arguments for a complete five-seed benchmark. Existing outputs
are reused only with matching protocol hashes. No MSCL-SS defaults are changed.
"""
import argparse
import copy
import hashlib
import itertools
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time

import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.svm import SVR
from library_models import LibraryModel, resolved_config, REPO

HOME = Path(__file__).resolve().parent
ROOT = HOME.parent
DATA = Path('C:/Users/creator/Downloads/pp_gas_emission/gt_2011.csv')
OUT = HOME/'results/gt_strong_baselines_20261012'
FEATURES = ['AT','AP','AH','AFDP','GTEP','TIT','TAT','TEY','CDP']
METHODS = ['MLP','ExtraTrees','SVR','GRU','TCN','Transformer','PatchTST']
SEEDS = [42,43,44,45,46]
WINDOW = 48
EPOCHS = 80

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,obj):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(obj,indent=2,ensure_ascii=False),encoding='utf-8')
def read(p): return json.loads(Path(p).read_text(encoding='utf-8'))
def seed_all(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
def calc(y,p):
    e=np.asarray(p)-np.asarray(y)
    return dict(rmse=float(np.sqrt(np.mean(e**2))),mae=float(np.mean(abs(e))),
                r2=float(1-np.sum(e**2)/np.sum((y-np.mean(y))**2)))

def load():
    raw=pd.read_csv(DATA)
    assert len(raw)==7411 and np.isfinite(raw[FEATURES+['NOX']].to_numpy()).all()
    cut=len(raw)*7//10
    return raw,cut,cut*8//10

def arrays(raw,fit_end,start,end,window):
    train=raw.iloc[:fit_end][FEATURES+['NOX']].to_numpy(dtype=np.float64)
    mean=train.mean(0);std=train.std(0);std=np.maximum(std,1e-8)
    a=((raw.iloc[:end][FEATURES+['NOX']].to_numpy(dtype=np.float64)-mean)/std).astype('float32')
    ids=np.arange(start+WINDOW-1,end)
    if window==1: x=a[ids,:-1]
    else:x=np.stack([a[t-window+1:t+1,:-1] for t in ids])
    assert len(ids)>0 and ids[0]-window+1>=start
    return torch.from_numpy(x),torch.from_numpy(a[ids,-1]),ids,mean,std

class SimpleNet(nn.Module):
    def __init__(self,method,dim,dropout):
        super().__init__();self.method=method
        if method=='GRU':
            self.encoder=nn.GRU(len(FEATURES),dim,num_layers=1,batch_first=True)
            self.head=nn.Sequential(nn.Linear(dim,dim),nn.ReLU(),nn.Dropout(dropout),nn.Linear(dim,1))
        else:
            self.head=nn.Sequential(nn.Linear(len(FEATURES),dim),nn.ReLU(),nn.Dropout(dropout),
                                    nn.Linear(dim,dim),nn.ReLU(),nn.Linear(dim,1))
    def forward(self,x):
        if self.method=='GRU':x=self.encoder(x)[0][:,-1]
        return self.head(x).flatten()

def candidates(method):
    if method=='ExtraTrees':
        return [dict(n_estimators=400,min_samples_leaf=l,max_features=f) for l,f in itertools.product([1,3],[.7,1.])]
    if method=='SVR':
        return [dict(C=c,gamma=g,epsilon=.05) for c,g in itertools.product([10.,100.],[.03,.1])]
    if method=='TCN':
        return [dict(dim=64,lr=lr,dropout=drop) for lr,drop in itertools.product([.0003,.001],[0.,.1])]
    return [dict(dim=dim,lr=lr,dropout=.1) for dim,lr in itertools.product([32,64],[.0003,.001])]

def make(method,cfg,seed):
    if method=='ExtraTrees':return ExtraTreesRegressor(**cfg,random_state=seed,n_jobs=1),None
    if method=='SVR':return SVR(**cfg),None
    if method in ['MLP','GRU']:return SimpleNet(method,cfg['dim'],cfg['dropout']),None
    c=dict(window=WINDOW,dim=cfg['dim'],ff_multiplier=2,heads=4,local_layers=1,history_layers=1,
           dropout=cfg['dropout'],batch_size=128,epochs=EPOCHS,learning_rate=cfg['lr'],weight_decay=.0005,
           seed=seed,data=str(DATA))
    rc=resolved_config(method,c,dict(features=FEATURES,target='NOX'))
    return LibraryModel(method,rc),rc

def forward(net,x):
    p=net(x)
    return p['prediction'] if isinstance(p,dict) else p

def predict(net,x):
    net.eval()
    with torch.no_grad():return torch.cat([forward(net,b) for b in x.split(256)]).numpy()

def fit(method,cfg,seed,train,folder,valid=None,epochs=EPOCHS):
    folder.mkdir(parents=True,exist_ok=True)
    done=folder/'done.json'
    if done.exists():return read(done)
    seed_all(seed);x,y,ids,mean,std=train
    model,rc=make(method,cfg,seed)
    save(folder/'config.json',dict(method=method,params=cfg,seed=seed,epochs=epochs,
        resolved_library_config=rc,mean=mean.tolist(),std=std.tolist()))
    start=time.time()
    if method in ['ExtraTrees','SVR']:
        model.fit(x.numpy(),y.numpy());joblib.dump(model,folder/'model.joblib')
        tr=model.predict(x.numpy())*std[-1]+mean[-1]
        result=dict(best_epoch=0,train=calc(y.numpy()*std[-1]+mean[-1],tr))
        if valid is not None:
            vx,vy,*_=valid;result['validation']=calc(vy.numpy()*std[-1]+mean[-1],model.predict(vx.numpy())*std[-1]+mean[-1])
        path=folder/'model.joblib'
    else:
        opt=torch.optim.AdamW(model.parameters(),lr=cfg['lr'],weight_decay=.0005)
        gen=torch.Generator().manual_seed(seed)
        best=float('inf');best_epoch=epochs;best_state=None;log=[]
        for epoch in range(1,epochs+1):
            model.train();total=0.;count=0
            for batch in torch.randperm(len(x),generator=gen).split(128):
                opt.zero_grad(set_to_none=True);p=forward(model,x[batch]);loss=(p-y[batch]).square().mean()
                if not torch.isfinite(loss):raise FloatingPointError(method)
                loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step()
                total+=float(loss.detach())*len(batch);count+=len(batch)
            row=dict(epoch=epoch,optimization_rmse=(total/count)**.5*std[-1])
            if valid is not None:
                vx,vy,*_=valid
                value=calc(vy.numpy()*std[-1]+mean[-1],predict(model,vx)*std[-1]+mean[-1])
                row.update({'validation_'+k:v for k,v in value.items()})
                if value['rmse']<best:
                    best=value['rmse'];best_epoch=epoch;best_state=copy.deepcopy(model.state_dict())
            log.append(row);pd.DataFrame(log).to_csv(folder/'training.csv',index=False)
            if epoch%10==0:print(method,folder.name,row,flush=True)
        if best_state is not None:model.load_state_dict(best_state)
        path=folder/'model.pt'
        torch.save(model.state_dict(),path)
        result=dict(best_epoch=best_epoch,parameters=sum(p.numel() for p in model.parameters()),
                    train=calc(y.numpy()*std[-1]+mean[-1],predict(model,x)*std[-1]+mean[-1]))
        if valid is not None:
            vx,vy,*_=valid
            result['validation']=calc(vy.numpy()*std[-1]+mean[-1],predict(model,vx)*std[-1]+mean[-1])
    result.update(seconds=time.time()-start,checkpoint=str(path),sha256=sha(path))
    save(done,result);return result

def train_method(method):
    raw,cut,inner=load();window=1 if method in ['MLP','SVR','ExtraTrees'] else WINDOW
    tr=arrays(raw,inner,0,inner,window);va=arrays(raw,inner,inner,cut,window)
    records=[]
    for i,cfg in enumerate(candidates(method)):
        rec=fit(method,cfg,42,tr,OUT/method/'selection'/f'candidate_{i}',va)
        records.append(dict(index=i,config=cfg,**rec))
    chosen=min(records,key=lambda r:r['validation']['rmse'])
    save(OUT/method/'selection.json',dict(candidates=records,chosen=chosen))
    print('SELECTED',method,chosen['config'],chosen['best_epoch'],chosen['validation'],flush=True)
    final=arrays(raw,cut,0,cut,window)
    for seed in SEEDS:
        fit(method,chosen['config'],seed,final,OUT/method/f'seed_{seed}',epochs=chosen['best_epoch'] or EPOCHS)

def protocol():
    raw,cut,inner=load()
    return dict(data=str(DATA),data_sha256=sha(DATA),source_sha256=sha(__file__),
        library_sources={str(p.relative_to(REPO)):sha(p) for parent in ['models','layers'] for p in sorted((REPO/parent).rglob('*.py'))},
        methods=METHODS,seeds=SEEDS,selection_seed=42,maximum_epochs=EPOCHS,window=WINDOW,
        outer_train_rows=cut,test_rows=len(raw)-cut,inner_train_rows=inner,inner_validation_rows=cut-inner,
        candidates={m:candidates(m) for m in METHODS},
        rules='Four candidates per method. Every neural candidate trains 80 epochs; choose candidate+epoch by inner chronological validation RMSE only. Refit full outer train for selected epochs, seeds42-46. Fit scalers only on corresponding training rows. Partition-contained windows; common endpoints. Test evaluated only after ALL final models frozen. Archived MSCL-SS is fixed reference, not newly tuned under this selection protocol.')

def smoke():
    raw,cut,inner=load()
    for method in METHODS:
        seed_all(42);win=1 if method in ['MLP','SVR','ExtraTrees'] else WINDOW
        x,y,*_=arrays(raw,inner,0,inner,win);model,_=make(method,candidates(method)[0],42)
        if method in ['SVR','ExtraTrees']:
            model.fit(x[:64].numpy(),y[:64].numpy());p=model.predict(x[:8].numpy())
        else:
            opt=torch.optim.AdamW(model.parameters(),lr=.001)
            for _ in range(2):
                opt.zero_grad();p=forward(model,x[:8]);loss=(p-y[:8]).square().mean();loss.backward();opt.step()
            p=p.detach().numpy()
        assert p.shape==(8,) and np.isfinite(p).all()
        print('SMOKE PASSED',method,flush=True)

def evaluate_all():
    raw,cut,inner=load();rows=[];frozen={}
    for m in METHODS:
        for seed in SEEDS:
            rec=read(OUT/m/f'seed_{seed}/done.json');assert sha(rec['checkpoint'])==rec['sha256']
            frozen[f'{m}/{seed}']=rec
    save(OUT/'frozen_checkpoints.json',frozen)
    for m in METHODS:
        cfg=read(OUT/m/'selection.json')['chosen']['config']
        win=1 if m in ['MLP','SVR','ExtraTrees'] else WINDOW
        x,y,ids,mean,std=arrays(raw,cut,cut,len(raw),win)
        truth=raw.NOX.iloc[ids].to_numpy()
        for seed in SEEDS:
            seed_all(seed);folder=OUT/m/f'seed_{seed}';rec=frozen[f'{m}/{seed}']
            if m in ['SVR','ExtraTrees']:pred=joblib.load(rec['checkpoint']).predict(x.numpy())
            else:
                net,_=make(m,cfg,seed);net.load_state_dict(torch.load(rec['checkpoint'],weights_only=True));pred=predict(net,x)
            pred=pred*std[-1]+mean[-1]
            pd.DataFrame(dict(row_index=ids,truth=truth,prediction=pred)).to_csv(folder/'predictions.csv',index=False)
            rows.append(dict(method=m,seed=seed,**calc(truth,pred),train_rmse=rec['train']['rmse'],epochs=rec['best_epoch']))
    archive=ROOT/'outputs/segment_contrast/runs/gt_five_seed_ablation_v1'
    for name,key in [('MSCL-SS (fixed)','full'),('Current branch (fixed)','current_only')]:
        for seed in SEEDS:
            f=pd.read_csv(archive/f'seed_{seed}'/key/'predictions.csv')
            assert np.array_equal(f.row_index,ids) and np.allclose(f.truth,truth)
            rows.append(dict(method=name,seed=seed,**calc(truth,f.prediction.to_numpy())))
    table=pd.DataFrame(rows);table.to_csv(OUT/'metrics.csv',index=False)
    summary=table.groupby('method')[['rmse','mae','r2']].agg(['mean','std'])
    summary.columns=['_'.join(c) for c in summary.columns];summary=summary.sort_values('rmse_mean')
    summary.to_csv(OUT/'summary.csv');print(summary.to_string(),flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--method',choices=METHODS);p.add_argument('--smoke',action='store_true');p.add_argument('--evaluate',action='store_true');a=p.parse_args()
    torch.set_num_threads(1)
    if a.smoke:smoke();return
    OUT.mkdir(parents=True,exist_ok=True);pr=protocol();path=OUT/'protocol.json'
    if path.exists():assert read(path)==pr,'Protocol changed: use a new output directory'
    else:save(path,pr)
    if a.method:train_method(a.method);return
    if not a.evaluate:
        pending=list(METHODS);active=[]
        while pending or active:
            while pending and len(active)<3:
                method=pending.pop(0);log=(OUT/f'{method}.log').open('a',encoding='utf-8')
                proc=subprocess.Popen([sys.executable,str(Path(__file__).resolve()),'--method',method],stdout=log,stderr=subprocess.STDOUT)
                active.append((method,proc,log));print('START',method,flush=True)
            for item in list(active):
                method,proc,log=item
                if proc.poll() is not None:
                    log.close();active.remove(item)
                    if proc.returncode:raise RuntimeError(f'{method} failed; see its log')
                    print('FINISHED',method,flush=True)
            time.sleep(2)
    evaluate_all()

if __name__=='__main__':main()
