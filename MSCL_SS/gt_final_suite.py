"""PTA comparator set + GRU/ExtraTrees, with training-only MSCL-SS selection."""
import argparse,contextlib,copy,itertools,json,subprocess,sys,time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import gt_strong_baselines as b
sys.path.insert(0,str(b.HOME/'core'))
from trainer import Windows,train_variant,evaluate
from model import SequenceBaseline
from multiscale_model import MultiScaleSegmentTransformer

OUT=b.HOME/'results/gt_final_suite_20261014'
SEEDS=b.SEEDS
CURRENT=[dict(dim=d,learning_rate=lr) for d,lr in itertools.product([32,64],[.0003,.001])]
HISTORY=[
    dict(learning_rate=.0003,history_correction_limit=.15,history_correction_penalty=.1,aux_multiplier=1.),
    dict(learning_rate=.0003,history_correction_limit=.05,history_correction_penalty=.1,aux_multiplier=1.),
    dict(learning_rate=.001,history_correction_limit=.15,history_correction_penalty=.01,aux_multiplier=1.),
    dict(learning_rate=.0003,history_correction_limit=.3,history_correction_penalty=.1,aux_multiplier=.2)]
old_make=b.make
def make(method,cfg,seed):
    if method=='LSTM':
        return SequenceBaseline(channels=9,window=48,dim=cfg['dim'],heads=4,local_layers=1,
            history_layers=1,ff_multiplier=2,dropout=cfg['dropout'],kind='lstm'),None
    return old_make(method,cfg,seed)
b.make=make

def datasets(fit_end,window,validation):
    raw,cut,inner=b.load();end=cut if validation else len(raw)
    values=raw.iloc[:end][b.FEATURES+['NOX']].to_numpy(dtype=np.float64)
    mean=values[:fit_end].mean(0);std=np.maximum(values[:fit_end].std(0),1e-8)
    z=((values-mean)/std).astype('float32');x=torch.from_numpy(z[:,:-1]);y=torch.from_numpy(z[:,-1])
    tr=Windows(x,y,0,fit_end,window);tr.ids=np.arange(47,fit_end)
    other=Windows(x,y,fit_end,end,window);other.ids=np.arange(fit_end+47,end)
    info=dict(features=b.FEATURES,target='NOX',mean=mean.tolist(),std=std.tolist(),
              split_windows=[len(tr),len(other) if validation else 0,0 if validation else len(other)],
              source=str(b.DATA),train_only_scaling=True)
    return [tr,other if validation else None,None if validation else other],info

def config(stage,params,seed,folder,epochs,anchor=None):
    cfg=b.read(b.HOME/'presets'/f"gt_{'current_only' if stage=='current' else 'full'}.json")
    params=copy.deepcopy(params);mult=params.pop('aux_multiplier',1.)
    cfg.update(params)
    for k in ['quality_weight','cross_length_weight','contrastive_weight','reconstruction_weight','alignment_weight']:
        cfg[k]*=mult
    cfg.update(seed=seed,out=str(folder),epochs=epochs,patience=epochs+1,threads=1,
        lr_schedule='none',init_checkpoint=None,current_anchor_checkpoint=str(anchor) if anchor else None,
        require_full_stage=stage=='history',fit_protocol='20261014 temporal inner selection; frozen selected epochs for refit')
    return cfg

def fit_ours(stage,params,seed,folder,epochs,validation,anchor=None,smoke=False):
    if (folder/'done.json').exists():
        rec=b.read(folder/'done.json');assert b.sha(rec['checkpoint'])==rec['sha256'];return rec
    torch.set_num_threads(1);raw,cut,inner=b.load()
    ds,info=datasets(inner if validation else cut,1 if stage=='current' else 48,validation)
    cfg=config(stage,params,seed,folder,epochs,anchor)
    if smoke:cfg['train_samples_per_epoch']=32
    variant='transformer' if stage=='current' else 'full'
    folder.mkdir(parents=True,exist_ok=True);b.save(folder/'config.json',cfg)
    with (folder/'console.log').open('w',encoding='utf-8') as log:
        with contextlib.redirect_stdout(log):
            train_variant(variant,ds,info,argparse.Namespace(**cfg),torch.device('cpu'),False,validation_free=not validation)
    path=folder/variant/'model.pt';ck=torch.load(path,map_location='cpu',weights_only=True)
    detail=b.read(path.parent/'details.json')
    record=dict(checkpoint=str(path),sha256=b.sha(path),best_epoch=ck['best_epoch'],epochs_run=detail['epochs_run'])
    if validation:
        p=b.read(path.parent/'validation_predictions.json')
        record['validation']=b.calc(np.array(p['truth']),np.array(p['prediction']))
    if stage=='history':
        anc=torch.load(anchor,map_location='cpu',weights_only=True)
        for key,v in anc['state_dict'].items():torch.testing.assert_close(ck['state_dict']['current_anchor.'+key],v,rtol=0,atol=0)
        log=pd.read_json(path.parent/'training.json')
        assert detail['best_checkpoint_has_cross_training']
        for key in ['contrastive_loss','quality_contrastive_loss','cross_length_loss','reconstruction_loss']:
            assert log[key].abs().max()>0,key
        record['frozen_anchor_verified']=True;record['full_objectives_active']=True
    b.save(folder/'done.json',record);print('DONE',stage,seed,folder.name,record,flush=True);return record

def trial(job):
    stage,index=job.split(':');i=int(index);raw,cut,inner=b.load()
    if stage=='lstm':
        b.fit('LSTM',b.candidates('LSTM')[i],42,b.arrays(raw,inner,0,inner,48),OUT/'LSTM/selection'/f'candidate_{i}',
              b.arrays(raw,inner,inner,cut,48),epochs=80)
    elif stage=='current':fit_ours(stage,CURRENT[i],42,OUT/'current/selection'/f'candidate_{i}',80,True)
    elif stage=='history':
        anchor=b.read(OUT/'current/selection.json')['chosen']['checkpoint']
        fit_ours(stage,HISTORY[i],42,OUT/'history/selection'/f'candidate_{i}',40,True,anchor)
    elif stage=='refit':
        c=b.read(OUT/'current/selection.json')['chosen'];h=b.read(OUT/'history/selection.json')['chosen']
        cr=fit_ours('current',c['config'],i,OUT/'current'/f'seed_{i}',c['best_epoch'],False)
        fit_ours('history',h['config'],i,OUT/'full'/f'seed_{i}',h['best_epoch'],False,cr['checkpoint'])
    elif stage=='lstmrefit':
        c=b.read(OUT/'LSTM/selection.json')['chosen']
        b.fit('LSTM',c['config'],i,b.arrays(raw,cut,0,cut,48),OUT/'LSTM'/f'seed_{i}',epochs=c['best_epoch'])

def parallel(jobs):
    pending=list(jobs);active=[]
    while pending or active:
        while pending and len(active)<3:
            job=pending.pop(0);log=(OUT/(job.replace(':','_')+'.log')).open('a',encoding='utf-8')
            p=subprocess.Popen([sys.executable,str(Path(__file__).resolve()),'--job',job],stdout=log,stderr=subprocess.STDOUT)
            active.append((job,p,log));print('START',job,flush=True)
        for item in list(active):
            job,p,log=item
            if p.poll() is not None:
                log.close();active.remove(item)
                if p.returncode:raise RuntimeError(f'{job} failed, see log')
                print('FINISHED',job,flush=True)
        time.sleep(2)

def select(stage,configs):
    rows=[dict(index=i,config=c,**b.read(OUT/stage/'selection'/f'candidate_{i}'/'done.json')) for i,c in enumerate(configs)]
    chosen=min(rows,key=lambda r:r['validation']['rmse'])
    b.save(OUT/stage/'selection.json',dict(candidates=rows,chosen=chosen))
    print('SELECTED',stage,chosen['config'],chosen['best_epoch'],chosen['validation'],flush=True)

def evaluate_suite():
    raw,cut,inner=b.load();ids=np.arange(cut+47,len(raw));truth=raw.NOX.iloc[ids].to_numpy();rows=[];manifest={}
    for method in ['current','full','LSTM']:
        for seed in SEEDS:
            rec=b.read(OUT/method/f'seed_{seed}/done.json');assert b.sha(rec['checkpoint'])==rec['sha256']
            manifest[f'{method}/{seed}']=rec
    # Verify cached comparator checkpoints and protocol before reuse.
    old=b.read(b.OUT/'protocol.json');assert old==b.protocol(),'Original baseline protocol/source changed'
    for method in ['SVR','Transformer','TCN','GRU','ExtraTrees']:
        for seed in SEEDS:
            rec=b.read(b.OUT/method/f'seed_{seed}/done.json');assert b.sha(rec['checkpoint'])==rec['sha256']
            manifest[f'{method}/{seed}']=rec
    b.save(OUT/'frozen_checkpoints.json',manifest)
    for method in ['current','full','LSTM']:
        for seed in SEEDS:
            folder=OUT/method/f'seed_{seed}';path=manifest[f'{method}/{seed}']['checkpoint'];b.seed_all(seed)
            if method=='LSTM':
                cfg=b.read(OUT/'LSTM/selection.json')['chosen']['config'];net,_=make('LSTM',cfg,seed)
                net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
                x,_,actual,mean,std=b.arrays(raw,cut,cut,len(raw),48);pred=b.predict(net,x)*std[-1]+mean[-1]
            else:
                ck=torch.load(path,map_location='cpu',weights_only=True)
                net=(SequenceBaseline if method=='current' else MultiScaleSegmentTransformer)(**ck['model_config'])
                net.load_state_dict(ck['state_dict']);ds,info=datasets(cut,1 if method=='current' else 48,False)
                _,pred,_,actual=evaluate(net,ds[2],torch.device('cpu'),ck['adaptive'])
                pred=pred*info['std'][-1]+info['mean'][-1]
            assert np.array_equal(actual,ids)
            pd.DataFrame(dict(row_index=ids,truth=truth,prediction=pred)).to_csv(folder/'predictions.csv',index=False)
            name={'current':'Current-state baseline','full':'MSCL-SS','LSTM':'LSTM'}[method]
            rows.append(dict(method=name,seed=seed,**b.calc(truth,pred)))
    for method in ['SVR','Transformer','TCN','GRU','ExtraTrees']:
        for seed in SEEDS:
            f=pd.read_csv(b.OUT/method/f'seed_{seed}/predictions.csv')
            assert np.array_equal(f.row_index,ids) and np.allclose(f.truth,truth)
            folder=OUT/method/f'seed_{seed}';folder.mkdir(parents=True,exist_ok=True)
            f.to_csv(folder/'predictions.csv',index=False)
            rows.append(dict(method=method,seed=seed,**b.calc(truth,f.prediction.to_numpy())))
    table=pd.DataFrame(rows);table.to_csv(OUT/'metrics.csv',index=False)
    s=table.groupby('method')[['rmse','mae','r2']].agg(['mean','std']);s.columns=['_'.join(c) for c in s.columns]
    s.sort_values('rmse_mean').to_csv(OUT/'summary.csv');print(s.to_string(),flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--job');p.add_argument('--smoke',action='store_true');p.add_argument('--evaluate',action='store_true');a=p.parse_args()
    torch.set_num_threads(1);OUT.mkdir(parents=True,exist_ok=True)
    protocol=dict(data_sha256=b.sha(b.DATA),runner_sha256=b.sha(__file__),
        source_hashes={str(p.relative_to(b.HOME)):b.sha(p) for p in (b.HOME/'core').glob('*.py')},
        seeds=SEEDS,current_candidates=CURRENT,history_candidates=HISTORY,lstm_candidates=b.candidates('LSTM'),
        current_search_epochs=80,history_search_epochs=40,history_samples_per_epoch=2048,
        split='Outer5187/2224; inner4149/1038; all endpoints common; fit-only scaling; select by inner validation; refit selected epochs; no test selection',
        architecture='Original current-state Transformer retained, shared with standalone current baseline; all contrast/reconstruction/alignment weights positive. No MLP replacement.',
        baseline_source=str(b.OUT),budget_note='Two-stage MSCL-SS searches four current and four history settings, not equal total compute to four-setting single-stage baselines.')
    if a.smoke:
        folder=OUT/'smoke';r=fit_ours('current',CURRENT[0],42,folder/'current',2,True,smoke=True)
        fit_ours('history',HISTORY[0],42,folder/'history',6,True,r['checkpoint'],smoke=True)
        net,_=make('LSTM',b.candidates('LSTM')[0],42);pred=net(torch.randn(3,48,9))['prediction'];assert pred.shape==(3,)
        print('SMOKE PASSED');return
    path=OUT/'protocol.json'
    if path.exists():assert b.read(path)==protocol,'Use a new output directory after changing protocol'
    else:b.save(path,protocol)
    if a.job:trial(a.job);return
    if not a.evaluate:
        parallel([f'current:{i}' for i in range(4)]+[f'lstm:{i}' for i in range(4)])
        select('current',CURRENT);select('LSTM',b.candidates('LSTM'))
        parallel([f'history:{i}' for i in range(4)]+[f'lstmrefit:{s}' for s in SEEDS])
        select('history',HISTORY)
        parallel([f'refit:{s}' for s in SEEDS])
    evaluate_suite()

if __name__=='__main__':main()
