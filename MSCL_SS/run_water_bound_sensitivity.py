"""Exploratory bound-only sensitivity, seed46, unchanged40+20 training budget."""
import argparse,contextlib,subprocess,sys,time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
import run_water_joint_five_seeds as prior
v=prior.v2
OUT=prior.first.ROOT/'MSCL_SS/results/water_bound_sensitivity_20261029'
BASE=prior.OUT/'seed_46/full'

def train(factor):
    torch.set_num_threads(1)
    for stage in ['history','joint']:
        c=v.read(BASE/stage/'config.json');folder=OUT/f'bound_{factor:g}'/stage
        c['out']=str(folder);c['history_correction_limit']*=factor
        c['fit_protocol']='Exploratory seed46 bound-only sensitivity; unchanged40+20epochs; final checkpoints; previously explored test interval.'
        if stage=='joint':c['init_checkpoint']=str(OUT/f'bound_{factor:g}/history/full/model.pt')
        folder.mkdir(parents=True,exist_ok=True)
        if (folder/'done.json').exists():
            d=v.read(folder/'done.json');assert v.sha(d['checkpoint'])==d['sha256'];assert v.read(folder/'config.json')==c;continue
        v.save(folder/'config.json',c);ds,info=v.prior.datasets('final');start=time.time()
        print('START',factor,stage,flush=True)
        with (folder/'console.log').open('w',encoding='utf8') as log,contextlib.redirect_stdout(log):
            fn=v.prior.train_variant if stage=='history' else v.train_variant
            fn('full',ds,info,argparse.Namespace(**c),torch.device('cpu'),False,validation_free=True)
        path=folder/'full/model.pt';ck=torch.load(path,map_location='cpu',weights_only=True)
        assert ck['best_epoch']==c['epochs'] and ck['training_config']['seed']==46
        assert np.isclose(ck['model_config']['history_correction_limit'],c['history_correction_limit'])
        v.save(folder/'done.json',dict(checkpoint=str(path),sha256=v.sha(path),seconds=time.time()-start))
        print('DONE',factor,stage,flush=True)

def assess():
    torch.set_num_threads(1);ds,info=v.prior.datasets('final');std=float(info['std'][-1]);mean=float(info['mean'][-1])
    records={str(f):v.read((BASE if f==1 else OUT/f'bound_{f:g}')/'joint/done.json') for f in [1,1.5,2]}
    for d in records.values():assert v.sha(d['checkpoint'])==d['sha256']
    v.save(OUT/'frozen_checkpoints.json',records)
    # Define low/high thresholds from training targets, before test assessment.
    train_y=ds[0].y[ds[0].ids].numpy()*std+mean
    q25,q90=np.quantile(train_y,[.25,.9]);rows=[]
    for factor,d in records.items():
        net,ck=v.load(d['checkpoint']);chunks=[]
        with torch.no_grad():
            for x,y,ids in DataLoader(ds[2],batch_size=64,shuffle=False):
                r=net(x,adaptive=ck['adaptive'])
                chunks.append(pd.DataFrame(dict(row_index=ids.numpy(),truth=y.numpy()*std+mean,
                    prediction=r['prediction'].numpy()*std+mean,current=r['anchor_prediction'].numpy()*std+mean,
                    correction=r['history_correction'].numpy()*std)))
        frame=pd.concat(chunks,ignore_index=True);frame['sample']=np.arange(1,len(frame)+1)
        np.testing.assert_array_equal(frame.row_index,np.arange(31343,44640))
        dest=OUT/f'bound_{float(factor):g}';dest.mkdir(exist_ok=True);frame.to_csv(dest/'predictions.csv',index=False)
        bound=net.history_correction_limit*std
        for name,mask in [('all',np.ones(len(frame),dtype=bool)),('peak_interval',frame['sample'].between(7000,8500)),
                          ('low_concentration',frame.truth<=q25),('high_concentration',frame.truth>=q90)]:
            f=frame.loc[mask];rows.append(dict(factor=float(factor),subset=name,n=len(f),bound=bound,
                **v.metrics(f.truth.to_numpy(),f.prediction.to_numpy()),saturation95=float((f.correction.abs()>=.95*bound).mean())))
    table=pd.DataFrame(rows);table.to_csv(OUT/'metrics.csv',index=False)
    v.save(OUT/'thresholds.json',dict(training_q25=float(q25),training_q90=float(q90)))
    note='Seed46 only; bound multipliers1,1.5,2; same80epoch pretrained current branch,40epoch frozen history+20epoch joint tuning; unchanged losses and learning rates; final epochs. Low/high concentration thresholds from training labels. Peak interval7000--8500 was selected for diagnosis using previous test plots. Exploratory sensitivity, not independent validation or five-seed evidence. Original benchmark remains unchanged.'
    (OUT/'report.html').write_text('<meta charset="utf-8"><style>body{font:16px Arial;max-width:1200px;margin:30px auto}td,th{padding:8px}</style><h1>Residual bound sensitivity</h1><p>'+note+'</p>'+table.to_html(index=False,float_format=lambda x:f'{x:.6f}'),encoding='utf8')
    print(table.to_string(index=False),flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--factor',type=float);a=p.parse_args();OUT.mkdir(exist_ok=True)
    if a.factor:train(a.factor);return
    proto=dict(source_hashes=prior.first.verify_sources(),script_sha=v.sha(__file__),factors=[1,1.5,2],seed=46)
    v.save(OUT/'protocol.json',proto)
    def launch(factor):
        with (OUT/f'bound_{factor:g}.log').open('w',encoding='utf8') as log:
            subprocess.run([sys.executable,__file__,'--factor',str(factor)],stdout=log,stderr=subprocess.STDOUT,check=True)
    with ThreadPoolExecutor(max_workers=2) as pool:list(pool.map(launch,[1.5,2]))
    assess()

if __name__=='__main__':main()
