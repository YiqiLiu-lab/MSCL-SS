"""GT window search: identical endpoints, frozen anchors, validation selection."""
import argparse
import subprocess
import sys
import numpy as np
import pandas as pd
import torch
import gt_final_suite as s
b = s.b
OUT = b.HOME / 'results/gt_window_search_20261014'
SCALES = [[12,24,48], [4,8,16], [8,16,32], [16,24,48], [24,48,96]]
COMMON = 96
ACTIVE = 48

def datasets(fit_end, ignored, validation):
    raw,cut,_ = b.load()
    end = cut if validation else len(raw)
    values = raw.iloc[:end][b.FEATURES+['NOX']].to_numpy(dtype=np.float64)
    mean = values[:fit_end].mean(0)
    std = np.maximum(values[:fit_end].std(0),1e-8)
    z = ((values-mean)/std).astype('float32')
    x,y = torch.from_numpy(z[:,:-1]),torch.from_numpy(z[:,-1])
    tr = s.Windows(x,y,0,fit_end,ACTIVE)
    other = s.Windows(x,y,fit_end,end,ACTIVE)
    tr.ids = np.arange(COMMON-1,fit_end)
    other.ids = np.arange(fit_end+COMMON-1,end)
    assert other.ids[0]-ACTIVE+1 >= fit_end
    info = dict(features=b.FEATURES,target='NOX',mean=mean.tolist(),std=std.tolist(),
        split_windows=[len(tr),len(other) if validation else 0,0 if validation else len(other)],
        source=str(b.DATA),train_only_scaling=True)
    return [tr,other if validation else None,None if validation else other],info

s.datasets = datasets

def fit(i, seed, validation, epochs):
    global ACTIVE
    ACTIVE = max(SCALES[i])
    anchor = b.read(s.OUT/'current/selection.json')['chosen'] if validation else b.read(s.OUT/'current'/f'seed_{seed}/done.json')
    assert b.sha(anchor['checkpoint']) == anchor['sha256']
    cfg = dict(multiscale_windows=SCALES[i],window=ACTIVE,target_start_window=COMMON,
        relation_exclusion_window=ACTIVE,learning_rate=.0001,history_correction_limit=.05,
        history_correction_penalty=.1,aux_multiplier=1.,residual_head_lr_multiplier=1.)
    folder = OUT/'selection'/f'candidate_{i}' if validation else OUT/f'candidate_{i}'/f'seed_{seed}'
    return s.fit_ours('history',cfg,seed,folder,epochs,validation,anchor['checkpoint'])

def report():
    global ACTIVE
    chosen = b.read(OUT/'selection.json')['chosen']['index']
    raw,cut,_ = b.load()
    ids = np.arange(cut+COMMON-1,len(raw)); truth=raw.NOX.iloc[ids].to_numpy()
    rows=[]; manifest={}
    for i in sorted({0,chosen}):
        for seed in s.SEEDS:
            r=b.read(OUT/f'candidate_{i}'/f'seed_{seed}/done.json')
            assert b.sha(r['checkpoint'])==r['sha256']
            manifest[f'{i}/{seed}']=r
    b.save(OUT/'frozen_checkpoints.json',manifest)
    for key,r in manifest.items():
        i,seed=map(int,key.split('/')); ACTIVE=max(SCALES[i])
        ck=torch.load(r['checkpoint'],map_location='cpu',weights_only=True)
        net=s.MultiScaleSegmentTransformer(**ck['model_config']);net.load_state_dict(ck['state_dict'])
        ds,info=datasets(cut,ACTIVE,False)
        _,pred,_,actual=s.evaluate(net,ds[2],torch.device('cpu'),ck['adaptive'])
        assert np.array_equal(ids,actual)
        pred=pred*info['std'][-1]+info['mean'][-1]
        pd.DataFrame(dict(row_index=ids,truth=truth,prediction=pred)).to_csv(OUT/f'candidate_{i}'/f'seed_{seed}/predictions.csv',index=False)
        rows.append(dict(method=str(SCALES[i]),seed=seed,**b.calc(truth,pred)))
    for seed in s.SEEDS:
        f=pd.read_csv(s.OUT/'current'/f'seed_{seed}/predictions.csv').set_index('row_index').loc[ids]
        assert np.allclose(f.truth,truth)
        rows.append(dict(method='Current-state baseline',seed=seed,**b.calc(truth,f.prediction.to_numpy())))
    table=pd.DataFrame(rows);table.to_csv(OUT/'metrics.csv',index=False)
    summary=table.groupby('method')[['rmse','mae','r2']].agg(['mean','std'])
    summary.columns=['_'.join(c) for c in summary.columns];summary.to_csv(OUT/'summary.csv')
    search=pd.DataFrame([dict(windows=str(r['windows']),epoch=r['best_epoch'],validation_rmse=r['validation']['rmse']) for r in b.read(OUT/'selection.json')['candidates']])
    search.to_csv(OUT/'window_search.csv',index=False)
    (OUT/'report.html').write_text('<meta charset="utf-8"><style>body{font:16px Arial;margin:35px}td,th{padding:8px}</style><h1>GT2011 窗口长度实验</h1><p>固定学习率0.0001及其他参数，五组各20轮，内部时间验证选配置和轮次；五种子复验。各组统一最长96步对应的终点，测试2129点。当前分支沿用冻结权重。原窗口也按本轮相同样本重训，因此不应直接和此前2177点指标比较。测试区间有此前探索历史。</p>'+search.to_html(index=False)+summary.to_html()+table.to_html(index=False),encoding='utf-8')
    b.save(OUT/'verification.json',dict(common_test_endpoints=len(ids),frozen_checkpoints_verified=True,full_losses_verified=True,selection_uses_validation_only=True))
    print(summary.to_string(),flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--job');a=p.parse_args()
    torch.set_num_threads(1);OUT.mkdir(parents=True,exist_ok=True)
    protocol=dict(scales=SCALES,common_horizon=COMMON,epochs=20,seeds=s.SEEDS,data_sha=b.sha(b.DATA),
        sources={str(f):b.sha(f) for f in [__file__,s.__file__,b.HOME/'core/trainer.py',b.HOME/'core/multiscale_model.py']})
    if (OUT/'protocol.json').exists(): assert b.read(OUT/'protocol.json')==protocol
    else:b.save(OUT/'protocol.json',protocol)
    if a.job:
        phase,i,seed,epochs=a.job.split(':');fit(int(i),int(seed),phase=='search',int(epochs));return
    def run(job):
        print('START',job,flush=True)
        with (OUT/(job.replace(':','_')+'.log')).open('a',encoding='utf-8') as log:
            subprocess.run([sys.executable,__file__,'--job',job],stdout=log,stderr=subprocess.STDOUT,check=True)
        print('DONE',job,flush=True)
    for i in range(len(SCALES)):run(f'search:{i}:42:20')
    candidates=[dict(index=i,windows=w,**b.read(OUT/'selection'/f'candidate_{i}/done.json')) for i,w in enumerate(SCALES)]
    chosen=min(candidates,key=lambda r:r['validation']['rmse'])
    b.save(OUT/'selection.json',dict(candidates=candidates,chosen=chosen));print('CHOSEN',chosen,flush=True)
    for i in sorted({0,chosen['index']}):
        for seed in s.SEEDS:run(f'refit:{i}:{seed}:{candidates[i]["best_epoch"]}')
    report()

if __name__=='__main__':main()
