"""Frozen-anchor search of head rate, contribution bound and history capacity."""
import argparse,json,subprocess,sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import gt_final_suite as s
b=s.b
OUT=b.HOME/'results/gt_history_parameters_20261014'
PREVIOUS=b.HOME/'results/gt_history_lr_20261014'
BASE=b.read(PREVIOUS/'selection.json')['chosen']
COMMON=dict(aux_multiplier=1.,history_correction_penalty=.1,history_correction_limit=.05)
CANDIDATES=[
 dict(**COMMON,learning_rate=.0003,residual_head_lr_multiplier=.03),
 dict(aux_multiplier=1.,learning_rate=.0003,residual_head_lr_multiplier=.1,history_correction_limit=.15,history_correction_penalty=.01),
 dict(aux_multiplier=1.,learning_rate=.0001,residual_head_lr_multiplier=.1,history_correction_limit=.3,history_correction_penalty=.01),
 dict(aux_multiplier=1.,learning_rate=.0003,residual_head_lr_multiplier=.1,history_correction_limit=.15,history_correction_penalty=.01,dim=32,dropout=.05,weight_decay=.003)]

def job(stage,i):
    if stage=='search':
        anc=b.read(s.OUT/'current/selection.json')['chosen']
        assert b.sha(anc['checkpoint'])==anc['sha256']
        s.fit_ours('history',CANDIDATES[i],42,OUT/'selection'/f'candidate_{i}',40,True,anc['checkpoint'])
    else:
        chosen=b.read(OUT/'selection.json')['chosen']
        anc=b.read(s.OUT/'current'/f'seed_{i}'/'done.json');assert b.sha(anc['checkpoint'])==anc['sha256']
        s.fit_ours('history',chosen['config'],i,OUT/'full'/f'seed_{i}',chosen['best_epoch'],False,anc['checkpoint'])

def serial(jobs):
    for name in jobs:
        print('START',name,flush=True)
        with (OUT/(name.replace(':','_')+'.log')).open('a',encoding='utf-8') as log:
            subprocess.run([sys.executable,__file__,'--job',name],stdout=log,stderr=subprocess.STDOUT,check=True)
        print('DONE',name,flush=True)

def report():
    choice=b.read(OUT/'selection.json')['chosen'];source=PREVIOUS if choice['source']=='previous' else OUT
    manifest={seed:b.read(source/'full'/f'seed_{seed}'/'done.json') for seed in s.SEEDS}
    for rec in manifest.values():assert b.sha(rec['checkpoint'])==rec['sha256']
    b.save(OUT/'frozen_checkpoints.json',manifest)
    raw,cut,_=b.load();ids=np.arange(cut+47,len(raw));truth=raw.NOX.iloc[ids].to_numpy();ds,info=s.datasets(cut,48,False)
    rows=[]
    for seed in s.SEEDS:
        ck=torch.load(manifest[seed]['checkpoint'],map_location='cpu',weights_only=True)
        net=s.MultiScaleSegmentTransformer(**ck['model_config']);net.load_state_dict(ck['state_dict'])
        _,pred,_,actual=s.evaluate(net,ds[2],torch.device('cpu'),ck['adaptive']);assert np.array_equal(actual,ids)
        pred=pred*info['std'][-1]+info['mean'][-1]
        folder=OUT/'full'/f'seed_{seed}';folder.mkdir(parents=True,exist_ok=True)
        pd.DataFrame(dict(row_index=ids,truth=truth,prediction=pred)).to_csv(folder/'predictions.csv',index=False)
        rows.append(dict(method='Selected full model',seed=seed,**b.calc(truth,pred)))
    old=pd.read_csv(PREVIOUS/'metrics.csv');old=old[old.method.isin(['Selected MSCL-SS','Current-state baseline'])].copy()
    old.loc[old.method=='Selected MSCL-SS','method']='Previous full model (LR=0.0001)'
    table=pd.concat([pd.DataFrame(rows),old],ignore_index=True);table.to_csv(OUT/'metrics.csv',index=False)
    summary=table.groupby('method')[['rmse','mae','r2']].agg(['mean','std']);summary.columns=['_'.join(c) for c in summary.columns];summary.to_csv(OUT/'summary.csv')
    search=pd.DataFrame([dict(source=c['source'],config=json.dumps(c['config']),epoch=c['best_epoch'],validation_rmse=c['validation']['rmse']) for c in b.read(OUT/'selection.json')['candidates']]);search.to_csv(OUT/'parameter_search.csv',index=False)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(7,3.5));ax.barh(summary.index,summary.rmse_mean,xerr=summary.rmse_std,capsize=3);ax.set_xlabel('Test RMSE (mean ± SD, 5 seeds)');fig.tight_layout();fig.savefig(OUT/'comparison.png',dpi=200);plt.close(fig)
    page='<html><meta charset="utf-8"><style>body{font:16px Arial;max-width:1150px;margin:30px auto}td,th{border:1px solid #ddd;padding:8px}table{border-collapse:collapse}img{max-width:100%}</style><h1>GT2011：完整模型参数搜索</h1><p>固定当前分支，全部对比和辅助目标保持启用。比较残差头独立学习率、贡献上限、正则及历史网络容量。四组各40轮，内部时间验证选择配置与轮次，种子42—46复验。参数未根据测试指标选择；测试区间有此前探索历史。</p>'
    page+='<h2>候选验证结果</h2>'+search.to_html(index=False)+'<h2>五种子测试汇总</h2>'+summary.to_html()+'<h2>逐种子</h2>'+table.to_html(index=False)+'<img src="comparison.png"></html>'
    (OUT/'report.html').write_text(page,encoding='utf-8');print(summary.to_string(),flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--job');p.add_argument('--smoke',action='store_true');p.add_argument('--report',action='store_true');a=p.parse_args()
    torch.set_num_threads(1);OUT.mkdir(parents=True,exist_ok=True)
    if a.smoke:
        original=torch.optim.AdamW;seen=[]
        def checked(groups,*args,**kwargs):
            assert len(groups)==3 and len(groups[2]['params'])==2
            flat=[id(p) for group in groups for p in group['params']];assert len(flat)==len(set(flat))
            assert np.isclose(groups[2]['lr'],.0003*.03)
            seen.append(True);return original(groups,*args,**kwargs)
        torch.optim.AdamW=checked
        try:
            anc=b.read(s.OUT/'current/selection.json')['chosen']['checkpoint']
            s.fit_ours('history',CANDIDATES[0],42,OUT/'smoke',6,True,anc,smoke=True)
        finally:torch.optim.AdamW=original
        assert seen;print('SMOKE: optimizer partition/rates, frozen anchor and full losses verified');return
    protocol=dict(candidates=CANDIDATES,epochs=40,seeds=s.SEEDS,data_hash=b.sha(b.DATA),source_hashes={str(p):b.sha(p) for p in [__file__,s.__file__,b.HOME/'core/trainer.py',b.HOME/'core/model.py',b.HOME/'core/multiscale_model.py']},reference_validation=BASE['validation'],selection='Training-only temporal validation, frozen current weights, all objectives active; serial runs to limit memory.')
    path=OUT/'protocol.json'
    if path.exists():assert b.read(path)==protocol
    else:b.save(path,protocol)
    if a.job:
        stage,i=a.job.split(':');job(stage,int(i));return
    if not a.report:
        serial([f'search:{i}' for i in range(len(CANDIDATES))])
        assert b.sha(BASE['checkpoint'])==BASE['sha256']
        candidates=[dict(**BASE,source_original=BASE['source'])];candidates[0]['source']='previous'
        for i,cfg in enumerate(CANDIDATES):candidates.append(dict(config=cfg,source='new',index=i,**b.read(OUT/'selection'/f'candidate_{i}'/'done.json')))
        chosen=min(candidates,key=lambda c:c['validation']['rmse']);b.save(OUT/'selection.json',dict(candidates=candidates,chosen=chosen));print('SELECTED',chosen,flush=True)
        if chosen['source']=='new':serial([f'refit:{seed}' for seed in s.SEEDS])
    report()

if __name__=='__main__':main()
