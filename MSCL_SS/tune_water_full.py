"""Train-only screening for the frozen-anchor full model; paired seed confirmation."""
from pathlib import Path
import argparse, contextlib, json, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
ROOT = Path(__file__).resolve().parents[1]
H = ROOT/'outputs/segment_contrast'
sys.path.insert(0,str(H))
import run_water_five_seed_ablation as old
import numpy as np
import pandas as pd
import torch
base=old.base
OUT=ROOT/'MSCL_SS/results/water_full_tuning_20261016'
RECIPES={'original':{}, 'lr_low':{'learning_rate':1e-4},
         'lr_high':{'learning_rate':1e-3},
         'gentle_aux':{'aux_gradient_ratio':.01,'quality_weight':.0003,'cross_length_weight':.00006}}

def run(stage,name,seed):
    torch.set_num_threads(1)
    folder=OUT/stage/f'{name}_s{seed}';folder.mkdir(parents=True,exist_ok=True)
    if (folder/'metrics.json').exists():return
    c=old.config(seed,'full');c.update(RECIPES[name],out=str(folder))
    c['fit_protocol']='Frozen-anchor full model. Inner chronological holdout selection, final paired seeds42/43. All losses remain enabled; final epoch.'
    ds,info=base.water.datasets(stage)
    if stage=='screen':
        anchor=base.water.ROOT/'screen/current_only/transformer/model.pt'
        c.update(current_anchor_checkpoint=str(anchor),data=str(base.water.ROOT/'screen/subset.csv'),row_ranges=[[0,21873],[21873,31248]])
        c['history_correction_limit']=base.core.read(base.water.ROOT/'screen/calibration.json')['bound']
    else:anchor=Path(c['current_anchor_checkpoint'])
    base.save(folder/'config.json',c)
    start=time.time();print('START',stage,name,seed,flush=True)
    with (folder/'console.log').open('w',encoding='utf8') as log,contextlib.redirect_stdout(log):
        base.train_variant('full',ds,info,argparse.Namespace(**c),torch.device('cpu'),False,validation_free=True)
    path=folder/'full/model.pt';ck=torch.load(path,map_location='cpu',weights_only=True)
    original=torch.load(anchor,map_location='cpu',weights_only=True)
    for k,v in original['state_dict'].items():torch.testing.assert_close(v,ck['state_dict']['current_anchor.'+k],rtol=0,atol=0)
    assert ck['best_epoch']==c['epochs']
    net=base.core.MultiScaleSegmentTransformer(**ck['model_config']);net.load_state_dict(ck['state_dict']);net.eval()
    y,p,_,ids=base.core.evaluate(net,ds[2],torch.device('cpu'),ck['adaptive'])
    y=y*info['std'][-1]+info['mean'][-1];p=p*info['std'][-1]+info['mean'][-1]
    if stage=='final':
        ref=pd.read_csv(old.folder(seed,'full')/'predictions.csv')
        np.testing.assert_array_equal(ids,ref.row_index)
        np.testing.assert_allclose(y,ref.truth,atol=1e-6,rtol=0)
    pd.DataFrame(dict(row_index=ids,truth=y,prediction=p)).to_csv(folder/'predictions.csv',index=False)
    result=dict(recipe=name,seed=seed,**base.core.metrics(y,p),seconds=time.time()-start,sha256=base.sha(path),frozen_anchor_verified=True)
    base.save(folder/'metrics.json',result);print('DONE',stage,result,flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--stage');p.add_argument('--recipe');p.add_argument('--seed',type=int,default=42);a=p.parse_args()
    if a.stage:run(a.stage,a.recipe,a.seed);return
    OUT.mkdir(parents=True,exist_ok=True)
    tracked=[Path(__file__),H/'contrast_v4/train_trial.py',H/'contrast_v4/losses.py',H/'multiscale_model.py',H/'model.py']
    protocol=dict(recipes=RECIPES,selection='Minimum inner holdout RMSE; original retained if best. Only selected recipe evaluated on final test for seeds42/43.',
                  sources={str(f):base.sha(f) for f in tracked},limitation='Previously explored dataset; exploratory tuning, not independent blind confirmation.')
    base.save(OUT/'protocol.json',protocol)
    def launch(job):
        stage,name,seed=job
        subprocess.run([sys.executable,str(Path(__file__).resolve()),'--stage',stage,'--recipe',name,'--seed',str(seed)],check=True)
    with ThreadPoolExecutor(max_workers=4) as pool:list(pool.map(launch,[('screen',n,42) for n in RECIPES]))
    table=pd.DataFrame([base.core.read(OUT/'screen'/f'{n}_s42/metrics.json') for n in RECIPES])
    table.to_csv(OUT/'screen_comparison.csv',index=False)
    selected=table.sort_values('RMSE').iloc[0].recipe
    base.save(OUT/'selection.json',dict(selected=selected,test_used=False));print('SELECTED',selected,flush=True)
    if selected!='original':
        with ThreadPoolExecutor(max_workers=2) as pool:list(pool.map(launch,[('final',selected,s) for s in [42,43]]))
    rows=[]
    for s in [42,43]:
        ref=pd.read_csv(old.folder(s,'full')/'predictions.csv');m=base.core.metrics(ref.truth.to_numpy(),ref.prediction.to_numpy())
        rows.append(dict(recipe='original',seed=s,**m))
        if selected!='original':rows.append(base.core.read(OUT/'final'/f'{selected}_s{s}/metrics.json'))
    final=pd.DataFrame(rows);final.to_csv(OUT/'final_comparison.csv',index=False)
    (OUT/'report.html').write_text('<meta charset="utf-8"><h1>污水完整模型参数优化</h1><p>冻结当前分支，保留全部损失。训练区间内部选参；最终只复核选中方案。未修改其他消融组。</p><h2>内部验证</h2>'+table.to_html(index=False)+'<h2>两个匹配种子测试</h2>'+final.to_html(index=False)+'<p>探索性结果；此前已探索本数据区间。两个种子不能代替完整五种子统计。</p>',encoding='utf8')
    print(final.to_string(index=False),flush=True)

if __name__=='__main__':main()
