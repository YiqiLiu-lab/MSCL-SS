"""Second bounded search: extend the original frozen-anchor model, retain all objectives."""
from pathlib import Path
import argparse, json, shutil, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
import tune_water_full as trial

PREVIOUS=trial.OUT
OUT=trial.ROOT/'MSCL_SS/results/water_continuation_20261016'
RECIPES={
    'extend_low':dict(epochs=10,learning_rate=.0001,aux_start=0,aux_ramp=3,segment_warmup=0,cross_warmup=0),
    'extend_same':dict(epochs=10,learning_rate=.0003,aux_start=0,aux_ramp=3,segment_warmup=0,cross_warmup=0),
    'extend_gentle':dict(epochs=10,learning_rate=.0001,aux_start=0,aux_ramp=3,segment_warmup=0,cross_warmup=0,
                       aux_gradient_ratio=.01,quality_weight=.0003,cross_length_weight=.00006),
    'gentle_aux':trial.RECIPES['gentle_aux'], 'original':{}}

def run(stage,name,seed):
    trial.OUT=OUT
    trial.RECIPES={k:dict(v) for k,v in RECIPES.items()}
    if name.startswith('extend_'):
        ck=PREVIOUS/'screen/original_s42/full/model.pt' if stage=='screen' else trial.old.folder(seed,'full')/'full/model.pt'
        trial.RECIPES[name]['init_checkpoint']=str(ck)
    trial.run(stage,name,seed)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--stage');ap.add_argument('--recipe');ap.add_argument('--seed',type=int,default=42);a=ap.parse_args()
    if a.stage:run(a.stage,a.recipe,a.seed);return
    OUT.mkdir(parents=True,exist_ok=True)
    sources=[Path(__file__),Path(trial.__file__),trial.H/'contrast_v4/train_trial.py',trial.H/'contrast_v4/losses.py',trial.H/'multiscale_model.py',trial.H/'model.py']
    protocol=dict(recipes=RECIPES,selection='Inner chronological holdout only, seed42; original and previous gentle20 retained as candidates; selected recipe checked on paired seeds42,43.',
        sources={str(f):trial.base.sha(f) for f in sources},
        limitations='Exploratory follow-up on previously evaluated interval. Extended models total30 history epochs vs original20. Frozen current branch; all objectives enabled; new optimizer/teacher and3epoch auxiliary ramp for continuation.')
    trial.base.save(OUT/'protocol.json',protocol)
    def launch(job):
        stage,name,seed=job
        subprocess.run([sys.executable,str(Path(__file__).resolve()),'--stage',stage,'--recipe',name,'--seed',str(seed)],check=True)
    with ThreadPoolExecutor(max_workers=3) as pool:list(pool.map(launch,[('screen',n,42) for n in RECIPES if n.startswith('extend_')]))
    rows=[]
    for n in RECIPES:
        folder=(OUT if n.startswith('extend_') else PREVIOUS)/'screen'/f'{n}_s42'
        r=trial.base.core.read(folder/'metrics.json');r['history_epochs']=30 if n.startswith('extend_') else 20
        rows.append(r)
    screen=pd.DataFrame(rows);screen.to_csv(OUT/'screen_comparison.csv',index=False)
    selected=screen.sort_values('RMSE').iloc[0].recipe
    trial.base.save(OUT/'selection.json',dict(selected=selected,final_test_used=False))
    print('SCREEN',screen[['recipe','RMSE','MAE','history_epochs']].to_string(index=False),flush=True)
    print('SELECTED',selected,flush=True)
    if selected!='original':
        with ThreadPoolExecutor(max_workers=2) as pool:list(pool.map(launch,[('final',selected,s) for s in [42,43]]))
    rows=[]
    for s in [42,43]:
        ref=pd.read_csv(trial.old.folder(s,'full')/'predictions.csv')
        rows.append(dict(recipe='original',seed=s,**trial.base.core.metrics(ref.truth.to_numpy(),ref.prediction.to_numpy())))
        if selected!='original':rows.append(trial.base.core.read(OUT/'final'/f'{selected}_s{s}/metrics.json'))
    final=pd.DataFrame(rows);final.to_csv(OUT/'final_comparison.csv',index=False)
    means=final.groupby('recipe')[['RMSE','MAE','R2']].mean();means.to_csv(OUT/'paired_mean.csv')
    assert all(trial.base.sha(f)==h for f,h in protocol['sources'].items())
    (OUT/'report.html').write_text('<meta charset="utf-8"><style>body{font:16px Arial;max-width:1100px;margin:30px auto}td,th{padding:8px}</style><h1>污水完整模型：继续训练与辅助强度优化</h1><p>冻结当前分支，保留全部损失；内部时间验证选参。延长方案共30轮历史训练，原模型20轮。未修改其他消融组。本区间曾被探索，两个种子不足以证明稳定性。</p><h2>内部验证</h2>'+screen.to_html(index=False)+'<h2>配对测试</h2>'+final.to_html(index=False)+'<h2>两种子均值</h2>'+means.to_html(),encoding='utf8')
    print('FINAL',final.to_string(index=False),flush=True)
    print('MEANS',means.to_string(),flush=True)

if __name__=='__main__':main()
