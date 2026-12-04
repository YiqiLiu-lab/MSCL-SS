"""History learning-rate search with the selected current branch frozen."""
import argparse,json,subprocess,sys,time
import numpy as np
import pandas as pd
import torch
import gt_final_suite as s

b=s.b
OUT=b.HOME/'results/gt_history_lr_20261014'
RATES=[.0001,.001,.002,.005]
BASE=b.read(s.OUT/'history/selection.json')['chosen']

def params(lr):return {**BASE['config'],'learning_rate':lr}

def worker(job):
    stage,value=job.split(':');i=int(value)
    if stage=='search':
        anchor=b.read(s.OUT/'current/selection.json')['chosen']
        assert b.sha(anchor['checkpoint'])==anchor['sha256']
        s.fit_ours('history',params(RATES[i]),42,OUT/'selection'/f'candidate_{i}',40,True,anchor['checkpoint'])
    else:
        chosen=b.read(OUT/'selection.json')['chosen']
        anchor=b.read(s.OUT/'current'/f'seed_{i}'/'done.json')
        assert b.sha(anchor['checkpoint'])==anchor['sha256']
        s.fit_ours('history',chosen['config'],i,OUT/'full'/f'seed_{i}',chosen['best_epoch'],False,anchor['checkpoint'])

def parallel(jobs):
    pending=list(jobs);active=[]
    while pending or active:
        while pending and len(active)<3:
            job=pending.pop(0);log=(OUT/(job.replace(':','_')+'.log')).open('a',encoding='utf-8')
            proc=subprocess.Popen([sys.executable,__file__,'--job',job],stdout=log,stderr=subprocess.STDOUT)
            active.append((job,proc,log));print('START',job,flush=True)
        for item in list(active):
            job,proc,log=item
            if proc.poll() is not None:
                log.close();active.remove(item)
                if proc.returncode:raise RuntimeError(job+' failed')
                print('DONE',job,flush=True)
        time.sleep(2)

def report():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    chosen=b.read(OUT/'selection.json')['chosen'];old=chosen['source']=='previous'
    # Lock and verify all final checkpoints before any new test evaluation.
    manifest={seed:b.read((s.OUT if old else OUT)/'full'/f'seed_{seed}'/'done.json') for seed in s.SEEDS}
    for record in manifest.values():assert b.sha(record['checkpoint'])==record['sha256']
    b.save(OUT/'frozen_checkpoints.json',manifest)
    raw,cut,_=b.load();ids=np.arange(cut+47,len(raw));truth=raw.NOX.iloc[ids].to_numpy()
    rows=[];ds,info=s.datasets(cut,48,False)
    for seed in s.SEEDS:
        if old:
            pred=pd.read_csv(s.OUT/'full'/f'seed_{seed}'/'predictions.csv').prediction.to_numpy()
        else:
            ck=torch.load(manifest[seed]['checkpoint'],map_location='cpu',weights_only=True)
            net=s.MultiScaleSegmentTransformer(**ck['model_config']);net.load_state_dict(ck['state_dict'])
            _,pred,_,actual=s.evaluate(net,ds[2],torch.device('cpu'),ck['adaptive'])
            assert np.array_equal(ids,actual)
            pred=pred*info['std'][-1]+info['mean'][-1]
        folder=OUT/'full'/f'seed_{seed}';folder.mkdir(parents=True,exist_ok=True)
        pd.DataFrame(dict(row_index=ids,truth=truth,prediction=pred)).to_csv(folder/'predictions.csv',index=False)
        rows.append(dict(method='Selected MSCL-SS',seed=seed,**b.calc(truth,pred)))
    previous=pd.read_csv(s.OUT/'metrics.csv')
    previous=previous[previous.method.isin(['MSCL-SS','Current-state baseline'])].copy()
    previous.loc[previous.method=='MSCL-SS','method']='Previous MSCL-SS'
    table=pd.concat([pd.DataFrame(rows),previous],ignore_index=True);table.to_csv(OUT/'metrics.csv',index=False)
    summary=table.groupby('method')[['rmse','mae','r2']].agg(['mean','std']);summary.columns=['_'.join(c) for c in summary.columns]
    summary.to_csv(OUT/'summary.csv')
    candidates=b.read(OUT/'selection.json')['candidates']
    search=pd.DataFrame([dict(lr=c['config']['learning_rate'],best_epoch=c['best_epoch'],validation_rmse=c['validation']['rmse'],source=c['source']) for c in candidates]).sort_values('lr')
    search.to_csv(OUT/'learning_rate_search.csv',index=False)
    fig,ax=plt.subplots(figsize=(6.5,3.5));ax.semilogx(search.lr,search.validation_rmse,'o-')
    ax.set(xlabel='Historical-branch learning rate',ylabel='Best eligible validation RMSE');ax.grid(alpha=.25);fig.tight_layout();fig.savefig(OUT/'lr_validation.png',dpi=250);plt.close(fig)
    plt.rcParams.update({'font.family':'Times New Roman'})
    fig,axes=plt.subplots(2,1,figsize=(7.2,5),sharex=True,sharey=True)
    for ax,(label,folder) in zip(axes,[('Previous MSCL-SS',s.OUT),('Selected MSCL-SS',OUT)]):
        f=pd.read_csv(folder/'full/seed_42/predictions.csv');x=np.arange(1,len(f)+1)
        ax.plot(x,f.truth,color='blue',lw=.7,label='Ground truth');ax.plot(x,f.prediction,color='red',lw=.7,label=label)
        ax.legend(ncol=2);ax.set_ylabel('NOX');ax.grid(alpha=.2)
    axes[-1].set_xlabel('Test samples');fig.tight_layout();fig.savefig(OUT/'prediction_comparison.png',dpi=250);plt.close(fig)
    page='<html><meta charset="utf-8"><style>body{font:16px Arial;max-width:1100px;margin:30px auto}td,th{padding:8px;border:1px solid #ddd}table{border-collapse:collapse}img{max-width:100%}</style><h1>GT2011：完整MSCL-SS学习率搜索</h1>'
    page+='<p>冻结上一轮选定的当前分支，只改变历史分支学习率。每候选40轮，全部对比及辅助损失启用后才允许选检查点。只用训练内部时间验证选配置和轮次，再按42—46五种子重训。原0.0003结果作为候选保留。测试区间存在此前探索历史。</p>'
    page+='<h2>训练内部验证</h2>'+search.to_html(index=False)+'<h2>选定配置</h2><pre>'+json.dumps(chosen['config'],indent=2)+'</pre><h2>测试汇总</h2>'+summary.to_html()+'<h2>逐种子</h2>'+table.to_html(index=False)
    page+='<img src="lr_validation.png"><img src="prediction_comparison.png"></html>'
    (OUT/'report.html').write_text(page,encoding='utf-8');print(summary.to_string(),flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--job');p.add_argument('--report',action='store_true');a=p.parse_args()
    torch.set_num_threads(1);OUT.mkdir(parents=True,exist_ok=True)
    protocol=dict(rates=RATES,base_config=BASE['config'],epochs=40,seeds=s.SEEDS,
        source_hashes={str(p):b.sha(p) for p in [__file__,s.__file__,b.HOME/'core/trainer.py',b.HOME/'core/model.py',b.HOME/'core/multiscale_model.py']},
        data_hash=b.sha(b.DATA),previous_protocol=b.read(s.OUT/'protocol.json'),
        selection='Fixed current branch; train-only temporal validation seed42, selected epochs; frozen 5-seed refits. No test-based candidate selection.')
    path=OUT/'protocol.json'
    if path.exists():assert b.read(path)==protocol
    else:b.save(path,protocol)
    if a.job:worker(a.job);return
    if not a.report:
        parallel([f'search:{i}' for i in range(len(RATES))])
        assert b.sha(BASE['checkpoint'])==BASE['sha256']
        candidates=[dict(**BASE,source='previous')]
        for i,lr in enumerate(RATES):
            candidates.append(dict(config=params(lr),source='new',index=i,**b.read(OUT/'selection'/f'candidate_{i}'/'done.json')))
        chosen=min(candidates,key=lambda c:c['validation']['rmse'])
        b.save(OUT/'selection.json',dict(candidates=candidates,chosen=chosen));print('SELECTED',chosen,flush=True)
        if chosen['source']=='new':parallel([f'refit:{seed}' for seed in s.SEEDS])
    report()

if __name__=='__main__':main()
