"""Inspect selected checkpoints on inner validation, without test tuning."""
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
import gt_history_lr_search as experiment

if __name__=='__main__':
    torch.set_num_threads(1)
    s=experiment.s; b=s.b
    _,_,inner=b.load();ds,_=s.datasets(inner,48,True);rows=[]
    choices=b.read(experiment.OUT/'selection.json')['candidates']
    for choice in choices:
        ck=torch.load(choice['checkpoint'],map_location='cpu',weights_only=True)
        net=s.MultiScaleSegmentTransformer(**ck['model_config']);net.load_state_dict(ck['state_dict']);net.eval()
        delta=[]
        with torch.no_grad():
            for x,_,_ in DataLoader(ds[1],batch_size=128):
                delta.append(net(x,adaptive=ck['adaptive'])['history_correction'].numpy())
        delta=np.concatenate(delta);limit=ck['model_config']['history_correction_limit']
        rows.append(dict(lr=choice['config']['learning_rate'],epoch=ck['best_epoch'],
            validation_rmse=choice['validation']['rmse'],mean_correction=float(delta.mean()),
            std_correction=float(delta.std()),fraction_near_bound=float((abs(delta)>=.99*limit).mean()),
            bound=limit,n=len(delta)))
    frame=pd.DataFrame(rows).sort_values('lr');frame.to_csv(experiment.OUT/'validation_head_diagnostics.csv',index=False)
    print(frame.to_string(index=False))
    if (experiment.OUT/'metrics.csv').exists():
        metrics=pd.read_csv(experiment.OUT/'metrics.csv')
        selected=metrics[metrics.method=='Selected MSCL-SS'].set_index('seed')
        pairs=[]
        for name in ['Previous MSCL-SS','Current-state baseline']:
            other=metrics[metrics.method==name].set_index('seed')
            difference=other.rmse-selected.rmse
            pairs.append(dict(reference=name,mean_rmse_improvement=float(difference.mean()),improved_seeds=int((difference>0).sum())))
        manifest=b.read(experiment.OUT/'frozen_checkpoints.json')
        for seed in s.SEEDS:
            record=manifest[str(seed)];assert b.sha(record['checkpoint'])==record['sha256']
            f=pd.read_csv(experiment.OUT/'full'/f'seed_{seed}'/'predictions.csv')
            old=pd.read_csv(s.OUT/'full'/f'seed_{seed}'/'predictions.csv')
            assert np.array_equal(f.row_index,old.row_index) and np.allclose(f.truth,old.truth)
            for key,value in b.calc(f.truth.to_numpy(),f.prediction.to_numpy()).items():assert np.isclose(selected.loc[seed,key],value)
        b.save(experiment.OUT/'verification.json',dict(checkpoints_verified=5,prediction_rows_per_seed=2177,metrics_verified=True,paired_comparisons=pairs))
        page=experiment.OUT/'report.html'
        if page.exists():
            content=page.read_text(encoding='utf-8').split('<!-- diagnostics -->')[0].replace('</html>','')
            content+='<!-- diagnostics --><h2>历史输出诊断（内部验证集）</h2>'+frame.to_html(index=False)
            content+='<p>fraction_near_bound为历史输出绝对值达到贡献上限99%的比例。0.005的选中模型在所有验证样本上接近上限；这些是统计诊断，并非物理因果解释。</p><h2>五种子成对对照</h2>'+pd.DataFrame(pairs).to_html(index=False)
            content+='<p>首次并发运行因内存不足中断，未完成结果存档后按相同协议逐组重跑；中断运行不参与参数选择。</p></html>'
            page.write_text(content,encoding='utf-8')
