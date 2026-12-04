"""Verified tables, training traces and figures for the GT baseline benchmark."""
from pathlib import Path
import html
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from gt_strong_baselines import OUT, METHODS, SEEDS, ROOT, calc, sha

def main():
    table=pd.read_csv(OUT/'metrics.csv');summary=pd.read_csv(OUT/'summary.csv')
    assert len(table)==45 and len(summary)==9
    audit=[];params=[];candidates=[]
    figdir=OUT/'figures';figdir.mkdir(exist_ok=True)
    plt.rcParams.update({'font.family':'Times New Roman','font.size':10,'svg.fonttype':'none'})
    for method in METHODS:
        selection=json.loads((OUT/method/'selection.json').read_text());chosen=selection['chosen']
        params.append(dict(method=method,parameters=json.dumps(chosen['config']),selected_epoch=chosen['best_epoch'],validation_rmse=chosen['validation']['rmse']))
        for c in selection['candidates']:
            candidates.append(dict(method=method,candidate=c['index'],config=json.dumps(c['config']),epoch=c['best_epoch'],validation_rmse=c['validation']['rmse']))
        for seed in SEEDS:
            folder=OUT/method/f'seed_{seed}';f=pd.read_csv(folder/'predictions.csv')
            assert np.array_equal(f.row_index,np.arange(5234,7411))
            rec=json.loads((folder/'done.json').read_text());assert sha(rec['checkpoint'])==rec['sha256']
            row=table[(table.method==method)&(table.seed==seed)].iloc[0]
            for k,v in calc(f.truth.to_numpy(),f.prediction.to_numpy()).items():assert np.isclose(row[k],v)
            assert len(f)==2177 and np.isfinite(f.prediction).all()
            audit.append(dict(method=method,seed=seed,checkpoint_verified=True,metrics_verified=True))
    pd.DataFrame(params).to_csv(OUT/'selected_parameters.csv',index=False)
    pd.DataFrame(candidates).to_csv(OUT/'validation_search.csv',index=False)
    (OUT/'verification.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
    ref=table[table.method=='MSCL-SS (fixed)'].set_index('seed');pairs=[]
    for method in METHODS:
        other=table[table.method==method].set_index('seed')
        diff=other.rmse-ref.rmse
        pairs.append(dict(method=method,mean_rmse_minus_MSCL_SS=diff.mean(),MSCL_SS_better_seeds=int((diff>0).sum()),seeds=5))
    pd.DataFrame(pairs).to_csv(OUT/'paired_comparisons.csv',index=False)
    display=pd.DataFrame({'Method':summary.method,
        'RMSE':[f'{m:.4f} ± {s:.4f}' for m,s in zip(summary.rmse_mean,summary.rmse_std)],
        'MAE':[f'{m:.4f} ± {s:.4f}' for m,s in zip(summary.mae_mean,summary.mae_std)],
        'R2':[f'{m:.4f} ± {s:.4f}' for m,s in zip(summary.r2_mean,summary.r2_std)]})
    display.to_csv(OUT/'paper_table.csv',index=False)
    lines=[r'\begin{table}[t]',r'\centering',r'\caption{GT2011 results over five seeds. Baselines use training-only temporal validation; MSCL-SS and its current branch are fixed archived references.}',r'\label{tab:gt_strong}',r'\resizebox{\columnwidth}{!}{%',r'\begin{tabular}{lccc}',r'\toprule',r'Method & RMSE & MAE & $R^2$ \\',r'\midrule']
    for r in display.itertuples(index=False):lines.append(' & '.join(str(v).replace('±',r'$\pm$') for v in r)+r' \\')
    lines += [r'\bottomrule',r'\end{tabular}}',r'\end{table}']
    (OUT/'table.tex').write_text('\n'.join(lines),encoding='utf-8')
    fig,ax=plt.subplots(figsize=(7,4.5))
    colors=['#df543b' if m=='MSCL-SS (fixed)' else '#737373' if m=='Current branch (fixed)' else '#377da6' for m in summary.method]
    ax.barh(summary.method,summary.rmse_mean,xerr=summary.rmse_std,color=colors,capsize=3)
    ax.invert_yaxis();ax.set_xlabel('Test RMSE (mean ± sample SD, five seeds)');ax.grid(axis='x',alpha=.2)
    fig.tight_layout();fig.savefig(figdir/'rmse.png',dpi=220);fig.savefig(figdir/'rmse.svg');plt.close(fig)
    # Every comparison method, fixed seed42, whole test partition.
    fig,axes=plt.subplots(8,1,figsize=(7.2,15.5),sharex=True,sharey=True)
    for ax,method in zip(axes,[*METHODS,'MSCL-SS (fixed)']):
        path=OUT/method/'seed_42/predictions.csv' if method in METHODS else ROOT/'outputs/segment_contrast/runs/gt_five_seed_ablation_v1/seed_42/full/predictions.csv'
        f=pd.read_csv(path);x=np.arange(1,len(f)+1)
        ax.plot(x,f.truth,color='blue',lw=.65,label='Ground truth');ax.plot(x,f.prediction,color='#e43725',lw=.65,label=method)
        ax.legend(loc='upper left',ncol=2,fontsize=8);ax.grid(alpha=.2);ax.set_ylabel('NOX')
    axes[-1].set_xlabel('Test samples');fig.tight_layout();fig.savefig(figdir/'predictions_seed42.png',dpi=220);fig.savefig(figdir/'predictions_seed42.svg');plt.close(fig)
    neural=[m for m in METHODS if m not in ['SVR','ExtraTrees']]
    fig,axes=plt.subplots(len(neural),2,figsize=(11,12))
    for row,m in enumerate(neural):
        for c in range(4):
            f=pd.read_csv(OUT/m/'selection'/f'candidate_{c}'/'training.csv')
            axes[row,0].plot(f.epoch,f.validation_rmse,label=f'Candidate {c}')
        for seed in SEEDS:
            f=pd.read_csv(OUT/m/f'seed_{seed}'/'training.csv')
            axes[row,1].plot(f.epoch,f.optimization_rmse,label=str(seed))
        axes[row,0].set_title(m+' — inner validation');axes[row,1].set_title(m+' — refit training')
        for ax in axes[row]:ax.set(xlabel='Epoch',ylabel='RMSE');ax.grid(alpha=.2);ax.legend(fontsize=7,ncol=2)
    fig.tight_layout();fig.savefig(figdir/'training_curves.png',dpi=170);plt.close(fig)
    note=('本轮7种基线各使用4个预设候选。前70%原始行中，前80%用于内层训练、后20%用于时间验证；内层标准化只拟合内层训练。'
          '神经模型每候选80轮，以内层验证RMSE选择配置和轮次，再在全部外层训练记录上重训42—46五个种子。'
          '所有时序基线窗口48；静态方法使用当前9变量；训练及测试终点一致（5140/2177）。'
          '只有全部权重固定后才计算测试指标。MSCL-SS及其当前分支来自已核验的旧五种子运行，未进行相同内层搜索；其测试集存在此前探索历史，因此不是全新的盲测。'
          '标准差描述优化随机性，不代表独立数据集；SVR确定性结果的零标准差不代表无泛化不确定性。'
          '训练曲线RMSE是优化过程中累计的批次误差，非同一最终权重的全训练集评估；最终训练RMSE另存metrics.csv。')
    page='<html><meta charset="utf-8"><title>GT strong baselines</title><style>body{font:16px Arial;max-width:1150px;margin:35px auto}table{border-collapse:collapse}td,th{padding:9px;border:1px solid #ddd}img{max-width:100%}</style><h1>GT2011：训练内验证与强基线比较</h1><p>'+html.escape(note)+'</p>'
    page+=display.to_html(index=False)+'<h2>选定参数</h2>'+pd.DataFrame(params).to_html(index=False)
    page+='<h2>成对比较</h2>'+pd.DataFrame(pairs).to_html(index=False)
    for stem in ['rmse','training_curves','predictions_seed42']:page+=f'<h2>{stem}</h2><img src="figures/{stem}.png">'
    page+='</html>';(OUT/'report.html').write_text(page,encoding='utf-8')
    (OUT/'REPORT.md').write_text('# GT2011 强基线比较\n\n'+note+'\n\n'+display.to_csv(index=False),encoding='utf-8')
    print(display.to_string(index=False))

if __name__=='__main__':main()
