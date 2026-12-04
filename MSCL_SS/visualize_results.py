"""Rebuild tables and publication-friendly PNG/SVG figures from actual saved results."""
from runtime import ensure_runtime
ensure_runtime()
import argparse
import html
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def summarize(root):
    root=Path(root);df=pd.read_csv(root/'metrics.csv')
    stats=df.groupby('group',sort=False)[['mae','rmse','r2']].agg(['mean','std'])
    stats.columns=['_'.join(c) for c in stats.columns];stats.to_csv(root/'summary.csv')
    pivot=df.pivot(index='group',columns='seed',values='rmse');pivot.to_csv(root/'rmse_by_seed.csv')
    paired=[]
    if 'full' in pivot.index:
        for group in pivot.index.drop('full'):
            delta=(pivot.loc[group]-pivot.loc['full']).dropna()
            paired.append(dict(group=group,n_pairs=len(delta),mean_difference=delta.mean(),std_difference=delta.std(),full_better_seeds=int((delta>0).sum())))
    if paired:pd.DataFrame(paired).to_csv(root/'paired_differences.csv',index=False)
    return stats

def export(fig,path):
    fig.tight_layout();fig.savefig(path.with_suffix('.png'),dpi=180);fig.savefig(path.with_suffix('.svg'));plt.close(fig)

def plot_results(root):
    root=Path(root);df=pd.read_csv(root/'metrics.csv');stats=summarize(root);out=root/'figures';out.mkdir(exist_ok=True)
    fig,axs=plt.subplots(1,3,figsize=(16,max(3.5,len(stats)*.42)))
    for ax,metric in zip(axs,['rmse','mae','r2']):
        y=np.arange(len(stats));ax.errorbar(stats[metric+'_mean'],y,xerr=stats[metric+'_std'].fillna(0),fmt='o',capsize=3,label='Mean ± sample SD')
        for i,g in enumerate(stats.index):
            vals=df.loc[df.group==g,metric];ax.scatter(vals,np.full(len(vals),i),s=12,alpha=.4,color='gray')
        ax.set_yticks(y,stats.index if ax is axs[0] else ['']*len(stats));ax.invert_yaxis();ax.set_xlabel(metric.upper());ax.grid(axis='x',alpha=.2)
        if metric!='r2':ax.set_xlim(left=0)
    axs[0].legend(fontsize=8);export(fig,out/'metrics')
    for path in root.glob('seed_*/*/predictions.csv'):
        p=pd.read_csv(path);fig,axs=plt.subplots(1,3,figsize=(15,3.4))
        x=pd.to_datetime(p.date) if 'date' in p else p.row_index
        axs[0].plot(x,p.truth,lw=.7,label='Measured');axs[0].plot(x,p.prediction,lw=.7,alpha=.8,label='Predicted');axs[0].legend();axs[0].set_title('Test trajectory')
        axs[1].scatter(p.truth,p.prediction,s=4,alpha=.35);lo=min(p.truth.min(),p.prediction.min());hi=max(p.truth.max(),p.prediction.max());axs[1].plot([lo,hi],[lo,hi],'k--');axs[1].set(xlabel='Measured',ylabel='Predicted',title='Parity')
        axs[2].hist(p.prediction-p.truth,bins=35);axs[2].axvline(0,color='k',ls='--');axs[2].set_title('Prediction error (original units)')
        export(fig,out/f'{path.parent.parent.name}_{path.parent.name}')
    for path in root.glob('seed_*/*/*/training.json'):
        log=pd.read_json(path)
        if 'train_rmse' in log:
            fig,axs=plt.subplots(1,3,figsize=(13,3.4))
            for ax,metric in zip(axs,['rmse','mae','r2']):
                ax.plot(log.epoch,log['train_'+metric]);ax.set(xlabel='Epoch',ylabel=metric.upper(),title='Training set (original units)');ax.grid(alpha=.2)
            export(fig,out/f'{path.parents[2].name}_{path.parents[1].name}_training_metrics')
        cols=[c for c in log if c.endswith('_loss') and pd.api.types.is_numeric_dtype(log[c])]
        if not cols:continue
        fig,ax=plt.subplots(figsize=(8,4));log[cols].plot(ax=ax);ax.set(xlabel='Epoch index',ylabel='Raw loss (before weighting)',yscale='symlog');ax.legend(fontsize=7)
        export(fig,out/f'{path.parents[2].name}_{path.parents[1].name}_loss')
    print('Figures:',out,flush=True)
    parts=['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>MSCL-SS 实验结果</title>',
           '<style>body{font:16px system-ui;margin:32px;background:#f5f7fa;color:#172536}section{background:white;padding:20px;margin:20px 0;border-radius:12px}img{max-width:100%}table{border-collapse:collapse}td,th{padding:8px;border:1px solid #ddd}</style>',
           '<h1>MSCL-SS 实验结果</h1><p>训练曲线：每轮结束后在全部训练窗口上评估，原始单位。测试指标：固定最终轮次后统一评估。未设置验证集。</p>',
           '<h2>测试集结果</h2>',df.to_html(index=False,float_format=lambda x:f'{x:.6f}',escape=True)]
    figures=sorted(out.glob('*.png'),key=lambda p:(0 if p.stem=='metrics' else 1 if 'training_metrics' in p.stem else 3 if p.stem.endswith('_loss') else 2,p.name))
    for p in figures:
        parts.append(f'<section><h2>{html.escape(p.stem)}</h2><img loading="lazy" src="figures/{html.escape(p.name,quote=True)}"></section>')
    parts.append('</html>')
    (root/'report.html').write_text('\n'.join(parts),encoding='utf8')
    print('Report:',root/'report.html',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--results',required=True,type=Path);a=p.parse_args();plot_results(a.results)
