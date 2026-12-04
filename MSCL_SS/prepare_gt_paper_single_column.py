"""Assemble audited GT table and matched-endpoint scatter plots for Section IV-B."""
from pathlib import Path
import shutil
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import gt_final_suite as s

def main():
    root=s.b.HOME;out=root/'paper/gt_case/final';figs=out/'figures';figs.mkdir(parents=True,exist_ok=True)
    best=root/'results/gt_history_lr_20261014'
    order=['SVR','LSTM','Transformer','TCN','GRU','ExtraTrees','MSCL-SS']
    table=pd.read_csv(s.OUT/'summary.csv').set_index('method')
    new=pd.read_csv(best/'summary.csv').set_index('method').loc['Selected MSCL-SS']
    table.loc['MSCL-SS']=new;table=table.loc[order];table.to_csv(out/'results.csv')
    frames={}
    for method in order:
        if method=='MSCL-SS':p=best/'full/seed_42/predictions.csv'
        else:p=s.OUT/({'Current-state baseline':'current'}.get(method,method))/'seed_42/predictions.csv'
        f=pd.read_csv(p);assert np.array_equal(f.row_index,np.arange(5234,7411))
        if frames:assert np.allclose(f.truth,next(iter(frames.values())).truth)
        frames[method]=f
    plt.rcParams.update({'font.family':'Times New Roman','font.size':8,'axes.titlesize':8,'axes.labelsize':8,'pdf.fonttype':42,'svg.fonttype':'none'})
    fig=plt.figure(figsize=(3.5,7.25),layout='constrained')
    gs=fig.add_gridspec(4,4)
    axes=[fig.add_subplot(gs[r,j:j+2]) for r in range(3) for j in [0,2]]+[fig.add_subplot(gs[3,1:3])] 
    lo=5*np.floor(min(min(f.truth.min(),f.prediction.min()) for f in frames.values())/5)
    hi=5*np.ceil(max(max(f.truth.max(),f.prediction.max()) for f in frames.values())/5)
    for i,(ax,method) in enumerate(zip(axes,order)):
        f=frames[method];ax.scatter(f.truth,f.prediction,s=3.5,c='#2864B7',alpha=.35,edgecolors='none',rasterized=True)
        ax.plot([lo,hi],[lo,hi],color='#DD5546',lw=.85)
        rmse=s.b.calc(f.truth.to_numpy(),f.prediction.to_numpy())['rmse']
        ax.text(.04,.96,f'RMSE = {rmse:.3f}',transform=ax.transAxes,va='top',fontsize=7,bbox=dict(facecolor='white',alpha=.85,edgecolor='none',pad=1))
        ax.set(title=f'({chr(97+i)}) {method}',xlim=(lo,hi),ylim=(lo,hi),aspect='equal')
        ax.set_xticks([25,75,125]);ax.set_yticks([25,75,125])
        ax.grid(color='#CAD5E5',lw=.4,alpha=.6);ax.tick_params(labelsize=7)
        ax.set_xlabel('Measured NOX',fontsize=7)
        if i in [0,2,4,6]:ax.set_ylabel('Predicted NOX',fontsize=7)
    for ext in ['png','pdf','svg']:fig.savefig(figs/f'gt_scatter_single_column.{ext}',dpi=400)
    plt.close(fig)
    src=best/'process_visualization/composite_style'
    for ext in ['png','pdf','svg']:shutil.copy2(src/f'gt_process_single_column.{ext}',figs/f'gt_process_single_column.{ext}')
    lines=[r'\begin{table}[t]',r'\centering',r'\caption{GT2011 test results over five seeds. RMSE is mean $\pm$ standard deviation; MAE and $R^2$ are means.}',r'\label{tab:gt_comparison}',r'\setlength{\tabcolsep}{3pt}',r'\footnotesize',r'\begin{tabular}{lccc}',r'\toprule',r'Method & RMSE & MAE & $R^2$ \\',r'\midrule']
    for method,r in table.iterrows():
        lines.append(f"{method} & ${r.rmse_mean:.4f}\\pm{r.rmse_std:.4f}$ & {r.mae_mean:.4f} & {r.r2_mean:.4f} \\\\")
    lines += [r'\bottomrule',r'\end{tabular}',r'\end{table}']
    (out/'table.tex').write_text('\n'.join(lines),encoding='utf-8')
    print(out)

if __name__=='__main__':main()
