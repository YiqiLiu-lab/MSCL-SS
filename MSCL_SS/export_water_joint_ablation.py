"""Export finished matched five-seed results without altering training or selection."""
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT=Path(__file__).resolve().parent/'results/water_joint_five_seeds_20261027'
LABELS={'current_only':'Current state only','no_contrast':'w/o contrastive losses',
        'no_auxiliary':'w/o auxiliary losses','full':'Full MSCL-SS'}

def main():
    df=pd.read_csv(OUT/'metrics.csv')
    assert len(df)==20 and set(df.seed)==set(range(42,47))
    s=pd.read_csv(OUT/'summary.csv',index_col=0)
    lines=[r'\begin{table}[t]',r'\caption{Wastewater ablation results over five matched seeds. Historical variants share the same 40-epoch training and 20-epoch joint fine-tuning protocol. RMSE is mean $\pm$ standard deviation; MAE and $R^2$ are means.}',
           r'\label{tab:water_ablation}',r'\centering',r'\footnotesize',r'\setlength{\tabcolsep}{3pt}',r'\begin{tabular}{lccc}',r'\toprule',r'Configuration & RMSE & MAE & $R^2$ \\',r'\midrule']
    for group,label in LABELS.items():
        r=s.loc[group]
        lines.append(f"{label} & ${r.RMSE_mean:.4f} \\pm {r.RMSE_std:.4f}$ & {r.MAE_mean:.4f} & {r.R2_mean:.4f} " + r"\\")
    lines += [r'\bottomrule',r'\end{tabular}',r'\end{table}']
    (OUT/'table.tex').write_text('\n'.join(lines),encoding='utf8')
    plt.rcParams.update({'font.family':'Times New Roman','font.size':8,'pdf.fonttype':42})
    fig,ax=plt.subplots(figsize=(4.5,1.55));ax.axis('off')
    cells=[]
    for group,label in LABELS.items():
        r=s.loc[group]
        cells.append([label,f'{r.RMSE_mean:.4f} ± {r.RMSE_std:.4f}',f'{r.MAE_mean:.4f}',f'{r.R2_mean:.4f}'])
    t=ax.table(cellText=cells,colLabels=['Configuration','RMSE','MAE',r'$R^2$'],cellLoc='center',
               colWidths=[.42,.29,.145,.145],bbox=[0,.08,1,.84])
    t.auto_set_font_size(False);t.set_fontsize(8)
    for (i,j),cell in t.get_celld().items():
        cell.set_facecolor('white');cell.visible_edges=''
        if j==0:cell.set_text_props(ha='left')
        if i==0:cell.visible_edges='TB';cell.set_linewidth(.7)
        if i==len(cells):cell.visible_edges='B';cell.set_linewidth(.7)
    for col,key in [(1,'RMSE_mean'),(2,'MAE_mean'),(3,'R2_mean')]:
        best=s[key].idxmax() if col==3 else s[key].idxmin()
        t[list(LABELS).index(best)+1,col].set_text_props(fontweight='bold')
    for ext in ['png','pdf']:fig.savefig(OUT/f'table.{ext}',dpi=400,bbox_inches='tight',pad_inches=.03)
    plt.close(fig)
    print(s.to_string())

if __name__=='__main__':main()
