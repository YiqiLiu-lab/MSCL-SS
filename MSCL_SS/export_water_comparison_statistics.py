"""Export paired seed uncertainty, including simultaneous confidence intervals."""
import itertools
import numpy as np
import pandas as pd
from scipy.stats import t
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from run_water_comparison_five_seeds import OUT,METHODS

def main():
    df=pd.read_csv(OUT/'metrics.csv');rows=[]
    for metric in ['rmse','mae','r2']:
        pivot=df.pivot(index='seed',columns='method',values=metric)
        for method in METHODS[:-1]:
            diff=pivot[method]-pivot['MSCL-SS']
            if metric=='r2':diff=-diff
            mean=diff.mean();se=diff.std(ddof=1)/np.sqrt(5)
            half=t.ppf(.975,4)*se
            simultaneous=t.ppf(1-.05/(2*6),4)*se
            vals=diff.to_numpy();signs=np.array(list(itertools.product([-1,1],repeat=5)))
            p=float(np.mean(np.abs((signs*vals).mean(1))>=abs(mean)-1e-14))
            rows.append(dict(metric=metric,method=method,mean_advantage=mean,ci95_low=mean-half,ci95_high=mean+half,
                simultaneous95_low=mean-simultaneous,simultaneous95_high=mean+simultaneous,
                exact_signflip_p=p,full_better_seeds=int((diff>0).sum())))
    results=pd.DataFrame(rows)
    # Holm adjustment separately within each metric's six comparisons.
    for metric in ['rmse','mae','r2']:
        ix=results.index[results.metric==metric];order=results.loc[ix].sort_values('exact_signflip_p').index
        adjusted=np.minimum(1,np.maximum.accumulate(results.loc[order,'exact_signflip_p'].to_numpy()*np.arange(6,0,-1)))
        results.loc[order,'holm_p']=adjusted
    results.to_csv(OUT/'paired_statistics.csv',index=False)
    summary=pd.read_csv(OUT/'summary.csv').set_index('method')
    plt.rcParams.update({'font.family':'Times New Roman','font.size':9})
    fig,ax=plt.subplots(figsize=(7,2.7));ax.axis('off')
    cells=[[m]+[f'{summary.loc[m,k+"_mean"]:.4f} ± {summary.loc[m,k+"_std"]:.4f}' for k in ['rmse','mae','r2']] for m in METHODS]
    table=ax.table(cellText=cells,colLabels=['Method','RMSE','MAE',r'$R^2$'],loc='center',cellLoc='center',colWidths=[.24,.26,.25,.25])
    table.auto_set_font_size(False);table.set_fontsize(9);table.scale(1,1.5)
    for (r,c),cell in table.get_celld().items():
        cell.visible_edges='B' if r==len(METHODS) else ('TB' if r==0 else '')
        if c==0:cell.get_text().set_ha('left')
    fig.savefig(OUT/'table.png',dpi=300,bbox_inches='tight');fig.savefig(OUT/'table.pdf',bbox_inches='tight');plt.close(fig)
    note=('Positive paired differences favor MSCL-SS. Student-t intervals use five seed-level differences (df=4); '
          'simultaneous intervals use Bonferroni adjustment across six methods within each metric. '
          'Exact two-sided sign-flip tests enumerate all32 sign patterns and Holm-adjust within each metric. '
          'With five nonzero pairs the smallest attainable two-sided exact p is0.0625; these experiments cannot '
          'establish p<0.05 using that test. Approximate t intervals assume approximately normal seed-level differences. '
          'Seeds quantify training randomness on a fixed, previously explored test period, not uncertainty over future industrial conditions.')
    (OUT/'statistics_notes.txt').write_text(note,encoding='utf8')
    with (OUT/'report.html').open('a',encoding='utf8') as f:f.write('<h2>Additional uncertainty analysis</h2><p>'+note+'</p>'+results.to_html(index=False,float_format=lambda x:f'{x:.6f}'))
    print(results.to_string(index=False))

if __name__=='__main__':main()
