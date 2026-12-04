"""Plot all predeclared bound sensitivity runs without smoothing."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from run_water_bound_sensitivity import OUT

def main():
    frames={f:pd.read_csv(OUT/f'bound_{f:g}/predictions.csv') for f in [1,1.5,2]}
    plt.rcParams.update({'font.family':'Times New Roman','font.size':9,'pdf.fonttype':42,'path.simplify':False})
    fig,axes=plt.subplots(3,1,figsize=(7,6),sharex=True)
    styles={1:('#e6332a','Original bound'),1.5:('#009e73','1.5x bound'),2:('#a855a0','2x bound')}
    for factor in frames:
        f=frames[factor].query('7000 <= sample <= 8500');color,label=styles[factor]
        if factor==1:axes[0].plot(f['sample'],f.truth,color='blue',lw=.8,label='Ground truth')
        axes[0].plot(f['sample'],f.prediction,color=color,lw=.7,label=label)
        axes[1].plot(f['sample'],f.correction,color=color,lw=.7,label=label)
        axes[2].plot(f['sample'],f.prediction-f.truth,color=color,lw=.7,label=label)
    for ax in axes:
        ax.set_xlim(7000,8500);ax.grid(color='#dddddd',lw=.5);ax.legend(fontsize=7,ncol=2)
    axes[0].set_ylabel('Phosphate (mg/L)');axes[0].set_title('(a) Measured and predicted concentrations')
    axes[1].set_ylabel('Contribution (mg/L)');axes[1].set_title('(b) Learned history contribution')
    axes[2].set_ylabel('Error (mg/L)');axes[2].set_title('(c) Prediction errors');axes[2].set_xlabel('Test sample')
    axes[2].axhline(0,color='black',lw=.5)
    fig.tight_layout()
    for ext in ['png','pdf']:fig.savefig(OUT/f'bound_comparison.{ext}',dpi=300)
    plt.close(fig)
    with (OUT/'report.html').open('a',encoding='utf8') as file:file.write('<img src="bound_comparison.png" style="max-width:100%">')

if __name__=='__main__':main()
