"""Paper-style measured/predicted panels from the verified five-seed benchmark."""
from pathlib import Path
import argparse,json,hashlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator,MultipleLocator

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--seed',type=int,default=42,choices=range(42,47));args=parser.parse_args()
    root=Path(__file__).resolve().parent/'results/water_comparison_five_seeds_20261029'
    out=root/'figures';out.mkdir(exist_ok=True)
    methods=['SVR','LSTM','Transformer','TCN','GRU','ExtraTrees','MSCL-SS']
    frames={};audit={}
    for method in methods:
        p=root/method/f'seed_{args.seed}'/'predictions.csv';f=pd.read_csv(p)
        np.testing.assert_array_equal(f.row_index,np.arange(31343,44640))
        if frames:np.testing.assert_allclose(f.truth,next(iter(frames.values())).truth,atol=1e-6,rtol=0)
        assert np.isfinite(f[['truth','prediction']]).all().all()
        frames[method]=f;audit[method]=dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
    plt.rcParams.update({'font.family':'Times New Roman','font.size':7,'axes.linewidth':.65,
        'axes.labelsize':8,'axes.labelweight':'bold','pdf.fonttype':42,'svg.fonttype':'none','path.simplify':False})
    fig,axes=plt.subplots(7,1,figsize=(3.5,9.2))
    fig.subplots_adjust(left=.105,right=.985,bottom=.04,top=.98,hspace=.80)
    values=np.concatenate([f[['truth','prediction']].to_numpy().ravel() for f in frames.values()])
    low=min(-.8,float(values.min())-.1);high=max(4.2,float(values.max())+.1)
    for i,(ax,method) in enumerate(zip(axes,methods)):
        f=frames[method];x=np.arange(1,len(f)+1)
        ax.plot(x,f.truth,color='blue',lw=.48,label='Ground truth')
        ax.plot(x,f.prediction,color='#ff4036',lw=.44,label=method)
        ax.set(xlim=(1,len(f)),ylim=(low,high),xlabel='Samples')
        ax.set_title(f'({chr(97+i)})',fontsize=8,fontweight='bold',pad=4)
        ax.xaxis.set_major_locator(MultipleLocator(3000));ax.yaxis.set_major_locator(MultipleLocator(2))
        ax.xaxis.set_minor_locator(AutoMinorLocator(2));ax.yaxis.set_minor_locator(AutoMinorLocator(2))
        ax.grid(which='major',color='#8989ff',lw=.35,alpha=.7)
        ax.grid(which='minor',color='#8989ff',lw=.3,alpha=.5,linestyle='-.')
        ax.tick_params(labelsize=6.5,length=2,width=.5,pad=1);ax.xaxis.labelpad=1
        leg=ax.legend(loc='upper left',fontsize=6.5,framealpha=1,fancybox=False,edgecolor='#444444',
            borderpad=.2,labelspacing=.08,handlelength=1.8,handletextpad=.45)
        leg.get_frame().set_linewidth(.5)
    stem=f'wushui_comparison_seed{args.seed}'
    for ext in ['png','pdf','svg']:fig.savefig(out/f'{stem}.{ext}',dpi=450)
    plt.close(fig)
    (out/f'{stem}_audit.json').write_text(json.dumps(dict(seed=args.seed,sources=audit,n=13297,
        smoothing=False,downsampling=False,seed_average=False,shared_axis_limits=[low,high]),indent=2),encoding='utf8')
    (out/f'{stem}_caption.tex').write_text(r'\begin{figure}[t]'+'\n'+r'\centering'+'\n'+
        r'\includegraphics[width=\columnwidth]{'+stem+'.pdf}\n'+
        r'\caption{Wastewater test predictions (seed '+str(args.seed)+r'): (a) SVR; (b) LSTM; (c) Transformer; (d) TCN; (e) GRU; (f) ExtraTrees; and (g) MSCL-SS. Blue: measured; red: predicted.}'+'\n'+
        r'\label{fig:water_predictions}'+'\n'+r'\end{figure}',encoding='utf8')
    print(out/f'{stem}.png')

if __name__=='__main__':main()
