"""Complementary views of retained GT model states, using all test endpoints."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

ROOT=Path(__file__).resolve().parent/'results/gt_history_lr_20261014/process_visualization'
OUT=ROOT/'composite_style'

def main(single=False):
    OUT.mkdir(exist_ok=True)
    d=pd.read_csv(ROOT/'states_seed42.csv');n=len(d);x=np.arange(1,n+1)
    colors=['#2864B7','#DD5546','#D59A27']
    plt.rcParams.update({'font.family':'Times New Roman','font.size':8,'axes.titlesize':9,'axes.labelsize':8,'xtick.labelsize':7.5,'ytick.labelsize':7.5,'pdf.fonttype':42,'svg.fonttype':'none','axes.linewidth':.7})
    fig=plt.figure(figsize=(3.5,6.6) if single else (7.16,4.65),layout='constrained')
    fig.set_constrained_layout_pads(w_pad=.04,h_pad=.06)
    if single:
        gs=fig.add_gridspec(3,1,height_ratios=[1,1.05,1.15],hspace=.09)
        slots=[gs[0,0],gs[1,0],gs[2,0]]
    else:
        gs=fig.add_gridspec(2,2,height_ratios=[1,1.1],width_ratios=[1.05,1],hspace=.12,wspace=.08)
        slots=[gs[0,:],gs[1,0],gs[1,1]]
    ax=fig.add_subplot(slots[0])
    for j,l in enumerate([12,24,48]):
        ax.plot(x,d[f'weight_{l}'],lw=.8,color=colors[j],label=f'{l} steps')
    ax.set(xlim=(1,n),ylim=(.19,.53),xlabel='Test sample',ylabel='Fusion weight')
    ax.set_title('(a) Adaptive scale weights',loc='left',fontweight='bold',pad=8)
    ax.legend(loc='upper center',ncol=3,frameon=False,bbox_to_anchor=(.5,1.015),fontsize=8)
    ax.grid(axis='y',color='#CCD4DD',lw=.55,alpha=.8)
    ax.spines[['top','right']].set_visible(False)
    # Show exact learned durations relative to equal partition, without smoothing.
    ax=fig.add_subplot(slots[1]);lengths=d[[f'length_48_{k}' for k in [1,2,3]]].to_numpy()
    delta=(lengths-16).T
    limit=float(np.ceil(np.abs(delta).max()))
    im=ax.imshow(delta,aspect='auto',interpolation='nearest',cmap='RdBu_r',norm=TwoSlopeNorm(vmin=-limit,vcenter=0,vmax=limit),extent=[.5,n+.5,3.5,.5])
    ax.set(yticks=[1,2,3],yticklabels=['Earlier','Middle','Recent'],xlabel='Test sample',ylabel='Segment position')
    ax.set_title('(b) Segment-length deviations',loc='left',fontweight='bold',fontsize=8.5,pad=8)
    cb=fig.colorbar(im,ax=ax,orientation='horizontal',pad=.15,shrink=.94,aspect=28)
    cb.set_label('Length deviation from 16 steps',fontsize=8)
    # Fixed quartile positions, not chosen for visually favorable model behavior.
    ax=fig.add_subplot(slots[2]);indices=np.array([round((n-1)*q) for q in [.25,.5,.75]])
    ys=[2.5,1.5,.5]
    for idx,y in zip(indices,ys):
        values=lengths[idx];left=0.
        for k,v in enumerate(values):
            ax.barh(y,v,left=left,height=.40,color=colors[k],edgecolor='white',linewidth=1.2)
            ax.text(left+v/2,y,f'{v:.1f}',ha='center',va='center',color='white',fontweight='bold',fontsize=8.5)
            left+=v
        ax.text(0,y+.31,f'Sample {idx+1}',fontsize=8,color='#414B58')
    for boundary in [16,32]:ax.axvline(boundary,color='#5C6670',lw=.8,ls=(0,(3,3)),zorder=0)
    ax.set(xlim=(0,48),ylim=(0,3.2),xticks=[0,16,32,48],yticks=[],xlabel='Position in 48-step window')
    ax.set_title('(c) Learned window partitions',loc='left',fontweight='bold',fontsize=8.5,pad=8)
    ax.spines[['top','right','left']].set_visible(False)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(facecolor=c,label=l) for c,l in zip(colors,['Earlier','Middle','Recent'])],loc='upper center',bbox_to_anchor=(.5,-.2),ncol=3,frameon=False,fontsize=8,columnspacing=1)
    stem='gt_process_single_column' if single else 'gt_process_two_column'
    for ext in ['png','pdf','svg']:fig.savefig(OUT/f'{stem}.{ext}',dpi=450)
    plt.close(fig)
    pd.DataFrame({'sample':indices+1,**{f'length_{k+1}':lengths[indices,k] for k in range(3)}}).to_csv(OUT/'example_windows.csv',index=False)
    (OUT/'caption.txt').write_text('Internal states of MSCL-SS on the GT2011 test sequence (seed 42). (a) Adaptive fusion weights for the three historical scales. (b) Learned segment lengths in the 48-step window relative to equal-length segmentation; red and blue indicate longer and shorter segments, respectively. (c) Segment layouts at the 25%, 50%, and 75% positions of the test sequence; numbers denote learned durations and dashed lines mark equal-length boundaries. These computational partitions are not identified physical process stages. All test samples are retained and no smoothing is applied.',encoding='utf-8')
    print(OUT)

if __name__=='__main__':
    main(False)
    main(True)
