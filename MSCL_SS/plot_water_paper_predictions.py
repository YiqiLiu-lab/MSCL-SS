"""Matched-endpoint wastewater prediction plots, without smoothing or model selection."""
from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator,MaxNLocator

ROOT=Path(__file__).resolve().parent
SRC=ROOT/'results/water_matched_baselines_20261015'
OUT=ROOT/'paper/water_case/figures'
OUT.mkdir(parents=True,exist_ok=True)
methods=['SVR','LSTM','Transformer','TCN','GRU','ExtraTrees','MSCL-SS']
frames={};sources={}
for name in methods:
    path=SRC/('transformer32_ff64_drop01_window96/transformer_predictions.csv' if name=='Transformer' else f'{name}/predictions.csv')
    if not path.exists():path=SRC/name/'seed_42/predictions.csv'
    frame=pd.read_csv(path)
    assert np.array_equal(frame.row_index,np.arange(31343,44640))
    if frames:np.testing.assert_allclose(frame.truth,next(iter(frames.values())).truth,rtol=0,atol=1e-6)
    assert np.isfinite(frame[['truth','prediction']]).all().all()
    frames[name]=frame
    sources[name]={'path':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}

plt.rcParams.update({'font.family':'Times New Roman','font.size':7,'axes.linewidth':.55,
    'axes.labelsize':8,'axes.labelweight':'bold','pdf.fonttype':42,'svg.fonttype':'none',
    'path.simplify':False})

def draw(stem,count):
    fig,axes=plt.subplots(7,1,figsize=(3.5,9.1))
    fig.subplots_adjust(left=.115,right=.985,bottom=.045,top=.975,hspace=.79)
    values=np.concatenate([f[['truth','prediction']].iloc[:count].to_numpy().ravel() for f in frames.values()])
    lo,hi=values.min(),values.max();pad=(hi-lo)*.07
    for i,(ax,name) in enumerate(zip(axes,methods)):
        f=frames[name].iloc[:count];x=np.arange(1,len(f)+1)
        ax.plot(x,f.truth,color='#0000FF',lw=.55,label='Ground truth',zorder=2)
        ax.plot(x,f.prediction,color='#FF3026',lw=.5,label=name,zorder=3)
        ax.set_xlim(1,count);ax.set_ylim(lo-pad,hi+pad)
        ax.set_title(f'({chr(97+i)})',fontsize=8,fontweight='bold',pad=4)
        ax.set_xlabel('Samples',labelpad=1)
        ax.xaxis.set_major_locator(MaxNLocator(5));ax.yaxis.set_major_locator(MaxNLocator(3))
        ax.xaxis.set_minor_locator(AutoMinorLocator(2));ax.yaxis.set_minor_locator(AutoMinorLocator(2))
        ax.grid(which='major',color='#7373FF',alpha=.65,linewidth=.35)
        ax.grid(which='minor',color='#7373FF',alpha=.45,linestyle='-.',linewidth=.3)
        ax.tick_params(length=2,width=.5,pad=1,labelsize=6.5)
        leg=ax.legend(loc='upper left',fontsize=6,framealpha=1,fancybox=False,edgecolor='#333333',
                      borderpad=.25,labelspacing=.15,handlelength=2,handletextpad=.5)
        leg.get_frame().set_linewidth(.5)
    for ext in ['png','pdf','svg']:fig.savefig(OUT/f'{stem}.{ext}',dpi=450)
    plt.close(fig)

draw('water1',13297)
draw('water1_detail',720)
(OUT/'audit.json').write_text(json.dumps({'seed':42,'sources':sources,'common_endpoints':13297,
 'transformer':{'hidden':32,'feedforward':64,'dropout':.1,'window':96},
 'MSCL-SS':'v2 joint fine-tuning, not frozen five-seed ablation',
 'water1':'All13297 test endpoints; no smoothing or downsampling',
 'water1_detail':'First720 consecutive test endpoints (one day at2min intervals), chosen by position not error',
 'axes':'Identical limits across methods within each figure'},indent=2),encoding='utf8')
print(OUT)
