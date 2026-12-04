"""Whole-test prediction comparison and actual learned intermediate states."""
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE=Path(__file__).resolve().parent
HOME=HERE.parents[1];ROOT=HOME.parent
sys.path.insert(0,str(HOME));sys.path.insert(0,str(HOME/'core'))
from multiscale_model import MultiScaleSegmentTransformer
BENCH=HOME/'results/gt_strong_baselines_20261012'
ARCH=ROOT/'outputs/segment_contrast/runs/gt_five_seed_ablation_v1/seed_42/full'
FIG=HERE/'figures';FIG.mkdir(exist_ok=True)
torch.set_num_threads(1)
ck=torch.load(ARCH/'full/model.pt',map_location='cpu',weights_only=True)
model=MultiScaleSegmentTransformer(**ck['model_config'])
model.load_state_dict(ck['state_dict']);model.eval()
raw=pd.read_csv('C:/Users/creator/Downloads/pp_gas_emission/gt_2011.csv')
reference=pd.read_csv(ARCH/'predictions.csv');ids=reference.row_index.to_numpy()
x=torch.tensor(raw[ck['features']].to_numpy(dtype='float32'))
x=(x-torch.tensor(ck['mean'][:-1]))/torch.tensor(ck['std'][:-1])
windows=torch.stack([x[t-47:t+1] for t in ids])
states={k:[] for k in ['prediction','scale_weights','scale_lengths','history_correction','anchor_prediction']}
with torch.no_grad():
    for batch in windows.split(128):
        output=model(batch,adaptive=ck['adaptive'])
        for k in states:states[k].append(output[k].numpy())
states={k:np.concatenate(v) for k,v in states.items()}
p=states['prediction']*ck['std'][-1]+ck['mean'][-1]
err=float(np.max(abs(p-reference.prediction.to_numpy())))
assert err<2e-4,err
assert np.allclose(states['scale_weights'].sum(1),1,atol=1e-6)
scales=np.array(ck['model_config']['scales'])
assert np.allclose(states['scale_lengths'].sum(2),scales[None],atol=1e-4)
pd.DataFrame(dict(row_index=ids,**{f'weight_{s}':states['scale_weights'][:,j] for j,s in enumerate(scales)},
    **{f'length_{s}_segment_{k+1}':states['scale_lengths'][:,j,k] for j,s in enumerate(scales) for k in range(3)})).to_csv(HERE/'intermediate_states_seed42.csv',index=False)
stats={'seed':42,'prediction_reproduction_max_abs_error':err,
    'weight_mean':states['scale_weights'].mean(0).tolist(),'weight_std':states['scale_weights'].std(0).tolist(),
    'length_mean':states['scale_lengths'].mean(0).tolist(),'length_std':states['scale_lengths'].std(0).tolist(),
    'scales':scales.tolist(),'note':'Learned weights and boundaries are computational states, not physical influence or identified process-stage boundaries.'}
(HERE/'intermediate_state_audit.json').write_text(json.dumps(stats,indent=2),encoding='utf-8')
plt.rcParams.update({'font.family':'Times New Roman','font.size':10,'svg.fonttype':'none'})
xs=np.arange(1,len(ids)+1)
fig,axes=plt.subplots(2,1,figsize=(7.2,4.8),sharex=True)
colors=['#2b78ad','#ee8d32','#579d55']
for j,s in enumerate(scales):axes[0].plot(xs,states['scale_weights'][:,j],lw=.8,color=colors[j],label=f'Scale {s}')
axes[0].set(ylabel='Fusion weight',title='(a) Scale weights',ylim=(0,1))
axes[0].legend(loc='upper right',ncol=3,fontsize=9)
end=np.cumsum(states['scale_lengths'][:,-1],1)-scales[-1]
start=np.full(len(ids),-scales[-1])
for k in range(3):
    axes[1].fill_between(xs,start,end[:,k],color=colors[k],alpha=.6,label=f'Segment {k+1}')
    if k<2:axes[1].plot(xs,end[:,k],lw=.65,color='#333333')
    start=end[:,k]
for b in [-32,-16]:axes[1].axhline(b,color='black',ls='--',lw=.65)
axes[1].set(ylabel='Offset from window end',xlabel='Test samples',title='(b) Learned segmentation of the longest window',ylim=(-48,0))
axes[1].legend(loc='lower right',ncol=3,fontsize=8)
for ax in axes:ax.set_xlim(1,len(ids));ax.grid(alpha=.15)
fig.tight_layout()
for ext in ['png','svg']:fig.savefig(FIG/f'gt_intermediate_states.{ext}',dpi=300,bbox_inches='tight')
plt.close(fig)

methods=['MLP','SVR','ExtraTrees','GRU','Transformer','MSCL-SS']
frames={m:reference if m=='MSCL-SS' else pd.read_csv(BENCH/m/'seed_42/predictions.csv') for m in methods}
low=np.floor(min(min(f.truth.min(),f.prediction.min()) for f in frames.values())/10)*10
high=np.ceil(max(max(f.truth.max(),f.prediction.max()) for f in frames.values())/10)*10
fig,axes=plt.subplots(len(methods),1,figsize=(7.2,11.8),sharex=True,sharey=True)
for k,(ax,m) in enumerate(zip(axes,methods)):
    f=frames[m]
    assert np.array_equal(f.row_index,ids) and np.allclose(f.truth,reference.truth)
    ax.plot(xs,f.truth,color='blue',lw=.7,label='Ground truth')
    ax.plot(xs,f.prediction,color='#ed342b',lw=.7,label=m)
    ax.set_title(f'({chr(97+k)})',fontsize=12,pad=3)
    ax.legend(loc='upper left',ncol=2,fontsize=9)
    ax.set(ylabel='NOX',xlim=(1,len(ids)),ylim=(low,high));ax.grid(alpha=.2)
axes[-1].set_xlabel('Test samples');fig.tight_layout(h_pad=.7)
for ext in ['png','svg']:fig.savefig(FIG/f'gt_prediction_comparison.{ext}',dpi=300,bbox_inches='tight')
plt.close(fig)
print(json.dumps(stats,indent=2))
