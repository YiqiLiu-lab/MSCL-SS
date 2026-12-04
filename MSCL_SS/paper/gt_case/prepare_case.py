from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
FIG = OUT / 'figures'
FIG.mkdir(exist_ok=True)
runs = ROOT / 'outputs/segment_contrast/runs'
current = pd.read_csv(runs / 'gt_five_seed_ablation_v1/seed_42/current_only/predictions.csv')
full = pd.read_csv(runs / 'gt_five_seed_ablation_v1/seed_42/full/predictions.csv')
assert np.array_equal(current.row_index, full.row_index)
assert np.allclose(current.truth, full.truth)
def metrics(f):
    e = f.prediction.to_numpy() - f.truth.to_numpy()
    return dict(RMSE=float(np.sqrt(np.mean(e**2))), MAE=float(np.mean(abs(e))),
                R2=float(1-np.sum(e**2)/np.sum((f.truth-f.truth.mean())**2)))
rows = []
old = runs / 'gt2011_7030_comparison_s42_e40_v1'
for name in ['LSTM', 'Transformer', 'TCN', 'MSACNN', 'iTransformer', 'PatchTST']:
    f = pd.read_csv(old / f'InduTS_{name}_test_predictions.csv')
    assert np.array_equal(f.row_index, full.row_index)
    assert np.allclose(f.truth, full.truth)
    rows.append(dict(Method=name, Seed=42, Maximum_window=24, **metrics(f), Source=str(old)))
rows.append(dict(Method='MSCL-SS', Seed=42, Maximum_window=48, **metrics(full), Source=str(runs/'gt_five_seed_ablation_v1/seed_42/full')))
pd.DataFrame(rows).to_csv(OUT/'comparison_exploratory.csv', index=False)
delta = full.prediction.to_numpy()-current.prediction.to_numpy()
remaining = full.truth.to_numpy()-current.prediction.to_numpy()
diag = dict(seed=42, test_samples=len(full), current=metrics(current), full=metrics(full),
    mean_absolute_history_output=float(np.mean(abs(delta))),
    fraction_absolute_error_improved=float(np.mean(abs(remaining-delta)<abs(remaining))),
    note='Output decomposition, not physical or causal attribution. Baseline comparisons use archived, unequal training/window configurations.')
(OUT/'diagnostics.json').write_text(json.dumps(diag,indent=2),encoding='utf-8')
plt.rcParams.update({'font.family':'Times New Roman','font.size':10,'svg.fonttype':'none'})
x=np.arange(1,len(full)+1)
fig,axes=plt.subplots(2,1,figsize=(7.1,4.8),sharex=True)
axes[0].plot(x,full.truth,color='blue',lw=.75,label='Ground truth')
axes[0].plot(x,full.prediction,color='#ed342b',lw=.7,label='MSCL-SS')
axes[0].set_ylabel('NOX')
axes[0].set_title('(a) Quality prediction',fontsize=11)
axes[1].plot(x,remaining,color='#858585',lw=.7,label='Remaining baseline error')
axes[1].plot(x,delta,color='#ed342b',lw=.85,label='Historical output')
axes[1].axhline(0,color='black',lw=.5)
axes[1].set(xlabel='Test samples',ylabel='NOX difference')
axes[1].set_title('(b) Current-state and historical contributions',fontsize=11)
for ax in axes:
    ax.legend(loc='upper left',ncol=2,fontsize=9,framealpha=.95)
    ax.grid(alpha=.2)
    ax.set_xlim(1,len(full))
fig.tight_layout()
fig.savefig(FIG/'gt_history_contribution.png',dpi=300,bbox_inches='tight')
fig.savefig(FIG/'gt_history_contribution.svg',bbox_inches='tight')
print(json.dumps(diag,indent=2))
print(pd.DataFrame(rows).drop(columns='Source').to_string(index=False))
