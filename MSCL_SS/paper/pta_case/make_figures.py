from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / 'figures'
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({'font.family': 'DejaVu Serif', 'font.size': 9,
                     'pdf.fonttype': 42, 'ps.fonttype': 42})
methods = [('full', 'MSCL-SS'), ('TCN', 'TCN'), ('MSACNN', 'MSACNN'),
           ('DLinear', 'DLinear'), ('PatchTST', 'PatchTST')]
fig, axes = plt.subplots(3, 2, figsize=(7.2, 6.2), sharex=True, sharey=True)
reference = None
for ax, (key, label) in zip(axes.flat, methods):
    data = pd.read_csv(ROOT / 'results/library_pta_s43/seed_43' / key / 'predictions.csv')
    if reference is None:
        reference = data
    else:
        assert np.array_equal(data.row_index, reference.row_index)
        assert np.allclose(data.truth, reference.truth)
    t = np.arange(1, len(data) + 1)
    ax.plot(t, data.truth, color='black', lw=1, label='Measured')
    ax.plot(t, data.prediction, color='#2676a8', lw=1, ls='--', label='Predicted')
    ax.set_title(label)
    ax.set_xlabel('Test sample index')
    ax.set_ylabel('Target (original units)')
    ax.grid(alpha=.18)
axes[0, 0].legend(fontsize=8)
axes.flat[-1].axis('off')
fig.tight_layout()
for ext in ['pdf', 'png']:
    fig.savefig(OUT / f'pta_predictions.{ext}', dpi=220, bbox_inches='tight')
plt.close(fig)

data = pd.read_csv(ROOT / 'examples/pta/rmse_by_seed.csv').set_index('group')
seeds = ['42', '43', '44', '45', '46']
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1))
for key, label, marker in [('current_only', 'Current only', 's'), ('full', 'MSCL-SS', 'o'), ('no_contrast', 'No CL', '^')]:
    axes[0].plot(range(5), data.loc[key, seeds].astype(float), marker=marker, label=label, lw=1)
axes[0].set_xticks(range(5), seeds)
axes[0].set_xlabel('Random seed')
axes[0].set_ylabel('Test RMSE')
axes[0].legend(fontsize=8)
keys = ['fixed_segments', 'no_dynamic_compatibility', 'no_contrast', 'no_contrast_no_alignment', 'no_auxiliary_losses']
labels = ['Fixed segments', 'No window dyn.', 'No CL', 'No CL / align.', 'No auxiliary']
for idx, key in enumerate(keys):
    delta = (data.loc[key, seeds] - data.loc['full', seeds]).astype(float).to_numpy()
    axes[1].scatter(delta, idx + np.linspace(-.12, .12, 5), s=16, color='#2676a8', alpha=.8)
    axes[1].scatter([delta.mean()], [idx], marker='D', color='#bb4025', s=24, zorder=3)
axes[1].axvline(0, color='black', lw=.8)
axes[1].set_yticks(range(len(keys)), labels)
axes[1].invert_yaxis()
axes[1].set_xlabel('RMSE difference (ablation minus full)')
for ax in axes:
    ax.grid(alpha=.18)
fig.tight_layout()
for ext in ['pdf', 'png']:
    fig.savefig(OUT / f'pta_ablation.{ext}', dpi=220, bbox_inches='tight')
plt.close(fig)
print(OUT)
