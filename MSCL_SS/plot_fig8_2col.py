"""Generate 2-column (4x2 with (g) MSCL-SS centered) wushui_2col.png / .pdf in exact original colors."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.ticker import AutoMinorLocator, MaxNLocator

HOME = Path(__file__).resolve().parent
OLD = HOME / 'results/water_comparison_five_seeds_20261029'
NEW = HOME / 'results/water_final_suite_gpu_20261203'
OUT = NEW / 'figures'
OUT.mkdir(parents=True, exist_ok=True)

methods = ['SVR', 'LSTM', 'Transformer', 'TCN', 'GRU', 'ExtraTrees', 'MSCL-SS']
frames = {}
for name in methods:
    path = NEW / 'predictions/full/seed_42.csv' if name == 'MSCL-SS' else OLD / name / 'seed_42/predictions.csv'
    frames[name] = pd.read_csv(path)

plt.rcParams.update({
    'font.family': 'Times New Roman', 'font.size': 7.5, 'axes.linewidth': 0.55,
    'axes.labelsize': 8, 'axes.labelweight': 'bold', 'pdf.fonttype': 42,
    'svg.fonttype': 'none', 'path.simplify': False,
})

count = 13297
values = np.concatenate([f[['truth', 'prediction']].iloc[:count].to_numpy().ravel() for f in frames.values()])
lo, hi = values.min(), values.max()
pad = (hi - lo) * 0.07

# 4 rows x 4 grid columns: rows 0..2 take cols [0:2] and [2:4]; row 3 centers (g) in cols [1:3]
fig = plt.figure(figsize=(7.1, 5.6))
gs = GridSpec(4, 4, figure=fig, left=0.055, right=0.99, bottom=0.065, top=0.965, hspace=0.58, wspace=0.22)
slots = [
    gs[0, 0:2], gs[0, 2:4],
    gs[1, 0:2], gs[1, 2:4],
    gs[2, 0:2], gs[2, 2:4],
    gs[3, 1:3],
]

for i, (slot, name) in enumerate(zip(slots, methods)):
    ax = fig.add_subplot(slot)
    f = frames[name].iloc[:count]
    x = np.arange(1, len(f) + 1)
    ax.plot(x, f.truth, color='#0000FF', lw=0.50, label='Ground truth', zorder=2)
    ax.plot(x, f.prediction, color='#FF3026', lw=0.45, label=name, zorder=3)
    ax.set_xlim(1, count)
    ax.set_ylim(lo - pad, hi + pad)
    ax.set_title(f'({chr(97+i)})', fontsize=8.5, fontweight='bold', pad=3)
    ax.set_xlabel('Samples', fontsize=8, fontweight='bold', labelpad=1.5)
    ax.xaxis.set_major_locator(MaxNLocator(5))
    ax.yaxis.set_major_locator(MaxNLocator(3))
    ax.xaxis.set_minor_locator(AutoMinorLocator(2))
    ax.yaxis.set_minor_locator(AutoMinorLocator(2))
    ax.grid(which='major', color='#7373FF', alpha=0.65, linewidth=0.35)
    ax.grid(which='minor', color='#7373FF', alpha=0.45, linestyle='-.', linewidth=0.3)
    ax.tick_params(length=2, width=0.5, pad=1.5, labelsize=7)
    leg = ax.legend(loc='upper left', fontsize=6.5, framealpha=1, fancybox=False, edgecolor='#333333',
                    borderpad=0.25, labelspacing=0.15, handlelength=2, handletextpad=0.5)
    leg.get_frame().set_linewidth(0.5)

for ext in ['png', 'pdf']:
    fig.savefig(OUT / f'wushui_2col.{ext}', dpi=450)
fig.savefig(OUT / 'fig8_2col_preview.png', dpi=180)
plt.close(fig)
print('Saved exact-style wushui_2col.png and wushui_2col.pdf!')
