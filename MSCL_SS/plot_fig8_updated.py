"""Generate updated wushui.png / wushui.pdf using the exact original paper plotting style."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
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
    frame = pd.read_csv(path)
    assert np.array_equal(frame.row_index, np.arange(31343, 44640))
    if frames:
        np.testing.assert_allclose(frame.truth, next(iter(frames.values())).truth, rtol=0, atol=1e-5)
    frames[name] = frame

plt.rcParams.update({
    'font.family': 'Times New Roman', 'font.size': 7, 'axes.linewidth': 0.55,
    'axes.labelsize': 8, 'axes.labelweight': 'bold', 'pdf.fonttype': 42,
    'svg.fonttype': 'none', 'path.simplify': False,
})

fig, axes = plt.subplots(7, 1, figsize=(3.5, 9.1))
fig.subplots_adjust(left=0.115, right=0.985, bottom=0.045, top=0.975, hspace=0.79)
count = 13297
values = np.concatenate([f[['truth', 'prediction']].iloc[:count].to_numpy().ravel() for f in frames.values()])
lo, hi = values.min(), values.max()
pad = (hi - lo) * 0.07

for i, (ax, name) in enumerate(zip(axes, methods)):
    f = frames[name].iloc[:count]
    x = np.arange(1, len(f) + 1)
    ax.plot(x, f.truth, color='#0000FF', lw=0.55, label='Ground truth', zorder=2)
    ax.plot(x, f.prediction, color='#FF3026', lw=0.5, label=name, zorder=3)
    ax.set_xlim(1, count)
    ax.set_ylim(lo - pad, hi + pad)
    ax.set_title(f'({chr(97+i)})', fontsize=8, fontweight='bold', pad=4)
    ax.set_xlabel('Samples', labelpad=1)
    ax.xaxis.set_major_locator(MaxNLocator(5))
    ax.yaxis.set_major_locator(MaxNLocator(3))
    ax.xaxis.set_minor_locator(AutoMinorLocator(2))
    ax.yaxis.set_minor_locator(AutoMinorLocator(2))
    ax.grid(which='major', color='#7373FF', alpha=0.65, linewidth=0.35)
    ax.grid(which='minor', color='#7373FF', alpha=0.45, linestyle='-.', linewidth=0.3)
    ax.tick_params(length=2, width=0.5, pad=1, labelsize=6.5)
    leg = ax.legend(loc='upper left', fontsize=6, framealpha=1, fancybox=False, edgecolor='#333333',
                    borderpad=0.25, labelspacing=0.15, handlelength=2, handletextpad=0.5)
    leg.get_frame().set_linewidth(0.5)

for ext in ['png', 'pdf']:
    fig.savefig(OUT / f'wushui.{ext}', dpi=450)
fig.savefig(OUT / 'fig8_preview.png', dpi=180)
plt.close(fig)
print('Saved exact-style wushui.png and wushui.pdf!')
