"""PTA prediction curves in vertically stacked journal-style panels."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / 'figures'
OUT.mkdir(parents=True, exist_ok=True)
SEED = 43
METHODS = [('svr', 'SVR'), ('lstm', 'LSTM'),
           ('Transformer', 'Transformer'), ('TCN', 'TCN'),
           ('current_only', 'Current-state baseline'), ('full', 'MSCL-SS')]
plt.rcParams.update({'font.family': 'serif',
                     'font.serif': ['Times New Roman', 'DejaVu Serif'],
                     'font.size': 10, 'font.weight': 'bold',
                     'axes.labelweight': 'bold', 'axes.titleweight': 'bold',
                     'pdf.fonttype': 42, 'ps.fonttype': 42})
frames = []
for key, label in METHODS:
    run = ('pta_library_transformer_five_seed_20261012' if key == 'Transformer'
           else 'pta_reviewed_five_seed_20261012_s43')
    if key == 'full':
        run = 'pta_lr0002_s43_20261012'
    frame = pd.read_csv(ROOT / 'results' / run / f'seed_{SEED}' / key / 'predictions.csv')
    if frames:
        assert np.array_equal(frame.row_index, frames[0].row_index)
        np.testing.assert_allclose(frame.truth, frames[0].truth)
    frames.append(frame)
values = np.concatenate([f[['truth','prediction']].to_numpy().ravel() for f in frames])
low = np.floor((values.min() - .08) * 4) / 4
high = np.ceil((values.max() + .08) * 4) / 4
fig, axes = plt.subplots(len(METHODS), 1, figsize=(7.2, 12.3))
for i, (ax, (_, label), frame) in enumerate(zip(axes, METHODS, frames)):
    x = np.arange(1, len(frame) + 1)
    ax.plot(x, frame.truth, color='blue', lw=1.35, label='Ground truth')
    ax.plot(x, frame.prediction, color='red', lw=1.25, label=label)
    ax.set_xlim(0, len(frame) + 1)
    ax.set_ylim(low, high)
    ax.xaxis.set_major_locator(MultipleLocator(10))
    ax.xaxis.set_minor_locator(MultipleLocator(5))
    ax.yaxis.set_major_locator(MultipleLocator(.5))
    ax.yaxis.set_minor_locator(MultipleLocator(.25))
    ax.set_axisbelow(True)
    ax.grid(which='major', color='blue', lw=.38, alpha=.7)
    ax.grid(which='minor', color='blue', lw=.32, ls='-.', alpha=.55)
    ax.set_title(f'({chr(97+i)})', pad=9, fontsize=12)
    ax.set_xlabel('Samples', fontsize=13, labelpad=2)
    leg=ax.legend(loc='upper left', framealpha=1, fancybox=False,
                  edgecolor='black', fontsize=9, borderpad=.3,
                  labelspacing=.15, handlelength=2.3)
    leg.get_frame().set_linewidth(.6)
    ax.tick_params(axis='both', labelsize=10, width=.65, length=3)
    for spine in ax.spines.values(): spine.set_linewidth(.65)
fig.subplots_adjust(left=.09, right=.985, top=.973, bottom=.045, hspace=.65)
for ext in ['pdf', 'svg', 'png']:
    fig.savefig(OUT / f'ptaduibi_lr0p002.{ext}', dpi=300,
                bbox_inches='tight', pad_inches=.08)
plt.close(fig)
print(OUT / 'ptaduibi_lr0p002.pdf')
