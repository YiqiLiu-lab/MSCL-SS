"""Upgraded publication-grade Fig. 5 (GT2011 internal states, seed 42)."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Patch

HOME = Path(__file__).resolve().parent
DATA = HOME / 'paper/gt_case/states_seed42.csv'
OUT = Path(r'C:\Users\creator\Desktop\MSCL-SS_fig2')
OUT.mkdir(parents=True, exist_ok=True)

d = pd.read_csv(DATA)
n = len(d)
x = np.arange(1, n + 1)

plt.rcParams.update({
    'font.family': 'Times New Roman',
    'mathtext.fontset': 'stix',
    'font.size': 8,
    'axes.titlesize': 8.8,
    'axes.labelsize': 8,
    'xtick.labelsize': 7.5,
    'ytick.labelsize': 7.5,
    'axes.linewidth': 0.65,
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
})

# Distinct semantic palettes: scales (a) vs segments (c)
scale_colors = ['#2B5C8F', '#C8503C', '#C9972C']   # Short, Medium, Long
seg_colors   = ['#2E5978', '#528B8B', '#D4A259']   # Earlier, Middle, Recent

fig = plt.figure(figsize=(3.6, 5.75))
gs = fig.add_gridspec(3, 2, width_ratios=[22, 1], height_ratios=[1.05, 1.0, 1.15],
                      left=0.145, right=0.89, bottom=0.075, top=0.955, hspace=0.44, wspace=0.06)

# ---------------------------------------------------------------------
# (a) Adaptive scale weights
# ---------------------------------------------------------------------
ax1 = fig.add_subplot(gs[0, 0])
w12, w24, w48 = d['weight_12'].to_numpy(), d['weight_24'].to_numpy(), d['weight_48'].to_numpy()
ax1.axhline(1/3, color='#888888', lw=0.65, ls='--', zorder=1)
ax1.plot(x, w12, lw=0.65, color=scale_colors[0], alpha=0.92, label=f'Short ({w12.mean():.3f})', zorder=2)
ax1.plot(x, w24, lw=0.65, color=scale_colors[1], alpha=0.92, label=f'Medium ({w24.mean():.3f})', zorder=3)
ax1.plot(x, w48, lw=0.65, color=scale_colors[2], alpha=0.92, label=f'Long ({w48.mean():.3f})', zorder=4)
ax1.set_xlim(1, n)
ax1.set_ylim(0.19, 0.51)
ax1.set_yticks([0.2, 0.3, 0.4, 0.5])
ax1.set_ylabel('Fusion weight', labelpad=3)
ax1.set_xlabel('Test sample', labelpad=2)
ax1.set_title('(a) Adaptive scale weights', loc='left', fontweight='bold', pad=13)
ax1.legend(loc='upper center', bbox_to_anchor=(0.5, 1.16), ncol=3, frameon=False,
           fontsize=7.0, handlelength=1.1, columnspacing=0.65, handletextpad=0.35)
ax1.grid(axis='y', color='#D5DBE3', lw=0.45, alpha=0.85)
ax1.spines[['top', 'right']].set_visible(False)
ax1.tick_params(direction='in', length=2.5, width=0.6)

# ---------------------------------------------------------------------
# (b) Segment-length deviations (with crisp colorbar + sample markers)
# ---------------------------------------------------------------------
ax2 = fig.add_subplot(gs[1, 0])
cax = fig.add_subplot(gs[1, 1])
lengths = d[['length_48_1', 'length_48_2', 'length_48_3']].to_numpy()
delta = (lengths - 16.0).T
limit = float(np.ceil(np.abs(delta).max()))
im = ax2.imshow(delta, aspect='auto', interpolation='nearest', cmap='RdBu_r',
                norm=TwoSlopeNorm(vmin=-limit, vcenter=0.0, vmax=limit),
                extent=[0.5, n + 0.5, 3.5, 0.5])
# Subtle white row separators
for ry in [1.5, 2.5]:
    ax2.axhline(ry, color='white', lw=0.9, alpha=0.9)
# Mark the 3 quartile sample locations along top edge
indices = np.array([round((n - 1) * q) for q in [0.25, 0.50, 0.75]])
for idx in indices:
    ax2.plot(idx + 1, 0.54, marker='v', ms=3.2, color='#1F2937', clip_on=False, zorder=5)

ax2.set_xlim(1, n)
ax2.set_yticks([1, 2, 3])
ax2.set_yticklabels(['Earlier', 'Middle', 'Recent'])
ax2.set_xlabel('Test sample', labelpad=2)
ax2.set_title('(b) Segment-length deviations (48-step window)', loc='left', fontweight='bold', pad=6)
ax2.tick_params(direction='out', length=2.5, width=0.6)

cb = fig.colorbar(im, cax=cax)
cb.set_label(r'$\Delta$ length (steps)', fontsize=7.2, labelpad=2)
cb.set_ticks([-6, -3, 0, 3, 6])
cb.ax.tick_params(labelsize=6.8, length=2, width=0.5, pad=1.5)
cb.outline.set_linewidth(0.55)

# ---------------------------------------------------------------------
# (c) Learned window partitions (distinct segment palette + step axis)
# ---------------------------------------------------------------------
ax3 = fig.add_subplot(gs[2, 0])
ys = [2.35, 1.35, 0.35]
for idx, y in zip(indices, ys):
    vals = lengths[idx]
    left = 0.0
    for k, v in enumerate(vals):
        ax3.barh(y, v, left=left, height=0.44, color=seg_colors[k], edgecolor='white', linewidth=1.2, zorder=3)
        ax3.text(left + v / 2.0, y, f'{v:.1f}', ha='center', va='center',
                 color='white', fontweight='bold', fontsize=7.8, zorder=4)
        left += v
    ax3.text(0.2, y + 0.31, f'Sample {idx + 1}', fontsize=7.5, color='#374151', fontweight='bold')

for bnd in [16, 32]:
    ax3.axvline(bnd, color='#4B5563', lw=0.85, ls=(0, (3, 2.5)), zorder=2)

ax3.set_xlim(0, 48)
ax3.set_ylim(-0.08, 3.05)
ax3.set_xticks([0, 16, 32, 48])
ax3.set_xticklabels(['0', '16\n(1/3)', '32\n(2/3)', '48\n(steps)'])
ax3.set_yticks([])
ax3.set_title('(c) Learned window partitions', loc='left', fontweight='bold', pad=13)
ax3.spines[['top', 'right', 'left']].set_visible(False)
ax3.tick_params(axis='x', length=2.5, width=0.6, pad=2)
ax3.legend(handles=[Patch(facecolor=c, edgecolor='white', label=l)
                    for c, l in zip(seg_colors, ['Earlier', 'Middle', 'Recent'])],
           loc='upper center', bbox_to_anchor=(0.5, 1.15), ncol=3, frameon=False,
           fontsize=7.3, handlelength=1.1, columnspacing=0.9, handletextpad=0.35)

fig.savefig(OUT / 'fig5_gt_states.pdf', bbox_inches='tight')
fig.savefig(OUT / 'fig5_gt_states.png', dpi=600, bbox_inches='tight')
fig.savefig(OUT / 'fig5_gt_preview.png', dpi=180, bbox_inches='tight')
plt.close(fig)
print('Saved upgraded fig5_gt_states.pdf and .png!')
