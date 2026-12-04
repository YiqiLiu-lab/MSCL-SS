"""Final 5-seed GPU suite for MSCL-SS Wastewater (Case Study III): Table IV & Table V.

Protocol (zero test-set tuning, identical chronological 70/30 split & 13,297 test endpoints):
- Stage 1: shared verified 80-epoch pretrained current-state branch (seeds 42--46).
- Stage 2: 40-epoch frozen-anchor historical training (dynamic_soft enabled, exact paper settings).
           Reuses exact completed Stage-2 checkpoints where available (seeds 42, 43, 44-single_scale).
- Stage 3: 25-epoch clean joint fine-tuning (prediction + residual regularization only,
           CosineAnnealingLR 1e-4 -> 1e-5, anchor_lr_ratio=0.15, anchor_warmup=3).

Groups (5 seeds each):
  full, no_auxiliary, fixed_segments, single_scale, direct_add (+ current_only reference).
"""
from pathlib import Path
import argparse, contextlib, itertools, json, sys, time
import numpy as np
import pandas as pd
import torch
from scipy.stats import t as student_t

_orig_torch_load = torch.load
def _compat_torch_load(*args, **kwargs):
    kwargs.pop('weights_only', None)
    return _orig_torch_load(*args, **kwargs)
torch.load = _compat_torch_load

HOME = Path(__file__).resolve().parent
ROOT = HOME.parent
sys.path.insert(0, str(HOME / 'core'))
from trainer import Windows, train_variant, evaluate, metrics
from model import SequenceBaseline
from multiscale_model import MultiScaleSegmentTransformer

V1 = ROOT / 'outputs/segment_contrast/runs/agtrup_anchor_tuning_v1/final'
ANCHORS = HOME / 'results/water_joint_five_seeds_20261027'
OLD_COMP = HOME / 'results/water_comparison_five_seeds_20261029'
OUT = HOME / 'results/water_final_suite_gpu_20261203'

SEEDS = [42, 43, 44, 45, 46]
GROUPS = ['full', 'no_auxiliary', 'fixed_segments', 'single_scale', 'direct_add']
LABELS = {
    'current_only': 'Current state only',
    'single_scale': 'Single medium scale (46)',
    'fixed_segments': 'Fixed equal segments',
    'direct_add': 'Direct residual addition',
    'no_auxiliary': 'w/o auxiliary losses',
    'full': 'Full MSCL-SS',
}


def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8-sig'))


def load_data(seed, window=96):
    rec = read(ANCHORS / f'seed_{seed}/anchor.json')
    ck = torch.load(rec['checkpoint'], map_location='cpu')
    raw = pd.read_csv(V1 / 'subset.csv')
    values = raw[ck['features'] + [ck['target']]].to_numpy(dtype=np.float32)
    mean = np.asarray(ck['mean'], dtype=np.float32)
    std = np.asarray(ck['std'], dtype=np.float32)
    z = (values - mean) / std
    x = torch.tensor(z[:, :-1])
    y = torch.tensor(z[:, -1])
    tr = Windows(x, y, 0, 31248, window)
    tr.ids = np.arange(95, 31248)
    te = Windows(x, y, 31248, len(raw), window)
    te.ids = np.arange(31343, len(raw))
    info = dict(features=ck['features'], target=ck['target'], mean=ck['mean'], std=ck['std'],
                split_windows=[len(tr), 0, len(te)], source=str(V1 / 'subset.csv'))
    return [tr, None, te], info, rec


def eval_current_only(seed, device):
    out_file = OUT / 'runs' / f'seed_{seed}' / 'current_only' / 'result.json'
    if out_file.exists():
        return read(out_file)
    ds, info, rec = load_data(seed, 96)
    ck = torch.load(rec['checkpoint'], map_location='cpu')
    net = SequenceBaseline(**ck['model_config']).to(device)
    net.load_state_dict(ck['state_dict'])
    ds1, _, _ = load_data(seed, 1)
    y, p, _, ids = evaluate(net, ds1[2], device, False)
    y = y * info['std'][-1] + info['mean'][-1]
    p = p * info['std'][-1] + info['mean'][-1]
    m = metrics(y, p)
    high = y >= np.percentile(y, 95)
    m.update(
        High_RMSE=float(np.sqrt(np.mean((p[high] - y[high]) ** 2))),
        High_Bias=float(np.mean(p[high] - y[high])),
        P95_AE=float(np.percentile(np.abs(p - y), 95)),
        Bias=float(np.mean(p - y)),
        seed=seed, group='current_only', t_hist_s=0.0, t_joint_s=0.0,
    )
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(m, indent=2), encoding='utf8')
    return m


def run_group(seed, group, device):
    out_dir = OUT / 'runs' / f'seed_{seed}' / group
    res_file = out_dir / 'result.json'
    if res_file.exists():
        r = read(res_file)
        print(f"CACHED seed={seed} {group:16s} RMSE={r['RMSE']:.4f} MAE={r['MAE']:.4f} R2={r['R2']:.4f}", flush=True)
        return r

    window = 46 if group == 'single_scale' else 96
    ds, info, rec = load_data(seed, window)
    base_cfg = read(V1 / 'full/config.json')

    v2 = {'fixed_segments': 'no_segmentation', 'no_auxiliary': 'adaptive_supervised'}.get(group, 'full')
    hist_ckpt = out_dir / 'history' / v2 / 'model.pt'

    # Stage 2: frozen-anchor historical training (skip if exact Stage-2 checkpoint already exists)
    c_hist = dict(base_cfg)
    c_hist.update(
        seed=seed, out=str(out_dir / 'history'), variants=[v2],
        relation_trial='dynamic_soft',
        current_anchor_checkpoint=rec['checkpoint'],
        history_correction_limit=float(rec['bound']),
        epochs=40, patience=100, batch_size=64, train_samples_per_epoch=4096,
        train_monitor_samples=256, threads=4, init_checkpoint=None, deterministic=False,
    )
    if group == 'single_scale':
        c_hist.update(window=46, multiscale_windows=[46], cross_length_weight=0.0)
    if group == 'direct_add':
        c_hist['residual_fusion'] = 'direct'

    t_hist = 0.0
    if not hist_ckpt.exists():
        (out_dir / 'history').mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        with (out_dir / 'history/console.log').open('w', encoding='utf8') as log, contextlib.redirect_stdout(log):
            train_variant(v2, ds, info, argparse.Namespace(**c_hist), device, False, validation_free=True)
        t_hist = time.time() - t0
    assert hist_ckpt.exists(), f'Stage-2 failed: {hist_ckpt}'

    # Stage 3: clean joint fine-tuning (prediction + residual penalty only, CosineAnnealingLR)
    v3 = 'no_segmentation' if group == 'fixed_segments' else 'adaptive_supervised'
    c_joint = dict(c_hist)
    c_joint.update(
        out=str(out_dir / 'joint'), variants=[v3],
        epochs=25, learning_rate=1e-4, min_lr=1e-5, lr_schedule='cosine',
        trainable_anchor=True, anchor_lr_ratio=0.15, anchor_warmup=3,
        init_checkpoint=str(hist_ckpt), require_full_stage=False,
    )
    (out_dir / 'joint').mkdir(parents=True, exist_ok=True)
    t1 = time.time()
    with (out_dir / 'joint/console.log').open('w', encoding='utf8') as log, contextlib.redirect_stdout(log):
        train_variant(v3, ds, info, argparse.Namespace(**c_joint), device, False, validation_free=True)
    t_joint = time.time() - t1

    joint_ckpt = out_dir / 'joint' / v3 / 'model.pt'
    ck = torch.load(joint_ckpt, map_location='cpu')
    net = MultiScaleSegmentTransformer(**ck['model_config']).to(device)
    net.load_state_dict(ck['state_dict'])
    y, p, _, ids = evaluate(net, ds[2], device, ck['adaptive'])
    y = y * info['std'][-1] + info['mean'][-1]
    p = p * info['std'][-1] + info['mean'][-1]
    m = metrics(y, p)
    high = y >= np.percentile(y, 95)
    m.update(
        High_RMSE=float(np.sqrt(np.mean((p[high] - y[high]) ** 2))),
        High_Bias=float(np.mean(p[high] - y[high])),
        P95_AE=float(np.percentile(np.abs(p - y), 95)),
        Bias=float(np.mean(p - y)),
        seed=seed, group=group,
        t_hist_s=round(t_hist, 1), t_joint_s=round(t_joint, 1),
    )
    pred_dir = OUT / 'predictions' / group
    pred_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(dict(row_index=ids, truth=y, prediction=p)).to_csv(pred_dir / f'seed_{seed}.csv', index=False)
    res_file.write_text(json.dumps(m, indent=2), encoding='utf8')
    print(f"DONE seed={seed} {group:16s} RMSE={m['RMSE']:.4f} MAE={m['MAE']:.4f} R2={m['R2']:.4f} "
          f"HighRMSE={m['High_RMSE']:.4f} P95={m['P95_AE']:.4f} ({t_hist:.0f}s+{t_joint:.0f}s)", flush=True)
    return m


def compute_paired(df, ref_name='MSCL-SS'):
    rows = []
    for metric in ['RMSE', 'MAE', 'R2']:
        piv = df.pivot(index='seed', columns='method', values=metric)
        for name in piv.columns:
            if name == ref_name:
                continue
            d = (piv[name] - piv[ref_name]).to_numpy()
            if metric == 'R2':
                d = -d  # positive favors ref_name
            se = d.std(ddof=1) / np.sqrt(len(d))
            q = student_t.ppf(0.975, len(d) - 1)
            exact_p = np.mean([abs(np.mean(d * np.array(s))) >= abs(d.mean()) - 1e-12
                               for s in itertools.product([-1, 1], repeat=len(d))])
            rows.append(dict(metric=metric, comparator=name, mean_gain=d.mean(),
                             ci95_low=d.mean() - q * se, ci95_high=d.mean() + q * se,
                             exact_signflip_p=exact_p, wins_of_5=int(np.sum(d > 0))))
    return pd.DataFrame(rows)


def write_latex_table(summary, path, caption, bold_method):
    lines = [
        r'\begin{table}[t]', r'\centering\footnotesize',
        f'\\caption{{{caption}}}',
        r'\setlength{\tabcolsep}{4pt}',
        r'\begin{tabular}{lccc}', r'\toprule',
        r'Method & RMSE & MAE & $R^2$ \\', r'\midrule',
    ]
    for name, r in summary.iterrows():
        rmse = f"{r['RMSE_mean']:.4f} $\\pm$ {r['RMSE_std']:.4f}"
        mae = f"{r['MAE_mean']:.4f}"
        r2 = f"{r['R2_mean']:.4f}"
        if name == bold_method:
            lines.append(f"\\textbf{{{name}}} & \\textbf{{{rmse}}} & \\textbf{{{mae}}} & \\textbf{{{r2}}} \\\\")
        else:
            lines.append(f"{name} & {rmse} & {mae} & {r2} \\\\")
    lines += [r'\bottomrule', r'\end{tabular}', r'\end{table}']
    Path(path).write_text('\n'.join(lines), encoding='utf8')


def export_tables(all_rows):
    df_all = pd.DataFrame(all_rows)
    df_all.to_csv(OUT / 'all_metrics.csv', index=False)

    # Table IV: 5-seed comparison vs 6 baselines
    full_rows = df_all[df_all['group'] == 'full']
    if len(full_rows) == 5:
        base = pd.read_csv(OLD_COMP / 'metrics.csv')
        base = base[base['method'] != 'MSCL-SS'].rename(columns={'rmse': 'RMSE', 'mae': 'MAE', 'r2': 'R2'})
        ours = pd.DataFrame([dict(method='MSCL-SS', seed=r['seed'], RMSE=r['RMSE'], MAE=r['MAE'], R2=r['R2'])
                             for _, r in full_rows.iterrows()])
        comp = pd.concat([base[['method', 'seed', 'RMSE', 'MAE', 'R2']], ours], ignore_index=True)
        comp.to_csv(OUT / 'comparison_metrics.csv', index=False)
        csum = comp.groupby('method', sort=False)[['RMSE', 'MAE', 'R2']].agg(['mean', 'std'])
        csum.columns = ['_'.join(x) for x in csum.columns]
        csum.to_csv(OUT / 'comparison_summary.csv')
        cpaired = compute_paired(comp, 'MSCL-SS')
        cpaired.to_csv(OUT / 'comparison_paired_stats.csv', index=False)
        write_latex_table(csum, OUT / 'table4_comparison.tex',
                          'Prediction performance on the wastewater dataset over five seeds (42--46).', 'MSCL-SS')
        print('\n=== TABLE IV: 5-SEED COMPARISON ===')
        print(csum.to_string())
        print('\n=== TABLE IV PAIRED RMSE (Baseline - MSCL-SS) ===')
        print(cpaired[cpaired['metric'] == 'RMSE'].to_string(index=False))

    # Table V: 5-seed core ablations
    order = ['current_only', 'single_scale', 'fixed_segments', 'direct_add', 'no_auxiliary', 'full']
    present = [g for g in order if len(df_all[df_all['group'] == g]) == 5]
    if 'full' in present and len(present) >= 2:
        ab = df_all[df_all['group'].isin(present)].copy()
        ab['method'] = ab['group'].map(LABELS)
        ab['order'] = ab['group'].map({g: i for i, g in enumerate(present)})
        ab = ab.sort_values(['order', 'seed'])
        asum = ab.groupby('method', sort=False)[['RMSE', 'MAE', 'R2', 'High_RMSE']].agg(['mean', 'std'])
        asum.columns = ['_'.join(x) for x in asum.columns]
        asum.to_csv(OUT / 'ablation_summary.csv')
        apaired = compute_paired(ab[['method', 'seed', 'RMSE', 'MAE', 'R2']], 'Full MSCL-SS')
        apaired.to_csv(OUT / 'ablation_paired_stats.csv', index=False)
        write_latex_table(asum, OUT / 'table5_ablation.tex',
                          'Wastewater ablation results over five matched seeds (42--46).', 'Full MSCL-SS')
        print('\n=== TABLE V: 5-SEED CORE ABLATIONS ===')
        print(asum.to_string())
        print('\n=== TABLE V PAIRED RMSE (Variant - Full MSCL-SS) ===')
        print(apaired[apaired['metric'] == 'RMSE'].to_string(index=False))


if __name__ == '__main__':
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    OUT.mkdir(parents=True, exist_ok=True)
    all_rows = [eval_current_only(s, dev) for s in SEEDS]
    for g in GROUPS:
        for s in SEEDS:
            all_rows.append(run_group(s, g, dev))
        export_tables(all_rows)
    print('\nALL 5-SEED CORE SUITE COMPLETED!', flush=True)
