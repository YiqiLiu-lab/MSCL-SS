"""Separate frozen recipes: never apply one dataset's hyperparameters to another."""
import argparse
import json
from pathlib import Path

HOME = Path(__file__).resolve().parent
ABLATIONS = ['full', 'fixed_segments', 'no_dynamic_compatibility', 'no_contrast',
             'no_contrast_no_alignment', 'no_auxiliary_losses', 'current_only']
EXTERNAL = ['Transformer', 'TCN', 'MSACNN', 'DLinear', 'PatchTST']
BASELINES = ['full', 'current_only', 'transformer', 'lstm', 'ridge', 'svr', *EXTERNAL]
DATASETS = {
    'pta': dict(path=str(HOME.parent/'data/pta.xlsx'), start=None, end=None),
    'gt': dict(path=str(HOME.parent/'data/gt_2011.csv'), start=None, end=None),
    'water': dict(path=str(HOME.parent/'data/water_202212_202301.csv'), start='2022-12-01', end='2023-02-01'),
}


def parser(comparison):
    p = argparse.ArgumentParser(description='MSCL-SS: dataset-specific current + multiscale history model')
    p.add_argument('--dataset', choices=DATASETS, default='pta')
    p.add_argument('--data', help='Override raw file path only')
    p.add_argument('--out', type=Path)
    p.add_argument('--config', type=Path, help='JSON sections: history, current, baseline; overrides only supplied keys')
    p.add_argument('--scales', nargs='+', type=int)
    p.add_argument('--start', help='Water UTC start, inclusive')
    p.add_argument('--end', help='Water UTC end, exclusive')
    p.add_argument('--train-ratio', type=float, default=.7)
    p.add_argument('--epochs', type=int, help='History epochs only; does not change current/baseline budget')
    p.add_argument('--current-epochs', type=int)
    p.add_argument('--baseline-epochs', type=int)
    p.add_argument('--lr', type=float, help='History learning rate only')
    p.add_argument('--batch-size', type=int, help='History batch size only')
    p.add_argument('--dropout', type=float, help='History dropout only')
    p.add_argument('--threads', type=int, default=1)
    p.add_argument('--svr-c', type=float, help='SVR C; PTA defaults to its original recipe (100)')
    p.add_argument('--svr-gamma', help='SVR gamma: scale, auto, or a positive number')
    p.add_argument('--svr-epsilon', type=float, default=.05)
    p.add_argument('--ridge-alpha', type=float, default=1.)
    p.add_argument('--dry-run', action='store_true', help='Export resolved configs/data audit without training')
    p.add_argument('--smoke', action='store_true', help='Eight epochs x 64 samples, pipeline check; NOT accuracy experiment')
    if comparison:
        p.add_argument('--suite', choices=['ablation', 'baseline', 'all'], default='ablation')
        p.add_argument('--seeds', nargs='+', type=int, default=[42,43,44,45,46])
        p.add_argument('--methods', nargs='+', choices=list(dict.fromkeys(ABLATIONS+BASELINES)))
    else:
        p.add_argument('--seed', type=int, default=43)
        p.add_argument('--method', choices=list(dict.fromkeys(ABLATIONS+BASELINES)), default='full')
    return p

def recipes(a):
    def read(stage):
        return json.loads((HOME / 'presets' / f'{a.dataset}_{stage}.json').read_text(encoding='utf8'))
    h, c = read('full'), read('current_only')
    # Explicit standalone baseline recipe, separate from historical external-repo comparisons.
    b = dict(c)
    gamma = a.svr_gamma if a.svr_gamma is not None else (.1 if a.dataset == 'pta' else 'scale')
    if gamma not in ['scale', 'auto']:
        gamma = float(gamma)
        if gamma <= 0: raise ValueError('SVR gamma must be positive')
    b.update(svr_c=a.svr_c if a.svr_c is not None else (100. if a.dataset == 'pta' else 10.),
             svr_gamma=gamma, svr_epsilon=a.svr_epsilon, ridge_alpha=a.ridge_alpha)
    if b['svr_c'] <= 0 or b['svr_epsilon'] < 0 or b['ridge_alpha'] < 0:
        raise ValueError('Invalid classical baseline parameters')
    for section, cfg in [('history',h), ('current',c), ('baseline',b)]:
        if a.config:
            override=json.loads(a.config.read_text(encoding='utf8'))
            if set(override)-{'history','current','baseline'}:
                raise ValueError('Config sections must be history/current/baseline')
            changes=override.get(section,{})
            forbidden={'data','out','variants','current_anchor_checkpoint','window','multiscale_windows','seed','row_ranges','features','target','ratios','split_method'}
            if set(changes)-set(cfg) or set(changes)&forbidden:
                raise ValueError(f'Unsupported {section} override; paths/scales/seeds/split use CLI flags')
            cfg.update(changes)
        cfg.update(threads=a.threads, device='cpu', init_checkpoint=None, current_anchor_checkpoint=None,
                   lr_schedule='none', fit_protocol='Time70/30 by default; train-only scaling; fixed final epoch; no validation/test selection.')
    scales=a.scales or h['multiscale_windows']
    if len(scales)<2 or sorted(set(scales))!=scales or scales[0]<h['segments']*h['min_length']:
        raise ValueError('Scales must be increasing unique lengths; at least two and enough room for segments')
    h.update(multiscale_windows=scales,window=max(scales),relation_exclusion_window=max(scales))
    c.update(window=1,multiscale_windows=[],cross_length_weight=0.)
    b.update(window=max(scales),multiscale_windows=[],cross_length_weight=0.)
    for key,value in [('epochs',a.epochs),('learning_rate',a.lr),('batch_size',a.batch_size),('dropout',a.dropout)]:
        if value is not None:h[key]=value
    if a.current_epochs is not None:c['epochs']=a.current_epochs
    if a.baseline_epochs is not None:b['epochs']=a.baseline_epochs
    for cfg in [h,c,b]:
        cfg['target_start_window']=max(scales)
        if a.smoke:
            cfg.update(epochs=8,train_samples_per_epoch=64,require_full_stage=False,
                       segment_warmup=0,cross_warmup=0,aux_start=0,aux_ramp=1)
        if cfg['epochs']<1 or cfg['batch_size']<2 or cfg['learning_rate']<=0:
            raise ValueError('Invalid epochs/batch size/learning rate')
        if cfg['dim']%cfg['heads']:raise ValueError('dim must be divisible by heads')
    return dict(history=h,current=c,baseline=b)
