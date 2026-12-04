"""Run: python train.py --data path/to/gt_2011.csv --epochs 15 --out runs/demo"""
import argparse
import copy
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader, RandomSampler, WeightedRandomSampler
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from model import SegmentTransformer, SequenceBaseline, contrastive_relation
from data_io import read_table,inspect_time
from relations import TeacherMemory, confidence_relation
from quality_learning import quality_contrast, ordinal_contrast, prediction_priority_backward, dynamic_weights, warp_segments
from tail_prediction_loss import prediction_loss

# Each ablation changes ONE component relative to full unless explicitly a baseline.
VARIANTS = ['transformer', 'lstm', 'fixed_supervised', 'adaptive_supervised',
            'adaptive_self', 'full', 'no_segmentation', 'no_contrast', 'no_reconstruction',
            'pooled_reference', 'shuffled_reference','no_memory','static_relation','legacy_v2','independent_masks',
            'no_quality','no_gradient_protection']


def variant_spec(name):
    return dict(sequence=name in ['transformer', 'lstm'],
                adaptive=name not in ['transformer', 'lstm', 'fixed_supervised', 'no_segmentation'],
                auxiliary=name not in ['transformer', 'lstm', 'fixed_supervised', 'adaptive_supervised'],
                cross=name not in ['adaptive_self', 'transformer', 'lstm', 'fixed_supervised', 'adaptive_supervised'],
                contrast=name != 'no_contrast', reconstruction=name != 'no_reconstruction',
                legacy=name=='legacy_v2',static_weights=name=='static_relation',
                independent_masks=name in ['legacy_v2','independent_masks'],
                reference={'pooled_reference':'pooled','shuffled_reference':'shuffled'}.get(name, 'aligned'))

FEATURES = ['AT', 'AP', 'AH', 'AFDP', 'GTEP', 'TIT', 'TAT', 'TEY', 'CDP']


class Windows(Dataset):
    def __init__(self, x, y, start, end, window, stride=1, ranges=None):
        self.x, self.y, self.window = x, y, window
        self.ranges = ranges if ranges is not None else [(start, end)]
        self.ids = np.concatenate([np.arange(lo+window-1, hi, stride) for lo, hi in self.ranges])
        if len(self.ids) == 0:
            raise ValueError('Split too short for the selected window')

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        t = self.ids[i]
        x=self.x[t-self.window+1:t+1]
        if hasattr(self,'history_lengths'):
            from adaptive_window import pad_history
            x=pad_history(x[None],self.history_lengths[t:t+1])[0]
        return x, self.y[t], int(t)


def split_ranges(n, args):
    """Return three lists of [start,end) raw-row intervals. Never window across a block."""
    ratios = np.array(args.ratios, dtype=float)
    if len(ratios) != 3 or not np.isfinite(ratios).all() or (ratios <= 0).any() or not np.isclose(ratios.sum(), 1):
        raise ValueError('ratios must contain three positive numbers summing to 1')
    if args.split_method == 'chronological':
        a, b = int(n*ratios[0]), int(n*(ratios[0]+ratios[1]))
        groups = [[(0, a)], [(a+args.gap, b)], [(b+args.gap, n)]]
    elif args.split_method == 'row_ranges':
        if args.row_ranges is None or len(args.row_ranges) != 3:
            raise ValueError('row_ranges needs [[train_start,end],[val_start,end],[test_start,end]]')
        groups = [[tuple(r)] for r in args.row_ranges]
    elif args.split_method == 'random_blocks':
        if args.block_size < args.window:
            raise ValueError('block_size must be >= window')
        blocks = [(i, min(i+args.block_size, n)) for i in range(0, n, args.block_size)
                  if min(i+args.block_size, n)-i >= args.window]
        order = np.random.default_rng(args.seed).permutation(len(blocks))
        a, b = int(len(blocks)*ratios[0]), int(len(blocks)*(ratios[0]+ratios[1]))
        groups = [sorted([blocks[i] for i in indices]) for indices in [order[:a], order[a:b], order[b:]]]
        if args.gap:
            raise ValueError('gap applies only to chronological splitting')
    else:
        raise ValueError('Unknown split_method')
    used = np.zeros(n, dtype=bool)
    for group in groups:
        if not group:
            raise ValueError('Empty split: use more/smaller blocks or change ratios')
        for lo, hi in group:
            if not isinstance(lo, (int, np.integer)) or not isinstance(hi, (int, np.integer)):
                raise ValueError('Row boundaries must be integers')
            if not 0 <= lo < hi <= n or hi-lo < args.window:
                raise ValueError(f'Invalid or too-short interval [{lo},{hi}) for {n} rows')
            if used[lo:hi].any():
                raise ValueError('Raw-row intervals must not overlap')
            used[lo:hi] = True
    return groups


def prepare(path, window, target, args=None):
    if args is None:
        args = build_parser().parse_args(['--data', str(path), '--window', str(window), '--target', target])
    raw = read_table(path,getattr(args,'sheet',None))
    if args.max_rows is not None:
        raw = raw.iloc[:args.max_rows].copy()
    time_info=None
    if getattr(args,'time_column',None):
        time_info=inspect_time(raw,args.time_column,getattr(args,'lag_mode','none')!='none')
    features = args.features
    if not features or len(set(features)) != len(features) or target in features:
        raise ValueError('Features must be unique, nonempty and must exclude target')
    missing = set(features+[target])-set(raw.columns)
    if missing:
        raise ValueError(f'Missing columns: {sorted(missing)}; available: {list(raw.columns)}')
    values = raw[features+[target]].to_numpy(dtype=np.float32)
    if not np.isfinite(values).all():
        raise ValueError('Nonfinite data: resolve missing observations without future filling first')
    n = len(raw)
    ranges = split_ranges(n, args)
    training_rows = np.concatenate([np.arange(lo, hi) for lo, hi in ranges[0]])
    mean, std = values[training_rows].mean(0), values[training_rows].std(0)
    std = np.maximum(std, 1e-6)
    standardized = (values-mean)/std
    x = torch.tensor(standardized[:, :-1])
    y = torch.tensor(standardized[:, -1])
    # Split RAW ROWS before windowing: no train/validation/test input-window overlap.
    sets = [Windows(x, y, 0, n, window, args.stride, ranges=group) for group in ranges]
    # Keep target rows identical when comparing different input window lengths.
    target_start = max(window, getattr(args, 'target_start_window', 0))
    if target_start > window:
        for dataset, group in zip(sets, ranges):
            dataset.ids = np.concatenate([np.arange(lo+target_start-1, hi, args.stride) for lo,hi in group])
            if not len(dataset.ids):
                raise ValueError('Split too short for target_start_window')
    info = dict(rows=n, columns=list(raw.columns), features=features, target=target,
                source_format=Path(path).suffix, sheet=getattr(args,'sheet',None),
                split_method=args.split_method, raw_row_ranges=ranges,
                split_raw_rows=[sum(hi-lo for lo, hi in group) for group in ranges],
                split_windows=[len(s) for s in sets],
                target_row_indices=[s.ids.tolist() for s in sets],
                mean=mean.tolist(), std=std.tolist(),
                sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest(),
                assumptions=['Original row order assumed temporal; no timestamp available',
                             'No actual regime labels available',
                             'Target is excluded; other input availability must be checked by user',
                             'No raw input row shared between data partitions'])
    if args.split_method == 'random_blocks':
        info['assumptions'].append('Random blocks mix chronology: interpolation evaluation, NOT future generalization')
    if time_info is not None:
        info['time']=time_info
        info['assumptions'][0]='Row order agrees with file timestamps; original physical sampling period unverified'
    if getattr(args,'window_policy','fixed')=='cluster':
        from adaptive_window import attach_policy
        attach_policy(sets,info,args)
    return raw, sets, info


def metrics(y, p):
    return dict(MAE=float(mean_absolute_error(y, p)),
                RMSE=float(np.sqrt(mean_squared_error(y, p))), R2=float(r2_score(y, p)))


@torch.no_grad()
def evaluate(model, dataset, device, adaptive):
    model.eval()
    ys, ps, lengths, ids = [], [], [], []
    for x, y, idx in DataLoader(dataset, batch_size=128):
        out = model(x.to(device), adaptive=adaptive)
        ys.extend(y.numpy()); ps.extend(out['prediction'].cpu().numpy())
        lengths.extend(out['lengths'].cpu().numpy()); ids.extend(idx.numpy())
    return np.array(ys), np.array(ps), np.array(lengths), np.array(ids)


def train_variant(name, datasets, info, args, device, evaluate_test=True, validation_free=False):
    if validation_free:
        if datasets[1] is not None or args.lr_schedule not in ('none', 'cosine'):
            raise ValueError('Validation-free training requires no validation dataset and a fixed learning rate')
        if evaluate_test:
            raise ValueError('Validation-free fitting must defer test evaluation to its experiment runner')
    started = time.perf_counter()
    exclusion_window=max(args.window,getattr(args,'relation_exclusion_window',0))
    spec = variant_spec(name)
    relation_mode='legacy' if name=='legacy_v2' else args.relation_mode
    random.seed(args.seed);np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.use_deterministic_algorithms(args.deterministic)
    model_config = dict(channels=len(info['features']), window=args.window, segments=args.segments,
                        points=args.points, dim=args.dim, heads=args.heads,
                        local_layers=args.local_layers, history_layers=args.history_layers,
                        ff_multiplier=args.ff_multiplier, dropout=args.dropout, min_length=args.min_length,
                        token_reconstruction=args.token_reconstruction,
                        sampling_version='legacy' if name=='legacy_v2' else args.sampling_version,
                        quality_projection=args.quality_weight>0)
    if spec['sequence']:
        model_config['kind'] = name
    if getattr(args,'window_policy','fixed')=='cluster':
        if spec['sequence']:raise ValueError('Variable history currently requires the segment model')
        model_config['variable_window']=True
    if getattr(args,'lag_mode','none')!='none':
        if spec['sequence']:raise ValueError('Lag evidence branch currently requires the segment model')
        model_config.update(lag_mode=args.lag_mode,lag_offsets=args.lag_offsets,lag_radius=args.lag_radius)
    mode=getattr(args,'segmentation_mode','learned')
    if mode!='learned':
        if spec['sequence'] or relation_mode!='confidence' or args.quality_mode!='ordinal':
            raise ValueError('Cluster experiment requires segment model, confidence relations and ordinal objective')
        from cluster_segmentation import fit_state_centers
        model_config.update(segmentation_mode=mode,
            cluster_centers=fit_state_centers(datasets[0],getattr(args,'cluster_states',4),args.seed),
            cluster_min_length=getattr(args,'cluster_min_length',2),
            cluster_prior_weight=getattr(args,'cluster_prior_weight',.1))
    model_class = SequenceBaseline if spec['sequence'] else SegmentTransformer
    if getattr(args,'multiscale_windows',None):
        from multiscale_model import MultiScaleSegmentTransformer
        if spec['sequence']:raise ValueError('Multiscale encoder requires a segment model')
        model_config['scales']=args.multiscale_windows
        if getattr(args,'trainable_anchor',False):model_config['trainable_anchor']=True
        if getattr(args,'residual_fusion','bounded')!='bounded':model_config['residual_fusion']=args.residual_fusion
        if getattr(args,'current_anchor_checkpoint',None):
            anchor_path=Path(args.current_anchor_checkpoint)
            anchor_checkpoint=torch.load(anchor_path,map_location='cpu',weights_only=True)
            if (anchor_checkpoint['features']!=info['features'] or anchor_checkpoint['target']!=info['target']
                or not np.array_equal(anchor_checkpoint['mean'],info['mean']) or not np.array_equal(anchor_checkpoint['std'],info['std'])):
                raise ValueError('Current anchor must use identical training scalers and feature/target columns')
            model_config.update(current_anchor_config=anchor_checkpoint['model_config'],history_correction_limit=args.history_correction_limit)
        if getattr(args,'recent_detail_points',0):model_config['recent_detail_points']=args.recent_detail_points
        if getattr(args,'recent_detail_type','mlp')!='mlp':model_config['recent_detail_type']=args.recent_detail_type
        if getattr(args,'event_threshold',None) is not None:
            model_config.update(event_threshold=args.event_threshold,event_background=getattr(args,'event_background',6))
        if getattr(args,'scale_segments',None):model_config['scale_segments']=args.scale_segments
        if getattr(args,'shared_segments',False):model_config.update(shared_segments=True,suffix_counts=args.suffix_counts)
        if getattr(args,'stable_shared_bounds',False):model_config['stable_shared_bounds']=True
        if getattr(args,'scale_fusion','learned')!='learned':model_config['scale_fusion']=args.scale_fusion
        model_class=MultiScaleSegmentTransformer
    if getattr(args,'unified_config',None) is not None:
        from unified_model import UnifiedSoftSensor
        if spec['sequence'] or not getattr(args,'multiscale_windows',None):
            raise ValueError('Unified model requires the multiscale training path')
        if not args.unified_config.get('use_history',True) and spec['auxiliary']:
            raise ValueError('History-free ablation cannot use historical auxiliary tasks')
        model_config['unified_config']=args.unified_config
        model_class=UnifiedSoftSensor
    model = model_class(**model_config).to(device)
    if getattr(args,'unified_initialization',None):
        initial=torch.load(args.unified_initialization,map_location=device,weights_only=True)
        state=model.state_dict()
        for key,value in state.items():
            if key=='active_mask':continue
            if key not in initial or initial[key].shape!=value.shape:
                raise ValueError('Unified shared initialization mismatch: '+key)
            state[key]=initial[key]
        model.load_state_dict(state)
    if getattr(args,'current_anchor_checkpoint',None):
        model.current_anchor.load_state_dict(anchor_checkpoint['state_dict'])
    initialization=None
    if args.init_checkpoint:
        init_path=Path(args.init_checkpoint.format(seed=args.seed))
        if not init_path.is_absolute():init_path=Path(__file__).resolve().parent/init_path
        initial=torch.load(init_path,map_location=device,weights_only=True)
        initial_config=dict(initial['model_config'])
        if getattr(args,'trainable_anchor',False):initial_config['trainable_anchor']=True
        if initial_config!=model_config or initial['features']!=info['features'] or initial['target']!=info['target']:
            raise ValueError('Initialization architecture/features/target mismatch')
        if not np.allclose(initial['mean'],info['mean']) or not np.allclose(initial['std'],info['std']):
            raise ValueError('Initialization scaler differs; do not reuse on a different training split')
        model.load_state_dict(initial['state_dict'])
        initialization=dict(path=str(init_path),sha256=hashlib.sha256(init_path.read_bytes()).hexdigest())
    residual_reference=None
    if getattr(args,'trainable_anchor',False):
        residual_reference=copy.deepcopy(model.current_anchor).eval().requires_grad_(False)
        residual_reference.load_state_dict(anchor_checkpoint['state_dict'])
    teacher = copy.deepcopy(model).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    private_prefixes=('project.','quality_project.','decoder.','cross_attention.','cross_norm.')
    shared_params=[p for n,p in model.named_parameters() if p.requires_grad and not n.startswith(private_prefixes) and not n.startswith('current_anchor.')]
    private_params=[p for n,p in model.named_parameters() if p.requires_grad and n.startswith(private_prefixes)]
    groups=[{'params':shared_params},{'params':private_params,
        'lr':args.learning_rate*args.aux_head_lr_multiplier}]
    head_multiplier=getattr(args,'residual_head_lr_multiplier',1.)
    if not np.isfinite(head_multiplier) or head_multiplier<=0:
        raise ValueError('Residual-head learning-rate multiplier must be positive and finite')
    if head_multiplier!=1. and hasattr(model,'history_residual'):
        head_params=[p for p in model.history_residual.parameters() if p.requires_grad]
        head_ids={id(p) for p in head_params}
        groups[0]={'params':[p for p in shared_params if id(p) not in head_ids]}
        groups.append({'params':head_params,'lr':args.learning_rate*head_multiplier})
    # Keep the head in shared_params for prediction-priority gradient control.
    opt = torch.optim.AdamW(groups, lr=args.learning_rate, weight_decay=args.weight_decay)
    anchor_params=[p for n,p in model.named_parameters() if n.startswith('current_anchor.') and p.requires_grad]
    if anchor_params:opt.add_param_group({'params':anchor_params,'lr':args.learning_rate*args.anchor_lr_ratio})
    if args.lr_schedule=='plateau':
        scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,factor=.5,patience=args.lr_patience,min_lr=args.min_lr)
    elif args.lr_schedule=='cosine':
        scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=max(1,args.epochs),eta_min=args.min_lr)
    else:
        scheduler=None
    gen = torch.Generator().manual_seed(args.seed)
    sample_cap=getattr(args,'train_samples_per_epoch',0)
    sampling_info=None
    if getattr(args,'tail_sample_fraction',0):
        from tail_sampling import sampling_weights
        if not 0<sample_cap<len(datasets[0]):raise ValueError('Tail sampling requires a positive per-epoch cap smaller than the training pool')
        weights,sampling_info=sampling_weights(datasets[0].y[datasets[0].ids],getattr(args,'tail_sample_quantile',.9),args.tail_sample_fraction)
        sampler=WeightedRandomSampler(weights,sample_cap,replacement=False,generator=gen)
        loader=DataLoader(datasets[0],batch_size=args.batch_size,sampler=sampler,generator=gen)
    elif sample_cap:
        sampler=RandomSampler(datasets[0],replacement=False,num_samples=min(sample_cap,len(datasets[0])),generator=gen)
        loader=DataLoader(datasets[0],batch_size=args.batch_size,sampler=sampler,generator=gen)
    else:
        loader = DataLoader(datasets[0], batch_size=args.batch_size, shuffle=True, generator=gen)
    best, best_state, stale, log = float('inf'), None, 0, []
    capacity=args.memory_windows if relation_mode=='confidence' and spec['cross'] and name!='no_memory' else 0
    memory=TeacherMemory(capacity,args.memory_max_age,datasets[0].ids)
    step=0
    for epoch in range(args.epochs):
        model.train()
        if anchor_params:
            base_anchor_lr = opt.param_groups[0]['lr'] * args.anchor_lr_ratio
            opt.param_groups[-1]['lr'] = 0. if epoch < args.anchor_warmup else base_anchor_lr
        memory.clear()  # Avoid carrying stale encoder representations across epochs.
        adaptive = spec['adaptive'] and epoch >= args.segment_warmup
        total = np.zeros(6)
        relation_total=np.zeros(4)
        optimization_total=np.zeros(4)
        scale_total=0.;gate_total=None;branch_gate_total=None
        scale_relation_total=np.zeros(3)
        used_lr=opt.param_groups[0]['lr']
        aux_scale=min(1.,max(0.,(epoch-args.aux_start+1)/max(1,args.aux_ramp)))
        for x, y, ids in loader:
            step+=1
            x, y, ids = x.to(device), y.to(device), ids.to(device)
            clean = model(x, adaptive=adaptive)
            if 'branch_weights' in clean:
                batch_gates=clean['branch_weights'].detach().mean(0).cpu().numpy()
                branch_gate_total=batch_gates if branch_gate_total is None else branch_gate_total+batch_gates
            pred = clean['prediction']
            lp = prediction_loss(pred, y, args)
            quality_target=y
            if getattr(args,'residual_quality_target',False):
                quality_target=y-clean['anchor_prediction'].detach()
                if residual_reference is not None:
                    with torch.no_grad():quality_target=y-residual_reference(torch.nan_to_num(x[:,-1:]))['prediction']
            if 'history_correction' in clean:
                lp=lp+getattr(args,'history_correction_penalty',0.)*clean['history_correction'].square().mean()
            lr, lc, la, rate = lp*0, lp*0, lp*0, 0.0
            lq=lp*0
            rank_mode=getattr(args,'quality_mode','soft')=='ordinal'
            needs_views=not rank_mode or args.reconstruction_weight>0 or args.contrastive_weight>0 or args.alignment_weight>0
            cross=False
            if spec['auxiliary'] and needs_views:
                v1 = (torch.rand_like(x) > args.mask_rate).float()
                v2 = (torch.rand_like(x) > args.mask_rate).float()
                mask_mode='independent' if name in ['legacy_v2','independent_masks'] else args.mask_mode
                if mask_mode == 'shared':
                    v2 = v1.clone()
                v1=v1*torch.isfinite(x);v2=v2*torch.isfinite(x)
                # Common visible intersection determines shared boundaries for both views.
                common = v1*v2
                lengths = model.lengths(x, common, adaptive)
                noise=0. if name=='legacy_v2' else args.view_noise_std
                x1=x+noise*torch.randn_like(x) if noise else x
                x2=x+noise*torch.randn_like(x) if noise else x
                o1, o2 = model(x1, v1, lengths), model(x2, v2, lengths)
                with torch.no_grad():
                    t1 = teacher(x1, v1, lengths.detach())
                    t2 = teacher(x2, v2, lengths.detach())
                cross=spec['cross'] and epoch >= args.cross_warmup
                donor_bank=None
                if relation_mode=='confidence':
                    lc,q,donor_bank,relation_stats=confidence_relation([o1,o2],[t1,t2],ids,exclusion_window,
                        memory=memory.get(step) if cross else None,cross=cross,
                        temperature=args.temperature,threshold=args.relation_threshold,
                        neighbors=args.relation_neighbors,relation_temperature=args.relation_temperature,
                        cross_mass=args.cross_mass,static_weights=name=='static_relation')
                    rate=relation_stats['trusted_fraction']
                    relation_total += [relation_stats[key] for key in ['foreign_positive_mass',
                        'memory_positive_mass','memory_windows','uncertain_fraction']]
                else:
                    lc, q, rate = contrastive_relation(o1['z'], o2['z'], t1['z'], t2['z'], ids,
                        exclusion_window, cross=cross,temperature=args.temperature,threshold=args.relation_threshold)
                    relation_total[0] += .2*rate  # Legacy positives also carry foreign mass.
                b, k, d = o1['h'].shape
                if not spec['contrast']:
                    lc = lp*0
                elif args.quality_weight>0 and name!='no_quality' and not rank_mode:
                    lq,_=quality_contrast([o1,o2],[t1,t2],quality_target,ids,exclusion_window,
                        sigma=args.quality_sigma,temperature=args.temperature,foreign_mass=args.quality_mass)
                if spec['reconstruction']:
                    if args.token_reconstruction:
                        ref, la, _ = model.reference_tokens([o1,o2], q, spec['reference'],
                            donor_bank=donor_bank,max_donors=1+2*args.relation_neighbors if relation_mode=='confidence' else 3)
                        donors = ref.reshape(2,b,k,args.points,d)
                    else:
                        bank = donor_bank.mean(1) if donor_bank is not None else torch.cat([o1['h'].reshape(-1,d),o2['h'].reshape(-1,d)])
                        donors = (q@bank).reshape(2,b,k,d)
                    r1 = model.reconstruct(x, v1, o1, donors[0])
                    r2 = model.reconstruct(x, v2, o2, donors[1])
                    target=torch.nan_to_num(x)
                    m1=(1-v1)*torch.isfinite(x);m2=(1-v2)*torch.isfinite(x)
                    lr = (((r1-target)**2*m1).sum()/m1.sum().clamp_min(1)
                          + ((r2-target)**2*m2).sum()/m2.sum().clamp_min(1))/2
            if spec['auxiliary'] and spec['contrast'] and args.quality_weight>0 and name!='no_quality' and rank_mode:
                quality_relation=getattr(args,'quality_relation','global')
                if quality_relation=='process':
                    from process_quality import process_ordinal_contrast
                    lq=process_ordinal_contrast(model.quality_project(clean['window_feature']),x,quality_target,ids,
                        exclusion_window,info['features'],info['mean'],info['std'],args.temperature)
                else:
                    pair_weights=dynamic_weights(x) if getattr(args,'dynamic_quality',False) else None
                    feature=model.quality_project(clean['window_feature']) if quality_relation=='projection' else clean['window_feature']
                    if getattr(args,'relation_trial','original') in ['residual_soft','dynamic_soft','uncertain_soft']:
                        from losses import soft_relation
                        lq=soft_relation(feature,quality_target,ids,x,exclusion_window,args.relation_trial,args.temperature)
                    else:
                        lq=ordinal_contrast(feature,quality_target,ids,exclusion_window,args.temperature,pair_weights)
            lw=lp*0
            lscale=lp*0
            if getattr(args,'multiscale_windows',None):
                weights=clean['scale_weights'].detach().mean(0).cpu().numpy()
                gate_total=weights if gate_total is None else gate_total+weights
                if spec['auxiliary'] and spec['contrast'] and getattr(args,'cross_length_weight',0)>0 and aux_scale>0:
                    from multiscale_model import cross_length_contrast
                    with torch.no_grad():
                        scale_teacher=teacher(x,lengths=clean.get('boundary_lengths',clean['scale_lengths']).detach())
                    if getattr(args,'cross_length_mode','global')=='stage':
                        from stage_contrast import stage_contrast
                        lscale,scale_stats=stage_contrast(clean,scale_teacher,x,quality_target,ids,args.multiscale_windows,args.points,args.temperature)
                    else:
                        lscale,scale_stats=cross_length_contrast(clean,scale_teacher,quality_target,ids,args.multiscale_windows,args.temperature,
                            negative_policy=getattr(args,'cross_negative_policy','all'),
                            quality_band=getattr(args,'cross_quality_band',.5),min_evidence=getattr(args,'cross_min_evidence',.1))
                    scale_relation_total += [scale_stats['cross_length_uncertain_fraction'],scale_stats['cross_length_foreign_mass'],scale_stats.get('stage_anchor_coverage',0)]
                scale_total+=float(lscale.detach())
            if spec['auxiliary'] and spec['contrast'] and getattr(args,'warp_weight',0)>0 and aux_scale>0:
                with torch.no_grad():
                    target_h=teacher(x,lengths=clean['lengths'].detach())['h']
                    warped=warp_segments(x,clean['lengths'],args.warp_strength)
                warped_h=model(warped,lengths=clean['lengths'].detach())['h']
                lw=(1-F.cosine_similarity(warped_h,target_h,dim=-1)).mean()
            auxiliary=aux_scale*(args.reconstruction_weight*lr+args.contrastive_weight*lc+
                                 args.alignment_weight*la+args.quality_weight*lq+getattr(args,'warp_weight',0)*lw+
                                 getattr(args,'cross_length_weight',0)*lscale)
            loss = lp+auxiliary
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite training loss')
            opt.zero_grad()
            gradient_stats=dict(gradient_cosine=0.,gradient_conflict=0.,aux_gradient_scale=1.)
            if spec['auxiliary'] and args.protect_prediction and name!='no_gradient_protection':
                gradient_stats=prediction_priority_backward(lp,auxiliary,(p for p in model.parameters() if p.requires_grad),args.aux_gradient_ratio)
            else:
                loss.backward()
            optimization_total += [float(lq.detach()),gradient_stats['gradient_cosine'],
                                   gradient_stats['gradient_conflict'],gradient_stats['aux_gradient_scale']]
            if anchor_params and epoch<args.anchor_warmup:
                for p in anchor_params:p.grad=None
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            opt.step()
            with torch.no_grad():
                for tp, sp in zip(teacher.parameters(), model.parameters()):
                    tp.mul_(args.ema).add_(sp, alpha=1-args.ema)
            if spec['auxiliary'] and needs_views and cross and capacity:
                memory.push(ids,t1,t2,step)
            total += [float(lp.detach()), float(lr.detach()), float(lc.detach()), rate, 1, float(la.detach())]
        if validation_free:
            val = None
        else:
            vy, vp, _, _ = evaluate(model, datasets[1], device, adaptive=adaptive)
            val = float(np.mean((vy-vp)**2))
        row = dict(epoch=epoch+1, prediction_loss=total[0]/total[4],
                   reconstruction_loss=total[1]/total[4], contrastive_loss=total[2]/total[4],
                   trusted_fraction=total[3]/total[4], alignment_loss=total[5]/total[4],
                   validation_mse=val, adaptive=adaptive)
        row.update(dict(zip(['foreign_positive_mass','memory_positive_mass','memory_windows','uncertain_fraction'],
                            (relation_total/total[4]).tolist())))
        row.update(dict(zip(['quality_contrastive_loss','gradient_cosine','gradient_conflict','aux_gradient_scale'],
                            (optimization_total/total[4]).tolist())))
        row.update(learning_rate=used_lr,auxiliary_ramp=aux_scale)
        # Report the final weights of each epoch on all training endpoints.
        # Preserve RNG state: monitoring must not alter dropout/sampling in later epochs.
        with torch.random.fork_rng(devices=[] if device.type == 'cpu' else [device.index or 0]):
            monitor=datasets[0]
            monitor_cap=getattr(args,'train_monitor_samples',0)
            if monitor_cap and len(monitor)>monitor_cap and epoch+1<args.epochs:
                monitor=copy.copy(monitor)
                monitor.ids=monitor.ids[np.linspace(0,len(monitor.ids)-1,monitor_cap,dtype=int)]
            ty, tp, _, _ = evaluate(model, monitor, device, adaptive=adaptive)
        train_metrics = metrics(ty * info['std'][-1] + info['mean'][-1],
                                tp * info['std'][-1] + info['mean'][-1])
        row.update(train_rmse=train_metrics['RMSE'], train_mae=train_metrics['MAE'],
                   train_r2=train_metrics['R2'], train_metric_samples=len(ty))
        if branch_gate_total is not None:row['branch_weights']=(branch_gate_total/total[4]).tolist()
        if gate_total is not None:
            row.update(cross_length_loss=scale_total/total[4],scale_weights=(gate_total/total[4]).tolist())
            row.update(cross_length_uncertain_fraction=scale_relation_total[0]/total[4],
                cross_length_foreign_mass=scale_relation_total[1]/total[4])
            row['stage_anchor_coverage']=scale_relation_total[2]/total[4]
        log.append(row)
        progress_folder = Path(args.out)/name
        progress_folder.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(log).to_csv(progress_folder/'training_progress.csv', index=False)
        print(name, json.dumps(row), flush=True)
        last_stage = args.cross_warmup if spec['cross'] and spec['auxiliary'] else args.segment_warmup if spec['adaptive'] else 0
        if spec['auxiliary']:
            last_stage=max(last_stage,args.aux_start+max(1,args.aux_ramp)-1)
        eligible = not getattr(args, 'require_full_stage', False) or epoch >= last_stage
        if eligible and (validation_free or val < best):
            best, stale = val, 0
            best_adaptive, best_epoch = adaptive, epoch+1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
        if scheduler is not None:
            scheduler.step() if args.lr_schedule == 'cosine' else scheduler.step(val)
        # Allow each planned stage to execute before early stopping.
        if not validation_free and stale >= args.patience and epoch >= last_stage:
            break
    if best_state is None:
        raise ValueError('No eligible checkpoint: epochs must exceed warmup stages')
    model.load_state_dict(best_state)
    folder = Path(args.out)/name; folder.mkdir(parents=True, exist_ok=True)
    torch.save(dict(state_dict=best_state, window=args.window, adaptive=best_adaptive,
                    model_config=model_config, best_epoch=best_epoch,
                    model_type='unified' if getattr(args,'unified_config',None) is not None else 'sequence' if spec['sequence'] else 'segment',
                    features=info['features'], target=info['target'], mean=info['mean'], std=info['std'],
                    sheet=getattr(args,'sheet',None),training_config=vars(args),time_info=info.get('time'),window_policy_info=info.get('window_policy')),
               folder/'model.pt')
    pd.DataFrame(log).to_json(folder/'training.json', orient='records', indent=2)
    evaluation_set = datasets[0] if validation_free else datasets[2] if evaluate_test else datasets[1]
    y, p, lengths, ids = evaluate(model, evaluation_set, device, adaptive=best_adaptive)
    # Reload checkpoint to verify the saved model reproduces test predictions.
    loaded = model_class(**model_config).to(device)
    loaded.load_state_dict(torch.load(folder/'model.pt', map_location=device, weights_only=True)['state_dict'])
    _, repeat, _, _ = evaluate(loaded, evaluation_set, device, adaptive=best_adaptive)
    assert np.allclose(p, repeat, atol=1e-6)
    ym, ys = info['mean'][-1], info['std'][-1]
    y, p = y*ys+ym, p*ys+ym
    records = dict(row_index=ids.tolist(), truth=y.tolist(), prediction=p.tolist(),
                   segment_lengths=lengths.tolist())
    prediction_name = 'training_predictions.json' if validation_free else 'test_predictions.json' if evaluate_test else 'validation_predictions.json'
    (folder/prediction_name).write_text(json.dumps(records, indent=2), encoding='utf-8')
    details = dict(best_epoch=best_epoch, best_validation_mse=best,
                   epochs_run=len(log), training_seconds=time.perf_counter()-started,
                   parameters=sum(p.numel() for p in model.parameters()), spec=spec,
                   relation_mode=relation_mode,memory_capacity_windows=capacity,
                   mask_mode='independent' if name in ['legacy_v2','independent_masks'] else args.mask_mode,
                   view_noise_std=0. if name=='legacy_v2' else args.view_noise_std,
                   sampling_version=model_config['sampling_version'],
                   test_evaluated=evaluate_test,
                   initialization=initialization,
                   quality_mode=getattr(args,'quality_mode','soft'),
                   quality_weight=args.quality_weight if spec['auxiliary'] and spec['contrast'] and name!='no_quality' else 0.,
                   protect_prediction=spec['auxiliary'] and args.protect_prediction and name!='no_gradient_protection',
                   best_checkpoint_has_cross_training=bool(spec['cross'] and spec['auxiliary'] and best_epoch > args.cross_warmup and
                       ((spec['contrast'] and args.contrastive_weight>0) or
                        (spec['reconstruction'] and (args.reconstruction_weight>0 or args.alignment_weight>0)))))
    if validation_free:
        details['checkpoint_selection']='Final fixed epoch; no validation, no early stopping, no test feedback'
    if not validation_free and spec['auxiliary'] and spec['reconstruction'] and args.token_reconstruction and args.reconstruction_weight>0:
        details['reference_diagnostic'] = reference_diagnostic(model,datasets[1],args,device,best_adaptive,spec,folder)
    if sampling_info is not None:details['tail_sampling']=sampling_info
    (folder/'details.json').write_text(json.dumps(details,indent=2),encoding='utf-8')
    return metrics(y, p), records


@torch.no_grad()
def reference_diagnostic(model, dataset, args, device, adaptive, spec, folder):
    """Fixed validation-only masked batch; measure reference use, not final prediction causality."""
    model.eval()
    # Nonoverlapping validation windows to allow meaningful foreign candidates.
    exclusion_window=max(args.window,getattr(args,'relation_exclusion_window',0))
    selected, last = [], -exclusion_window
    for i, idx in enumerate(dataset.ids):
        if idx-last >= exclusion_window:
            selected.append(i); last = idx
        if len(selected) >= 16:
            break
    x = torch.stack([dataset[i][0] for i in selected]).to(device)
    ids = torch.tensor([dataset[i][2] for i in selected],device=device)
    gen = torch.Generator(device=device).manual_seed(123)
    v1 = (torch.rand(x.shape, generator=gen, device=device)>args.mask_rate).float()
    v2 = (torch.rand(x.shape, generator=gen, device=device)>args.mask_rate).float()
    if args.mask_mode=='shared' and not spec['independent_masks']:
        v2=v1.clone()
    v1=v1*torch.isfinite(x);v2=v2*torch.isfinite(x)
    lengths = model.lengths(x,v1*v2,adaptive)
    noise=args.view_noise_std if not spec['legacy'] else 0.
    x1=x+noise*torch.randn(x.shape,generator=gen,device=device)
    x2=x+noise*torch.randn(x.shape,generator=gen,device=device)
    a,b = model(x1,v1,lengths),model(x2,v2,lengths)
    bank=None
    if args.relation_mode=='confidence' and not spec['legacy']:
        _,q,bank,stats=confidence_relation([a,b],[a,b],ids,exclusion_window,cross=spec['cross'],
            temperature=args.temperature,threshold=args.relation_threshold,neighbors=args.relation_neighbors,
            relation_temperature=args.relation_temperature,cross_mass=args.cross_mass,static_weights=spec['static_weights'])
        rate=stats['trusted_fraction']
    else:
        _,q,rate = contrastive_relation(a['z'],b['z'],a['z'],b['z'],ids,exclusion_window,
            cross=spec['cross'],threshold=args.relation_threshold,temperature=args.temperature)
    result = {'windows':len(x),'trusted_fraction':rate,
              'note':'Student-derived diagnostic relations on validation data; not EMA training relations'}
    for mode in ['aligned','pooled','shuffled','none']:
        ref,_,attention = model.reference_tokens([a,b],q,mode,donor_bank=bank,
            max_donors=1+2*args.relation_neighbors if bank is not None else 3)
        donor=ref.reshape(2,len(x),args.segments,args.points,args.dim)[0]
        rec=model.reconstruct(x,v1,a,donor)
        mask=(1-v1)*torch.isfinite(x)
        result[mode]=float(((rec-torch.nan_to_num(x)).square()*mask).sum()/mask.sum().clamp_min(1))
        if mode == 'aligned':
            np.savez_compressed(folder/'attention_diagnostic.npz',attention=attention[0].cpu().numpy(),
                                lengths=lengths.cpu().numpy(),relations=q.cpu().numpy())
    return result


def build_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument('--relation-exclusion-window',type=int,default=0)
    ap.add_argument('--window-policy',choices=['fixed','cluster'],default='fixed')
    ap.add_argument('--window-min',type=int,default=12)
    ap.add_argument('--window-states',type=int,default=4)
    ap.add_argument('--window-persistence',type=int,default=3)
    ap.add_argument('--window-context',type=int,default=4)
    ap.add_argument('--time-column',default=None)
    ap.add_argument('--lag-mode',choices=['none','fixed','adaptive'],default='none')
    ap.add_argument('--lag-offsets',nargs='+',type=int,default=[0,5,7,9])
    ap.add_argument('--lag-radius',type=float,default=1.)
    ap.add_argument('--segmentation-mode',choices=['learned','cluster','cluster_refine','cluster_guided'],default='learned')
    ap.add_argument('--cluster-prior-weight',type=float,default=.1)
    ap.add_argument('--cluster-states',type=int,default=4)
    ap.add_argument('--cluster-min-length',type=int,default=2)
    ap.add_argument('--data', required=True)
    ap.add_argument('--sheet',default=None,help='Excel sheet name; default first sheet')
    ap.add_argument('--sampling-version',choices=['legacy','centered'],default='centered')
    ap.add_argument('--relation-mode',choices=['legacy','confidence'],default='confidence')
    ap.add_argument('--memory-windows',type=int,default=128)
    ap.add_argument('--memory-max-age',type=int,default=32)
    ap.add_argument('--relation-neighbors',type=int,default=3)
    ap.add_argument('--relation-temperature',type=float,default=.1)
    ap.add_argument('--cross-mass',type=float,default=.3)
    ap.add_argument('--deterministic',action=argparse.BooleanOptionalAction,default=True)
    ap.add_argument('--view-noise-std',type=float,default=.02)
    ap.add_argument('--init-checkpoint',default=None,help='Optional checkpoint path; {seed} expands per training seed')
    ap.add_argument('--aux-head-lr-multiplier',type=float,default=1.)
    ap.add_argument('--residual-head-lr-multiplier',type=float,default=1.)
    ap.add_argument('--quality-weight',type=float,default=0.)
    ap.add_argument('--multiscale-windows',type=int,nargs='+',default=None)
    ap.add_argument('--cross-negative-policy',choices=['all','exclude_uncertain'],default='all')
    ap.add_argument('--cross-length-mode',choices=['global','stage'],default='global')
    ap.add_argument('--train-samples-per-epoch',type=int,default=0,help='0 visits all training windows; positive caps fresh random windows per epoch')
    ap.add_argument('--cross-quality-band',type=float,default=.5)
    ap.add_argument('--cross-min-evidence',type=float,default=.1)
    ap.add_argument('--event-threshold',type=float,default=None)
    ap.add_argument('--event-background',type=int,default=6)
    ap.add_argument('--cross-length-weight',type=float,default=0.)
    ap.add_argument('--scale-fusion',choices=['learned','uniform','recent_residual'],default='learned')
    ap.add_argument('--scale-segments',type=int,nargs='+',default=None)
    ap.add_argument('--shared-segments',action='store_true')
    ap.add_argument('--stable-shared-bounds',action='store_true')
    ap.add_argument('--suffix-counts',type=int,nargs='+',default=[2,3,4])
    ap.add_argument('--dynamic-quality',action='store_true')
    ap.add_argument('--warp-weight',type=float,default=0.)
    ap.add_argument('--warp-strength',type=float,default=.15)
    ap.add_argument('--quality-mode',choices=['soft','ordinal'],default='soft')
    ap.add_argument('--quality-relation',choices=['global','projection','process'],default=argparse.SUPPRESS)
    ap.add_argument('--recent-detail-points',type=int,default=argparse.SUPPRESS)
    ap.add_argument('--quality-sigma',type=float,default=.5)
    ap.add_argument('--quality-mass',type=float,default=.5)
    ap.add_argument('--protect-prediction',action=argparse.BooleanOptionalAction,default=False)
    ap.add_argument('--aux-gradient-ratio',type=float,default=.2)
    ap.add_argument('--aux-start',type=int,default=0)
    ap.add_argument('--aux-ramp',type=int,default=1)
    ap.add_argument('--lr-schedule',choices=['constant','plateau'],default='constant')
    ap.add_argument('--lr-patience',type=int,default=3)
    ap.add_argument('--min-lr',type=float,default=1e-5)
    ap.add_argument('--target', default='NOX')
    ap.add_argument('--tail-weight',type=float,default=argparse.SUPPRESS)
    ap.add_argument('--tail-sample-fraction',type=float,default=argparse.SUPPRESS)
    ap.add_argument('--tail-sample-quantile',type=float,default=argparse.SUPPRESS)
    ap.add_argument('--tail-under-weight',type=float,default=argparse.SUPPRESS)
    ap.add_argument('--tail-low',type=float,default=argparse.SUPPRESS,help='Training-target threshold in standardized units')
    ap.add_argument('--tail-high',type=float,default=argparse.SUPPRESS,help='Training-target upper threshold in standardized units')
    ap.add_argument('--tail-normalizer',type=float,default=argparse.SUPPRESS,help='Fixed mean sample weight over training targets')
    ap.add_argument('--features', nargs='+', default=FEATURES.copy())
    ap.add_argument('--epochs', type=int, default=15)
    ap.add_argument('--window', type=int, default=24)
    ap.add_argument('--target-start-window', type=int, default=0,
                    help='0 follows window; set 24 to compare shorter windows on identical target rows')
    ap.add_argument('--require-full-stage', action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--out', default='runs/demo')
    ap.add_argument('--variants', nargs='+', choices=VARIANTS,
                    default=['fixed_supervised','adaptive_self','full'])
    ap.add_argument('--split-method', choices=['chronological','row_ranges','random_blocks'], default='chronological')
    ap.add_argument('--ratios', nargs=3, type=float, default=[0.7,0.15,0.15])
    ap.add_argument('--row-ranges', type=json.loads, default=None)
    ap.add_argument('--gap', type=int, default=0)
    ap.add_argument('--block-size', type=int, default=120)
    ap.add_argument('--stride', type=int, default=1)
    ap.add_argument('--max-rows', type=int, default=None)
    ap.add_argument('--segments', type=int, default=3)
    ap.add_argument('--points', type=int, default=8)
    ap.add_argument('--dim', type=int, default=32)
    ap.add_argument('--heads', type=int, default=4)
    ap.add_argument('--local-layers', type=int, default=1)
    ap.add_argument('--history-layers', type=int, default=1)
    ap.add_argument('--ff-multiplier', type=int, default=2)
    ap.add_argument('--dropout', type=float, default=0.0)
    ap.add_argument('--min-length', type=float, default=2.0)
    ap.add_argument('--learning-rate', type=float, default=0.001)
    ap.add_argument('--batch-size', type=int, default=32)
    ap.add_argument('--weight-decay', type=float, default=1e-4)
    ap.add_argument('--patience', type=int, default=6)
    ap.add_argument('--grad-clip', type=float, default=1.0)
    ap.add_argument('--mask-rate', type=float, default=0.2)
    ap.add_argument('--temperature', type=float, default=0.15)
    ap.add_argument('--relation-threshold', type=float, default=0.8)
    ap.add_argument('--ema', type=float, default=0.99)
    ap.add_argument('--reconstruction-weight', type=float, default=0.1)
    ap.add_argument('--contrastive-weight', type=float, default=0.05)
    ap.add_argument('--segment-warmup', type=int, default=3)
    ap.add_argument('--cross-warmup', type=int, default=5)
    ap.add_argument('--token-reconstruction', action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument('--alignment-weight', type=float, default=0.01)
    ap.add_argument('--mask-mode', choices=['independent','shared'], default='independent')
    ap.add_argument('--device', choices=['auto','cpu','cuda'], default='auto')
    ap.add_argument('--dry-run', action='store_true')
    return ap


def validate(args):
    sampling_fraction=getattr(args,'tail_sample_fraction',0.)
    if not 0<=sampling_fraction<1 or not 0<getattr(args,'tail_sample_quantile',.9)<1:
        raise ValueError('Invalid tail sampler fraction or quantile')
    tail_weight=getattr(args,'tail_weight',0.);tail_under=getattr(args,'tail_under_weight',0.)
    if not np.isfinite([tail_weight,tail_under]).all() or min(tail_weight,tail_under)<0:
        raise ValueError('Tail weights must be finite and nonnegative')
    if tail_weight or tail_under:
        if not all(hasattr(args,k) for k in ['tail_low','tail_high','tail_normalizer']):
            raise ValueError('Tail loss needs thresholds and normalizer fitted on training targets')
        if not np.isfinite([args.tail_low,args.tail_high,args.tail_normalizer]).all() or args.tail_high<=args.tail_low or args.tail_normalizer<1:
            raise ValueError('Invalid training-derived tail thresholds or normalizer')
    if getattr(args,'train_samples_per_epoch',0)<0:raise ValueError('train_samples_per_epoch must be nonnegative')
    if getattr(args,'cross_length_mode','global')=='stage':
        if (not getattr(args,'multiscale_windows',None) or getattr(args,'cross_length_weight',0)<=0
            or getattr(args,'shared_segments',False) or getattr(args,'scale_segments',None)
            or getattr(args,'event_threshold',None) is not None or args.points<3
            or getattr(args,'cross_negative_policy','all')!='all'):
            raise ValueError('Stage contrast requires independent fixed scales, >=3 points and original negative policy')
    if getattr(args,'cross_negative_policy','all') not in ['all','exclude_uncertain']:
        raise ValueError('Unknown cross-length negative policy')
    if getattr(args,'cross_quality_band',.5)<=0 or not 0<=getattr(args,'cross_min_evidence',.1)<=1:
        raise ValueError('Invalid cross-length uncertainty thresholds')
    if getattr(args,'cross_negative_policy','all')!='all' and (not getattr(args,'multiscale_windows',None) or getattr(args,'cross_length_weight',0)<=0):
        raise ValueError('Uncertain-pair exclusion requires active cross-length contrast')
    if getattr(args,'event_threshold',None) is not None:
        if (not getattr(args,'multiscale_windows',None) or args.event_threshold<=0 or getattr(args,'event_background',6)<0
            or args.window<7 or getattr(args,'shared_segments',False) or getattr(args,'scale_segments',None)
            or getattr(args,'scale_fusion','learned')!='learned'):
            raise ValueError('Event window requires original multiscale configuration and valid detector parameters')
    if getattr(args,'shared_segments',False):
        counts=args.suffix_counts
        if not getattr(args,'multiscale_windows',None) or len(counts)!=len(args.multiscale_windows) or sorted(set(counts))!=counts or counts[0]<1 or counts[-1]!=args.segments:
            raise ValueError('Shared segments require matching increasing suffix counts ending at segments')
    scales=getattr(args,'multiscale_windows',None)
    counts=getattr(args,'scale_segments',None)
    if counts is not None:
        if (not scales or getattr(args,'shared_segments',False) or len(counts)!=len(scales) or counts[-1]!=args.segments
            or any(k<1 or k>args.segments or k*args.min_length>l for k,l in zip(counts,scales))):
            raise ValueError('Invalid per-scale segment counts')
    if getattr(args,'cross_length_weight',0)<0:raise ValueError('Cross-length weight must be nonnegative')
    if getattr(args,'cross_length_weight',0)>0 and not scales:raise ValueError('Cross-length loss requires multiscale windows')
    if scales:
        first_count=counts[0] if counts else args.segments
        if len(scales)<2 or sorted(set(scales))!=scales or scales[-1]!=args.window or scales[0]<first_count*args.min_length:
            raise ValueError('Use increasing scales within segment constraints, ending at window')
        if (getattr(args,'window_policy','fixed')!='fixed' or getattr(args,'segmentation_mode','learned')!='learned'
            or getattr(args,'lag_mode','none')!='none' or getattr(args,'warp_weight',0)>0 or args.quality_mode!='ordinal'
            or any(v in ['transformer','lstm'] for v in args.variants)):
            raise ValueError('Multiscale requires learned segmentation, ordinal quality, no lag/warp/sequence baseline')
    if getattr(args,'warp_weight',0)<0 or not 0<=getattr(args,'warp_strength',.15)<1:
        raise ValueError('Require warp_weight>=0 and 0<=warp_strength<1')
    if (getattr(args,'dynamic_quality',False) or getattr(args,'warp_weight',0)>0) and (getattr(args,'window_policy','fixed')!='fixed' or getattr(args,'segmentation_mode','learned')!='learned'):
        raise ValueError('Dynamic contrast pilot requires fixed windows and learned segmentation')
    if getattr(args,'window_policy','fixed')=='cluster':
        if not args.segments*args.min_length<=args.window_min<=args.window or args.window_states<2 or not 1<=args.window_persistence<=args.window or args.window_context<0:
            raise ValueError('Invalid variable history parameters')
        if getattr(args,'segmentation_mode','learned')!='learned' or getattr(args,'lag_mode','none')!='none':
            raise ValueError('First variable-history version uses learned internal segmentation without lag branch')
    if getattr(args,'lag_mode','none')!='none':
        offsets=getattr(args,'lag_offsets',[0,5,7,9]);radius=getattr(args,'lag_radius',1.)
        if not offsets or min(offsets)<0 or len(set(offsets))!=len(offsets) or radius<0:
            raise ValueError('Invalid lag offsets/radius')
        if max(offsets)+(radius if args.lag_mode=='adaptive' else 0)>args.window-1:
            raise ValueError('Lag search range must fit inside the input window')
    if getattr(args,'segmentation_mode','learned')!='learned':
        if getattr(args,'cluster_states',4)<2 or not 2<=getattr(args,'cluster_min_length',2)<=args.window:
            raise ValueError('Cluster mode needs >=2 states and 2<=cluster_min_length<=window')
    for key in ['window','epochs','threads','stride','batch_size','patience','block_size',
                'segments','points','dim','heads','local_layers','history_layers','ff_multiplier','memory_max_age','relation_neighbors',
                'aux_ramp','lr_patience']:
        if getattr(args, key) < 1:
            raise ValueError(f'{key} must be positive')
    for key in ['gap','quality_weight','aux_start','view_noise_std','memory_windows','target_start_window','segment_warmup','cross_warmup','weight_decay','reconstruction_weight','contrastive_weight','alignment_weight']:
        if getattr(args, key) < 0:
            raise ValueError(f'{key} must be nonnegative')
    if not 0 < args.mask_rate < 1 or not 0 <= args.ema < 1 or not -1 <= args.relation_threshold <= 1:
        raise ValueError('Require mask_rate in (0,1), ema in [0,1), relation_threshold in [-1,1]')
    if args.relation_mode=='confidence' and not -1<args.relation_threshold<1:
        raise ValueError('Confidence relations require threshold strictly between -1 and 1')
    if not 0<=args.cross_mass<1 or args.relation_temperature<=0:
        raise ValueError('Require 0<=cross_mass<1 and positive relation_temperature')
    if min(args.quality_sigma,args.aux_gradient_ratio,args.min_lr,args.aux_head_lr_multiplier)<=0 or not 0<=args.quality_mass<1 or args.min_lr>args.learning_rate:
        raise ValueError('Invalid quality/gradient/scheduler parameters')
    if min(args.temperature,args.learning_rate,args.grad_clip) <= 0:
        raise ValueError('temperature, learning_rate, grad_clip must be positive')
    if args.max_rows is not None and args.max_rows < 1:
        raise ValueError('max_rows must be positive or None')
    if not args.variants or len(set(args.variants)) != len(args.variants) or not set(args.variants) <= set(VARIANTS):
        raise ValueError('Invalid or duplicate variants')
    if args.window < 2 or args.dim % args.heads or args.min_length <= 0 or args.segments*args.min_length > args.window:
        raise ValueError('Require window>=2, dim % heads == 0, segments*min_length <= window')
    if not 0 <= args.dropout < 1:
        raise ValueError('dropout must be in [0,1)')
    if args.split_method != 'chronological' and args.gap:
        raise ValueError('gap is used only for chronological splitting')


def main(args=None):
    if args is None:
        args = build_parser().parse_args()
    validate(args)
    random.seed(args.seed); np.random.seed(args.seed); torch.set_num_threads(args.threads)
    device = torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise ValueError('CUDA requested but unavailable; choose cpu or auto')
    root = Path(args.out); root.mkdir(parents=True, exist_ok=True)
    raw, datasets, info = prepare(args.data, args.window, args.target, args)
    info.update(config=vars(args), device=str(device), torch_version=torch.__version__)
    (root/'data_audit.json').write_text(json.dumps(info, indent=2), encoding='utf-8')
    print('Data:', info['rows'], 'rows; windows:', info['split_windows'], 'split:', args.split_method, flush=True)
    if args.dry_run:
        print('Configuration/data check passed. Training skipped.', flush=True)
        return
    # A current-row ridge is a useful test of whether temporal complexity helps at all.
    xtr = datasets[0].x[datasets[0].ids].numpy(); ytr = datasets[0].y[datasets[0].ids].numpy()
    xval = datasets[1].x[datasets[1].ids].numpy(); yval = datasets[1].y[datasets[1].ids].numpy()
    ridges = [Ridge(alpha=a).fit(xtr, ytr) for a in [0.1, 1, 10, 100]]
    ridge = min(ridges, key=lambda m: mean_squared_error(yval, m.predict(xval)))
    ytest = datasets[2].y[datasets[2].ids].numpy()*info['std'][-1]+info['mean'][-1]
    rp = ridge.predict(datasets[2].x[datasets[2].ids].numpy())*info['std'][-1]+info['mean'][-1]
    results = {'ridge_current_row': metrics(ytest, rp)}
    records = {}
    for name in args.variants:
        results[name], records[name] = train_variant(name, datasets, info, args, device)
        (root/'metrics.json').write_text(json.dumps(results, indent=2), encoding='utf-8')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 1, figsize=(12, 7), constrained_layout=True)
    ax[0].plot(datasets[2].ids, ytest, color='black', label='Observed', linewidth=1.5)
    for name, rec in records.items():
        ax[0].plot(rec['row_index'], rec['prediction'], label=name, alpha=.8)
    ax[0].set(ylabel=args.target, title='Held-out rows: preliminary single-seed comparison'); ax[0].legend()
    chosen = records.get('full', next(iter(records.values())))
    ll = np.array(chosen['segment_lengths'])
    for k in range(ll.shape[1]):
        ax[1].plot(chosen['row_index'], ll[:, k], label=f'Segment {k+1}')
    ax[1].set(xlabel='Original row index (timestamps unavailable)', ylabel='Length in row steps',
              title='Learned segment lengths; not verified operating-mode boundaries'); ax[1].legend()
    fig.savefig(root/'results.png', dpi=160); plt.close(fig)
    print(json.dumps(results, indent=2), flush=True)


if __name__ == '__main__':
    main()
