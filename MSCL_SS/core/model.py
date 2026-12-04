"""Research prototype: differentiable segmentation and hierarchical Transformers."""
import torch
from torch import nn
from torch.nn import functional as F


class SegmentTransformer(nn.Module):
    def __init__(self, channels=9, window=24, segments=3, points=8, dim=32,
                 heads=4, local_layers=1, history_layers=1, ff_multiplier=2,
                 dropout=0.0, min_length=2.0, token_reconstruction=False, sampling_version='legacy',quality_projection=False,
                 segmentation_mode='learned', cluster_centers=None, cluster_min_length=2, cluster_prior_weight=.1,
                 lag_mode='none', lag_offsets=(0,5,7,9), lag_radius=1.,variable_window=False):
        super().__init__()
        if min(channels, window, segments, points, dim, heads, local_layers, history_layers, ff_multiplier) < 1:
            raise ValueError('Network sizes must be positive')
        if window < 2 or dim % heads or min_length <= 0 or segments*min_length > window:
            raise ValueError('Require window>=2, dim divisible by heads, and segments*min_length<=window')
        if not 0 <= dropout < 1:
            raise ValueError('dropout must be in [0,1)')
        self.min_length = min_length
        self.variable_window=variable_window
        if segmentation_mode not in ['learned','cluster','cluster_refine','cluster_guided']:
            raise ValueError('Unknown segmentation mode')
        self.segmentation_mode=segmentation_mode
        self.cluster_min_length=cluster_min_length
        if not 0<=cluster_prior_weight<=1:raise ValueError('cluster_prior_weight must be in [0,1]')
        self.cluster_prior_weight=cluster_prior_weight
        if segmentation_mode!='learned':
            if cluster_centers is None or cluster_min_length<2 or cluster_min_length>window:
                raise ValueError('Cluster segmentation needs fitted centers and minimum >=2, <=window')
            self.register_buffer('cluster_centers',torch.tensor(cluster_centers,dtype=torch.float32))
        if sampling_version not in ['legacy','centered']:
            raise ValueError('Unknown sampling_version')
        self.sampling_version = sampling_version
        self.token_reconstruction = token_reconstruction
        self.channels, self.window = channels, window
        self.segments, self.points, self.dim = segments, points, dim
        self.boundary = nn.Sequential(nn.Flatten(), nn.Linear(window*channels*2, 64),
                                      nn.GELU(), nn.Linear(64, segments))
        nn.init.zeros_(self.boundary[-1].weight)
        nn.init.zeros_(self.boundary[-1].bias)
        self.embed = nn.Linear(channels*2, dim)
        self.local_pos = nn.Parameter(torch.randn(1, points, dim)*0.02)
        layer = lambda: nn.TransformerEncoderLayer(dim, heads, dim*ff_multiplier, dropout=dropout,
                                                    batch_first=True, activation='gelu')
        self.local = nn.TransformerEncoder(layer(), local_layers, enable_nested_tensor=False)
        self.history = nn.TransformerEncoder(layer(), history_layers, enable_nested_tensor=False)
        self.time_embed = nn.Linear(2, dim)
        self.query = nn.Parameter(torch.randn(1, 1, dim)*0.02)
        self.readout = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.regressor = nn.Sequential(nn.Linear(2*dim, dim), nn.GELU(), nn.Linear(dim, 1))
        self.project = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, dim))
        self.decoder = nn.Sequential(nn.Linear(2*dim+2*channels+1, dim*2), nn.GELU(),
                                     nn.Linear(dim*2, channels))
        if token_reconstruction:
            self.cross_attention = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
            self.cross_norm = nn.LayerNorm(dim)
        self.quality_projection=quality_projection
        if quality_projection:
            self.quality_project=nn.Sequential(nn.Linear(2*dim,dim),nn.GELU(),nn.Linear(dim,dim))
        if lag_mode not in ['none','fixed','adaptive']:raise ValueError('Unknown lag mode')
        self.lag_mode=lag_mode
        if lag_mode!='none':
            from lag_features import LagEvidence
            self.lag_evidence=LagEvidence(channels,window,2*dim,lag_offsets,lag_mode=='adaptive',lag_radius)

    def lengths(self, x, visible, adaptive=True):
        # Only visible values enter the segmenter; no complete-data shortcut.
        span=self.window
        if self.variable_window:
            valid=torch.isfinite(x).all(-1)
            span=valid.sum(-1,keepdim=True).to(x.dtype)
            visible=visible*valid[...,None]
            x=torch.nan_to_num(x)
        logits = self.boundary(torch.cat([x*visible, visible], -1))
        if self.segmentation_mode!='learned':
            from cluster_segmentation import state_lengths
            prior=state_lengths(x,visible,self.cluster_centers,self.segments,self.cluster_min_length)
            if self.segmentation_mode=='cluster_guided':
                # Keep the original token capacity: subdivide longest state runs.
                for _ in range(self.segments-1):
                    need=(prior>0).sum(-1)<self.segments
                    end=prior.cumsum(-1)
                    index=prior.argmax(-1,keepdim=True)
                    midpoint=end.gather(1,index)-prior.gather(1,index)/2
                    cuts=torch.cat([end[:,:-1],midpoint],-1).sort(-1).values
                    divided=torch.diff(torch.cat([torch.zeros_like(cuts[:,:1]),cuts],-1),dim=-1)
                    prior=torch.where(need[:,None],divided,prior)
                base=self.min_length+(self.window-self.segments*self.min_length)*(logits if adaptive else logits*0).softmax(-1)
                weight=self.cluster_prior_weight if adaptive else 0.
                return (1-weight)*base+weight*prior
            if self.segmentation_mode=='cluster' or not adaptive:
                return prior
            active=prior>0
            # Preserve state-derived segment count; learn a bounded redistribution.
            minimum=float(self.cluster_min_length)
            residual=(prior-minimum).clamp_min(0)
            weighted=residual*torch.exp(logits.clamp(-2,2))
            refined=minimum+weighted/weighted.sum(-1,keepdim=True).clamp_min(1e-8)*residual.sum(-1,keepdim=True)
            return torch.where(active,.75*prior+.25*refined,torch.zeros_like(prior))
        if not adaptive:
            logits = logits*0
        minimum = self.min_length
        return minimum + (span-self.segments*minimum)*logits.softmax(-1)

    def forward(self, x, visible=None, lengths=None, adaptive=True):
        if visible is None:
            visible = torch.ones_like(x)
        if lengths is None:
            lengths = self.lengths(x, visible, adaptive)
        b, t, _ = x.shape
        offset=x.new_zeros(b,1)
        if self.variable_window:
            valid=torch.isfinite(x).all(-1)
            if (valid[:,:-1] & ~valid[:,1:]).any() or (~valid[:,-1]).any():
                raise ValueError('Variable history must have only a leading padding prefix')
            offset=(t-valid.sum(-1,keepdim=True)).to(x.dtype)
            visible=visible*valid[...,None];x=torch.nan_to_num(x)
        end = lengths.cumsum(-1)+offset
        start = end-lengths
        phase = (torch.arange(self.points, device=x.device)+0.5)/self.points
        position = (start[..., None]+lengths[..., None]*phase-0.5).clamp(0, t-1)
        if self.variable_window:position=torch.maximum(position,offset[...,None])
        # Differentiable sampling at fixed relative positions inside variable-length segments.
        grid = torch.stack([position/(t-1)*2-1, torch.zeros_like(position)], -1)
        inp = torch.cat([x*visible, visible], -1).transpose(1, 2).unsqueeze(2)
        samples = F.grid_sample(inp, grid, align_corners=True, padding_mode='border')
        samples = samples.permute(0, 2, 3, 1).reshape(b*self.segments, self.points, -1)
        tokens = self.local(self.embed(samples)+self.local_pos)
        h = tokens.mean(1).reshape(b, self.segments, self.dim)
        z = F.normalize(self.project(h), dim=-1)
        timing = torch.stack([lengths/t, (t-end)/t], -1)
        active=lengths>0
        padding=~active if self.segmentation_mode in ['cluster','cluster_refine'] or not active.all() else None
        hist = self.history(h+self.time_embed(timing),src_key_padding_mask=padding)
        context, _ = self.readout(self.query.expand(b, -1, -1), hist, hist,key_padding_mask=padding, need_weights=False)
        last=hist[torch.arange(b,device=x.device),active.sum(-1)-1]
        window_feature=torch.cat([context[:, 0], last], -1)
        if self.lag_mode!='none':
            window_feature=window_feature+self.lag_evidence(x,visible)
        pred = self.regressor(window_feature).squeeze(-1)
        result = {'prediction': pred, 'window_feature': window_feature, 'h': h, 'z': z, 'lengths': lengths,
                'tokens': tokens.reshape(b, self.segments, self.points, self.dim),'active':active,'offset':offset}
        if self.quality_projection:
            result['quality_z']=F.normalize(self.quality_project(window_feature),dim=-1)
        return result

    def reference_tokens(self, outputs, q, mode='aligned', donor_bank=None, max_donors=3):
        """Cross-attend to local tokens from up to max_donors q-positive views.

        q is the detached relationship PRIOR; student queries/keys/values are trainable.
        Aligned here means learned soft correspondence, not guaranteed DTW alignment.
        """
        queries = torch.cat([o['tokens'].flatten(0, 1) for o in outputs], 0)
        bank = queries if donor_bank is None else donor_bank
        n, p, d = queries.shape
        if q.shape != (n, len(bank)):
            raise ValueError('q must match current queries and donor bank')
        weights, indices = q.topk(min(max_donors, len(bank)), dim=-1)
        donors = bank[indices]
        if mode == 'shuffled':
            donors = bank[torch.roll(indices, 1, 0)]
        if mode == 'none':
            return torch.zeros_like(queries), queries.sum()*0, None
        if mode == 'pooled':
            pooled = (donors.mean(2)*weights[..., None]).sum(1)
            return pooled[:, None, :].expand(-1, p, -1), bank.sum()*0, None
        count = donors.size(1)
        values = donors.reshape(n, count*p, d)
        # log q becomes an additive attention prior for each donor token.
        prior = weights.clamp_min(1e-12).log().repeat_interleave(p, -1)
        prior = prior.masked_fill(weights.repeat_interleave(p, -1) == 0, float('-inf'))
        mask = prior[:, None, :].expand(-1, p, -1)
        mask = mask.repeat_interleave(self.cross_attention.num_heads, dim=0)
        reference, attention = self.cross_attention(queries, values, values, attn_mask=mask,
                                                    need_weights=True)
        reference = self.cross_norm(reference)
        attn = attention.reshape(n, p, count, p)
        position = (torch.arange(p, device=bank.device)+.5)/p
        mass = attn.sum(-1).clamp_min(1e-8)
        expected = (attn*position).sum(-1)/mass
        # Penalize backwards progression, weighted by the donor prior. Soft only.
        monotonic = (F.relu(expected[:, :-1]-expected[:, 1:]).square()*weights[:, None]).sum()
        # Padded query segments do not contribute to alignment regularization.
        if self.segmentation_mode in ['cluster','cluster_refine']:
            active=torch.cat([o['active'].flatten() for o in outputs])
            penalty=(F.relu(expected[:, :-1]-expected[:, 1:]).square()*weights[:, None]).sum((1,2))
            monotonic=(penalty*active).sum()/(active.sum().clamp_min(1)*max(p-1,1))
        else:
            monotonic = monotonic/(n*max(p-1, 1))
        return reference, monotonic, attention

    def reconstruct(self, x, visible, output, donor):
        if self.variable_window:
            visible=visible*torch.isfinite(x);x=torch.nan_to_num(x)
        lengths = output['lengths']
        end = lengths.cumsum(-1)+output.get('offset',0)
        start = end-lengths
        time = torch.arange(self.window, device=x.device)+0.5
        assign = torch.sigmoid((time[None, None, :]-start[..., None])/0.7)
        assign = assign*torch.sigmoid((end[..., None]-time[None, None, :])/0.7)
        assign = assign*(lengths>0)[...,None]
        assign = assign/assign.sum(1, keepdim=True).clamp_min(1e-8)
        if donor.ndim == 4:
            # Decode each original row from its RELATIVE position in each segment.
            relative = ((time[None, None, :]-start[..., None])/lengths[..., None].clamp_min(1e-8)).clamp(0, 1)
            # Encoder samples cell centers (j+.5)/P, not endpoints j/(P-1).
            # Legacy remains loadable for existing checkpoints.
            coordinate = self.relative_token_grid(relative)
            grid = torch.stack([coordinate, torch.zeros_like(relative)], -1)
            grid = grid.reshape(-1, 1, self.window, 2)
            def interpolate(tokens):
                b, k, p, d = tokens.shape
                vals = tokens.reshape(b*k, p, d).transpose(1, 2).unsqueeze(2)
                sampled = F.grid_sample(vals, grid, align_corners=True, padding_mode='border')
                sampled = sampled.squeeze(2).transpose(1, 2).reshape(b, k, self.window, d)
                return (sampled*assign[..., None]).sum(1)
            own, other = interpolate(output['tokens']), interpolate(donor)
        else:
            own = torch.einsum('bkt,bkd->btd', assign, output['h'])
            other = torch.einsum('bkt,bkd->btd', assign, donor)
        clock = (time/self.window).view(1, -1, 1).expand(x.size(0), -1, -1)
        return self.decoder(torch.cat([own, other, x*visible, visible, clock], -1))

    def relative_token_grid(self, relative):
        if self.sampling_version == 'legacy':
            return 2*relative-1
        if self.points == 1:
            return torch.zeros_like(relative)
        return 2*(relative*self.points-.5)/(self.points-1)-1


def contrastive_relation(z1, z2, teacher1, teacher2, row_ids, window,
                         cross=False, temperature=0.15, threshold=0.8):
    """q is detached teacher supervision; p comes exclusively from the student.

    Overlapping foreign windows and nonmatching same-window segments are excluded.
    Cross positives must be mutual nearest neighbors stable in BOTH masked views.
    """
    b, k, d = z1.shape
    z = torch.cat([z1.reshape(-1, d), z2.reshape(-1, d)])
    m = b*k
    n = 2*m
    base = torch.arange(m, device=z.device)
    mate = (torch.arange(n, device=z.device)+m) % n
    owner = row_ids.repeat_interleave(k).repeat(2)
    valid = (owner[:, None]-owner[None, :]).abs() >= window
    valid[torch.arange(n), mate] = True
    with torch.no_grad():
        a, c = teacher1.reshape(m, d), teacher2.reshape(m, d)
        score = torch.minimum(a@a.T, c@c.T)
        foreign = (owner[:m, None]-owner[None, :m]).abs() >= window
        score = score.masked_fill(~foreign, -2)
        best = score.argmax(-1)
        mutual = best[best] == base
        trusted = mutual & (score[base, best] >= threshold) & cross
        q = torch.zeros(n, n, device=z.device)
        q[torch.arange(n), mate] = 1.0
        for view in range(2):
            anchor = base[trusted]+view*m
            q[anchor, mate[anchor]] = 0.8
            q[anchor, best[trusted]] += 0.1
            q[anchor, best[trusted]+m] += 0.1
        assert torch.all(q[~valid] == 0)
    logits = (z@z.T/temperature).masked_fill(~valid, -1e4)
    loss = -(q*F.log_softmax(logits, -1)).sum(-1).mean()
    return loss, q, float(trusted.float().mean())


class SequenceBaseline(nn.Module):
    """Plain Transformer/LSTM using exactly the same historical input windows."""
    def __init__(self, channels=9, window=24, dim=32, heads=4, local_layers=1,
                 history_layers=1, ff_multiplier=2, dropout=0., kind='transformer', **unused):
        super().__init__()
        self.window = window
        self.embed = nn.Linear(channels, dim)
        self.position = nn.Parameter(torch.randn(1, window, dim)*.02)
        self.kind = kind
        depth = local_layers+history_layers
        if kind == 'transformer':
            layer = nn.TransformerEncoderLayer(dim, heads, dim*ff_multiplier,
                                               dropout=dropout, batch_first=True, activation='gelu')
            self.encoder = nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)
        else:
            self.encoder = nn.LSTM(dim, dim, depth, dropout=dropout if depth > 1 else 0,
                                   batch_first=True)
        self.head = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, 1))

    def forward(self, x, adaptive=False):
        h = self.embed(x)+self.position
        h = self.encoder(h)
        if isinstance(h, tuple):
            h = h[0]
        return dict(prediction=self.head(h[:, -1]).squeeze(-1),
                    lengths=x.new_full((len(x), 1), self.window))
