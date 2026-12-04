"""Input-gated current, multiscale-history and causal-local prediction experts.

All active experts train jointly. Labels never enter the gate. Historical
auxiliary fields remain those of the historical encoder, not the fused experts.
"""
import torch
from torch import nn
from multiscale_model import MultiScaleSegmentTransformer
from local_dynamics import CausalBlock


class UnifiedSoftSensor(nn.Module):
    branch_names=('current','history','local')

    def __init__(self, unified_config, **kwargs):
        super().__init__()
        cfg=dict(unified_config)
        self.active=tuple(bool(cfg.get('use_'+n,True)) for n in self.branch_names)
        if not any(self.active):raise ValueError('At least one branch is required')
        if kwargs.get('current_anchor_config') or kwargs.get('recent_detail_points',0):
            raise ValueError('Unified experts replace legacy anchor/residual paths')
        self.channels=kwargs['channels'];self.window=kwargs['window'];self.dim=kwargs['dim']
        self.scales=tuple(kwargs['scales']);self.local_points=int(cfg['local_points'])
        if not 1<=self.local_points<=self.window:raise ValueError('Invalid local support')
        self.uniform_gate=cfg.get('uniform_gate',False)
        d=self.dim;drop=kwargs.get('dropout',.05)
        # Construct in fixed order. Paired runner copies common initialization
        # from a full reference model, so removed branches cannot shift RNG draws.
        if self.active[1]:self.history=MultiScaleSegmentTransformer(**kwargs)
        if self.active[0]:
            self.current_encoder=nn.Sequential(nn.Linear(2*self.channels,d),nn.GELU(),nn.Dropout(drop),nn.Linear(d,2*d),nn.GELU())
            self.current_head=nn.Linear(2*d,1)
        if self.active[2]:
            width=d//2
            self.local_input=nn.Conv1d(2*self.channels,width,1)
            self.local_blocks=nn.Sequential(*[CausalBlock(width,k,drop) for k in (1,2,4)])
            self.local_encoder=nn.Sequential(nn.Linear(2*width,2*d),nn.GELU())
            self.local_head=nn.Linear(2*d,1)
        self.branch_gate=nn.Sequential(nn.Linear(6*d,d),nn.GELU(),nn.Linear(d,3))
        nn.init.zeros_(self.branch_gate[-1].weight);nn.init.zeros_(self.branch_gate[-1].bias)
        self.register_buffer('active_mask',torch.tensor(self.active,dtype=torch.bool))

    @property
    def quality_project(self):return self.history.quality_project

    def lengths(self,x,visible,adaptive=True):
        if not self.active[1]:return x.new_full((len(x),1),self.window)
        return self.history.lengths(x,visible,adaptive)

    def reference_tokens(self,*args,**kwargs):return self.history.reference_tokens(*args,**kwargs)

    def reconstruct(self,*args,**kwargs):return self.history.reconstruct(*args,**kwargs)

    def forward(self,x,visible=None,lengths=None,adaptive=True):
        finite=torch.isfinite(x)
        mask=finite.to(x.dtype) if visible is None else visible.to(x.dtype)*finite
        values=torch.nan_to_num(x)*mask
        z=x.new_zeros((len(x),2*self.dim));p=x.new_zeros(len(x))
        features=[z,z,z];predictions=[p,p,p]
        if self.active[1]:
            result=self.history(x,mask,lengths,adaptive)
            features[1]=result['window_feature'];predictions[1]=result['prediction']
        else:
            result=dict(lengths=x.new_full((len(x),1),self.window),
                        scale_weights=x.new_zeros((len(x),len(self.scales))))
        if self.active[0]:
            features[0]=self.current_encoder(torch.cat([values[:,-1],mask[:,-1]],-1))
            predictions[0]=self.current_head(features[0]).squeeze(-1)
        if self.active[2]:
            recent=torch.cat([values[:,-self.local_points:],mask[:,-self.local_points:]],-1).transpose(1,2)
            h=self.local_blocks(self.local_input(recent))
            features[2]=self.local_encoder(torch.cat([h[:,:,-1],h.mean(-1)],-1))
            predictions[2]=self.local_head(features[2]).squeeze(-1)
        logits=self.branch_gate(torch.cat(features,-1))
        if self.uniform_gate:logits=logits*0
        weights=logits.masked_fill(~self.active_mask[None],-torch.inf).softmax(-1)
        experts=torch.stack(predictions,-1)
        result.update(prediction=(weights*experts).sum(-1),branch_weights=weights,branch_predictions=experts)
        return result
