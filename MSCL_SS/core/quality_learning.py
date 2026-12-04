"""Window-level quality supervision and prediction-priority gradient combination.

Quality labels describe window endpoints, never internal segment labels. No labels
are passed into the model forward path or used during inference.
"""
import torch
from torch.nn import functional as F


def ordinal_contrast(features, quality, row_ids, window, temperature=.2, pair_weights=None):
    """RNC-inspired single-view regression ordering on prediction features.

    For each i,j, compare j against nonoverlapping k with |yi-yk|>=|yi-yj|.
    Equal target distances share the same denominator (no arbitrary tie order).
    Labels and eligibility are detached. No instance-identity positive dominates.
    """
    z=F.normalize(features,dim=-1)
    logits=(z@z.T)/temperature
    with torch.no_grad():
        delta=(quality.detach()[:,None]-quality.detach()[None,:]).abs()
        valid=(row_ids[:,None]-row_ids[None,:]).abs()>=window
        valid.fill_diagonal_(False)
        denominator=(delta[:,None,:]>=delta[:,:,None]) & valid[:,None,:]
        # Invalid pairs still get a finite denominator, then are excluded below.
        denominator=denominator | (~valid[:,:,None])
    log_den=torch.logsumexp(logits[:,None,:].expand_as(denominator).masked_fill(~denominator,-torch.inf),dim=-1)
    terms=(log_den-logits)[valid]
    if not terms.numel():return features.sum()*0
    if pair_weights is not None:
        # Keep the original normalization: incompatible pairs weaken, not redistribute, supervision.
        return (terms*pair_weights.detach()[valid]).mean()
    return terms.mean()


@torch.no_grad()
def dynamic_weights(x, floor=.25):
    """Observed standardized first-difference compatibility, not physical regime labels."""
    d=torch.diff(x,dim=1).flatten(1)
    z=F.normalize(d,dim=-1)
    cosine=(z@z.T).clamp(0,1)
    return floor+(1-floor)*cosine


def warp_segments(x, lengths, strength=.15):
    """Monotone within-segment time warp, fixed segment boundaries and window endpoints."""
    b,t,c=x.shape
    ends=lengths.detach().cumsum(-1);starts=ends-lengths.detach()
    time=torch.arange(t,device=x.device,dtype=x.dtype)[None,:]+.5
    index=(time[:,:,None]>=ends[:,None,:]).sum(-1).clamp_max(lengths.size(1)-1)
    start=starts.gather(1,index);span=lengths.detach().gather(1,index)
    phase=((time-start)/span).clamp(0,1)
    amplitude=(torch.rand_like(lengths)*2-1)*strength
    phase=phase+amplitude.gather(1,index)*torch.sin(2*torch.pi*phase)/(2*torch.pi)
    position=(start+span*phase-.5).clamp(0,t-1)
    position[:,0]=0;position[:,-1]=t-1
    grid=torch.stack([2*position/(t-1)-1,torch.zeros_like(position)],-1)[:,None]
    warped=F.grid_sample(x.transpose(1,2)[:,:,None],grid,align_corners=True,padding_mode='border')
    return warped.squeeze(2).transpose(1,2)


def quality_contrast(outputs, teachers, quality, row_ids, window, sigma=.5, temperature=.2, foreign_mass=.5):
    z=torch.cat([o['quality_z'] for o in outputs])
    b=len(quality)
    with torch.no_grad():
        dy=(quality[:,None]-quality[None,:])/sigma
        # Dynamic compatibility is teacher-derived; label closeness alone is insufficient.
        similarity=torch.minimum(*[t['quality_z'].detach()@t['quality_z'].detach().T for t in teachers])
        compatibility=((similarity+1)/2).clamp_min(1e-4)
        foreign=(row_ids[:,None]-row_ids[None,:]).abs()>=window
        weights=torch.exp(-.5*dy.square())*compatibility*foreign
        confidence=weights.amax(-1)
        weights=weights/weights.sum(-1,keepdim=True).clamp_min(1e-8)
        mass=foreign_mass*confidence
        q=torch.zeros(2*b,2*b,device=z.device)
        for view in range(2):
            rows=torch.arange(b,device=z.device)+view*b
            mate=torch.arange(b,device=z.device)+(1-view)*b
            q[rows,mate]=1-mass
            q[rows,:b]+=weights*(mass/2)[:,None]
            q[rows,b:]+=weights*(mass/2)[:,None]
        valid=foreign.repeat(2,2)
        idx=torch.arange(2*b,device=z.device)
        valid[idx,(idx+b)%(2*b)]=True
    logits=(z@z.T/temperature).masked_fill(~valid,-1e4)
    loss=-(q*F.log_softmax(logits,-1)).sum(-1).mean()
    return loss,q


def prediction_priority_backward(prediction_loss, auxiliary_loss, parameters, max_ratio=.2):
    """Project conflicting auxiliary gradients off the prediction gradient.

    Bounds the Euclidean norm on shared parameters. This is a first-order gradient
    safeguard, not a guarantee about the AdamW step, future loss or generalization.
    Auxiliary-only parameters retain their own weighted gradients.
    """
    params=list(parameters)
    gp=torch.autograd.grad(prediction_loss,params,retain_graph=True,allow_unused=True)
    ga=torch.autograd.grad(auxiliary_loss,params,allow_unused=True)
    shared=[i for i,(p,a) in enumerate(zip(gp,ga)) if p is not None and a is not None]
    if not shared:
        for param,p,a in zip(params,gp,ga):
            param.grad=p if a is None else a if p is None else p+a
        return dict(gradient_cosine=0.,gradient_conflict=0.,aux_gradient_scale=1.)
    dot=sum((gp[i]*ga[i]).sum() for i in shared)
    pnorm=sum(gp[i].square().sum() for i in shared)
    anorm=sum(ga[i].square().sum() for i in shared)
    cosine=dot/(pnorm*anorm).sqrt().clamp_min(1e-12)
    projection=dot.clamp_max(0)/pnorm.clamp_min(1e-12)
    corrected={i:ga[i]-projection*gp[i] for i in shared}
    norm=sum(v.square().sum() for v in corrected.values()).sqrt()
    scale=(max_ratio*pnorm.sqrt()/norm.clamp_min(1e-12)).clamp_max(1.)
    for i,(param,p,a) in enumerate(zip(params,gp,ga)):
        param.grad=p+scale*corrected[i] if i in corrected else p if a is None else a if p is None else p+a
    return dict(gradient_cosine=float(cosine),gradient_conflict=float(dot<0),aux_gradient_scale=float(scale))
