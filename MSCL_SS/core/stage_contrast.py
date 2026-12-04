"""Local overlap targets, dynamic-stage soft neighbours, unrestricted prediction history.

Only local (pre-history-attention) embeddings enter this loss. A matched segment
must have its complete interpolation support inside the two scales' common range.
No hard phase labels or physical state identification are claimed.
"""
import torch
from torch.nn import functional as F


def geometry(lengths, scales, points):
    window=max(scales)
    origin=lengths.new_tensor([window-s for s in scales])[None,:,None]
    end=origin+lengths.cumsum(-1);start=end-lengths
    phase=(torch.arange(points,device=lengths.device)+.5)/points
    pos=(start[...,None]+lengths[...,None]*phase-.5).clamp(0,window-1)
    pos=torch.maximum(pos,origin[...,None])
    return start,end,pos


def phase_features(x,pos):
    """Scale-normalized progress shape plus magnitude: no unit-speed invariance.

    Both rising-then-falling and flat paths can have zero net change; half-path
    changes and total variation distinguish them. Quality labels are not used.
    """
    b,s,k,p=pos.shape
    grid=torch.stack([2*pos/(x.size(1)-1)-1,torch.zeros_like(pos)],-1).reshape(b,s*k,p,2)
    sampled=F.grid_sample(x.transpose(1,2).unsqueeze(2),grid,align_corners=True,padding_mode='border')
    sampled=sampled.permute(0,2,3,1).reshape(b,s,k,p,-1)
    mid=p//2;early=sampled[...,mid,:]-sampled[...,0,:]
    late=sampled[...,-1,:]-sampled[...,mid,:]
    variation=sampled.diff(dim=-2).abs().sum(-2)
    duration=(pos[...,-1]-pos[...,0]).clamp_min(1)[...,None]
    return torch.cat([early,late,late-early,variation,(early+late)/duration],-1)


def relation_targets(teacher,x,quality,ids,scales,points,sigma=.5):
    with torch.no_grad():
        lengths=teacher['scale_lengths'].detach();b,s,k=lengths.shape
        start,end,pos=geometry(lengths,scales,points)
        start=start.flatten();end=end.flatten()
        lo=pos[...,0].floor().flatten();hi=pos[...,-1].ceil().flatten()
        endpoint=ids[:,None,None].expand(b,s,k).flatten()
        scale=lengths.new_tensor(scales)[None,:,None].expand(b,s,k).flatten()
        common_start=max(scales)-torch.minimum(scale[:,None],scale[None,:])
        contained=(lo[:,None]>=common_start)&(lo[None,:]>=common_start)
        overlap=(torch.minimum(end[:,None],end[None,:])-torch.maximum(start[:,None],start[None,:])).clamp_min(0)
        positive=(endpoint[:,None]==endpoint[None,:])&(scale[:,None]!=scale[None,:])&contained&(overlap>0)
        # Full original window supports provide conservative temporal exclusion.
        foreign=(endpoint[:,None]<endpoint[None,:]-scale[None,:]+1)|(endpoint[None,:]<endpoint[:,None]-scale[:,None]+1)
        eligible=positive.any(-1)
        foreign=foreign&eligible[:,None]&eligible[None,:]&(scale[:,None]!=scale[None,:])
        tz=F.normalize(teacher['scale_local_z'].flatten(0,2),dim=-1)
        descriptor=phase_features(x,pos).flatten(0,2)
        distance=torch.cdist(descriptor,descriptor).square()/descriptor.size(-1)
        stage=torch.exp(-distance/2)
        y=quality[:,None,None].expand(b,s,k).flatten()
        affinity=torch.exp(-.5*((y[:,None]-y[None,:])/sigma).square())
        affinity=affinity*((tz@tz.T-.8)/.2).clamp(0,1)*stage*foreign
        mass=.3*affinity.amax(-1,keepdim=True)
        common=overlap*positive
        target=(1-mass)*common/common.sum(-1,keepdim=True).clamp_min(1e-8)
        target+=mass*affinity/affinity.sum(-1,keepdim=True).clamp_min(1e-8)
        allowed=positive|foreign
        return target,allowed,eligible,dict(
            cross_length_uncertain_fraction=0.,cross_length_foreign_mass=float(mass[eligible].mean()) if eligible.any() else 0.,
            stage_anchor_coverage=float(eligible.float().mean()))


def stage_contrast(student,teacher,x,quality,ids,scales,points,temperature=.2):
    target,allowed,eligible,stats=relation_targets(teacher,x,quality,ids,scales,points)
    z=F.normalize(student['scale_local_z'].flatten(0,2),dim=-1)
    if not eligible.any():return z.sum()*0,stats
    logits=(z@z.T/temperature).masked_fill(~allowed,-1e4)
    loss=-(target*F.log_softmax(logits,dim=-1)).sum(-1)[eligible].mean()
    return loss,stats
