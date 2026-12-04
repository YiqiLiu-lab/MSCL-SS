"""Training-only regression contrast within compatible observed process states."""
import torch
from torch.nn import functional as F


@torch.no_grad()
def compatible_pairs(x, ids, window, names, mean, std, bandwidth=.75):
    """Exact valid inlet/outlet tank codes plus nearby flow/temperature context.

    Flow and temperature distances use train-standardized window means. These
    are observed-state compatibility rules, not inferred biochemical phases.
    """
    required=['PROCESSPHASE_INLET','PROCESSPHASE_OUTLET','IN_Q','TEMPERATURE']
    indices=[names.index(n) for n in required]
    state=x[:,-1,indices[:2]]
    mu=x.new_tensor([mean[i] for i in indices[:2]])
    sd=x.new_tensor([std[i] for i in indices[:2]])
    raw=state*sd+mu
    valid=((raw-1).abs()<1e-5)|((raw-2).abs()<1e-5)
    same=(raw[:,None,:]-raw[None,:,:]).abs().amax(-1)<1e-5
    same &= valid.all(-1)[:,None]&valid.all(-1)[None,:]
    context=x[:,:,indices[2:]].mean(1)
    nearby=(context[:,None,:]-context[None,:,:]).abs().amax(-1)<=bandwidth
    return same&nearby&((ids[:,None]-ids[None,:]).abs()>=window)


def process_ordinal_contrast(features,x,quality,ids,window,names,mean,std,
                             temperature=.2,bandwidth=.75,margin=.05):
    """Rank only distinguishable target distances among compatible peers.

    Projection features retain gradient; labels and pair construction do not.
    Pairs without a strictly farther eligible comparator carry no ranking term.
    Normalization over all nonoverlapping pairs makes low coverage weaken the
    objective instead of amplifying a few surviving examples.
    """
    logits=F.normalize(features,dim=-1)@F.normalize(features,dim=-1).T/temperature
    with torch.no_grad():
        eligible=compatible_pairs(x,ids,window,names,mean,std,bandwidth)
        delta=(quality.detach()[:,None]-quality.detach()[None,:]).abs()
        farther=(delta[:,None,:]>=delta[:,:,None]+margin)&eligible[:,None,:]
        valid=eligible&farther.any(-1)
        denominator=farther|torch.eye(len(x),device=x.device,dtype=torch.bool)[None,:,:]
        all_pairs=((ids[:,None]-ids[None,:]).abs()>=window).sum().clamp_min(1)
    terms=torch.logsumexp(logits[:,None,:].masked_fill(~denominator,-torch.inf),-1)-logits
    return (terms*valid).sum()/all_pairs
