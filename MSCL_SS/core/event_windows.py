"""Input-only, causal recent change detector; a statistical proxy, not true regime labels."""
import torch

def change_scores(x,visible,width=3):
    values=torch.nan_to_num(x)*visible
    sums=values.unfold(1,width,1).sum(-1)
    count=visible.unfold(1,width,1).sum(-1)
    means=sums/count.clamp_min(1)
    pair=(count[:,width:]==width)&(count[:,:-width]==width)
    delta=(means[:,width:]-means[:,:-width])*pair
    score=(delta.square().sum(-1)/pair.sum(-1).clamp_min(1)).sqrt()
    return score.masked_fill(pair.sum(-1)<max(1,x.shape[-1]//2),0)

@torch.no_grad()
def detect_event(x,visible,threshold,background=6):
    score=change_scores(x,visible)
    high=score>threshold
    confirmed=high[:,1:]&high[:,:-1]
    previous=torch.nn.functional.pad(confirmed[:,:-1],(1,0),value=False)
    onset=confirmed&~previous
    # First score ends at row5, first confirmed score ends at row6.
    index=torch.arange(6,x.shape[1],device=x.device)[None]
    latest=torch.where(onset,index,-1).amax(-1)
    span=(x.shape[1]-latest+background).clamp(6,x.shape[1])
    span=torch.where(latest>=0,span,torch.full_like(span,x.shape[1]))
    return span,latest

def fit_threshold(raw,info,quantile=.95):
    values=[]
    for lo,hi in info['raw_row_ranges'][0]:
        x=torch.tensor(raw.iloc[lo:hi][info['features']].to_numpy(),dtype=torch.float32)
        x=(x-torch.tensor(info['mean'][:-1]))/torch.tensor(info['std'][:-1])
        values.append(change_scores(x[None],torch.ones_like(x)[None]).flatten())
    return max(float(torch.quantile(torch.cat(values),quantile)),1e-6)
