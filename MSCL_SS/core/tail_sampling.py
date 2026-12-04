"""Training-only weights for bounded high-target exposure, without duplicate endpoints."""
import torch

def sampling_weights(y,quantile=.9,fraction=.3):
    if not 0<quantile<1 or not 0<fraction<1:raise ValueError('Quantile and fraction must be in (0,1)')
    y=torch.as_tensor(y,dtype=torch.float64)
    threshold=torch.quantile(y,quantile);high=y>=threshold;p=high.double().mean().item()
    if not 0<p<fraction:raise ValueError('Requested tail fraction must exceed observed nondegenerate tail mass')
    multiplier=fraction*(1-p)/(p*(1-fraction))
    w=torch.where(high,torch.full_like(y,multiplier),torch.ones_like(y))
    return w,dict(standardized_threshold=float(threshold),observed_tail_fraction=p,
        initial_draw_tail_mass=fraction,tail_multiplier=multiplier,
        note='Without replacement: realized epoch tail fraction is not exactly initial draw mass.')
