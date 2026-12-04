"""Bounded training-label emphasis; inference never uses target labels."""
import torch
from torch.nn import functional as F

def prediction_loss(pred,target,args):
    weight=getattr(args,'tail_weight',0.)
    under=getattr(args,'tail_under_weight',0.)
    if weight==0 and under==0:return F.mse_loss(pred,target)
    ramp=((target-args.tail_low)/(args.tail_high-args.tail_low)).clamp(0,1).detach()
    error=pred-target
    # Normalizer is fixed from training targets, not computed from each minibatch.
    weighted=((1+weight*ramp)*error.square()).mean()/args.tail_normalizer
    return weighted+under*(ramp*torch.relu(-error).square()).mean()
