"""Detached residual/dynamics soft targets; uncertain pairs excluded from both sides."""
import torch
from torch.nn import functional as F

def soft_relation(features,target,ids,x,window,mode,temperature=.2,sigma=.5):
 z=F.normalize(features,dim=-1)
 with torch.no_grad():
  valid=(ids[:,None]-ids[None,:]).abs()>=window;valid.fill_diagonal_(False)
  dist=(target.detach()[:,None]-target.detach()[None,:]).abs()
  affinity=torch.exp(-.5*(dist/sigma).square())
  d=torch.diff(torch.nan_to_num(x.detach()),dim=1)
  descriptor=torch.cat([d.mean(1),d.abs().mean(1),d.std(1,unbiased=False)],-1)
  # RBF on observed standardized dynamics; no learned teacher collapse shortcut.
  distance=torch.cdist(descriptor,descriptor).square()/descriptor.shape[-1]
  eligible=distance[valid]
  bandwidth=eligible.median().clamp_min(1e-6) if eligible.numel() else distance.new_tensor(1.)
  compatibility=torch.exp(-distance/(2*bandwidth))
  if mode in ['dynamic_soft','uncertain_soft']:affinity*=compatibility
  allowed=valid.clone()
  if mode=='uncertain_soft':
   # Similar targets but incompatible dynamics: neither positive nor negative.
   uncertain=valid&(dist<sigma)&(compatibility<.5)
   allowed &= ~uncertain
  weights=affinity*allowed;mass=weights.sum(-1,keepdim=True)
  q=weights/mass.clamp_min(1e-12);active=(mass[:,0]>1e-8)&(allowed.sum(-1)>1)
 logits=(z@z.T/temperature).masked_fill(~allowed,-1e4)
 terms=-(q*F.log_softmax(logits,-1)).sum(-1)
 return terms[active].mean() if active.any() else features.sum()*0
