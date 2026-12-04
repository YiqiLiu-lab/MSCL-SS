"""Causal, variable-specific lag evidence. Lags are sample counts, not residence times."""
import math
import torch
from torch import nn


class LagEvidence(nn.Module):
    def __init__(self,channels,window,feature_dim,lags=(0,5,7,9),adaptive=False,radius=1.):
        super().__init__()
        if not lags or min(lags)<0 or len(set(lags))!=len(lags) or radius<0:
            raise ValueError('Use unique nonnegative lags and nonnegative radius')
        if max(lags)+(radius if adaptive else 0)>window-1:
            raise ValueError('Window must contain every candidate lag including its adjustment radius')
        self.window=window;self.radius=radius;self.adaptive=adaptive
        self.register_buffer('prior',torch.tensor(lags,dtype=torch.float32).expand(channels,-1).clone())
        if adaptive:self.offset=nn.Parameter(torch.zeros(channels,len(lags)))
        else:self.register_buffer('offset',torch.zeros(channels,len(lags)))
        self.encoder=nn.Sequential(nn.Linear(channels*len(lags)*3,feature_dim),nn.GELU(),nn.Linear(feature_dim,feature_dim))
        self.gate=nn.Parameter(torch.tensor(math.log(.1/.9)))

    def actual_lags(self):
        adjustment=self.radius*self.offset.tanh()*(self.prior>0) if self.adaptive else self.offset*0
        return (self.prior+adjustment).clamp(0,self.window-1)

    def samples(self,x,visible):
        # Fractional lag interpolation is separate for every variable and lag slot.
        lags=self.actual_lags()
        position=self.window-1-lags
        lo=position.floor().long();hi=(lo+1).clamp_max(self.window-1)
        fraction=(position-lo).unsqueeze(0)
        def gather(values):
            values=values.transpose(1,2)
            left=values.gather(2,lo.unsqueeze(0).expand(len(x),-1,-1))
            right=values.gather(2,hi.unsqueeze(0).expand(len(x),-1,-1))
            return left*(1-fraction)+right*fraction
        return gather(x*visible),gather(visible),lags

    def forward(self,x,visible):
        values,observed,lags=self.samples(x,visible)
        times=(lags/(self.window-1)).unsqueeze(0).expand(len(x),-1,-1)
        feature=self.encoder(torch.cat([values.flatten(1),observed.flatten(1),times.flatten(1)],-1))
        return self.gate.sigmoid()*feature
