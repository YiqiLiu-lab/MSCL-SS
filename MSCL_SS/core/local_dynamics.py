"""Causal local residual preserves details bypassed by segment resampling."""
import torch
from torch import nn
from torch.nn import functional as F

class CausalBlock(nn.Module):
    def __init__(self,width,dilation,dropout):
        super().__init__();self.pad=2*dilation
        self.a=nn.Conv1d(width,width,3,dilation=dilation)
        self.b=nn.Conv1d(width,width,3,dilation=dilation)
        self.drop=nn.Dropout(dropout)
    def forward(self,x):
        h=self.drop(F.gelu(self.a(F.pad(x,(self.pad,0)))))
        h=self.drop(F.gelu(self.b(F.pad(h,(self.pad,0)))))
        return x+h

class LocalDynamicsResidual(nn.Module):
    def __init__(self,channels,width=32,dropout=.05):
        super().__init__();self.input=nn.Conv1d(2*channels,width,1)
        self.blocks=nn.Sequential(*[CausalBlock(width,d,dropout) for d in (1,2,4)])
        self.head=nn.Sequential(nn.Linear(2*width,width),nn.GELU(),nn.Linear(width,1))
        nn.init.zeros_(self.head[-1].weight);nn.init.zeros_(self.head[-1].bias)
    def forward(self,x):
        h=self.blocks(self.input(x.transpose(1,2)))
        return self.head(torch.cat([h[:,:,-1],h.mean(-1)],-1))
