"""Train-only state clustering; time order is never rearranged."""
import numpy as np
import torch
from sklearn.cluster import KMeans


def fit_state_centers(dataset, clusters=4, seed=42):
    # Fit raw training rows once, resetting backward differences at every split block.
    chunks=[]
    for lo,hi in dataset.ranges:
        x=dataset.x[lo:hi].numpy()
        delta=np.concatenate([np.zeros_like(x[:1]),np.diff(x,axis=0)])
        chunks.append(np.concatenate([x,delta],axis=1))
    features=np.concatenate(chunks)
    fitted=KMeans(n_clusters=clusters,n_init=10,random_state=seed).fit(features)
    return fitted.cluster_centers_.astype(np.float32).tolist()


def state_lengths(x, visible, centers, max_segments, minimum=2):
    """Greedy chronological cuts after a two-row persistent state change.

    All observations belong to the available trailing window. Masked coordinates
    are excluded from distances; an entirely missing row retains its prior state.
    Up to max_segments contiguous pieces, padded with zero lengths.
    """
    b,t,c=x.shape
    delta=torch.cat([torch.zeros_like(x[:,:1]),x[:,1:]-x[:,:-1]],1)
    dvis=torch.cat([torch.zeros_like(visible[:,:1]),visible[:,1:]*visible[:,:-1]],1)
    features=torch.cat([x,delta],-1)
    observed=torch.cat([visible,dvis],-1)
    distance=((features[:,:,None]-centers[None,None]).square()*observed[:,:,None]).sum(-1)
    labels=distance.argmin(-1)
    for j in range(1,t):
        labels[:,j]=torch.where(observed[:,j].sum(-1)>0,labels[:,j],labels[:,j-1])
    lengths=x.new_zeros(b,max_segments)
    count=torch.zeros(b,dtype=torch.long,device=x.device)
    last=torch.zeros_like(count)
    state=labels[:,0].clone()
    rows=torch.arange(b,device=x.device)
    # Estimated state must persist for two rows. No cut within minimum of an edge.
    for j in range(minimum,t-minimum+1):
        cut=(labels[:,j]!=state) & (labels[:,j]==labels[:,j+1])
        cut &= (j-last>=minimum) & (count<max_segments-1)
        lengths[rows[cut],count[cut]]=(j-last[cut]).to(x.dtype)
        last=torch.where(cut,j,last)
        state=torch.where(cut,labels[:,j],state)
        count=count+cut.long()
    lengths[rows,count]=(t-last).to(x.dtype)
    return lengths
