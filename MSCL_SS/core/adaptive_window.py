"""Causal state-guided history selection. Never regroup noncontiguous rows."""
import torch


def choose_lengths(windows,centers,minimum=12,persistence=3,context=4):
    b,t,c=windows.shape
    if not 1<=minimum<=t or not 1<=persistence<=t or context<0:
        raise ValueError('Invalid history selection bounds')
    delta=torch.cat([torch.zeros_like(windows[:,:1]),windows[:,1:]-windows[:,:-1]],1)
    features=torch.cat([windows,delta],-1)
    labels=(features[:,:,None]-centers[None,None]).square().sum(-1).argmin(-1)
    state=labels[:,0].clone();pending=state.clone()
    run=torch.zeros(b,dtype=torch.long,device=windows.device)
    boundary=torch.zeros_like(run)
    # A change is accepted only after persistence observations already in history.
    for j in range(1,t):
        label=labels[:,j]
        changed=label!=state
        run=torch.where(changed,torch.where(label==pending,run+1,torch.ones_like(run)),torch.zeros_like(run))
        pending=label
        confirmed=changed & (run>=persistence)
        boundary=torch.where(confirmed,j-persistence+1,boundary)
        state=torch.where(confirmed,label,state)
        run=torch.where(confirmed,torch.zeros_like(run),run)
    return (t-boundary+context).clamp(minimum,t)


def pad_history(windows,lengths):
    valid=torch.arange(windows.size(1),device=windows.device)[None]>=windows.size(1)-lengths[:,None]
    # All-NaN prefix is an internal padding marker, not an imputation of raw data.
    return windows.masked_fill(~valid[:,:,None],float('nan'))


def attach_policy(datasets,info,args):
    from cluster_segmentation import fit_state_centers
    saved=getattr(args,'saved_window_policy',None)
    centers=saved['centers'] if saved else fit_state_centers(datasets[0],args.window_states,args.seed)
    policy=dict(centers=centers,minimum=args.window_min,maximum=args.window,
        persistence=args.window_persistence,context=args.window_context,
        fit='training raw rows only; standardized values and backward differences',
        selection='Only use each endpoint trailing maximum window; no future samples')
    if saved and policy!=saved:
        raise ValueError('Saved window policy does not match requested configuration')
    center_tensor=torch.tensor(centers,dtype=datasets[0].x.dtype)
    distributions=[]
    for ds in datasets:
        selected=torch.zeros(len(ds.x),dtype=torch.long)
        for start in range(0,len(ds.ids),256):
            ids=ds.ids[start:start+256]
            windows=torch.stack([ds.x[i-ds.window+1:i+1] for i in ids])
            selected[ids]=choose_lengths(windows,center_tensor,args.window_min,args.window_persistence,args.window_context)
        ds.history_lengths=selected
        counts=selected[ds.ids]
        distributions.append(dict(minimum=int(counts.min()),maximum=int(counts.max()),mean=float(counts.float().mean()),
            counts={str(int(v)):int((counts==v).sum()) for v in counts.unique()}))
    info['window_policy']=policy;info['history_length_statistics']=distributions
