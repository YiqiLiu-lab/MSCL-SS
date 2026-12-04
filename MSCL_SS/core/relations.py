"""Train-only EMA memory and confidence-weighted multi-positive contrastive targets."""
import torch
from torch.nn import functional as F


class TeacherMemory:
    def __init__(self, capacity, max_age, training_ids):
        self.capacity=capacity
        self.max_age=max_age
        self.allowed=set(map(int,training_ids))
        self.clear()

    def clear(self):
        self.state=None

    def get(self, step):
        if self.state is None:
            return None
        keep=step-self.state['step']<=self.max_age
        if not keep.any():
            return None
        return {k:v[keep] for k,v in self.state.items()}

    @torch.no_grad()
    def push(self, ids, view1, view2, step):
        if self.capacity==0:
            return
        if not set(ids.tolist())<=self.allowed:
            raise ValueError('Memory accepts TRAINING target rows only')
        new={'ids':ids.detach().clone(),'step':torch.full_like(ids,step)}
        new['active']=view1.get('active',torch.ones_like(view1['z'][...,0],dtype=torch.bool)).detach().clone()
        for i,out in enumerate([view1,view2],1):
            new[f'z{i}']=out['z'].detach().clone()
            new[f'tokens{i}']=out['tokens'].detach().clone()
        old=self.get(step)
        if old is not None:
            keep=~torch.isin(old['ids'],ids)
            new={k:torch.cat([old[k][keep],v]) for k,v in new.items()}
        self.state={k:v[-self.capacity:] for k,v in new.items()}


def confidence_relation(outputs, teachers, row_ids, window, memory=None, cross=True,
                        temperature=.2, threshold=.8, neighbors=3, relation_temperature=.1,
                        cross_mass=.3, static_weights=False):
    """Targets are detached. Historical keys/tokens are frozen EMA snapshots.

    Keys are ordered [view1(current,memory), view2(current,memory)]. Queries
    include current views only. Overlapping windows never become negatives or
    foreign positives. Similar non-reciprocal candidates are excluded as uncertain.
    """
    b,k,d=outputs[0]['z'].shape
    m=b*k
    mem_count=0 if memory is None else len(memory['ids'])*k
    size=m+mem_count
    zs=[];ts=[];donors=[]
    for i,(student,teacher) in enumerate(zip(outputs,teachers),1):
        z=student['z'].flatten(0,1)
        t=teacher['z'].detach().flatten(0,1)
        token=student['tokens'].flatten(0,1)
        if memory is not None:
            z=torch.cat([z,memory[f'z{i}'].flatten(0,1).detach()])
            t=torch.cat([t,memory[f'z{i}'].flatten(0,1).detach()])
            token=torch.cat([token,memory[f'tokens{i}'].flatten(0,1).detach()])
        zs.append(z);ts.append(t);donors.append(token)
    key=torch.cat(zs)
    query=torch.cat([o['z'].flatten(0,1) for o in outputs])
    owners=row_ids.repeat_interleave(k)
    all_owners=owners if memory is None else torch.cat([owners,memory['ids'].repeat_interleave(k)])
    active=outputs[0].get('active',torch.ones((b,k),dtype=torch.bool,device=query.device)).flatten()
    all_active=active if memory is None else torch.cat([active,memory.get('active',torch.ones_like(memory['z1'][...,0],dtype=torch.bool)).flatten()])
    with torch.no_grad():
        scores=[t@t.T for t in ts]
        score=torch.minimum(*scores)
        foreign=(all_owners[:,None]-all_owners[None,:]).abs()>=window
        foreign &= all_active[:,None] & all_active[None,:]
        neighbor=foreign.clone()
        for view_score in scores:
            top=view_score.masked_fill(~foreign,-2).sort(dim=-1,descending=True,stable=True).indices[:,:min(neighbors,size)]
            neighbor &= torch.zeros_like(foreign).scatter_(1,top,True)
        trusted=(neighbor&neighbor.T&(score>=threshold))[:m] & cross
        affinity=((score[:m]-threshold)/(1-threshold)).clamp(0,1)
        weights=torch.softmax(((score[:m]-threshold)/relation_temperature).masked_fill(~trusted,-1e4),-1)
        weights=weights*trusted
        weights=weights/weights.sum(-1,keepdim=True).clamp_min(1e-8)
        confidence=(affinity*trusted).amax(-1)
        mass=cross_mass*(trusted.any(-1).float() if static_weights else confidence)
        q=torch.zeros(2*m,2*size,device=query.device)
        for view in range(2):
            rows=torch.arange(m,device=query.device)+view*m
            mate=torch.arange(m,device=query.device)+(1-view)*size
            q[rows,mate]=1-mass
            q[rows,:size]+=weights*(mass/2)[:,None]
            q[rows,size:]+=weights*(mass/2)[:,None]
        valid=foreign[:m] & ((score[:m]<threshold)|trusted) if cross else foreign[:m]
        valid=valid.repeat(2,2)
        for view in range(2):
            valid[torch.arange(m,device=query.device)+view*m,
                  torch.arange(m,device=query.device)+(1-view)*size]=True
        queue_positive=weights[:,m:].sum(-1)*mass if mem_count else mass*0
        stats=dict(trusted_fraction=float(trusted.any(-1).float().mean()),
                   foreign_positive_mass=float(mass.mean()),
                   memory_positive_mass=float(queue_positive.mean()),
                   memory_windows=mem_count//k,
                   uncertain_fraction=float((foreign[:m] & (score[:m]>=threshold) & ~trusted).float().mean()) if cross else 0.)
    logits=(query@key.T/temperature).masked_fill(~valid,-1e4)
    terms=-(q*F.log_softmax(logits,-1)).sum(-1)
    loss=terms[active.repeat(2)].mean()
    return loss,q,torch.cat(donors),stats
