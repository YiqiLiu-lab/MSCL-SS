"""Shared encoder over trailing histories; soft selection, not hard history truncation."""
import torch
from torch import nn
from torch.nn import functional as F
from model import SegmentTransformer,SequenceBaseline


class MultiScaleSegmentTransformer(SegmentTransformer):
    def __init__(self, scales=(12,24,48), scale_fusion='learned', shared_segments=False, suffix_counts=(2,3,4), stable_shared_bounds=False, scale_segments=None, event_threshold=None, event_background=6, recent_detail_points=0, recent_detail_type='mlp', current_anchor_config=None, history_correction_limit=.15, residual_fusion='bounded', trainable_anchor=False, **kwargs):
        if scale_fusion not in ['learned','uniform','recent_residual']:raise ValueError('Unknown scale fusion')
        scales=tuple(scales)
        if tuple(sorted(set(scales)))!=scales or len(scales)<1 or scales[-1]!=kwargs['window']:
            raise ValueError('Scales must be increasing and end at maximum window')
        first_count=scale_segments[0] if scale_segments else kwargs.get('segments',3)
        if scales[0]<first_count*kwargs.get('min_length',1):
            raise ValueError('Shortest scale cannot fit the requested segments')
        kwargs['variable_window']=True
        super().__init__(**kwargs)
        self.scales=scales
        self.event_threshold=event_threshold
        self.event_background=event_background
        if event_threshold is not None and (event_threshold<=0 or event_background<0 or kwargs['window']<7 or shared_segments or scale_segments or scale_fusion!='learned'):
            raise ValueError('Event window requires positive threshold and original independent learned scales')
        self.scale_segments=tuple(scale_segments) if scale_segments is not None else None
        if self.scale_segments is not None:
            if (shared_segments or len(self.scale_segments)!=len(scales) or self.scale_segments[-1]!=self.segments
                or any(k<1 or k>self.segments or k*self.min_length>l for k,l in zip(self.scale_segments,scales))):
                raise ValueError('Per-scale segment counts must fit each scale and end at all segment slots')
        self.shared_segments=shared_segments
        self.stable_shared_bounds=stable_shared_bounds
        self.suffix_counts=tuple(suffix_counts)
        if shared_segments and (len(self.suffix_counts)!=len(scales) or tuple(sorted(set(self.suffix_counts)))!=self.suffix_counts or self.suffix_counts[0]<1 or self.suffix_counts[-1]!=self.segments):
            raise ValueError('Suffix counts must increase and end at all shared segments')
        self.scale_fusion=scale_fusion
        self.quality_branch=nn.Sequential(nn.Linear(2*self.dim,self.dim),nn.GELU())
        self.context_branch=nn.Sequential(nn.Linear(2*self.dim,self.dim),nn.GELU())
        self.scale_time=nn.Linear(1,2*self.dim)
        self.gate=nn.Sequential(nn.Linear(2*self.dim+2*self.channels,32),nn.GELU(),nn.Linear(32,1))
        self.recent_detail_points=int(recent_detail_points)
        if not 0<=self.recent_detail_points<=self.window:raise ValueError('Invalid recent detail length')
        if self.recent_detail_points:
            if recent_detail_type=='causal_conv':
                from local_dynamics import LocalDynamicsResidual
                self.recent_detail=LocalDynamicsResidual(self.channels,self.dim//2,kwargs.get('dropout',.05))
            elif recent_detail_type=='mlp':
                self.recent_detail=nn.Sequential(nn.Flatten(),nn.Linear(self.recent_detail_points*2*self.channels,self.dim),
                    nn.GELU(),nn.Linear(self.dim,1))
                nn.init.zeros_(self.recent_detail[-1].weight);nn.init.zeros_(self.recent_detail[-1].bias)
            else:raise ValueError('Unknown recent detail type')
        self.current_anchor=None
        self.trainable_anchor=trainable_anchor
        if residual_fusion not in ['bounded','direct']:raise ValueError('Unknown residual fusion')
        self.residual_fusion=residual_fusion
        if current_anchor_config is not None:
            if recent_detail_points or history_correction_limit<=0 or current_anchor_config['window']!=1 or current_anchor_config['channels']!=self.channels:
                raise ValueError('Current anchor requires matching channels, one time point and positive residual limit')
            self.current_anchor=SequenceBaseline(**current_anchor_config).eval()
            self.current_anchor.requires_grad_(trainable_anchor)
            self.history_correction_limit=float(history_correction_limit)
            self.history_residual=nn.Linear(2*self.dim,1)
            nn.init.zeros_(self.history_residual.weight);nn.init.zeros_(self.history_residual.bias)

    def train(self,mode=True):
        super().train(mode)
        if self.current_anchor is not None:self.current_anchor.eval()
        return self

    def _crop(self,x,visible,length):
        valid=torch.arange(self.window,device=x.device)>=self.window-length
        return x.masked_fill(~valid[None,:,None],float('nan')),visible*valid[None,:,None]

    def lengths(self,x,visible,adaptive=True):
        if self.event_threshold is not None:
            from event_windows import detect_event
            span,_=detect_event(x,visible,self.event_threshold,self.event_background)
            span=span.clamp_min(max(6,int(self.segments*self.min_length+.999999)))
            base=torch.stack([SegmentTransformer.lengths(self,*self._crop(x,visible,l),adaptive) for l in self.scales],1)
            valid=torch.arange(self.window,device=x.device)[None]>=self.window-span[:,None]
            cropped=x.masked_fill(~valid[...,None],float('nan'));mask=visible*valid[...,None]
            extra=SegmentTransformer.lengths(self,cropped,mask,adaptive)
            return torch.cat([base,extra[:,None]],1)
        if self.shared_segments:return SegmentTransformer.lengths(self,x,visible,adaptive)
        if self.scale_segments is not None:
            result=[]
            for length,count in zip(self.scales,self.scale_segments):
                cropped,mask=self._crop(x,visible,length)
                logits=self.boundary(torch.cat([torch.nan_to_num(cropped)*mask,mask],-1))[:,:count]
                if not adaptive:logits=logits*0
                active=self.min_length+(length-count*self.min_length)*logits.softmax(-1)
                result.append(F.pad(active,(0,self.segments-count)))
            return torch.stack(result,1)
        return torch.stack([super(MultiScaleSegmentTransformer,self).lengths(*self._crop(x,visible,l),adaptive)
                            for l in self.scales],1)

    def _fusion_weights(self,gate_inputs):
        weights=self.gate(gate_inputs).squeeze(-1).softmax(-1)
        if self.scale_fusion=='uniform':return torch.ones_like(weights)/len(self.scales)
        if self.scale_fusion=='recent_residual':
            # f = f_short + 0.5 * sum_i alpha_i (f_i - f_short).
            # Bounded correction; this is not a disjoint older-history encoder.
            anchor=torch.zeros_like(weights);anchor[:,0]=1
            weights=.5*anchor+.5*weights
        return weights

    def forward(self,x,visible=None,lengths=None,adaptive=True):
        result=self._forward_multiscale(x,visible,lengths,adaptive)
        if self.current_anchor is not None:
            mask=torch.isfinite(x) if visible is None else visible*torch.isfinite(x)
            with torch.set_grad_enabled(torch.is_grad_enabled() and self.trainable_anchor):
                anchor=self.current_anchor(torch.nan_to_num(x[:,-1:])*mask[:,-1:])['prediction']
            raw_correction=self.history_residual(result['window_feature']).squeeze(-1)
            correction=self.history_correction_limit*torch.tanh(raw_correction) if self.residual_fusion=='bounded' else raw_correction
            result['unconstrained_history_prediction']=result['prediction']
            result['anchor_prediction']=anchor
            result['history_correction']=correction
            result['prediction']=anchor+correction
        if self.recent_detail_points:
            mask=torch.isfinite(x).to(x.dtype) if visible is None else visible*torch.isfinite(x)
            p=self.recent_detail_points
            recent=torch.cat([torch.nan_to_num(x[:,-p:])*mask[:,-p:],mask[:,-p:]],-1)
            correction=self.recent_detail(recent).squeeze(-1)
            result['history_prediction']=result['prediction']
            result['recent_correction']=correction
            result['prediction']=result['prediction']+correction
        return result

    def _forward_multiscale(self,x,visible=None,lengths=None,adaptive=True):
        if visible is None:visible=torch.ones_like(x)
        if lengths is None:lengths=self.lengths(x,visible,adaptive)
        if self.event_threshold is not None:return self._event_forward(x,visible,lengths,adaptive)
        if self.shared_segments:return self._shared_forward(x,visible,lengths,adaptive)
        if lengths.shape[1:]!=(len(self.scales),self.segments):
            raise ValueError('Expected boundaries for every history scale')
        outputs=[];gate_inputs=[];dynamics=[]
        for i,l in enumerate(self.scales):
            cropped,mask=self._crop(x,visible,l)
            o=super().forward(cropped,mask,lengths[:,i],adaptive)
            # Padding/augmentation masks prevent hidden values entering selection.
            values=torch.nan_to_num(cropped[:,-l:])*mask[:,-l:]
            pair=mask[:,-l+1:]*mask[:,-l:-1]
            diff=torch.diff(values,dim=1)*pair
            mean=diff.sum(1)/pair.sum(1).clamp_min(1)
            magnitude=diff.abs().sum(1)/pair.sum(1).clamp_min(1)
            timing=x.new_full((len(x),1),l/self.window)
            feature=o['window_feature']+self.scale_time(timing)
            gate_inputs.append(torch.cat([feature,mean,magnitude],-1))
            dynamics.append(mean);outputs.append(o)
        raw=torch.stack([o['window_feature'] for o in outputs],1)
        q=self.quality_branch(raw);c=self.context_branch(raw)
        weights=self._fusion_weights(torch.stack(gate_inputs,1))
        fused=(torch.cat([q,c],-1)*weights[...,None]).sum(1)
        # Original segment relation/reconstruction fields refer to longest history.
        result=dict(outputs[-1])
        result.update(prediction=self.regressor(fused).squeeze(-1),window_feature=fused,
            scale_quality=q,scale_context=c,scale_weights=weights,scale_lengths=lengths,
            scale_local_z=torch.stack([o['z'] for o in outputs],1),
            scale_dynamics=torch.stack(dynamics,1),effective_window=(weights*x.new_tensor(self.scales)).sum(-1))
        return result

    def _event_forward(self,x,visible,lengths,adaptive):
        if lengths.shape[1:]!=(len(self.scales)+1,self.segments):raise ValueError('Missing event boundaries')
        # The supplied boundary sum preserves shared geometry for noisy student/teacher views.
        span=lengths[:,-1].sum(-1).detach().round().clamp(6,self.window)
        active=span<self.window
        for l in self.scales:active &= span!=l
        outputs=[];inputs=[];dynamics=[]
        spans=torch.cat([x.new_tensor(self.scales)[None].expand(len(x),-1),span[:,None]],1)
        for i in range(spans.shape[1]):
            valid=torch.arange(self.window,device=x.device)[None]>=self.window-spans[:,i,None]
            mask=visible*valid[...,None];cropped=x.masked_fill(~valid[...,None],float('nan'))
            o=SegmentTransformer.forward(self,cropped,mask,lengths[:,i],adaptive)
            values=torch.nan_to_num(cropped)*mask;pair=mask[:,1:]*mask[:,:-1]
            delta=torch.diff(values,dim=1)*pair
            mean=delta.sum(1)/pair.sum(1).clamp_min(1)
            magnitude=delta.abs().sum(1)/pair.sum(1).clamp_min(1)
            inputs.append(torch.cat([o['window_feature']+self.scale_time(spans[:,i,None]/self.window),mean,magnitude],-1))
            outputs.append(o);dynamics.append(mean)
        raw=torch.stack([o['window_feature'] for o in outputs],1)
        q=self.quality_branch(raw);c=self.context_branch(raw)
        enabled=torch.ones_like(spans,dtype=torch.bool);enabled[:,-1]=active
        logits=self.gate(torch.stack(inputs,1)).squeeze(-1).masked_fill(~enabled,-1e4)
        weights=logits.softmax(-1);fused=(torch.cat([q,c],-1)*weights[...,None]).sum(1)
        result=dict(outputs[len(self.scales)-1]) # Original auxiliary losses stay on longest fixed scale.
        support=spans.clone();support[:,-1]=self.window # Event selection reads maximum history.
        result.update(prediction=self.regressor(fused).squeeze(-1),window_feature=fused,
            scale_quality=q,scale_context=c,scale_weights=weights,scale_lengths=lengths,
            scale_dynamics=torch.stack(dynamics,1),scale_window_lengths=spans,scale_support_lengths=support,
            scale_active=enabled,contrast_scales=(*self.scales,self.window),effective_window=(weights*spans).sum(-1))
        return result

    def _shared_forward(self,x,visible,lengths,adaptive):
        # One local encoding for all foundation segments. History attention is rerun per suffix.
        result=SegmentTransformer.forward(self,x,visible,lengths,adaptive)
        end=lengths.cumsum(-1)
        timing=torch.stack([lengths/self.window,(self.window-end)/self.window],-1)
        raw=[];gate_inputs=[];dynamics=[];windows=[];supports=[];segment_lengths=[]
        for count in self.suffix_counts:
            first=self.segments-count
            span=lengths[:,first:].sum(-1);start=self.window-span
            if self.stable_shared_bounds and count==self.segments:
                span=torch.full_like(span,self.window);start=torch.zeros_like(start)
            if count==self.segments:
                feature=result['window_feature']
            else:
                hist=self.history(result['h'][:,first:]+self.time_embed(timing[:,first:]))
                context,_=self.readout(self.query.expand(len(x),-1,-1),hist,hist,need_weights=False)
                feature=torch.cat([context[:,0],hist[:,-1]],-1)
            membership_start=start.detach()
            if self.stable_shared_bounds:
                # Snap numerical noise near integral cutoffs, not the differentiable sampling boundary.
                nearest=membership_start.round()
                membership_start=torch.where((membership_start-nearest).abs()<1e-4,nearest,membership_start)
            valid=(torch.arange(self.window,device=x.device)[None]>=membership_start[:,None])
            mask=visible*valid[...,None]
            values=x*mask
            pair=mask[:,1:]*mask[:,:-1]
            delta=torch.diff(values,dim=1)*pair
            mean=delta.sum(1)/pair.sum(1).clamp_min(1)
            magnitude=delta.abs().sum(1)/pair.sum(1).clamp_min(1)
            gate_inputs.append(torch.cat([feature+self.scale_time(span[:,None]/self.window),mean,magnitude],-1))
            raw.append(feature);dynamics.append(mean);windows.append(span)
            # Conservative input support includes floor/ceil interpolation near the boundary.
            supports.append(self.window-torch.floor((start.detach()-.5).clamp_min(0)))
            active=torch.arange(self.segments,device=x.device)>=first
            segment_lengths.append(lengths*active[None])
        raw=torch.stack(raw,1);q=self.quality_branch(raw);c=self.context_branch(raw)
        weights=self._fusion_weights(torch.stack(gate_inputs,1))
        fused=(torch.cat([q,c],-1)*weights[...,None]).sum(1)
        windows=torch.stack(windows,1)
        result.update(prediction=self.regressor(fused).squeeze(-1),window_feature=fused,scale_quality=q,scale_context=c,
            scale_weights=weights,scale_lengths=torch.stack(segment_lengths,1),boundary_lengths=lengths,
            scale_window_lengths=windows,scale_support_lengths=torch.stack(supports,1),
            scale_dynamics=torch.stack(dynamics,1),effective_window=(weights*windows).sum(-1))
        return result


def interval_relations(row_ids,scales,window_lengths=None):
    """Closed input intervals; adjacent windows without shared rows are eligible."""
    end=row_ids[:,None].expand(-1,len(scales)).flatten()
    length=(torch.as_tensor(scales,device=row_ids.device)[None].expand(len(row_ids),-1) if window_lengths is None else window_lengths.detach()).flatten()
    start=end-length+1
    same=end[:,None]==end[None,:]
    same.fill_diagonal_(False)
    foreign=(end[:,None]<start[None,:]) | (end[None,:]<start[:,None])
    return same,foreign


def cross_length_contrast(student,teacher,quality,row_ids,scales,temperature=.2,sigma=.5,
                          negative_policy='all',quality_band=.5,min_evidence=.1):
    """Endpoint positives plus detached quality/dynamics-compatible foreign soft positives."""
    if negative_policy not in ['all','exclude_uncertain']:raise ValueError('Unknown cross-length negative policy')
    if quality_band<=0 or not 0<=min_evidence<=1:raise ValueError('Invalid uncertainty thresholds')
    scales=student.get('contrast_scales',scales)
    z=F.normalize(student['scale_quality'].flatten(0,1),dim=-1)
    same,foreign=interval_relations(row_ids,scales,student.get('scale_support_lengths'))
    active=student.get('scale_active')
    if active is not None:
        active=active.flatten();valid=active[:,None]&active[None,:]
        same=same&valid;foreign=foreign&valid
    with torch.no_grad():
        teacher_z=F.normalize(teacher['scale_quality'].flatten(0,1),dim=-1)
        sim=teacher_z@teacher_z.T
        d=F.normalize(teacher['scale_dynamics'].flatten(0,1),dim=-1)
        compatible=(d@d.T).clamp_min(0)
        y=quality.repeat_interleave(len(scales))
        affinity=torch.exp(-.5*((y[:,None]-y[None,:])/sigma).square())
        affinity=affinity*((sim-.8)/.2).clamp(0,1)*compatible*foreign
        allowed=same|foreign
        uncertain=torch.zeros_like(foreign)
        if negative_policy=='exclude_uncertain':
            evidence=((sim-.8)/.2).clamp(0,1)*compatible
            uncertain=foreign&((y[:,None]-y[None,:]).abs()<=quality_band)&(evidence<min_evidence)
            # Remove uncertain pairs from BOTH the denominator and soft target.
            # Renormalize target mass afterwards; same-endpoint positives remain.
            affinity=affinity.masked_fill(uncertain,0)
            allowed=same|(foreign&~uncertain)
        mass=.3*affinity.amax(-1,keepdim=True)
        target=(1-mass)*same/same.sum(-1,keepdim=True).clamp_min(1)
        target=target+mass*affinity/affinity.sum(-1,keepdim=True).clamp_min(1e-8)
    logits=(z@z.T/temperature).masked_fill(~allowed,-1e4)
    terms=-(target*F.log_softmax(logits,dim=-1)).sum(-1)
    loss=terms.mean() if active is None else terms[active].mean()
    return loss,dict(cross_length_foreign_mass=float(mass.mean()),cross_length_eligible_pairs=int(foreign.sum()),
        cross_length_uncertain_fraction=float(uncertain.sum()/foreign.sum().clamp_min(1)),
        cross_length_uncertain_pairs=int(uncertain.sum()),cross_length_retained_pairs=int((foreign&allowed).sum()))
