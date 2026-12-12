"""Differentiable host integration. No gold labels or future facts are read in forward.
Host must supply facts retrieved from its past, authorized memory; no internal truth oracle.
One recurrent update per observed chunk (chunk boundaries are part of the interface).
"""
from __future__ import annotations
import torch
from torch import nn


def encode_values(values,max_bytes=128):
    if max_bytes<1:raise ValueError('max_bytes')
    ids=torch.zeros((len(values),max_bytes),dtype=torch.long)
    for i,v in enumerate(values):
        if v is None:continue
        raw=v.encode('utf-8') if isinstance(v,str) else bytes(v)
        if len(raw)>max_bytes:raise ValueError('value exceeds adapter byte window; caller must segment explicitly')
        if raw:ids[i,:len(raw)]=torch.tensor([a+1 for a in raw])
    return ids

class FactFusion(nn.Module):
    """Learned read attention over retrieved bytes; a missing fact contributes exactly zero."""
    def __init__(self,d,heads=4,max_bytes=128):
        super().__init__();self.d=d;self.max_bytes=max_bytes
        self.value=nn.Embedding(257,d,padding_idx=0);self.position=nn.Embedding(max_bytes,d)
        self.attention=nn.MultiheadAttention(d,heads,batch_first=True)
        self.norm=nn.LayerNorm(d);self.gate=nn.Linear(2*d,1);self.out=nn.Linear(d,d,bias=False)
        nn.init.constant_(self.gate.bias,-1.)
    def forward(self,h,ids):
        if h.ndim!=3 or h.shape[-1]!=self.d or ids.ndim!=2 or ids.shape[0]!=h.shape[0] or not 1<=ids.shape[1]<=self.max_bytes:raise ValueError('shape')
        if ids.dtype!=torch.long or ids.device!=h.device or (ids<0).any() or (ids>256).any():raise ValueError('byte ids/device')
        mask=ids!=0;present=mask.any(1);safe=mask.clone();safe[:,0]|=~present
        kv=self.value(ids)+self.position(torch.arange(ids.shape[1],device=ids.device))[None]
        v,_=self.attention(self.norm(h),kv,kv,key_padding_mask=~safe,need_weights=False)
        residual=self.out(v)*self.gate(torch.cat((h,v),-1)).sigmoid()*present[:,None,None]
        pooled=(self.value(ids)*mask[:,:,None]).sum(1)/mask.sum(1,keepdim=True).clamp_min(1)
        return h+residual,pooled

class ContextAdapter(nn.Module):
    """Host-independent SVYAZ integration: 512 inherited heterogeneous cells and learned read gates.
    Uses the continuous MergeCore (8 KiB state), not the categorical 4-slot shortcut.
    FPN event markers stay zero on ordinary text; their structured protocol is available via legacy API.
    """
    def __init__(self,d,heads=4,max_bytes=128,*,seed=11,use_core=True):
        super().__init__();self.d=d;self.use_core=use_core;self.fusion=FactFusion(d,heads,max_bytes)
        if use_core:
            from .legacy import load_continuous
            self.core=load_continuous(seed,native=False)
            for p in self.core.parameters():p.requires_grad_(False)
            self.core.eval();self.project=nn.Linear(2*d,24);self.read=nn.Linear(512,d,bias=False);self.mix=nn.Linear(2*d,1)
            nn.init.constant_(self.mix.bias,-2.)
            mask=torch.ones(24);mask[[8,9,11,12,18,19,20,21,22,23]]=0;self.register_buffer('event_mask',mask)
    def enable_native(self):
        if self.use_core:
            from native_merge import MergePlan,NativeMerge
            if hasattr(self.core,'native_plan'):
                self.core.native_plan.close()
            self.core.native_plan=MergePlan(self.core,5,1,16);self.core.__class__=NativeMerge
        return self
    def disable_native(self):
        if self.use_core and hasattr(self.core,'native_plan'):
            from svyaz import MergeCore
            self.core.native_plan.close();del self.core.native_plan;self.core.__class__=MergeCore
        return self
    def forward(self,h,ids,state=None,*,token_mask=None,write=None,reset_core=False):
        if h.ndim!=3 or h.shape[-1]!=self.d:raise ValueError('host shape')
        z,pool=self.fusion(h,ids)
        if not self.use_core:return z,None
        if token_mask is None:token_mask=torch.ones(h.shape[:2],dtype=torch.bool,device=h.device)
        if token_mask.shape!=h.shape[:2] or token_mask.dtype!=torch.bool:raise ValueError('token mask')
        pooled=(z*token_mask[:,:,None]).sum(1)/token_mask.sum(1,keepdim=True).clamp_min(1)
        x=self.project(torch.cat((pooled,pool),-1)).tanh()*self.event_mask
        # write is an externally authorized event, never inferred from target answers.
        if write is not None:
            if write.shape!=(h.shape[0],) or not ((write==0)|(write==1)).all():raise ValueError('binary write event')
            x=x.clone();x[:,8]=write.to(x.dtype)
        x=x[:,None,:]
        hs,_,s,_=self.core(x,None if reset_core else state)
        r=self.read(hs[:,-1])
        correction=r*self.mix(torch.cat((pooled,r),-1)).sigmoid()
        return z+correction[:,None,:],s

    def forward_causal_chunk(self,h,ids,state=None,*,token_mask=None,write=None):
        """Causal chunk interface. Only PREVIOUS recurrent state and a read that existed
        before this chunk may affect current token logits. The new state is for the next chunk.
        Assumes host hidden states are themselves causal. No future-token pooling in output.
        """
        if h.ndim!=3 or h.shape[-1]!=self.d:raise ValueError('host shape')
        z,pool=self.fusion(h,ids)
        if not self.use_core:return z,None
        if token_mask is None:token_mask=torch.ones(h.shape[:2],dtype=torch.bool,device=h.device)
        if token_mask.shape!=h.shape[:2] or token_mask.dtype!=torch.bool:raise ValueError('token mask')
        prev=torch.zeros(h.shape[0],self.d,device=h.device,dtype=h.dtype) if state is None else self.read(state.h)
        r=prev[:,None,:].expand_as(z)
        out=z+r*self.mix(torch.cat((z,r),-1)).sigmoid()
        pooled=(z*token_mask[:,:,None]).sum(1)/token_mask.sum(1,keepdim=True).clamp_min(1)
        x=self.project(torch.cat((pooled,pool),-1)).tanh()*self.event_mask
        if write is not None:
            if write.shape!=(h.shape[0],) or not ((write==0)|(write==1)).all():raise ValueError('binary write event')
            x=x.clone();x[:,8]=write.to(x.dtype)
        _,_,new_state,_=self.core(x[:,None,:],state)
        return out,new_state
