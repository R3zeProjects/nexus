"""SVYAZ Extended: ten bank ISB512, two full associative stores, causal read mixer.
PyTorch reference supports first order training and checkpointing; C++ backend inference only.
"""
import sys
from pathlib import Path
from typing import NamedTuple
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'vendor'))
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from isb import FullISB
from optimize import Transition
try:
    from training import FusedState
except Exception:
    FusedState = None

# Runtime role registry: inherited topology and distinct dynamics; not twelve independent cell families.
BANKS=(
    ('DMN',96,'working_state'),('FPN',96,'ACC_event_operator'),
    ('semantic',64,'slow_semantic_state'),('attention',32,'fast_attention_state'),
    ('salience',32,'significance_state'),('hippocampus',48,'dual_associative_read'),
    ('basal_ganglia',32,'write_gate'),('thalamus',32,'relay_state'),
    ('cerebellum',64,'prediction_correction'),('modulation',16,'slow_modulation_state'))

class MergeState(NamedTuple):
    h:torch.Tensor
    m:torch.Tensor
    fast:torch.Tensor
    long:torch.Tensor
    started:torch.Tensor
    def detach(self):return MergeState(*(t.detach() for t in self))

class MergeCore(FullISB):
    @torch.no_grad()
    def enable_compact_inference(self):
        """Convert loaded CPU recurrence to an inference-only CSR snapshot.

        Topology training masks and dense recurrence are not needed by execute.
        This is deliberately irreversible on the instance; reload the original
        checkpoint for training or dense checkpoint export.
        """
        if hasattr(self, '_packed_w'):
            return self
        if self.training or self.w.device.type != 'cpu' or self.w.dtype != torch.float32:
            raise ValueError('compact BPCN requires an eval CPU FP32 core')
        effective=self.w*self.mask
        if not bool(torch.isfinite(effective).all()):
            raise ValueError('nonfinite recurrent weights')
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', UserWarning)
            csr = effective.to_sparse_csr()
            packed = torch.sparse_csr_tensor(
                csr.crow_indices().to(torch.int32),
                csr.col_indices().to(torch.int32),
                csr.values(),
                size=csr.shape,
                device=effective.device,
            )
        self.register_buffer('_packed_w',packed,persistent=False)
        for name in ('w','mask','local','far','protected'):
            delattr(self,name)
        self.requires_grad_(False)
        return self
    def train(self,mode=True):
        if mode and hasattr(self,'_packed_w'):
            raise RuntimeError('compact BPCN is inference-only; reload dense checkpoint')
        return super().train(mode)
    def state_dict(self,*args,**kwargs):
        if hasattr(self,'_packed_w'):
            raise RuntimeError('compact BPCN is not a training checkpoint; reload dense core')
        return super().state_dict(*args,**kwargs)
    def initial_state(self,x):
        h=x.new_zeros(x.shape[0],self.n);a=x.new_zeros(x.shape[0],self.dk,self.dv)
        return MergeState(h,torch.zeros_like(h),a,torch.zeros_like(a),torch.zeros((),device=x.device,dtype=torch.bool))
    def rates(self):
        idx=(self.group-(self.group>1).long()).clamp(0,8)
        r=self.rate_logits.sigmoid()[:,idx];r=torch.where(self.group==1,torch.ones_like(r),r)
        return r[0],r[1]
    def validate(self,x,s):
        if x.ndim!=3 or x.shape[-1]!=24 or min(x.shape[:2])<1:raise ValueError('input must be B,T,24')
        if not isinstance(s,MergeState):raise ValueError('expected MergeState')
        if s.h.shape!=(x.shape[0],512) or s.m.shape!=s.h.shape or s.fast.shape!=(x.shape[0],16,32) or s.long.shape!=s.fast.shape or s.started.shape!=torch.Size([]):raise ValueError('state shape')
        if any(z.device!=x.device or z.dtype!=x.dtype for z in s[:4]) or s.started.dtype!=torch.bool or s.started.device!=x.device:raise ValueError('state dtype/device')
    def forward(self,x,state=None):
        s=self.initial_state(x) if state is None else state;self.validate(x,s)
        if not self.cp_chunk or not torch.is_grad_enabled():return self.execute(x,s)
        hs=[];ps=[];aux=x.new_zeros(())
        for xx in x.split(self.cp_chunk,1):
            def f(inp,*ss):
                h,p,st,a=self.execute(inp,MergeState(*ss));return h,p,*st,a
            h,p,*ss,a=checkpoint(f,xx,*s,use_reentrant=False);s=MergeState(*ss);hs.append(h);ps.append(p);aux=aux+a
        return torch.cat(hs,1),torch.cat(ps,1),s,aux
    def _eval_cached_tensors(self, packed):
        """Return cached eval-only (w, in_w, rates_h, rates_m, group_eq1), invalidated on any mutation."""
        cache = getattr(self, "_eval_cache", None)
        w_key = (
            ("packed", id(packed))
            if packed is not None
            else (id(self.w), getattr(self.w, "_version", -1), id(self.mask), getattr(self.mask, "_version", -1))
        )
        in_w_t = self.input.weight
        key = (
            w_key,
            id(in_w_t),
            getattr(in_w_t, "_version", -1),
            id(self.input_route),
            getattr(self.input_route, "_version", -1),
            id(self.rate_logits),
            getattr(self.rate_logits, "_version", -1),
            id(self.group),
            getattr(self.group, "_version", -1),
        )
        if cache is not None and cache[0] == key:
            return cache[1]
        w = packed if packed is not None else (self.w * self.mask)
        in_w = in_w_t * self.input_route
        rates_h, rates_m = self.rates()
        group_eq1 = self.group == 1
        val = (w, in_w, rates_h, rates_m, group_eq1)
        self._eval_cache = (key, val)
        return val

    def execute(self,x,state=None):
        flags=self.train_flags;state=self.initial_state(x) if state is None else state;h,m,mem,longmem,started=state;b,t,_=x.shape
        packed=getattr(self,'_packed_w',None)
        if packed is not None:
            if torch.is_grad_enabled() or self.training or x.device.type!='cpu' or x.dtype!=torch.float32:
                raise RuntimeError('compact BPCN requires CPU FP32 eval without gradients')
        if not self.training and not torch.is_grad_enabled():
            w,in_w,rates_h,rates_m,group_eq1=self._eval_cached_tensors(packed)
        else:
            w=packed if packed is not None else self.w*self.mask
            in_w=self.input.weight*self.input_route
            rates_h,rates_m=self.rates()
            group_eq1=self.group==1
        if 'P' in flags:
            mods=[self.input,self.write,self.role,self.key,self.value,self.mem_gate];pw=torch.cat([in_w]+[m.weight for m in mods[1:]]);pb=torch.cat([m.bias for m in mods]);u,gw,gr,key,val,gate=F.linear(x,pw,pb).split([m.out_features for m in mods],-1);key=F.normalize(key,dim=-1,eps=1e-6);val=val.tanh()
        else:u=F.linear(x,in_w,self.input.bias);gw=self.write(x);gr=self.role(x);key=F.normalize(self.key(x),dim=-1,eps=1e-6);val=self.value(x).tanh();gate=self.mem_gate(x)
        gate=gate+5.*x[:,:,8:9]-5.*(1.-x[:,:,8:9]);aux=x.new_zeros(());h0,h1=self.hip;b0,b1=self.bg;c0,c1=self.cb
        ev=[x[:,:,11:12],torch.maximum(x[:,:,21:22],x[:,:,22:23])];idle=[(~v.bool().any(0).squeeze(-1)).tolist() for v in ev]
        prepared=[]
        for q,(a,end,i0,i1) in enumerate(self.ranges):
            if all(idle[q]):
                prepared.append(None)
                continue
            c=x[:,:,i0:i1];cell=self.cells[q]
            if isinstance(cell,Transition):prepared.append(cell.prepare(c))
            else:prepared.append((cell.inp(c),cell.selector(c).softmax(-1),F.linear(c,cell.gate.weight[:,:c.shape[-1]],cell.gate.bias),cell.gate.weight[:,c.shape[-1]:]))
        hs=[]
        for j in range(t):
            recurrent=torch.sparse.mm(w,h.T).T if packed is not None else F.linear(h,w)
            drive=u[:,j]+recurrent+.5*m;k=key[:,j];g=torch.sigmoid(gate[:,j]+self.bg_gate(h[:,b0:b1]))
            fast=torch.bmm(k[:,None,:],mem).squeeze(1);slow=torch.bmm(k[:,None,:],longmem).squeeze(1)
            marker=x[:,j,8:9].clamp(0,1);gl=g*marker
            mem=self.fast_decay*mem+g[:,:,None]*k[:,:,None]*(val[:,j]-fast)[:,None,:]
            longmem=(1-(1-self.fast_decay)*gl)[:,:,None]*longmem+gl[:,:,None]*k[:,:,None]*(val[:,j]-slow)[:,None,:]
            ef=fast.square().sum(-1,keepdim=True);el=slow.square().sum(-1,keepdim=True);den=ef+el+1e-6
            diff=(fast-slow).square().sum(-1,keepdim=True)
            r=self.router;mix=torch.sigmoid(r[0]+r[1]*(ef-el)/den+r[2]*diff/den) if self.fixed_route<0 else self.fixed_route
            old=mix*fast+(1-mix)*slow
            # Fresh drive not used in an earlier nonlinear op; slice updates avoid padded temporaries.
            drive[:,h0:h1].add_(self.read(old));err=x[:,j]-self.prediction(h[:,c0:c1]);use=started.to(x.dtype) if j==0 else 1.;aux=aux+use*err.square().mean();drive[:,c0:c1].add_(use*self.correction(err))
            if 'F' in flags:hnew,mnew,gg=FusedState.apply(h,m,drive,gw[:,j],gr[:,j],self.write_h,self.write_m,self.role_h,self.role_m)
            else:
                z=.25*h+.75*torch.tanh(drive);gg=torch.sigmoid(gw[:,j]+self.write_h*h+self.write_m*m);r=torch.sigmoid(gr[:,j]+self.role_h*h+self.role_m*m);mnew=(1-gg)*m+gg*z;hnew=r*z+(1-r)*mnew
            parts=[];mp=[];last=0
            for q,(a,end,i0,i1) in enumerate(self.ranges):
                event=ev[q][:,j];prev=h[:,a:end];cell=self.cells[q]
                if idle[q][j]:hn=prev;mn=m[:,a:end]
                else:
                    if isinstance(cell,Transition):initial,op=prepared[q];work=cell.step(prev,initial[:,j],op[:,j],x[:,j,22:23]>0)
                    else:
                        inp,weights,gate0,gh=prepared[q];delta=(cell.up(cell.down(prev)).reshape(b,cell.experts,cell.d)*weights[:,j,:,None]).sum(1);candidate=torch.tanh(inp[:,j]+delta+drive[:,a:end]);g=torch.sigmoid(gate0[:,j]+F.linear(prev,gh));work=prev+g*(candidate-prev)
                    memory=(1-gg[:,a:end])*m[:,a:end]+gg[:,a:end]*work;hn=prev+event*(work-prev);mn=m[:,a:end]+event*(memory-m[:,a:end])
                parts.extend((hnew[:,last:a],hn));mp.extend((mnew[:,last:a],mn));last=end
            hn=torch.cat((*parts,hnew[:,last:]),1);mn=torch.cat((*mp,mnew[:,last:]),1)
            if self.heterogeneous:
                h=torch.where(group_eq1,hn,h+rates_h*(hn-h));m=torch.where(group_eq1,mn,m+rates_m*(mn-m))
            else:h,m=hn,mn
            hs.append(h)
        hs=torch.stack(hs,1);logits=torch.cat((self.output(hs),*(head(hs[:,:,a:z]) for head,(a,z,_,_) in zip(self.heads,self.ranges))),-1)
        return hs,logits,MergeState(h,m,mem,longmem,torch.ones_like(started)),aux


def merge_from(core,heterogeneous=True,fixed_route=-1.):
    if core.n!=512:raise ValueError('initial merge specialization supports 512 neurons')
    if isinstance(core,MergeCore):raise ValueError('already merged')
    if fixed_route!=-1 and not 0<=fixed_route<=1:raise ValueError('fixed_route must be -1 (adaptive) or [0,1]')
    core.__class__=MergeCore
    core.router=nn.Parameter(torch.tensor([1.5,10.,0.],dtype=core.w.dtype,device=core.w.device))
    # Separate update constants for the nine non-FPN banks; FPN retains ACC event hold.
    h=[.995,.98,.997,.995,.99,.995,.997,.995,.98]
    m=[.99,.95,.99,.98,.97,.99,.995,.99,.95]
    core.rate_logits=nn.Parameter(torch.logit(torch.tensor([h,m],dtype=core.w.dtype,device=core.w.device)))
    core.fast_decay=.995;core.fixed_route=float(fixed_route);core.heterogeneous=bool(heterogeneous);core.train_flags='BE';core.cp_chunk=0
    return core
