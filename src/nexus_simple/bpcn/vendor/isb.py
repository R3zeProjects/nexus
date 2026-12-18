"""Full v0.7 BPCN as a caller-owned, streaming state block. No arithmetic labels in forward."""
from typing import NamedTuple
import torch
from torch import nn
from torch.nn import functional as F
from optimize import FastACC, Transition
from compute import counts

class State(NamedTuple):
    h: torch.Tensor
    m: torch.Tensor
    A: torch.Tensor
    started: torch.Tensor
    def detach(self): return State(*(t.detach() for t in self))

class FullISB(FastACC):
    """Stateful port of FastACC(operator), with all 10 banks. Input protocol v0.7.
    Returns hidden trajectory, original output heads, state, prediction loss sum.
    started preserves first-step prediction semantics across chunk boundaries.
    """
    def __init__(self,n,seed):
        super().__init__(n,seed,'operator')
    def initial_state(self,x):
        h=x.new_zeros(x.shape[0],self.n)
        return State(h,torch.zeros_like(h),x.new_zeros(x.shape[0],self.dk,self.dv),torch.zeros((),device=x.device,dtype=torch.bool))
    def forward(self,x,state=None):
        if x.ndim!=3 or x.shape[-1]!=24 or x.shape[1]<1:raise ValueError('expected [B,T,24], T>=1')
        state=self.initial_state(x) if state is None else state
        h,m,mem,started=state;b,t,_=x.shape
        if h.shape!=(b,self.n) or m.shape!=h.shape or mem.shape!=(b,self.dk,self.dv):raise ValueError('state shape')
        w=self.w*self.mask
        u=F.linear(x,self.input.weight*self.input_route,self.input.bias)
        gw=self.write(x);gr=self.role(x)
        key=F.normalize(self.key(x),dim=-1,eps=1e-6);val=torch.tanh(self.value(x))
        gate=self.mem_gate(x)+5.*x[:,:,8:9]-5.*(1.-x[:,:,8:9])
        aux=x.new_zeros(());h0,h1=self.hip;b0,b1=self.bg;c0,c1=self.cb
        prepared=[]
        for q,(a,end,i0,i1) in enumerate(self.ranges):
            c=x[:,:,i0:i1];cell=self.cells[q]
            if isinstance(cell,Transition):prepared.append(cell.prepare(c))
            else:prepared.append((cell.inp(c),cell.selector(c).softmax(-1),F.linear(c,cell.gate.weight[:,:c.shape[-1]],cell.gate.bias),cell.gate.weight[:,c.shape[-1]:]))
        hs=[]
        for j in range(t):
            drive=u[:,j]+F.linear(h,w)+.5*m
            k=key[:,j];g=torch.sigmoid(gate[:,j]+self.bg_gate(h[:,b0:b1]));old=torch.bmm(k[:,None,:],mem).squeeze(1)
            mem=self.fast_decay*mem+g[:,:,None]*k[:,:,None]*(val[:,j]-old)[:,None,:]
            drive=drive+F.pad(self.read(old),(h0,self.n-h1))
            err=x[:,j]-self.prediction(h[:,c0:c1]);use=started.to(x.dtype) if j==0 else 1.
            aux=aux+use*err.square().mean();drive=drive+use*F.pad(self.correction(err),(c0,self.n-c1))
            z=.25*h+.75*torch.tanh(drive);gg=torch.sigmoid(gw[:,j]+self.write_h*h+self.write_m*m);r=torch.sigmoid(gr[:,j]+self.role_h*h+self.role_m*m)
            mnew=(1-gg)*m+gg*z;hnew=r*z+(1-r)*mnew
            parts=[];mp=[];last=0
            for q,(a,end,i0,i1) in enumerate(self.ranges):
                event=x[:,j,11:12] if q==0 else torch.maximum(x[:,j,21:22],x[:,j,22:23]);prev=h[:,a:end];cell=self.cells[q]
                if isinstance(cell,Transition):
                    initial,op=prepared[q];work=cell.step(prev,initial[:,j],op[:,j],x[:,j,22:23]>0)
                else:
                    inp,weights,gate0,gh=prepared[q]
                    delta=(cell.up(cell.down(prev)).reshape(b,cell.experts,cell.d)*weights[:,j,:,None]).sum(1)
                    candidate=torch.tanh(inp[:,j]+delta+drive[:,a:end]);g=torch.sigmoid(gate0[:,j]+F.linear(prev,gh));work=prev+g*(candidate-prev)
                memory=(1-gg[:,a:end])*m[:,a:end]+gg[:,a:end]*work
                parts.extend((hnew[:,last:a],prev+event*(work-prev)));mp.extend((mnew[:,last:a],m[:,a:end]+event*(memory-m[:,a:end])));last=end
            h=torch.cat((*parts,hnew[:,last:]),1);m=torch.cat((*mp,mnew[:,last:]),1);hs.append(h)
        hs=torch.stack(hs,1)
        logits=torch.cat((self.output(hs),*(head(hs[:,:,a:z]) for head,(a,z,_,_) in zip(self.heads,self.ranges))),-1)
        return hs,logits,State(h,m,mem,torch.ones_like(started)),aux

class HostLayer(nn.Module):
    def __init__(self,d=32,heads=4):
        super().__init__();self.heads=heads;self.d=d
        self.norm=nn.LayerNorm(d);self.qkv=nn.Linear(d,3*d);self.proj=nn.Linear(d,d)
        self.ff=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,2*d),nn.GELU(),nn.Linear(2*d,d))
    def forward(self,x,window):
        b,t,d=x.shape;orig=x
        if window:
            assert t%window==0;x=x.reshape(-1,window,d)
        q,k,v=self.qkv(self.norm(x)).reshape(x.shape[0],x.shape[1],3,self.heads,d//self.heads).permute(2,0,3,1,4).unbind(0)
        a=F.scaled_dot_product_attention(q,k,v,is_causal=True).transpose(1,2).reshape(x.shape)
        x=x+self.proj(a);x=x+self.ff(x)
        return x.reshape(orig.shape)

# Layer numbers 0..3; D combines two local blocks and a global output block.
LAYOUTS={'A':[(3,128)],'B':[(1,128),(3,128)],'C':[(0,128),(1,128),(2,128),(3,128)],'D':[(0,128),(2,128),(3,128)],'A256':[(3,256)],'A384':[(3,384)],'A512':[(3,512)]}
MODES=['full','window','rnn','gru','lstm',*LAYOUTS]

class Adapter(nn.Module):
    """Raw observable event protocol retained, contextual information from host added to data fields.
    The operator symbols and masks stay exact, not inferred by the state block.
    The original value/key/init fields are retained as a residual; no targets provided.
    """
    def __init__(self,d,n,seed):
        super().__init__();self.core=FullISB(n,seed);self.encode=nn.Linear(d,24);self.decode=nn.Linear(n+16,d)
        nn.init.zeros_(self.encode.weight);nn.init.zeros_(self.encode.bias)
        mask=torch.ones(24);mask[[8,9,11,12,18,19,20,21,22,23]]=0
        self.register_buffer('data_mask',mask)
    def forward(self,h,x,state):
        inp=x+.25*self.encode(h).tanh()*self.data_mask
        z,p,s,a=self.core(inp,state)
        return h+self.decode(torch.cat((z,p),-1)),s,a

class SimpleState(nn.Module):
    def __init__(self,d,kind,width):
        super().__init__();self.width=width;self.kind=kind
        self.rnn={'rnn':nn.RNN,'gru':nn.GRU,'lstm':nn.LSTM}[kind](d+24,width,batch_first=True)
        self.out=nn.Linear(width,d)
    def forward(self,h,x,state):
        z,s=self.rnn(torch.cat((h,x),-1),state)
        return h+self.out(z),s,h.new_zeros(())

class Model(nn.Module):
    def __init__(self,mode,seed,d=32,window=8):
        super().__init__();self.mode=mode;self.window=0 if mode=='full' else window;self.d=d
        self.embed=nn.Linear(24,d);self.layers=nn.ModuleList(HostLayer(d) for _ in range(4));self.head=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,16))
        self.blocks=nn.ModuleDict();self.width=0
        if mode in LAYOUTS:
            for layer,n in LAYOUTS[mode]:self.blocks[str(layer)]=Adapter(d,n,seed+layer*100)
        elif mode in ('rnn','gru','lstm'):
            # Match allocated params of A (not the theoretical active masked count).
            st=torch.random.get_rng_state();probe=Adapter(d,128,seed);target=sum(p.numel() for p in probe.parameters());del probe;torch.random.set_rng_state(st)
            mult={'rnn':1,'gru':3,'lstm':4}[mode]
            width=min(range(4,513),key=lambda w:abs(mult*w*(d+24+w+2)+w*d+d-target));self.width=width
            self.blocks['3']=SimpleState(d,mode,width)
    def forward(self,x,states=None,offset=0):
        states={} if states is None else states;new={};aux=x.new_zeros(())
        pos=torch.arange(offset,offset+x.shape[1],device=x.device,dtype=x.dtype)[:,None]
        freq=torch.exp(-torch.arange(0,self.d,2,device=x.device,dtype=x.dtype)*(9.21034/self.d))
        pe=torch.stack((torch.sin(pos*freq),torch.cos(pos*freq)),-1).flatten(-2)
        h=self.embed(x)+.1*pe
        for i,layer in enumerate(self.layers):
            h=layer(h,self.window)
            if str(i) in self.blocks:
                h,s,a=self.blocks[str(i)](h,x,states.get(str(i)));new[str(i)]=s;aux=aux+a
        return self.head(h),new,aux/max(1,len(self.blocks)*max(1,x.shape[1]-1))
    @torch.no_grad()
    def project(self):
        for b in self.blocks.values():
            if isinstance(b,Adapter):b.core.project()
    def size(self):
        alloc=sum(p.numel() for p in self.parameters());active=alloc;state=0;n=0;edges=0
        for b in self.blocks.values():
            if isinstance(b,Adapter):
                a,c=counts(b.core);active+=c-a;n+=b.core.n;edges+=int(b.core.mask.sum());state+=2*b.core.n+b.core.dk*b.core.dv
            else:state+=b.width*(2 if b.kind=='lstm' else 1)
        return dict(allocated=alloc,active_est=active,state_floats=state,neurons=n,edges=edges,width=self.width,blocks=len(self.blocks))
