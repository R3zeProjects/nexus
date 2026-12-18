"""Fit a sparse corpus-derived residual under a hard serialized byte budget."""
from dataclasses import dataclass
import torch
from .auxiliary import Correction, HEADER

@dataclass(slots=True)
class Cached:
    x:torch.Tensor
    y:torch.Tensor
    z:torch.Tensor

@torch.inference_mode()
def cache(model,datasets,batch=32):
    groups=[]
    for d in datasets:
        z=torch.cat([model(x).detach().cpu().contiguous() for x in d.x.split(batch)])
        if z.shape!=(*d.y.shape,256) or not torch.isfinite(z).all():raise ValueError('bad cached logits')
        groups.append(Cached(d.x,d.y,z))
    return groups

def _contexts(x):
    c=torch.full_like(x,65536);c[:,1:]=x[:,:-1]*256+x[:,1:];return c.flatten()

@torch.no_grad()
def fit_candidates(groups,max_bytes=346,*,batch_rounds=4,regularization=2.,damping=.75,arity=(1,2,3),max_delta=2.0,teacher_groups=None,teacher_mix=0.):
    if max_bytes<HEADER.size or max_bytes>4096 or not 1<=batch_rounds<=16 or not arity or any(i not in (1,2,3) for i in arity) or not 0<=teacher_mix<=1 or not 0<damping<=1 or regularization<0:raise ValueError('fit options')
    if not groups:raise ValueError('training groups required')
    z=torch.cat([g.z.reshape(-1,256) for g in groups]);y=torch.cat([g.y.flatten() for g in groups]);ctx1=torch.cat([g.x.flatten() for g in groups]);ctx2=torch.cat([_contexts(g.x) for g in groups]);N=len(y);ix=torch.arange(N)
    t=None
    if teacher_mix:
        if teacher_groups is None or len(groups)!=len(teacher_groups) or any(not torch.equal(a.x,b.x) or not torch.equal(a.y,b.y) for a,b in zip(groups,teacher_groups)):raise ValueError('teacher groups mismatch')
        t=torch.cat([g.z.reshape(-1,256).softmax(-1) for g in teacher_groups])
    a=1.;zy=z[ix,y]
    for _ in range(6):
        p=(a*z).softmax(-1);e=(p*z).sum(-1);h=((p*z.square()).sum(-1)-e.square()).mean().clamp_min(.01);d=(e-zy).mean();a=max(.75,min(1.25,a-float(d/h)))
    gc=round(1024*a);a=gc/1024
    yield Correction(gc)
    q=z*a;del z,p
    c1=torch.unique(ctx1,sorted=True,return_inverse=True);c2=torch.unique(ctx2,sorted=True,return_inverse=True)
    keys={1:torch.zeros(1,dtype=torch.long),2:c1[0],3:c2[0]};inv={1:torch.zeros(N,dtype=torch.long),2:c1[1],3:c2[1]}
    chosen={k:{} for k in arity};spent=HEADER.size
    for step in range(batch_rounds):
        p=q.softmax(-1);h=p*(1-p);g=-p
        if t is not None:g=g+teacher_mix*t
        g[ix,y]+=1-teacher_mix
        pool=[]
        for k in arity:
            G=torch.zeros(len(keys[k]),256);H=torch.zeros_like(G);G.index_add_(0,inv[k],g);H.index_add_(0,inv[k],h)
            delta=(G/(H+regularization)).clamp(-max_delta,max_delta)*damping;dv=(delta*16).round().clamp(-127,127);d=dv/16;utility=(G*d-.5*(H+regularization)*d.square())/(k+1)
            if k==3 and int(keys[k][-1])==65536:utility[-1,:]=-torch.inf
            for key in chosen[k]:utility[key[0],key[1]]=-torch.inf
            val,ids=utility.flatten().topk(min(256,utility.numel()))
            for v,j in zip(val.tolist(),ids.tolist()):
                if v<=0:break
                c,b=divmod(j,256);vcode=int(dv[c,b]);
                if vcode:pool.append((v,k,c,b,vcode))
        del p,h,g
        pool.sort(key=lambda r:(-r[0],r[1],r[2],r[3]));cap=HEADER.size+((max_bytes-HEADER.size)*(step+1))//batch_rounds
        for _,k,c,b,d in pool:
            if spent+k+1>cap:continue
            chosen[k][(c,b)]=d;spent+=k+1
            if k==1:q[:,b]+=d/16
            else:q[inv[k]==c,b]+=d/16
        out=[]
        for k in (1,2,3):
            rs=[]
            for (c,b),d in chosen.get(k,{}).items():
                key=int(keys[k][c]);rs.append((b,d) if k==1 else (key,b,d) if k==2 else (key//256,key%256,b,d))
            out.append(tuple(sorted(rs)))
        yield Correction(gc,*out)
