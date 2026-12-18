"""Byte-budgeted quantized Newton refinement of causal sparse logit corrections."""
import torch
from .auxiliary import Correction, HEADER
from .auxfit import _contexts

@torch.no_grad()
def refine(groups, initial, max_bytes, *, rounds=4, ridge=5., damping=.65, max_delta=2.5, teacher_groups=None, teacher_mix=0.):
    if initial.suffix:raise ValueError('fit sparse corrections before adding suffix correction')
    if not groups or not HEADER.size<=max_bytes<=4096 or initial.bytes>max_bytes or rounds<1 or ridge<=0 or not 0<damping<=1 or not 0<=teacher_mix<=1:
        raise ValueError('invalid refinement options')
    if teacher_mix and (teacher_groups is None or len(teacher_groups)!=len(groups) or any(not torch.equal(a.x,b.x) or not torch.equal(a.y,b.y) for a,b in zip(groups,teacher_groups))):
        raise ValueError('teacher groups mismatch')
    z=torch.cat([g.z.reshape(-1,256) for g in groups]);y=torch.cat([g.y.flatten() for g in groups]);ix=torch.arange(len(y))
    contexts=[torch.zeros_like(y),torch.cat([g.x.flatten() for g in groups]),torch.cat([_contexts(g.x) for g in groups])]
    keys,inv=zip(*(torch.unique(c,sorted=True,return_inverse=True) for c in contexts))
    ids=[{int(v):i for i,v in enumerate(k.tolist())} for k in keys]
    weights=torch.cat([torch.full((g.y.numel(),),len(y)/(len(groups)*g.y.numel())) for g in groups])
    teacher=None if not teacher_mix else torch.cat([g.z.reshape(-1,256).softmax(-1) for g in teacher_groups])
    chosen=[{}, {}, {}]
    for i,rs in enumerate((initial.unary,initial.pair,initial.triple)):
        for r in rs:
            k=0 if i==0 else r[0] if i==1 else 256*r[0]+r[1]
            if k in ids[i]:chosen[i][(ids[i][k],r[-2])]=r[-1]
    gc=initial.gain;q=z*(gc/1024.)
    # Precompute positions per context, only for the training fit.
    positions=[]
    for j in range(3):
        order=inv[j].argsort();counts=inv[j].bincount(minlength=len(keys[j])).tolist();positions.append(order.split(counts))
    def apply(i,c,b,delta):
        if i==0:q[:,b]+=delta/16
        else:q[positions[i][c],b]+=delta/16
    for i,rs in enumerate(chosen):
        for (c,b),v in rs.items():apply(i,c,b,v)
    def loss(q):
        l=q.logsumexp(-1)-(1-teacher_mix)*q[ix,y]
        if teacher is not None:l-=teacher_mix*(teacher*q).sum(-1)
        return float((l*weights).mean())
    def export():
        rs=[]
        for i,dd in enumerate(chosen):
            rows=[]
            for (c,b),v in dd.items():
                k=int(keys[i][c]);rows.append((b,v) if i==0 else (k,b,v) if i==1 else (k//256,k%256,b,v))
            rs.append(tuple(sorted(rows)))
        return Correction(gc,*rs)
    yield export()
    spent=HEADER.size+sum((i+2)*len(rs) for i,rs in enumerate(chosen));start=spent
    for step in range(rounds):
        p=q.softmax(-1);ez=(p*z).sum(-1);tg=(1-teacher_mix)*z[ix,y]
        if teacher is not None:tg+=teacher_mix*(teacher*z).sum(-1)
        h=((p*z.square()).sum(-1)-ez.square()).clamp_min(0)
        g=float(((tg-ez)*weights).sum());hh=float((h*weights).sum())
        new=max(768,min(1280,round(gc+1024*damping*g/max(1.,hh))))
        del p,ez,tg,h
        if new!=gc:
            test=q+z*((new-gc)/1024.)
            if loss(test)<=loss(q):q=test;gc=new
            del test
        p=q.softmax(-1);g=-p.clone();g[ix,y]+=1-teacher_mix
        if teacher is not None:g+=teacher_mix*teacher
        h=p*(1-p);g*=weights[:,None];h*=weights[:,None];del p
        proposals=[];pool=[]
        for i in range(3):
            G=torch.zeros(len(keys[i]),256);H=torch.zeros_like(G);G.index_add_(0,inv[i],g);H.index_add_(0,inv[i],h)
            delta=(G/(H+ridge)).clamp(-max_delta,max_delta)*damping
            dv=(delta*16).round().clamp(-127,127).to(torch.int16);d=dv.float()/16;utility=(G*d-.5*(H+ridge)*d.square())/(i+2)
            for (c,b),old in chosen[i].items():
                new=max(-127,min(127,old+int(dv[c,b])))
                if new!=old:proposals.append((i,c,b,old,new))
                utility[c,b]=-torch.inf
            if i==2 and int(keys[i][-1])==65536:utility[-1,:]=-torch.inf
            vv,jj=utility.flatten().topk(min(1024,utility.numel()))
            for v,j in zip(vv.tolist(),jj.tolist()):
                if v<=0:break
                c,b=divmod(j,256);n=int(dv[c,b]);
                if n:pool.append((v,i,c,b,n))
        del g,h,G,H,utility,dv,d,delta
        before=loss(q)
        for i,c,b,old,new in proposals:apply(i,c,b,new-old)
        if loss(q)<=before:
            for i,c,b,old,new in proposals:
                if new:chosen[i][(c,b)]=new
                else:del chosen[i][(c,b)];spent-=i+2
        else:
            for i,c,b,old,new in proposals:apply(i,c,b,old-new)
        cap=start+(max_bytes-start)*(step+1)//rounds;added=[];before=loss(q)
        for _,i,c,b,n in sorted(pool,key=lambda t:(-t[0],t[1],t[2],t[3])):
            if (c,b) in chosen[i] or spent+i+2>cap:continue
            chosen[i][(c,b)]=n;spent+=i+2;apply(i,c,b,n);added.append((i,c,b,n))
        if loss(q)>before:
            for i,c,b,n in added:apply(i,c,b,-n);del chosen[i][(c,b)];spent-=i+2
        result=export();assert result.bytes<=max_bytes
        yield result
