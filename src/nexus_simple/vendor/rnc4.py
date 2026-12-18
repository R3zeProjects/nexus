"""Covariance-aware RNC planning and sequential layer repair, RNC3 compatible."""
import struct
import numpy as np
from scipy.linalg import cholesky, solve_triangular, cho_factor, cho_solve
from rnc3_codec import F,U8,CLUSTER,ZERO,basis,qencode,bencode,tencode,rencode,decode,rawencode
from rnc3_plan import Candidate,Block,Tensor,candidate_set,pareto,PROFILES

def covariance(x):
    x=np.asarray(x,F)
    if x.ndim!=2 or not x.size or not np.isfinite(x).all():raise ValueError('bad activations')
    h=x.T@x/len(x);return (h+h.T)*.5

def factor(h,ridge=1e-3):
    h=np.asarray(h,F)
    if h.ndim!=2 or h.shape[0]!=h.shape[1] or not np.isfinite(h).all() or ridge<=0:raise ValueError('bad covariance')
    scale=max(float(np.trace(h))/len(h),1e-8)
    return cholesky((h+h.T)*.5+np.eye(len(h),dtype=F)*scale*ridge,lower=True)

def error(w,z,c):
    a=(w-z)@c;return float(np.sum(a*a,dtype=np.float64))

def target_error(z,x,y):
    a=x@z.T-y;return float(np.sum(a*a,dtype=np.float64)/len(x))

def ridge_target(w,x,y,ridge=.03):
    """min ||X Z^T-Y||^2/n + lambda ||Z-W||^2."""
    x=np.asarray(x,F);y=np.asarray(y,F);w=np.asarray(w,F)
    if x.ndim!=2 or y.shape!=(len(x),len(w)) or x.shape[1]!=w.shape[1] or ridge<=0:raise ValueError('bad repair shape')
    h=covariance(x);lam=ridge*max(float(np.trace(h))/len(h),1e-8)
    d=cho_solve(cho_factor(h+np.eye(len(h),dtype=F)*lam,lower=True),(x.T@(y-x@w.T))/len(x))
    return np.ascontiguousarray(w+d.T,F)

def cov_cluster_base(w,c,seed,rg,rl,k=4):
    """Fit in covariance metric; encode original-coordinate factors."""
    m,d=w.shape;k=min(k,max(1,m//8));rg=min(rg,m,d);rl=min(rl,max(0,d-rg),max(1,m//k))
    rng=np.random.default_rng(seed);x=w@c;g=basis(x,rg,rng);a=x@g.T;e=x-a@g
    p=basis(x,min(6,d,m),rng);f=x@p.T;f/=np.maximum(np.linalg.norm(f,axis=1,keepdims=True),1e-8)
    centers=f[rng.choice(m,k,replace=False)].copy();labs=np.zeros(m,U8)
    for _ in range(5):
        labs=np.argmin(((f[:,None,:]-centers[None,:,:])**2).sum(2),axis=1).astype(U8)
        for j in range(k):
            if np.any(labs==j):centers[j]=f[labs==j].mean(0)
    l=np.zeros((k,rl,d),F);b=np.zeros((m,rl),F)
    for j in range(k):
        sel=labs==j
        if np.any(sel) and rl:
            v=basis(e[sel],rl,rng);l[j,:len(v)]=v;b[sel,:len(v)]=e[sel]@v.T
    def back(v):return np.ascontiguousarray(solve_triangular(c.T,v.T,lower=False).T,F)
    vals=[back(g),a]+([back(l.reshape(k*rl,d)),b] if rl else []);ps=[];zs=[]
    for v in vals:
        p,z=qencode(np.ascontiguousarray(v),np.ones(v.shape[1],F),8,128);ps.append(p);zs.append(z)
    z=zs[1]@zs[0]
    if rl:
        ls=zs[2].reshape(k,rl,d)
        for j in range(k):
            mask=labs==j;z[mask]+=zs[3][mask]@ls[j]
    return struct.pack('<BBBB',CLUSTER,k,rg,rl)+labs.tobytes()+b''.join(ps),z

def cov_candidates(w,h,c,seed=11,large=False,include_legacy=True,legacy=None):
    opts=[]
    def add(name,p):opts.append(Candidate(name,p,error(w,decode(p,w.shape),c)))
    if include_legacy:
        for v in (candidate_set(w,h,seed,large) if legacy is None else legacy):add(v.method,v.data)
    else:
        for b in (2,3,4,5,6,8):
            for g in (128,512):add(f'Q{b}-G{g}',qencode(w,h,b,g)[0])
        for b in (1,2,3):add(f'B{b}',bencode(w,h,b,128)[0])
        add('T2',tencode(w,h)[0]);add('RAW',rawencode(w)[0]);add('ZERO',bytes([ZERO]))
    if min(w.shape)>=8:
        for rg,rl in ((4,3),) if large else ((4,3),(8,4)):
            base,z=cov_cluster_base(w,c,seed,rg,rl);r=w-z;suf=f'-COV{rg}+{rl}'
            add('RNC-base'+suf,base+bytes([ZERO]))
            for b in (1,2,3):add('RNC-B'+str(b)+suf,base+bencode(r,h,b,128)[0])
            for b in (2,3,4):add('RNC-Q'+str(b)+suf,base+qencode(r,h,b,128)[0])
            add('RNC-T'+suf,base+tencode(r,h)[0]);add('RNC-ROT2'+suf,base+rencode(r,h,2)[0])
    return opts

def prepare_pair(name,w,h,c,rows,seed,importance=1.,large=False):
    diag=[];cov=[]
    for i in range(0,len(w),rows):
        a=w[i:i+rows];old=candidate_set(a,h,seed+i,large);new=cov_candidates(a,h,c,seed+i,large,legacy=old)
        for opts,dest in ((old,diag),(new,cov)):
            keep={id(v) for f in PROFILES.values() for v in pareto([v for v in opts if f(v.method)])}
            dest.append(Block(a.shape,[Candidate(v.method,v.data,v.error*importance) for v in opts if id(v) in keep]))
    return Tensor(name,w.shape,rows,diag),Tensor(name,w.shape,rows,cov)

def repair_block(old,shape,x,y,seed=11,ridges=(.03,.15),allow_cluster=True):
    w=decode(old.data,shape);H=covariance(x);h=np.maximum(np.diag(H),1e-8);c=factor(H)
    best=Candidate(old.method,old.data,target_error(w,x,y));bestz=w
    for ridge in ridges:
        target=ridge_target(w,x,y,ridge)
        for v in cov_candidates(target,h,c,seed,large=True,include_legacy=False):
            if v.size>old.size or (not allow_cluster and "RNC" in v.method):continue
            z=decode(v.data,shape);e=target_error(z,x,y)
            if e<best.error-1e-10:best=Candidate('REPAIR/'+v.method,v.data,e);bestz=z
    return best,bestz
