"""RNC v0.5 research encoder. Additive corrections over an RNC3 base.

Physical tensors are ordinary RNC3 records. Reserved names describe the logical
sum. A shared G is stored exactly once; every A uses that decoded G. All sizes
include container metadata. No final-test data is used here.
"""
from dataclasses import dataclass
import io, re, struct
import numpy as np
from scipy.linalg import solve_triangular, cho_factor, cho_solve
from scipy.sparse.linalg import LinearOperator, cg
from rnc3_codec import F, BIN, ZERO, pack, decode, qencode, bencode, tencode, rawencode, rencode, mixencode, basis
from rnc3_plan import Candidate, Block, Tensor, plan, write_container, read_container, roundtrip
from rnc4 import factor, error, cov_cluster_base

PREFIX='@r5/'

def check_h(h,d):
    h=np.asarray(h,np.float64)
    if h.shape!=(d,d) or not np.isfinite(h).all() or not np.allclose(h,h.T,rtol=1e-6,atol=1e-8):raise ValueError('bad covariance')
    h=(h+h.T)*.5
    if np.min(np.linalg.eigvalsh(h)) < -1e-7*max(1.,np.linalg.norm(h,2)):raise ValueError('covariance not PSD')
    return h

def binary_cov(w,h,levels=1,group=128,sweeps=1,validate=True):
    """Block-coordinate nonnegative least squares and exact sign flips.
    Groups are aligned to a row. Optimizes block-diagonal H; full-H guard.
    Returns a standard RNC3 BIN record, with FP32 scales and packed bitplanes.
    """
    w=np.asarray(w,F);m,d=w.shape
    if not (1<=levels<=4 and 1<=group<=65535 and 0<=sweeps<=8 and m and d and np.isfinite(w).all()):raise ValueError('binary arguments')
    h=check_h(h,d) if validate else np.asarray(h,np.float64)
    # Use the largest divisor no greater than the requested group.
    g=next(k for k in range(min(group,d),0,-1) if d%k==0)
    diag=np.maximum(np.diag(h),0).astype(F)
    old,oldz=bencode(w,diag,levels,g)
    signs=np.empty((levels,m,d),bool);scales=np.empty((levels,m,d//g),F)
    for gi,j in enumerate(range(0,d,g)):
        H=h[j:j+g,j:j+g];r=w[:,j:j+g].astype(np.float64);hh=np.diag(H)
        s=np.empty((m,levels,g),np.float64);a=np.zeros((m,levels),np.float64);e=r.copy()
        for k in range(levels):
            v=np.where(e>=0,1.,-1.);s[:,k]=v;den=np.einsum('mi,ij,mj->m',v,H,v,optimize=True);num=np.sum((e@H)*v,axis=1)
            a[:,k]=np.maximum(np.divide(num,den,out=np.zeros_like(num),where=den>1e-20),0);e-=a[:,k,None]*v
        for _ in range(sweeps+1):
            # Update scales jointly by cyclic exact minimizations, nonnegative.
            for k in range(levels):
                v=s[:,k];e+=a[:,k,None]*v;den=np.sum((v@H)*v,axis=1);num=np.sum((e@H)*v,axis=1)
                a[:,k]=np.maximum(np.divide(num,den,out=np.zeros_like(num),where=den>1e-20),0);e-=a[:,k,None]*v
            if _==sweeps:break
            eh=e@H
            for k in range(levels):
                for t in range(g):
                    delta=2*a[:,k]*s[:,k,t];gain=2*delta*eh[:,t]+delta*delta*hh[t];chg=np.where(gain<-1e-14,delta,0.)
                    e[:,t]+=chg;eh+=chg[:,None]*H[t];s[:,k,t]=np.where(chg!=0,-s[:,k,t],s[:,k,t])
        signs[:,:,j:j+g]=np.transpose(s>0,(1,0,2));scales[:,:,gi]=a.T.astype(F)
    p=struct.pack('<BBH',BIN,levels,g)+b''.join(scales[k].tobytes()+pack(signs[k],1) for k in range(levels));z=decode(p,w.shape)
    def loss(a):
        e=(w-a).astype(np.float64);return float(np.sum((e@h)*e))
    return (p,z) if loss(z)<=loss(oldz)+1e-10 else (old,oldz)

@dataclass(frozen=True)
class Physical:
    name:str
    shape:tuple
    rows:int
    records:tuple
    @property
    def size(self):return 14+len(self.name.encode())+sum(8+len(p) for p in self.records)
    def dense(self):return np.concatenate([decode(p,(min(self.rows,self.shape[0]-i*self.rows),self.shape[1])) for i,p in enumerate(self.records)],axis=0)

def physical(name,w,encoder,rows=256):
    w=np.asarray(w,F)
    return Physical(name,w.shape,rows,tuple(encoder(w[i:i+rows])[0] for i in range(0,len(w),rows)))

def factor_record(name,w):return physical(name,w,lambda a:qencode(a,np.ones(a.shape[1],F),8,128))

def size(items):return 8+sum(p.size for p in items)

def mapping(items):
    """Strict naming contract. Reject dangling, duplicate or wrong-shaped components."""
    by={p.name:p for p in items}
    if len(by)!=len(items):raise ValueError('duplicate tensors')
    base={k:[] for k in by if not k.startswith(PREFIX)};gs=set();used=set()
    if not base:raise ValueError('no base tensors')
    for n,p in by.items():
        if not n.startswith(PREFIX):continue
        parts=n.split('/',3)
        if n.startswith(PREFIX+'g/'):
            if not re.fullmatch(r'@r5/g/[A-Za-z0-9_.-]+',n):raise ValueError('bad group name')
            gs.add(n);continue
        if n.startswith(PREFIX+'r/'):
            key=n[len(PREFIX+'r/'):];b=by.get(key)
            if key not in base or p.shape!=b.shape:raise ValueError('invalid residual')
            base[key].append((n,None));continue
        if len(parts)==4 and parts[1]=='a':
            g=PREFIX+'g/'+parts[2];key=parts[3]
            if key not in base or g not in by or not re.fullmatch(r'[A-Za-z0-9_.-]+',parts[2]):raise ValueError('invalid coefficient reference')
            b=by[key];G=by[g]
            if p.shape!=(b.shape[0],G.shape[0]) or G.shape[1]!=b.shape[1]:raise ValueError('invalid factor shape')
            used.add(g);base[key].append((n,g));continue
        raise ValueError('unknown reserved name')
    if gs!=used:raise ValueError('unused basis')
    return base

def logical(items):
    mp=mapping(items);ws={p.name:p.dense() for p in items};out={}
    for n,terms in mp.items():
        z=ws[n].copy()
        for a,g in terms:z+=ws[a] if g is None else ws[a]@ws[g]
        out[n]=z
    return out

def serialize(items):
    mapping(items);ts=[];cs=[]
    for p in items:
        blocks=[]
        for i,b in enumerate(p.records):
            c=Candidate('physical',b,0.);blocks.append(Block((min(p.rows,p.shape[0]-i*p.rows),p.shape[1]),[c]));cs.append(c)
        ts.append(Tensor(p.name,p.shape,p.rows,blocks))
    fp=io.BytesIO();assert write_container(fp,ts,cs)==size(items);return fp.getvalue()

def parse_physical(data):
    """Parse validated RNC3 bytes, keeping packed payloads. Validate all records."""
    import zlib
    f=io.BytesIO(data)
    def take(n):
        z=f.read(n)
        if len(z)!=n:raise ValueError('truncated')
        return z
    magic,nt=struct.unpack('<4sI',take(8));out=[]
    if magic!=b'RNC3' or not 1<=nt<=100000:raise ValueError('bad header')
    for _ in range(nt):
        n=take(struct.unpack('<H',take(2))[0]).decode();m,d,rows=struct.unpack('<III',take(12))
        if not min(m,d,rows) or min(m,rows)*d>100_000_000:raise ValueError('bad shape')
        rs=[]
        for i in range(0,m,rows):
            sz,crc=struct.unpack('<II',take(8))
            if sz>max(1024,min(rows,m-i)*d*16):raise ValueError('record size')
            p=take(sz)
            if zlib.crc32(p)!=crc:raise ValueError('CRC')
            decode(p,(min(rows,m-i),d));rs.append(p)
        out.append(Physical(n,(m,d),rows,tuple(rs)))
    if f.read(1):raise ValueError('trailing data')
    mapping(out);return tuple(out)

def base_tensors(ws,hs,imps,seed=11,rows=256,legacy=False):
    from rnc4 import cov_candidates
    out=[]
    for n,w in ws.items():
        if n.startswith(PREFIX):raise ValueError('reserved tensor name')
        H=hs[n];C=factor(H);h=np.maximum(np.diag(H),1e-8).astype(F);blocks=[]
        for i in range(0,len(w),rows):
            a=w[i:i+rows];opts=[]
            def add(name,p):opts.append(Candidate(name,p,error(a,decode(p,a.shape),C)*imps[n]))
            if legacy:
                for c in cov_candidates(a,h,C,seed+i,large=True,include_legacy=False):opts.append(Candidate(c.method,c.data,c.error*imps[n]))
            else:
                for b in (2,3,4,5,6,8):
                    for g in (32,128,512):add(f'Q{b}-{g}',qencode(a,h,b,g)[0])
                for k in (1,2,3):
                    add(f'B{k}',bencode(a,h,k,128)[0]);add(f'B{k}-COV',binary_cov(a,H,k,64,1,False)[0])
                add('T2',tencode(a,h)[0]);add('RAW',rawencode(a)[0]);add('ZERO',bytes([ZERO]))
                for b in (2,3,4):add('ROT'+str(b),rencode(a,h,b)[0])
                if len(a)>1:
                    for frac in (.25,.5,.75):add('MIX'+str(frac),mixencode(a,h,frac,4)[0])
            blocks.append(Block(a.shape,opts))
        out.append(Tensor(n,w.shape,rows,blocks))
    return out

def base_plan(ts,budget,profile):
    cs,used,_=plan(ts,budget,profile);ix=0;out=[]
    for t in ts:
        k=len(t.blocks);out.append(Physical(t.name,t.shape,t.rows_per_block,tuple(c.data for c in cs[ix:ix+k])));ix+=k
    assert size(out)==used
    return tuple(out)

def coeff(E,H,G,ridge=1e-5):
    K=G@H@G.T;K=(K+K.T)*.5;lam=ridge*max(float(np.trace(K))/len(K),1e-10)
    return np.ascontiguousarray(cho_solve(cho_factor(K+np.eye(len(K))*lam,lower=True),G@H@E.T).T,F)

def shared_basis(es,hs,imps,rank,seed=11,iterations=2):
    """Weighted shared subspace. Alternating ridge LS for A and CG for G.
    Individual H are retained; initialization uses average H. No inverse stored.
    """
    ns=list(es);d=es[ns[0]].shape[1];r=min(rank,d,sum(len(e) for e in es.values()));
    if r<1 or any(e.shape[1]!=d for e in es.values()):raise ValueError('incompatible family')
    hs={n:np.asarray(hs[n],np.float64)+np.eye(d)*max(float(np.trace(hs[n]))/d,1e-8)*1e-4 for n in ns}
    weights={n:float(imps[n]) for n in ns};total=sum(weights.values());avg=sum(weights[n]*hs[n] for n in ns)/total;C=factor(avg)
    Z=np.concatenate([es[n]@C*np.sqrt(weights[n]) for n in ns]).astype(F);G=solve_triangular(C.T,basis(Z,r,np.random.default_rng(seed)).T,lower=False).T.astype(F)
    def score(G,A):return sum(weights[n]*float(np.sum(((es[n]-A[n]@G)@hs[n])*(es[n]-A[n]@G))) for n in ns)
    for _ in range(iterations):
        A={n:coeff(es[n],hs[n],G) for n in ns};old=score(G,A);K={n:weights[n]*(A[n].T.astype(np.float64)@A[n]) for n in ns};rhs=sum(weights[n]*(A[n].T.astype(np.float64)@es[n]@hs[n]) for n in ns)
        diag=sum(np.outer(np.diag(K[n]),np.diag(hs[n])) for n in ns);lam=1e-7*max(float(diag.mean()),1e-10)
        def mv(v):
            a=v.reshape(r,d);return (sum(K[n]@a@hs[n] for n in ns)+lam*a).ravel()
        op=LinearOperator((r*d,r*d),matvec=mv,dtype=np.float64);pre=LinearOperator(op.shape,matvec=lambda v:v/(diag.ravel()+lam),dtype=np.float64)
        x,info=cg(op,rhs.ravel(),x0=G.astype(np.float64).ravel(),M=pre,maxiter=24,rtol=1e-5)
        if info>=0 and np.isfinite(x).all():
            z=x.reshape(r,d).astype(F)
            if score(z,A)<=old:G=z
        # Orthogonalize the row space to avoid unstable scales (A refitted).
        G=np.ascontiguousarray(np.linalg.qr(G.T,mode='reduced')[0].T,F)
    return G

@dataclass(frozen=True)
class Bundle:
    tag:str
    items:tuple
    loss:float
    @property
    def size(self):return sum(p.size for p in self.items)

def family_options(names,residuals,hs,imps,groupid,mode,seed=11,ranks=(4,8,16,32)):
    es={n:residuals[n] for n in names};C={n:factor(hs[n]) for n in names}
    def loss(ds):return sum(imps[n]*error(es[n],ds[n],C[n]) for n in names)
    opts=[Bundle('none',(),loss({n:np.zeros_like(es[n]) for n in names}))]
    def add(tag,items,ds):opts.append(Bundle(tag,tuple(items),loss(ds)))
    def binary_extra(es):
        ps=[physical(PREFIX+'r/'+n,es[n],lambda a,H=hs[n]:binary_cov(a,H,1,128,1,False)) for n in names];return ps,{n:p.dense() for n,p in zip(names,ps)}
    # Non-cluster additive baseline, same overhead and budget.
    if mode=='binary':
        ps,ds=binary_extra(es);add('binary-residual',ps,ds)
        return opts
    if mode=='local':
        for rg,rl,k in ((4,0,1),(4,2,2),(4,3,4),(8,4,4)):
            if any(min(es[n].shape)<8 for n in names):continue
            for b in (0,1):
                ps=[];ds={}
                for n in names:
                    def enc(a,n=n):
                        p,z=cov_cluster_base(a,C[n],seed,rg,rl,k);q=bytes([ZERO]) if b==0 else binary_cov(a-z,hs[n],1,128,1,False)[0];return p+q,decode(p+q,a.shape)
                    p=physical(PREFIX+'r/'+n,es[n],enc);ps.append(p);ds[n]=p.dense()
                add(f'local-{rg}+{rl}-k{k}-B{b}',ps,ds)
        return opts
    if mode not in ('shared','independent','combined'):raise ValueError('mode')
    groups=[names] if mode!='independent' else [[n] for n in names]
    for rank in ranks:
        ps=[];ds={}
        for j,ns in enumerate(groups):
            gid=f'{groupid}.{j}';G=shared_basis({n:es[n] for n in ns},hs,imps,rank,seed,iterations=1 if len(ns)>1 else 0)
            gp=factor_record(PREFIX+'g/'+gid,G);Gq=gp.dense();ps.append(gp)
            for n in ns:
                A=coeff(es[n],hs[n],Gq);ap=factor_record(PREFIX+'a/'+gid+'/'+n,A);ps.append(ap);ds[n]=ap.dense()@Gq
        add(f'{mode}-r{rank}',ps,ds)
        if mode=='combined' and rank in (4,8,16):
            # Choose private residual model on the post-decoding shared residual.
            rest={n:es[n]-ds[n] for n in names};rp,rd=binary_extra(rest);add(f'shared-r{rank}+B1',ps+rp,{n:ds[n]+rd[n] for n in names})
            # True shared + local cluster; small candidate to control search cost.
            if rank==8 and all(min(rest[n].shape)>=8 for n in names):
                lp=[];ld={}
                for n in names:
                    def enc(a,n=n):
                        p,z=cov_cluster_base(a,C[n],seed,4,2,2);q=binary_cov(a-z,hs[n],1,128,1,False)[0];return p+q,decode(p+q,a.shape)
                    p=physical(PREFIX+'r/'+n,rest[n],enc);lp.append(p);ld[n]=ds[n]+p.dense()
                add('shared-r8+local+B1',ps+lp,ld)
    return opts

def allocate_bundles(groups,budget):
    """Deterministic greedy MCKP; no claim of global exactness."""
    fronts=[]
    for opts in groups:
        out=[];last=float('inf')
        for x in sorted(opts,key=lambda x:(x.size,x.loss,x.tag)):
            if x.loss<last-1e-12:out.append(x);last=x.loss
        fronts.append(out)
    chosen=[f[0] for f in fronts];used=sum(x.size for x in chosen)
    if used>budget:raise ValueError('bundle budget infeasible')
    while True:
        options=[((a.loss-b.loss)/(b.size-a.size),i,b) for i,(a,fs) in enumerate(zip(chosen,fronts)) for b in fs if 0<b.size-a.size<=budget-used and b.loss<a.loss]
        if not options:break
        _,i,b=max(options,key=lambda x:(x[0],-x[1],-x[2].size,x[2].tag));used+=b.size-chosen[i].size;chosen[i]=b
    return chosen

def reverse_plan(base,ws,hs,imps,families,budget,mode,seed=11,ranks=(4,8,16,32)):
    if size(base)>budget:raise ValueError('base too large')
    if sorted(n for ns in families for n in ns)!=sorted(ws):raise ValueError('families must partition tensors')
    z=logical(base);res={n:ws[n]-z[n] for n in ws};groups=[]
    for i,ns in enumerate(families):groups.append(family_options(ns,res,hs,imps,f'g{i}',mode,seed+i,ranks))
    chosen=allocate_bundles(groups,budget-size(base));result=tuple(base)+tuple(p for b in chosen for p in b.items);assert size(result)<=budget;mapping(result)
    return result,','.join(b.tag for b in chosen)
