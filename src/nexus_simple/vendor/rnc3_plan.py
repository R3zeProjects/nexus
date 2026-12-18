"""Candidate generation and global rate/distortion allocation."""
from dataclasses import dataclass
import heapq, struct, zlib, io
from collections import Counter
import numpy as np
from rnc3_codec import *

@dataclass(frozen=True)
class Candidate:
    method:str
    data:bytes
    error:float
    @property
    def size(self):return len(self.data)

@dataclass
class Block:
    shape:tuple
    candidates:list

@dataclass
class Tensor:
    name:str
    shape:tuple
    rows_per_block:int
    blocks:list

PROFILES={
 'Q':lambda m:m.startswith('Q') or m=='RAW',
 'Q+B':lambda m:(m.startswith(('Q','B','T','MIX')) and 'RNC' not in m) or m=='RAW',
 'Q+RNC':lambda m:m.startswith(('Q','RNC-Q','RNC-base')) or m=='RAW',
 'Q+ROT':lambda m:m.startswith(('Q','ROT')) or m=='RAW',
 'RNC-HYBRID':lambda m:True,
 'NO-BINARY':lambda m:not(m.startswith(('B','T','MIX','RNC-B','RNC-T','RNC-MIX'))),
 'NO-RNC':lambda m:'RNC' not in m,
 'NO-ROT':lambda m:not m.startswith(('ROT','RNC-ROT')),
}

def candidate_set(w,h,seed=11,large=False,verify=False):
    if w.dtype!=F or w.ndim!=2 or min(w.shape)<=0 or not np.isfinite(w).all():raise ValueError('finite FP32 matrix required')
    h=np.asarray(h,F)
    if h.shape!=(w.shape[1],) or not np.isfinite(h).all() or np.any(h<0):raise ValueError('invalid calibration')
    h=np.maximum(h,1e-8);out=[]
    def add(name,p,z):
        if verify:np.testing.assert_allclose(decode(p,w.shape),z,atol=2e-6,rtol=2e-5)
        delta=w-z;e=float(np.sum(delta*delta*h,dtype=np.float64));out.append(Candidate(name,p,e))
    def emit(name,fn,*args):
        p,z=fn(w,h,*args);add(name,p,z)
    # Independent baselines, all include scales and headers.
    for bits in (2,3,4,5,6,8):emit('Q'+str(bits),qencode,bits,128)
    for bits in (2,3,4,5,6):emit('Q'+str(bits)+'-G512',qencode,bits,512)
    if not large:
        for bits in (2,3,4,5):emit('Q'+str(bits)+'-G32',qencode,bits,32)
    for lev in (1,2,3) if not large else (1,2):emit('B'+str(lev),bencode,lev,128)
    emit('T2',tencode,128)
    for bits in (2,3,4) if not large else (2,4):emit('ROT'+str(bits),rencode,bits,128)
    if w.shape[0]>1:
        for f,b in ((.25,4),(.5,4),(.5,6)) if not large else ((.5,4),):
            emit(f'MIX{int(f*100)}-B1-Q{b}',mixencode,f,b,128,'activation',1)
        if not large:emit('MIX50-B1-Q4-MAG',mixencode,.5,4,128,'magnitude',1)
    if w.size>1:
        for f,b in ((.5,4),(.75,6)) if not large else ((.5,4),):
            emit(f'MIXW{int(f*100)}-B1-Q{b}',mixweight,f,b,128,1)
    if min(w.shape)>=8:
        # Common and private bases are computed from the original weights.
        for rg,rl in ((4,3),(8,4)) if not large else ((4,3),):
            base,z=cluster_base(w,h,seed,rg,rl);r=w-z;suf=f'-{rg}+{rl}'
            add('RNC-base'+suf,base+bytes([ZERO]),z)
            for b in (1,2,3) if not large else (1,2):
                p,rh=bencode(r,h,b,128);add(f'RNC-B{b}'+suf,base+p,z+rh)
            for b in (2,3,4) if not large else (2,4):
                p,rh=qencode(r,h,b,128);add(f'RNC-Q{b}'+suf,base+p,z+rh)
            p,rh=tencode(r,h,128);add('RNC-T'+suf,base+p,z+rh)
            p,rh=rencode(r,h,2,128);add('RNC-ROT2'+suf,base+p,z+rh)
            if not large:
                p,rh=mixweight(r,h,.5,4,128);add('RNC-MIXW'+suf,base+p,z+rh)
        if not large and w.shape[0]>=16:
            m,d=w.shape;score=np.sum(w*w*h,axis=1,dtype=np.float64);low=np.zeros(m,bool);low[np.argsort(score,kind='stable')[:m//2]]=True
            a,az=bencode(w[low],h,1,128);base,z=cluster_base(w[~low],h,seed,4,3);p,rh=bencode(w[~low]-z,h,1,128);zz=np.empty_like(w);zz[low]=az;zz[~low]=z+rh
            add('MIX50-B1-RNC-B1',bytes([MIX])+np.packbits(low,bitorder='little').tobytes()+a+base+p,zz)
    p,z=rawencode(w);add('RAW',p,z)
    # Whole block pruning is experimental, and can never be selected without a budget/error trade-off.
    add('ZERO',bytes([ZERO]),np.zeros_like(w))
    return out

def prepare(name,w,h,rows=1024,seed=11,large=False,verify=False,importance=1.0):
    # Keep only Pareto candidates per profile. No discarded candidate can improve
    # any listed ablation under an additive calibration-error objective.
    blocks=[]
    for i in range(0,len(w),rows):
        z=w[i:i+rows];opts=candidate_set(z,h,seed+i,large,verify)
        keep={id(c) for f in PROFILES.values() for c in pareto([v for v in opts if f(v.method)])}
        blocks.append(Block(z.shape,[Candidate(c.method,c.data,c.error*importance) for c in opts if id(c) in keep]))
    return Tensor(name,w.shape,rows,blocks)

def pareto(cs):
    last=float('inf');out=[]
    for c in sorted(cs,key=lambda x:(x.size,x.error,x.method)):
        if c.error<last-1e-15:out.append(c);last=c.error
    return out

def hull(cs):
    out=[]
    for c in cs:
        while len(out)>1:
            a,b=out[-2:];s1=(a.error-b.error)/(b.size-a.size);s2=(b.error-c.error)/(c.size-b.size)
            if s1>s2:break
            out.pop()
        out.append(c)
    return out

def overhead(tensors):return 8+sum(2+len(t.name.encode())+12+8*len(t.blocks) for t in tensors)

def plan(tensors,budget,profile='RNC-HYBRID'):
    if profile not in PROFILES:raise ValueError('unknown profile')
    bs=[b for t in tensors for b in t.blocks];f=PROFILES[profile]
    ps=[pareto([c for c in b.candidates if f(c.method)]) for b in bs]
    if any(not p for p in ps):raise ValueError('empty candidates')
    hs=[hull(p) for p in ps];chosen=[p[0] for p in hs];used=overhead(tensors)+sum(c.size for c in chosen)
    if used>budget:raise ValueError('budget infeasible')
    def gain(a,b):return (a.error-b.error)/(b.size-a.size)
    # Greedy convex-hull improvements; then a second pass over non-hull candidates
    # to fill the remaining budget. This is not an exact knapsack solver.
    heap=[]
    for i,p in enumerate(hs):
        if len(p)>1:heapq.heappush(heap,(-gain(p[0],p[1]),i,1))
    while heap:
        _,i,j=heapq.heappop(heap);p=hs[i];delta=p[j].size-chosen[i].size
        if used+delta<=budget:
            chosen[i]=p[j];used+=delta
            if j+1<len(p):heapq.heappush(heap,(-gain(p[j],p[j+1]),i,j+1))
    heap=[]
    for i,p in enumerate(ps):
        for j,c in enumerate(p):
            a=chosen[i]
            if c.size>a.size and c.error<a.error and used+c.size-a.size<=budget:heapq.heappush(heap,(-gain(a,c),i,j,a.size))
    while heap:
        _,i,j,old=heapq.heappop(heap);a=chosen[i];c=ps[i][j]
        if a.size!=old:continue
        delta=c.size-a.size
        if used+delta<=budget and c.error<a.error:
            chosen[i]=c;used+=delta
            for k,v in enumerate(ps[i]):
                if v.size>c.size and v.error<c.error and used+v.size-c.size<=budget:heapq.heappush(heap,(-gain(c,v),i,k,c.size))
    return chosen,used,sum(c.error for c in chosen)

def select(tensors,budget,profile):
    # Guarantee no worse *calibration* objective than any feasible nested ablation
    # that the greedy solver actually evaluated. No guarantee on holdout error.
    result=plan(tensors,budget,profile);source=profile
    if profile=='RNC-HYBRID':
        for p in ('Q','Q+B','Q+RNC','Q+ROT','NO-BINARY','NO-RNC','NO-ROT'):
            try:a=plan(tensors,budget,p)
            except ValueError:continue
            if a[2]<result[2]:result=a;source=p
    return *result,source

def write_container(fp,tensors,chosen):
    fp.write(struct.pack('<4sI',b'RNC3',len(tensors)));it=iter(chosen)
    for t in tensors:
        name=t.name.encode();fp.write(struct.pack('<H',len(name)));fp.write(name);fp.write(struct.pack('<III',*t.shape,t.rows_per_block))
        for b in t.blocks:
            c=next(it);fp.write(struct.pack('<II',c.size,zlib.crc32(c.data)));fp.write(c.data)
    if next(it,None) is not None:raise ValueError('extra candidates')
    return fp.tell()

def read_container(fp):
    def take(n):
        b=fp.read(n)
        if len(b)!=n:raise ValueError('truncated container')
        return b
    magic,nt=struct.unpack('<4sI',take(8));seen=set()
    if magic!=b'RNC3' or not 1<=nt<=100000:raise ValueError('bad header')
    for _ in range(nt):
        ln=struct.unpack('<H',take(2))[0];name=take(ln).decode();m,d,rows=struct.unpack('<III',take(12))
        if not min(m,d,rows) or name in seen or min(m,rows)*d>100000000:raise ValueError('bad tensor')
        seen.add(name)
        for i in range(0,m,rows):
            size,crc=struct.unpack('<II',take(8));shape=(min(rows,m-i),d)
            if size>max(1024,shape[0]*shape[1]*16):raise ValueError('record too large')
            payload=take(size)
            if zlib.crc32(payload)!=crc:raise ValueError('CRC mismatch')
            yield name,i,decode(payload,shape)
    if fp.read(1):raise ValueError('trailing container bytes')

def roundtrip(tensors,chosen):
    fp=io.BytesIO();size=write_container(fp,tensors,chosen);fp.seek(0)
    output={t.name:np.empty(t.shape,F) for t in tensors}
    for name,i,w in read_container(fp):output[name][i:i+len(w)]=w
    return output,size

def histogram(cs):return dict(Counter(c.method for c in cs))
