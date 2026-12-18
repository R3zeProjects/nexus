"""RNC v0.3 research codecs. CPU reference; all sizes are actual bytes.

Records are self-delimiting given a matrix shape. The outer container adds CRC32.
Not a production parser for untrusted files. No third-party model format claimed.
"""
import struct
import numpy as np
from scipy.linalg import eigh

ZERO,Q,BIN,TERN,ROT,MIX,CLUSTER,RAW,MIXW=range(9)
F=np.dtype('<f4'); U8=np.dtype('u1')

def pack(q,b):
    q=np.asarray(q,np.uint8).ravel()
    return b''.join(np.packbits((q>>i)&1,bitorder='little').tobytes() for i in range(b))

def unpack(buf,n,b):
    width=(n+7)//8; z=np.zeros(n,np.uint8)
    for i in range(b): z|=np.unpackbits(np.frombuffer(buf[i*width:(i+1)*width],U8),count=n,bitorder='little')<<i
    return z

def bf16(w):
    w=np.array(w,dtype=F,copy=True,order='C'); u=w.view(np.uint32)
    u[:]=(u+np.uint32(0x7fff)+((u>>16)&1))&np.uint32(0xffff0000)
    return w

def groups(w,h,g):
    n=w.size; pad=(-n)%g
    a=np.pad(w.ravel(),(0,pad)).reshape(-1,g)
    hh=np.pad(np.broadcast_to(h,w.shape).ravel(),(0,pad)).reshape(-1,g)
    return a,hh,n

def qencode(w,h,b,g=128,refine=True):
    if not 2<=b<=8: raise ValueError('q bits')
    a,hh,n=groups(w,h,g); k=(1<<(b-1))-1
    s=np.maximum(np.max(np.abs(a),axis=1,keepdims=True)/k,1e-30).astype(F)
    z=np.clip(np.rint(a/s),-k,k)
    if refine:
        # weighted least-squares scale, then reassign; non-increasing weighted SSE
        den=np.sum(hh*z*z,axis=1,keepdims=True)
        num=np.sum(hh*a*z,axis=1,keepdims=True)
        s=np.where(den>0,np.maximum(num/np.maximum(den,1e-30),1e-30),s).astype(F)
        z=np.clip(np.rint(a/s),-k,k)
    rec=struct.pack('<BBH',Q,b,g)+s.tobytes()+pack((z.ravel()[:n]+k).astype(U8),b)
    return rec,(z*s).ravel()[:n].reshape(w.shape)

def bencode(w,h,levels=1,g=128):
    a,hh,n=groups(w,h,g); rem=a.copy(); approx=np.zeros_like(a); payload=[]
    den=np.sum(hh,axis=1,keepdims=True)
    for _ in range(levels):
        s=(np.sum(hh*np.abs(rem),axis=1,keepdims=True)/np.maximum(den,1e-30)).astype(F)
        code=rem>=0; z=np.where(code,s,-s).astype(F)
        payload.append(s.tobytes()+pack(code.ravel()[:n],1)); approx+=z;rem=a-approx
    return struct.pack('<BBH',BIN,levels,g)+b''.join(payload),approx.ravel()[:n].reshape(w.shape)

def tencode(w,h,g=128):
    a,hh,n=groups(w,h,g); s=np.maximum(np.sum(hh*np.abs(a),axis=1,keepdims=True)/np.maximum(np.sum(hh,axis=1,keepdims=True),1e-30),1e-30).astype(F)
    for _ in range(3):
        z=np.clip(np.rint(a/s),-1,1); den=np.sum(hh*z*z,axis=1,keepdims=True)
        s=np.where(den>0,np.maximum(np.sum(hh*a*z,axis=1,keepdims=True)/np.maximum(den,1e-30),1e-30),s).astype(F)
    z=np.clip(np.rint(a/s),-1,1)
    return struct.pack('<BH',TERN,g)+s.tobytes()+pack((z.ravel()[:n]+1).astype(U8),2),(z*s).ravel()[:n].reshape(w.shape)

def rotation(x,inverse=False):
    """Fixed signed, normalized Hadamard, power-of-two subblocks, no padding.
    Sign pattern is format-defined. Inverse H D, forward D H for row vectors.
    TurboQuant-inspired only; not its Lloyd-Max/QJL algorithm.
    """
    z=np.array(x,dtype=F,copy=True,order='C'); d=z.shape[1]; start=0
    signs=np.where(((np.arange(d,dtype=np.uint64)*np.uint64(0x9E3779B1))>>np.uint64(16))&1, -1.,1.).astype(F)
    if not inverse:z*=signs
    while start<d:
        n=1<<((d-start).bit_length()-1); block=np.ascontiguousarray(z[:,start:start+n]); step=1
        while step<n:
            v=block.reshape(len(z),-1,2*step); a=v[:,:,:step].copy(); b=v[:,:,step:].copy(); v[:,:,:step]=a+b; v[:,:,step:]=a-b;step*=2
        z[:,start:start+n]=block*np.float32(1/np.sqrt(n));start+=n
    if inverse:z*=signs
    return z

def rencode(w,h,b=3,g=128):
    z=rotation(w); rec,zh=qencode(z,np.full(w.shape[1],float(np.mean(h)),F),b,g)
    return bytes([ROT])+rec,rotation(zh,True)

def rawencode(w):
    a=bf16(w); return bytes([RAW])+(a.view(np.uint32)>>16).astype('<u2').tobytes(),a

def mixencode(w,h,fraction,highbits,group=128,criterion='activation',binary_levels=1):
    """Low-importance rows use binary; others remain multi-bit. Bitmap is stored."""
    n,d=w.shape; count=min(n-1,max(1,int(round(n*fraction))))
    if n<2: raise ValueError('mixed needs two rows')
    score=np.sum(w*w*(h if criterion=='activation' else 1),axis=1,dtype=np.float64)
    low=np.zeros(n,bool);low[np.argsort(score,kind='stable')[:count]]=True
    a,az=bencode(w[low],h,binary_levels,group);b,bz=qencode(w[~low],h,highbits,group)
    out=np.empty_like(w);out[low]=az;out[~low]=bz
    return bytes([MIX])+np.packbits(low,bitorder='little').tobytes()+a+b,out

def mixweight(w,h,fraction=.5,highbits=4,group=128,binary_levels=1):
    """Element-level importance mask. Both the mask and grouped scales are charged."""
    n=w.size; count=min(n-1,max(1,int(round(n*fraction))))
    if n<2:raise ValueError('mixed needs two weights')
    a=w.ravel();hh=np.broadcast_to(h,w.shape).ravel();score=a*a*hh
    low=np.zeros(n,bool);low[np.argpartition(score,count-1)[:count]]=True
    p,az=bencode(a[low][None,:],hh[low],binary_levels,group)
    q,bz=qencode(a[~low][None,:],hh[~low],highbits,group)
    z=np.empty(n,F);z[low]=az.ravel();z[~low]=bz.ravel()
    return bytes([MIXW])+np.packbits(low,bitorder='little').tobytes()+p+q,z.reshape(w.shape)

def basis(x,r,rng):
    d=x.shape[1];r=min(r,len(x),d)
    if r==0:return np.empty((0,d),F)
    if d<=128 and len(x)>=r:
        cov=x.T@x
        _,v=eigh(cov,subset_by_index=(d-r,d-1),check_finite=False)
        return np.ascontiguousarray(v[:,::-1].T,dtype=F)
    q=min(r+4,len(x),d); omega=rng.standard_normal((d,q),dtype=np.float32)
    y=x@omega; y=x@(x.T@y); u,_=np.linalg.qr(y,mode='reduced'); _,_,v=np.linalg.svd(u.T@x,full_matrices=False)
    return np.ascontiguousarray(v[:r],dtype=F)

def cluster_base(w,h,seed=11,rg=4,rl=3,k=4):
    """Shared and cluster bases of one compatible row block, quantized factors.
    Fit to column-weighted data, then transform factors back. No true labels used.
    """
    m,d=w.shape;k=min(k,max(1,m//8));rg=min(rg,m,d);rl=min(rl,max(0,d-rg),max(1,m//k))
    rng=np.random.default_rng(seed); scale=np.sqrt(np.maximum(h,1e-8)).astype(F); x=w*scale
    g=basis(x,rg,rng); ag=x@g.T; e=x-ag@g
    # Deterministic K-means on normalized features, including the global projection.
    p=basis(x,min(6,d,m),rng); f=x@p.T; f/=np.maximum(np.linalg.norm(f,axis=1,keepdims=True),1e-8)
    centers=f[rng.choice(m,k,replace=False)].copy(); labs=np.zeros(m,U8)
    for _ in range(5):
        labs=np.argmin(((f[:,None,:]-centers[None,:,:])**2).sum(2),axis=1).astype(U8)
        for c in range(k):
            if np.any(labs==c):centers[c]=f[labs==c].mean(0)
    ls=np.zeros((k,rl,d),F); al=np.zeros((m,rl),F)
    for c in range(k):
        sel=labs==c
        if np.any(sel) and rl:
            v=basis(e[sel],rl,rng);ls[c,:len(v)]=v;al[sel,:len(v)]=e[sel]@v.T
    # Original-coordinate bases; actual storage and error include factor quantization.
    g=g/scale;ls=ls/scale
    vals=[g,ag]+([ls.reshape(k*rl,d),al] if rl else [])
    enc=[];dec=[]
    for v in vals:
        p,z=qencode(np.ascontiguousarray(v),np.ones(v.shape[1],F),8,128);enc.append(p);dec.append(z)
    out=dec[1]@dec[0]
    if rl:
        l=dec[2].reshape(k,rl,d)
        for c in range(k):
            mask=labs==c;out[mask]+=dec[3][mask]@l[c]
    header=struct.pack('<BBBB',CLUSTER,k,rg,rl)+labs.tobytes()+b''.join(enc)
    return header,out

class Reader:
    def __init__(self,data):self.buf=memoryview(data);self.pos=0
    def take(self,n):
        if n<0 or self.pos+n>len(self.buf):raise ValueError('truncated record')
        r=self.buf[self.pos:self.pos+n];self.pos+=n;return r
    def u8(self):return self.take(1)[0]
    def u16(self):return struct.unpack('<H',self.take(2))[0]
    def scales(self,n):
        a=np.frombuffer(self.take(n*4),F)
        if not np.all(np.isfinite(a)) or np.any(a<0):raise ValueError('invalid scales')
        return a
    def codes(self,n,b):return unpack(self.take(((n+7)//8)*b),n,b)

def _decode(r,shape,depth=0):
    m,d=shape;n=m*d
    if min(shape)<=0 or n>100_000_000 or depth>8:raise ValueError('invalid shape/depth')
    mode=r.u8()
    if mode==ZERO:return np.zeros(shape,F)
    if mode==RAW:return (np.frombuffer(r.take(2*n),'<u2').astype(np.uint32)<<16).view(F).reshape(shape)
    if mode in (Q,BIN,TERN):
        b=r.u8() if mode!=TERN else 2;g=r.u16()
        if not 1<=g<=65535 or (mode==Q and not 2<=b<=8) or (mode==BIN and not 1<=b<=4):raise ValueError('invalid quantizer')
        ng=(n+g-1)//g; idx=np.arange(n)//g
        if mode==BIN:
            z=np.zeros(n,F)
            for _ in range(b):
                s=r.scales(ng);code=r.codes(n,1);z+=np.where(code,s[idx],-s[idx])
        else:
            s=r.scales(ng);code=r.codes(n,b);k=(1<<(b-1))-1
            if np.any(code>2*k):raise ValueError('invalid code')
            z=(code.astype(F)-k)*s[idx]
        return z.reshape(shape)
    if mode==ROT:return rotation(_decode(r,shape,depth+1),True)
    if mode==MIX:
        mask=np.unpackbits(np.frombuffer(r.take((m+7)//8),U8),count=m,bitorder='little').astype(bool);nl=int(mask.sum())
        if not 0<nl<m:raise ValueError('invalid partition')
        out=np.empty(shape,F);out[mask]=_decode(r,(nl,d),depth+1);out[~mask]=_decode(r,(m-nl,d),depth+1);return out
    if mode==MIXW:
        mask=np.unpackbits(np.frombuffer(r.take((n+7)//8),U8),count=n,bitorder='little').astype(bool);nl=int(mask.sum())
        if not 0<nl<n:raise ValueError('invalid weight partition')
        z=np.empty(n,F);z[mask]=_decode(r,(1,nl),depth+1).ravel();z[~mask]=_decode(r,(1,n-nl),depth+1).ravel();return z.reshape(shape)
    if mode==CLUSTER:
        k,rg,rl=r.u8(),r.u8(),r.u8()
        if not 1<=k<=min(m,255) or not 1<=rg<=min(m,d) or not 0<=rl<=d-rg:raise ValueError('invalid cluster ranks')
        labs=np.frombuffer(r.take(m),U8)
        if np.any(labs>=k):raise ValueError('invalid cluster labels')
        g=_decode(r,(rg,d),depth+1);ag=_decode(r,(m,rg),depth+1);out=ag@g
        if rl:
            l=_decode(r,(k*rl,d),depth+1).reshape(k,rl,d);al=_decode(r,(m,rl),depth+1)
            for c in range(k):
                mask=labs==c;out[mask]+=al[mask]@l[c]
        return out+_decode(r,shape,depth+1)
    raise ValueError('unknown record')

def decode(payload,shape):
    r=Reader(payload);z=_decode(r,shape)
    if r.pos!=len(r.buf) or not np.isfinite(z).all():raise ValueError('invalid trailing data or nonfinite decoded weights')
    return z
