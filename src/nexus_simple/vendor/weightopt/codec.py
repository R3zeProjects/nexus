"""WOS4/WOC4 compatible byte codec, all stored bytes included in compression.
Zstandard is loaded lazily; no native build is needed for the Python codec.
Only the fixed supported architecture is decoded. Do not treat CRC as authentication.
"""
from __future__ import annotations
import ctypes as C
import ctypes.util
from functools import lru_cache
import math, os, struct, zlib
from pathlib import Path
import numpy as np
import torch
from .model import MetricShared, HeadComp
from .mathops import fixed_quant

class FormatError(ValueError):
    pass

def require(ok, msg):
    if not ok: raise FormatError(msg)

@lru_cache(maxsize=1)
def _zstd():
    for name in (os.environ.get('WEIGHTOPT_ZSTD_LIB'),ctypes.util.find_library('zstd'),'libzstd.so.1','libzstd.dylib','libzstd.dll','zstd.dll'):
        if not name: continue
        try: lib=C.CDLL(name); break
        except OSError: continue
    else: raise OSError('Install libzstd or set WEIGHTOPT_ZSTD_LIB')
    S=C.c_size_t; V=C.c_void_p
    for n,args,ret in [('compressBound',[S],S),('compress',[V,S,V,S,C.c_int],S),('decompress',[V,S,V,S],S),('isError',[S],C.c_uint)]:
        fn=getattr(lib,'ZSTD_'+n);fn.argtypes=args;fn.restype=ret
    return lib

def zcompress(b,level=19):
    lib=_zstd();out=C.create_string_buffer(lib.ZSTD_compressBound(len(b)));n=lib.ZSTD_compress(out,len(out),b,len(b),level)
    require(not lib.ZSTD_isError(n),'Zstd encode');return struct.pack('<I',len(b))+out.raw[:n]

def zdecode(b,n,limit=1_000_000):
    require(0<n<=limit and len(b)>=4 and struct.unpack_from('<I',b)[0]==n,'frame size')
    lib=_zstd();out=C.create_string_buffer(n);v=lib.ZSTD_decompress(out,n,b[4:],len(b)-4)
    require(not lib.ZSTD_isError(v) and v==n,'Zstd decode');return out.raw

class Reader:
    def __init__(self,data):self.data=data;self.at=0
    def take(self,n):
        require(n>=0 and self.at+n<=len(self.data),'truncated record');v=self.data[self.at:self.at+n];self.at+=n;return v
    def done(self):require(self.at==len(self.data),'extra record bytes')

def pack4(q):
    a=np.asarray(q,np.uint8).reshape(-1);require(np.all(a<16),'nibble range')
    if len(a)%2:a=np.pad(a,(0,1))
    return (a[::2]|(a[1::2]<<4)).tobytes()

def unpack4(b,n):
    v=np.frombuffer(b,np.uint8);require(len(v)==(n+1)//2,'nibble length')
    return np.stack((v&15,v>>4),axis=1).reshape(-1)[:n].copy()

def trits(q):
    q=np.asarray(q,np.uint8).reshape(-1);require(np.all(q<3),'trit range')
    return (np.pad(q,(0,(-len(q))%5)).reshape(-1,5).astype(np.uint16)@np.array([1,3,9,27,81],np.uint16)).astype(np.uint8).tobytes()

def untrits(b,n):
    a=np.frombuffer(b,np.uint8);require(len(a)==(n+4)//5 and np.all(a<243),'trit data')
    return ((a[:,None].astype(np.uint16)//np.array([1,3,9,27,81],np.uint16))%3).reshape(-1)[:n].astype(np.uint8)

MODES=('trit','bit','byte'); SCALES=('fp16','log4','log8')
def encode_codes(q):
    flat=q.reshape(-1); padded=np.pad(flat,(0,(-len(flat))%8));p=np.packbits(((padded[:,None]>>np.arange(2,dtype=np.uint8))&1).reshape(-1),bitorder='little').tobytes()
    options=[('bit',p),('byte',flat.tobytes()),('trit',trits(flat))]
    return min((kv for kv in options if len(kv[1])<=65535),key=lambda kv:len(zcompress(kv[1],12)))

def decode_codes(b,mode,shape):
    n=math.prod(shape); a=np.frombuffer(b,np.uint8)
    if mode=='trit':q=untrits(b,n)
    elif mode=='bit':
        require(len(a)==((n+7)//8)*2,'bit length');q=(np.unpackbits(a,bitorder='little').reshape(-1,2)[:n]@np.array([1,2],np.uint8)).astype(np.uint8)
    else:require(len(a)==n,'byte length');q=a
    require(np.all(q<3),'invalid ternary code');return q.reshape(shape).copy()

def encode_scales(sc,bits):
    a=np.asarray(sc,np.float16).reshape(-1);require(np.isfinite(a).all() and (a>0).all(),'invalid scales')
    raw=a.astype('<f2').view(np.uint8).reshape(-1,2).T.copy().tobytes();y=np.log2(a.astype(np.float32));lo=np.float32(y.min());step=np.float32((y.max()-lo)/((1<<bits)-1))
    q=np.zeros(len(y),np.uint8) if step==0 else np.rint((y-lo)/step).clip(0,(1<<bits)-1).astype(np.uint8)
    b=struct.pack('<ff',lo,step)+(pack4(q) if bits==4 else q.tobytes());return (f'log{bits}',b) if len(b)<len(raw) else ('fp16',raw)

def decode_scales(b,kind,n):
    if kind=='fp16':
        require(len(b)==2*n,'FP16 scale length');a=np.frombuffer(b,np.uint8).reshape(2,n).T.copy().view('<f2').reshape(n)
    else:
        require(len(b)>=8,'scale header');lo,step=struct.unpack('<ff',b[:8]);require(math.isfinite(lo) and math.isfinite(step) and step>=0,'scale values')
        q=unpack4(b[8:],n) if kind=='log4' else np.frombuffer(b[8:],np.uint8);require(len(q)==n,'log scale length');a=np.exp2(np.float32(lo)+np.float32(step)*q.astype(np.float32)).astype('<f2')
    require(np.isfinite(a).all() and (a>0).all(),'nonfinite/zero scale');return a.astype('f4')

@torch.no_grad()
def encode_base(m,fb=4,sb=4):
    require(fb in (4,8) and sb in (4,8) and m.bits==m.corebits==2 and m.bias_substitution,'unsupported codec profile')
    raw=bytearray(struct.pack('<8B',*(m.ranks[k] for k in ('R','H','F','E','P')),m.metric_rank,fb,sb))
    for group in (m.bases,m.cores):
        for x in group.values():
            q,sc=x.packed();mode,b=encode_codes(q);sm,bs=encode_scales(sc,sb);raw.extend(struct.pack('<BBHH',MODES.index(mode),SCALES.index(sm),len(b),len(bs)));raw.extend(b);raw.extend(bs)
    for name,x in m.fixed.items():
        _,q,sc=fixed_quant(x,m.fixed_offsets[name],fb);a=q.numpy();raw.extend(struct.pack('<e',float(sc)));raw.extend(pack4(a.astype(np.int16)+7) if fb==4 else a.tobytes())
    raw=bytes(raw);return b'WOS4'+struct.pack('<II',len(raw),zlib.crc32(raw))+zcompress(raw)

@torch.no_grad()
def decode_base(b):
    require(len(b)>=16 and b[:4]==b'WOS4','WOS4 header');n,crc=struct.unpack_from('<II',b,4);raw=zdecode(b[12:],n);require(zlib.crc32(raw)==crc and len(raw)>=8,'base CRC/header')
    rr=struct.unpack_from('<8B',raw);ranks=dict(zip(('R','H','F','E','P'),rr[:5]));mr,fb,sb=rr[5:]
    require(fb in (4,8) and sb in (4,8) and all(0<a<=cap for a,cap in zip(rr[:5],(128,128,255,255,64))) and mr<=32,'rank/bits')
    with torch.random.fork_rng(devices=[]):m=MetricShared(ranks,2,2,mr,bias_substitution=True)
    r=Reader(raw[8:])
    for group in (m.bases,m.cores):
        for x in group.values():
            mode,sm,qn,sn=struct.unpack('<BBHH',r.take(6));require(mode<len(MODES) and sm<len(SCALES),'codec mode');q=decode_codes(r.take(qn),MODES[mode],tuple(x.values.shape));sc=decode_scales(r.take(sn),SCALES[sm],q.shape[0]);x.values.copy_(torch.from_numpy((q.astype('f4')-1)*sc[:,None]));x.log_scale.copy_(torch.from_numpy(sc).reshape(-1,1).log())
    for name,x in m.fixed.items():
        sc=struct.unpack('<e',r.take(2))[0];num=x.numel();q=unpack4(r.take((num+1)//2),num).astype('f4')-7 if fb==4 else np.frombuffer(r.take(num),np.int8).astype('f4');require(math.isfinite(sc) and sc>0 and (np.abs(q)<=((1<<(fb-1))-1)).all(),'fixed data');x.copy_(torch.from_numpy(q.reshape(tuple(x.shape))*sc+m.fixed_offsets[name]))
    r.done();return m.eval()

@torch.no_grad()
def encode(m,fb=4,sb=4):
    base=encode_base(m.base,fb,sb);raw=bytearray(struct.pack('<BBHe',m.rank,m.bits,0,float(m.loggain)))
    for x,bits in ((m.bias,4),(m.u,m.bits),(m.v,m.bits)):
        if not x.numel():continue
        _,q,sc=m.quant(x,bits);raw.extend(sc.numpy().astype('<f2').tobytes());q=q.numpy().reshape(-1).astype(np.int16)+((1<<(bits-1))-1);raw.extend(trits(q) if bits==2 else pack4(q))
    return b'WOC4'+struct.pack('<III',len(base),len(raw),zlib.crc32(raw))+base+zcompress(bytes(raw))

@torch.no_grad()
def decode(data):
    b=bytes(data);require(len(b)>=32 and len(b)<=2_000_000 and b[:4]==b'WOC4','WOC4 header/size');n,k,crc=struct.unpack_from('<III',b,4);require(12<=n<len(b)-16 and 6<=k<=10000,'WOC4 sizes');raw=zdecode(b[16+n:],k,10000);require(zlib.crc32(raw)==crc,'head CRC');base=decode_base(b[16:16+n]);rank,bits,reserved,g=struct.unpack_from('<BBHe',raw);require(rank<=16 and bits in (2,4) and reserved==0 and math.isfinite(g),'head profile');m=HeadComp(base,rank,bits);m.loggain.fill_(g);r=Reader(raw[6:])
    for x,bb in ((m.bias,4),(m.u,bits),(m.v,bits)):
        if not x.numel():continue
        nr=x.shape[0] if x.ndim==2 else 1;sc=np.frombuffer(r.take(2*nr),'<f2').astype('f4');require(np.isfinite(sc).all() and (sc>0).all(),'head scales');num=x.numel();q=untrits(r.take((num+4)//5),num).astype('f4')-1 if bb==2 else unpack4(r.take((num+1)//2),num).astype('f4')-7;require((np.abs(q)<=((1<<(bb-1))-1)).all(),'head codes');x.copy_(torch.from_numpy((q.reshape(nr,-1)*sc[:,None]).reshape(tuple(x.shape))))
    r.done();return m.eval()

def load(path):
    p=Path(path);require(0<p.stat().st_size<=2_000_000,'archive size');return decode(p.read_bytes())
