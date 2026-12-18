"""WOA1/2/3: compact causal corrections to WOC4 logits.
No external corpus or teacher is required at inference. The archive includes every byte.
"""
from dataclasses import dataclass
import math, struct, zlib
import torch
from torch import nn
from .codec import require

HEADER=struct.Struct('<4sIhHHHI')
MAGIC=b'WOA1'
COMPACT_MAGIC=b'WOA2'
SUFFIX_MAGIC=b'WOA3'
MAX_RECORDS=4096

@dataclass(frozen=True,slots=True)
class Correction:
    gain:int=1024
    unary:tuple=()
    pair:tuple=()
    triple:tuple=()
    suffix:tuple=()
    def __post_init__(self):
        require(isinstance(self.gain,int) and 512<=self.gain<=1536,'auxiliary gain')
        require(isinstance(self.suffix,tuple) and len(self.suffix) in (0,12) and all(isinstance(v,int) and -127<=v<=127 for v in self.suffix),'suffix coefficients')
        for arity,records in enumerate((self.unary,self.pair,self.triple),1):
            require(len(records)<=MAX_RECORDS,'auxiliary count')
            keys=[]
            for row in records:
                require(len(row)==arity+1 and all(isinstance(v,int) and 0<=v<=255 for v in row[:-1]) and isinstance(row[-1],int) and -127<=row[-1]<=127 and row[-1]!=0,'auxiliary record')
                keys.append(tuple(row[:-1]))
            require(len(set(keys))==len(keys),'duplicate auxiliary record')
    @property
    def bytes(self):return HEADER.size+2*len(self.unary)+3*len(self.pair)+4*len(self.triple)+len(self.suffix)

def wrap(base,correction):
    if correction.suffix:return wrap_compact(base,correction)
    base=bytes(base);require(base[:4]==b'WOC4' and 32<=len(base)<=2_000_000,'auxiliary base')
    records=b''.join(struct.pack('<'+'B'*i+'b',*r) for i,rs in enumerate((correction.unary,correction.pair,correction.triple),1) for r in sorted(rs))
    payload=base+records
    return HEADER.pack(MAGIC,len(base),correction.gain,len(correction.unary),len(correction.pair),len(correction.triple),zlib.crc32(payload))+payload

def wrap_compact(base, correction):
    """WOA2/3: compressed columnar corrections; WOC4 unchanged."""
    base=bytes(base);require(base[:4]==b'WOC4' and 32<=len(base)<=2_000_000,'auxiliary base')
    groups=[tuple(sorted(r)) for r in (correction.unary,correction.pair,correction.triple)]
    if correction.suffix:
        raw=bytearray()
        for rows in groups:
            for i,col in enumerate(zip(*rows)):
                if i<len(rows[0])-1:raw.extend((v-(col[j-1] if j else 0))&255 for j,v in enumerate(col))
                else:raw.extend(v&255 for v in col)
        payload=base+struct.pack('<12b',*correction.suffix)+zlib.compress(bytes(raw),9);magic=SUFFIX_MAGIC
    else:
        raw=bytes(v&255 for rows in groups for col in zip(*rows) for v in col)
        payload=base+zlib.compress(raw,9);magic=COMPACT_MAGIC
    return HEADER.pack(magic,len(base),correction.gain,*(len(r) for r in groups),zlib.crc32(payload))+payload

def unwrap(data):
    data=bytes(data)
    if data[:4] not in (MAGIC,COMPACT_MAGIC,SUFFIX_MAGIC):return data,None
    require(HEADER.size<=len(data)<=2_060_000,'auxiliary size')
    magic,n,g,u,p,t,crc=HEADER.unpack_from(data)
    raw_size=2*u+3*p+4*t
    require(max(u,p,t)<=MAX_RECORDS and 32<=n<=2_000_000 and len(data)>=HEADER.size+n,'auxiliary lengths')
    payload=data[HEADER.size:];require(zlib.crc32(payload)==crc,'auxiliary CRC')
    base=payload[:n];require(base[:4]==b'WOC4','auxiliary base magic')
    encoded=payload[n:];suffix=()
    if magic==SUFFIX_MAGIC:
        require(len(encoded)>=12,'suffix header');suffix=struct.unpack('<12b',encoded[:12]);encoded=encoded[12:]
    if magic in (COMPACT_MAGIC,SUFFIX_MAGIC):
        try:
            dec=zlib.decompressobj();raw=dec.decompress(encoded,raw_size+1)
        except zlib.error as exc:
            from .codec import FormatError
            raise FormatError('auxiliary DEFLATE data') from exc
        require(len(raw)==raw_size and dec.eof and not dec.unused_data and not dec.unconsumed_tail,'auxiliary compressed lengths')
    else:
        raw=encoded;require(len(raw)==raw_size,'auxiliary lengths')
    at=0;groups=[]
    for arity,count in enumerate((u,p,t),1):
        if magic in (COMPACT_MAGIC,SUFFIX_MAGIC):
            cols=[raw[at+j*count:at+(j+1)*count] for j in range(arity+1)]
            if magic==SUFFIX_MAGIC:
                import itertools
                cols=[bytes(v&255 for v in itertools.accumulate(c)) if i<arity else c for i,c in enumerate(cols)]
            groups.append(tuple(tuple(r[:-1])+(r[-1] if r[-1]<128 else r[-1]-256,) for r in zip(*cols)))
            at+=(arity+1)*count
        else:
            f=struct.Struct('<'+'B'*arity+'b');groups.append(tuple(f.unpack_from(raw,at+i*f.size) for i in range(count)));at+=f.size*count
    return base,Correction(g,*groups,suffix=suffix)

class SparseCorrection(nn.Module):
    def __init__(self,c):
        super().__init__();self.gain=c.gain/1024
        self.register_buffer('gain_code',torch.tensor(c.gain,dtype=torch.int16))
        self.register_buffer('unary_ids',torch.tensor([r[0] for r in c.unary],dtype=torch.uint8))
        self.register_buffer('unary_values',torch.tensor([r[1] for r in c.unary],dtype=torch.int8))
        for name,rs,arity in [('pair',c.pair,2),('triple',c.triple,3)]:
            records=sorted(rs);keys=[];starts=[];counts=[];targets=[];values=[]
            for r in records:
                k=r[0] if arity==2 else r[0]*256+r[1]
                if not keys or keys[-1]!=k:keys.append(k);starts.append(len(targets));counts.append(0)
                counts[-1]+=1;targets.append(r[-2]);values.append(r[-1])
            for suffix,data,dtype in [('keys',keys,torch.int32),('starts',starts,torch.int16),('counts',counts,torch.int16),('targets',targets,torch.uint8),('values',values,torch.int8)]:
                self.register_buffer(name+'_'+suffix,torch.tensor(data,dtype=dtype))
    def _apply_context(self,z,context,name):
        keys=getattr(self,name+'_keys');
        if not keys.numel():return
        flat=context.reshape(-1).to(torch.int32); ix=torch.searchsorted(keys,flat).clamp_max(keys.numel()-1); rows=torch.nonzero(keys[ix]==flat).flatten()
        if not rows.numel():return
        groups=ix[rows]; counts=getattr(self,name+'_counts')[groups].long(); starts=getattr(self,name+'_starts')[groups].long()
        # Only matched entries are expanded, not a dense vocabulary-square table.
        offsets=torch.cumsum(counts,0)-counts
        r=torch.repeat_interleave(rows,counts); pos=torch.repeat_interleave(starts-offsets,counts)+torch.arange(r.numel(),device=z.device)
        cols=getattr(self,name+'_targets')[pos].long(); v=getattr(self,name+'_values')[pos].to(z.dtype)/16
        z.reshape(-1,256)[r,cols]+=v
    def forward(self,z,tokens):
        z=z.mul(self.gain).contiguous()
        if self.unary_ids.numel():z[...,self.unary_ids.long()]+=self.unary_values.to(z.dtype)/16
        self._apply_context(z,tokens,'pair')
        if tokens.shape[1]>1:
            context=torch.full_like(tokens,65536);context[:,1:]=tokens[:,:-1]*256+tokens[:,1:];self._apply_context(z,context,'triple')
        return z

class CorrectedRuntime(nn.Module):
    def __init__(self,base,correction):
        super().__init__();self.base=base;self.correction=SparseCorrection(correction)
        self.suffix=SuffixCorrection(correction.suffix,None) if correction.suffix else None
    def forward(self,tokens):
        z=self.correction(self.base(tokens),tokens)
        return self.suffix(z,tokens) if self.suffix is not None else z

class FastSparseCorrection(nn.Module):
    """CSR offsets replace redundant starts/counts; byte and signed-short keys.
    Stores exactly the same correction values in a smaller resident form.
    """
    def __init__(self,c,native):
        super().__init__();self.native=native;self.gain=c.gain/1024
        self.register_buffer('gain_code',torch.tensor(c.gain,dtype=torch.int16))
        self.register_buffer('unary_ids',torch.tensor([r[0] for r in c.unary],dtype=torch.uint8))
        self.register_buffer('unary_values',torch.tensor([r[1] for r in c.unary],dtype=torch.int8))
        for name,rs,arity in [('pair',c.pair,2),('triple',c.triple,3)]:
            keys=[];offsets=[];targets=[];values=[]
            for r in sorted(rs):
                k=r[0] if arity==2 else r[0]*256+r[1]-32768
                if not keys or keys[-1]!=k:keys.append(k);offsets.append(len(targets))
                targets.append(r[-2]);values.append(r[-1])
            offsets.append(len(targets))
            for suffix,data,dtype in [('keys',keys,torch.uint8 if arity==2 else torch.int16),('offsets',offsets,torch.int16),('targets',targets,torch.uint8),('values',values,torch.int8)]:
                self.register_buffer(name+'_'+suffix,torch.tensor(data,dtype=dtype))
    def _apply_context(self,z,context,name):
        keys=getattr(self,name+'_keys')
        if not keys.numel():return
        flat=context.reshape(-1).to(torch.int32);ix=torch.searchsorted(keys,flat).clamp_max(keys.numel()-1);rows=torch.nonzero(keys[ix]==flat).flatten()
        if not rows.numel():return
        groups=ix[rows];offsets=getattr(self,name+'_offsets');starts=offsets[groups].long();counts=offsets[groups+1].long()-starts
        r=torch.repeat_interleave(rows,counts);pos=torch.repeat_interleave(starts-(torch.cumsum(counts,0)-counts),counts)+torch.arange(r.numel(),device=z.device)
        cols=getattr(self,name+'_targets')[pos].long();v=getattr(self,name+'_values')[pos].to(z.dtype)/16
        z.reshape(-1,256)[r,cols]+=v
    def forward(self,z,tokens):
        if self.native is not None and not torch.is_grad_enabled() and z.dtype==torch.float32 and z.device.type=='cpu' and tokens.device.type=='cpu':
            return self.native.correct(self,z,tokens)
        z=z.mul(self.gain).contiguous()
        if self.unary_ids.numel():z[...,self.unary_ids.long()]+=self.unary_values.to(z.dtype)/16
        self._apply_context(z,tokens,'pair')
        if tokens.shape[1]>1:
            context=torch.full_like(tokens,32768);context[:,1:]=tokens[:,:-1]*256+tokens[:,1:]-32768;self._apply_context(z,context,'triple')
        return z

class FastCorrectedRuntime(nn.Module):
    def __init__(self,base,correction):
        super().__init__();self.base=base;self.correction=FastSparseCorrection(correction,base.native)
        self.suffix=SuffixCorrection(correction.suffix,base.native) if correction.suffix else None
    def forward(self,tokens):
        z=self.correction(self.base(tokens),tokens)
        return self.suffix(z,tokens) if self.suffix is not None else z

class SuffixCorrection(nn.Module):
    """Use only the causal prefix supplied to this forward."""
    def __init__(self,boosts,native):
        super().__init__();self.register_buffer('boosts',torch.tensor(boosts,dtype=torch.int8));self.fn=None
        if native is not None and hasattr(native.lib,'wo_suffix_apply'):
            from .fast import P,S
            self.fn=native.lib.wo_suffix_apply;self.fn.argtypes=[P,P,S,S,P];self.fn.restype=None
    def forward(self,z,tokens):
        if tokens.shape[1]==1:return z
        z=z.contiguous();tokens=tokens.contiguous()
        if self.fn is not None and not torch.is_grad_enabled() and z.dtype==torch.float32 and tokens.dtype==torch.int64 and z.device.type=='cpu' and tokens.device.type=='cpu':
            self.fn(tokens.data_ptr(),z.data_ptr(),*tokens.shape,self.boosts.data_ptr());return z
        z=z.clone();coeff=self.boosts.tolist();tops=z.argmax(-1).tolist()
        for i,row in enumerate(tokens.tolist()):
            for t in range(1,len(row)):
                longest=0;counts={}
                for k in range(t):
                    if row[k]!=row[t]:continue
                    l=1
                    while l<16 and l<=k and row[k-l]==row[t-l]:l+=1
                    if l<longest:continue
                    if l>longest:longest=l;counts={}
                    a=row[k+1];counts[a]=counts.get(a,0)+1
                if counts:
                    b=2*(min(longest,6)-1)+int(tops[i][t] in counts)
                    s=torch.tensor(coeff[b]/(16.*sum(counts.values())),dtype=torch.float32)
                    for j,n in counts.items():z[i,t,j]+=s*n
        return z
