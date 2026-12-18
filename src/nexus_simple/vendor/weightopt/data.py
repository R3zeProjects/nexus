"""Explicit next-byte datasets; no implicit downloading or training corpus."""
from dataclasses import dataclass
from pathlib import Path
import hashlib
import numpy as np
import torch

@dataclass(frozen=True, slots=True)
class Dataset:
    name: str
    x: torch.Tensor
    y: torch.Tensor
    sources: frozenset[str] = frozenset()

    def __post_init__(self):
        if not self.name or self.x.ndim!=2 or self.x.shape!=self.y.shape or not 1<=self.x.shape[1]<=64 or self.x.shape[0]<1:raise ValueError('expected nonempty [batch,1..64] matching tensors')
        for a in (self.x,self.y):
            if a.device.type!='cpu' or a.dtype!=torch.long or bool(((a<0)|(a>255)).any()):raise ValueError('tokens must be CPU int64 in [0,255]')
        # Avoid accidental mutation by caller after construction (tensors themselves remain mutable).
        object.__setattr__(self,'x',self.x.detach().contiguous().clone());object.__setattr__(self,'y',self.y.detach().contiguous().clone());object.__setattr__(self,'sources',frozenset(self.sources))

    @property
    def digest(self):
        h=hashlib.sha256();h.update(str(tuple(self.x.shape)).encode());h.update(self.x.numpy().tobytes());h.update(self.y.numpy().tobytes());return h.hexdigest()

    @classmethod
    def from_files(cls,name,files,windows,seed,context=64):
        ps=tuple(Path(p) for p in files)
        if not ps:raise ValueError('empty corpus')
        blobs=[p.read_bytes() for p in ps]
        return cls.from_bytes(name,b'\n'.join(blobs),windows,seed,context,frozenset(hashlib.sha256(b).hexdigest() for b in blobs))

    @classmethod
    def from_bytes(cls,name,blob,windows,seed,context=64,sources=None):
        if not 1<=context<=64 or windows<1 or len(blob)<=context+1:raise ValueError('corpus too short or invalid window count')
        a=torch.from_numpy(np.frombuffer(blob,np.uint8).copy()).long();g=torch.Generator().manual_seed(seed);ii=torch.randint(0,len(a)-context-1,(windows,),generator=g);z=a[ii[:,None]+torch.arange(context+1)[None,:]]
        return cls(name,z[:,:-1],z[:,1:],frozenset({hashlib.sha256(blob).hexdigest()}) if sources is None else sources)


def check_splits(training,calibration,validation):
    roles={'train':tuple(training),'calibration':tuple(calibration),'validation':tuple(validation)}
    if not roles['calibration'] or not roles['validation']:raise ValueError('calibration and validation are required')
    for key,ds in roles.items():
        if len({d.name for d in ds})!=len(ds):raise ValueError(f'duplicate dataset name in {key}')
    sets={k:{('dataset',d.digest) for d in ds}|{('source',h) for d in ds for h in d.sources} for k,ds in roles.items()}
    for a,b in (('train','calibration'),('train','validation'),('calibration','validation')):
        if sets[a]&sets[b]:raise ValueError(f'duplicate corpus or dataset between {a} and {b}')
    # Compare exact labeled windows across roles too. Partial overlap and provenance of external tensors are caller responsibilities.
    def windows(ds):
        return {hashlib.sha256(x.numpy().astype(np.uint8).tobytes()+y.numpy().astype(np.uint8).tobytes()).digest() for d in ds for x,y in zip(d.x,d.y)}
    ww={k:windows(ds) for k,ds in roles.items()}
    for a,b in (('train','calibration'),('train','validation'),('calibration','validation')):
        if ww[a]&ww[b]:raise ValueError(f'exact labeled window overlap between {a} and {b}')
