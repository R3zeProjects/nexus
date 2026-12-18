"""Optional C++23 CPU kernels; only used by explicit packed_fast mode.
No external model state, no persistent decoded matrices, no automatic compilation.
"""
import ctypes as C
import os
from pathlib import Path
import torch

P=C.c_void_p
S=C.c_size_t
class _Context(C.Structure):
    _fields_=[(name,P) for name in ('keys','offsets','targets','values')]+[('groups',S)]

class NativeFast:
    def __init__(self,path):
        self.path=str(Path(path).resolve())
        self.lib=C.CDLL(self.path)
        self.lib.wo_fast_abi.argtypes=[];self.lib.wo_fast_abi.restype=C.c_int
        if self.lib.wo_fast_abi()!=2:raise RuntimeError('WeightOpt fast ABI mismatch')
        self.decode_fn=self.lib.wo_decode_trits
        self.decode_fn.argtypes=[P,P,P,C.c_int,S,S,P];self.decode_fn.restype=None
        self.correct_fn=self.lib.wo_apply_compact
        self.correct_fn.argtypes=[P,P,S,S,P,P,S,C.POINTER(_Context),C.POINTER(_Context)];self.correct_fn.restype=None
    def decode(self,codes,lut,scale,shape):
        if any(t.device.type!='cpu' or not t.is_contiguous() for t in (codes,lut,scale)) or codes.dtype!=torch.uint8 or lut.dtype!=torch.int8 or scale.dtype not in (torch.float16,torch.float32):
            raise ValueError('unsupported fast decoder buffer')
        rows,cols=shape
        if codes.numel()!=(rows*cols+4)//5 or scale.numel()!=rows or lut.numel()!=1215:raise ValueError('invalid fast decoder shape')
        out=torch.empty(shape,dtype=torch.float32,device='cpu')
        self.decode_fn(codes.data_ptr(),lut.data_ptr(),scale.data_ptr(),int(scale.dtype==torch.float16),rows,cols,out.data_ptr())
        return out
    @staticmethod
    def context(c,name):
        ts=[getattr(c,name+'_'+suffix) for suffix in ('keys','offsets','targets','values')]
        return _Context(*(t.data_ptr() for t in ts),ts[0].numel())
    def correct(self,c,z,tokens):
        # z is a fresh, CPU float32 output of the base runtime.
        if z.device.type!='cpu' or z.dtype!=torch.float32 or tokens.device.type!='cpu' or tokens.dtype!=torch.int64 or tokens.ndim!=2 or tuple(z.shape)!=(*tokens.shape,256):
            raise ValueError('invalid native correction inputs')
        z=z.mul(c.gain).contiguous();tokens=tokens.contiguous()
        pair=self.context(c,'pair');triple=self.context(c,'triple')
        self.correct_fn(z.data_ptr(),tokens.data_ptr(),tokens.shape[0],tokens.shape[1],c.unary_ids.data_ptr(),c.unary_values.data_ptr(),c.unary_ids.numel(),C.byref(pair),C.byref(triple))
        return z

def native_fast():
    path=os.environ.get('WEIGHTOPT_FAST_LIBRARY')
    return NativeFast(path) if path else None
