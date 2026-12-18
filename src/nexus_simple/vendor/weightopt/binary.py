"""Direct ternary bitplane CPU path, only for T=1 with no KV cache."""
import ctypes as C
import torch
from .fast import P,S
class Mat(C.Structure):
    _fields_=[('codes',P),('scale',P),('rows',S),('cols',S),('half',C.c_int),('layout',C.c_int)]
class BinarySingle:
    def __init__(self, base):
        lib=base.native.lib
        lib.wo_binary_abi.argtypes=[];lib.wo_binary_abi.restype=C.c_int
        if lib.wo_binary_abi()!=3:raise RuntimeError('binary ABI mismatch')
        lib.wo_binary_avx2.argtypes=[];lib.wo_binary_avx2.restype=C.c_int
        self.avx=bool(lib.wo_binary_avx2());self.fn=lib.wo_binary_single
        self.fn.argtypes=[C.POINTER(Mat),C.POINTER(P),S,S,P,S,P,C.c_int];self.fn.restype=None
        names=['core_emb','core_pos','core_head','Rbasis','basis_E','basis_F']+[f'{k}_{i}' for i in range(4) for k in ('qkv','proj','fc','out')]
        ms=[];self._keep=[]
        for name in names:
            r,c=base.packed[name];q=getattr(base,name+'_codes');s=getattr(base,name+'_scale')
            if not (0<r<=512 or name.startswith('qkv_')) or not 0<c<=512 or q.dtype!=torch.uint8 or s.dtype not in (torch.float16,torch.float32) or q.numel()!=(r*((c+7)//8)*2 if getattr(base,'plane_layout',False) else (r*c+4)//5) or s.numel()!=r or not q.is_contiguous() or not s.is_contiguous() or q.device.type!='cpu' or s.device.type!='cpu':raise ValueError('binary matrix')
            ms.append(Mat(q.data_ptr(),s.data_ptr(),r,c,int(s.dtype==torch.float16),int(getattr(base,'plane_layout',False))));self._keep.extend((q,s))
        self.ms=(Mat*len(ms))(*ms)
        names=['diag','low','basis_P','gain','head_bias','head_u','head_v']+[f'blocks_{i}_ln{j}_{k}' for i in range(4) for j in (1,2) for k in ('gamma','beta')]+['ln_gamma','ln_beta']+[f'{k}_bias_{i}' for i in range(4) for k in ('fc','out')]
        fs=[];qs=[]
        for k in names:
            if k in ('head_bias','head_u','head_v') and k+'_int8' in base._buffers:
                t=getattr(base,k+'_int8');sc=getattr(base,k+'_qscale');qs.append(sc)
                if t.dtype!=torch.int8 or sc.dtype!=torch.float32 or sc.device.type!='cpu' or not sc.is_contiguous():raise ValueError('head quantization buffer')
            else:
                t=getattr(base,k)
                if k in ('head_bias','head_u','head_v'):qs.append(None)
                if t.dtype!=torch.float32:raise ValueError('binary fixed dtype')
            if t.device.type!='cpu' or not t.is_contiguous():raise ValueError('binary fixed data')
            fs.append(t)
        # Append nullable row-scale pointers in order bias,u,v.
        self.fs=(P*(len(fs)+len(qs)))(*(t.data_ptr() for t in fs),*(t.data_ptr() if t is not None else None for t in qs));self._keep.extend(fs+[t for t in qs if t is not None]);self.mr=base.low.shape[1];self.hr=base.rank
        self.descriptor_bytes=C.sizeof(self.ms)+C.sizeof(self.fs)
    def __call__(self,tokens,variant=1):
        if tokens.device.type!='cpu' or tokens.dtype!=torch.int64 or tokens.ndim!=2 or tokens.shape[1]!=1:raise ValueError('expected CPU single-token windows')
        t=tokens.contiguous();out=torch.empty((len(t),1,256),dtype=torch.float32)
        self.fn(self.ms,self.fs,self.mr,self.hr,t.data_ptr(),len(t),out.data_ptr(),variant);return out

class PlaneDecoder:
    def __init__(self,native):
        self.fn=native.lib.wo_decode_planes;self.fn.argtypes=[C.POINTER(Mat),P];self.fn.restype=None
    def decode(self,codes,scale,shape):
        r,c=shape;out=torch.empty(shape,dtype=torch.float32)
        m=Mat(codes.data_ptr(),scale.data_ptr(),r,c,int(scale.dtype==torch.float16),1)
        self.fn(C.byref(m),out.data_ptr());return out
