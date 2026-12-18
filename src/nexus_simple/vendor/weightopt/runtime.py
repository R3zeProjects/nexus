"""CPU reference runtimes. No KV state ownership. Persistent bytes exclude scratch."""
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from . import model as s

class Prepared(nn.Module):

    @torch.no_grad()
    def __init__(self, m, mode='diagonal'):
        super().__init__()
        self.mode = mode
        self.H = m.base.ranks['H']
        self.r = m.base.metric_rank
        for k, a in m.base.bases.items():
            if k != 'metric':
                self.register_buffer('basis_' + k, a().detach().clone())
        self.register_buffer('basis_P', m.base.pos_basis.detach().clone())
        for k, a in m.base.cores.items():
            self.register_buffer('core_' + k, a().detach().clone())
        fs = {k: s.q8(a, m.base.fixed_offsets[k])[0].detach() for k, a in m.base.fixed.items()}
        d = fs.pop('metric_diag')
        u = m.base.bases['metric']().reshape(4, self.r, self.H).detach() if self.r else d.new_zeros((4, 0, self.H))
        if mode == 'matrix':
            self.register_buffer('transform', torch.cat((torch.diag_embed(d), u), dim=1))
        elif mode == 'diagonal':
            self.register_buffer('diag', d.clone())
            self.register_buffer('low', u.clone())
        else:
            raise ValueError(mode)
        for k, a in fs.items():
            self.register_buffer('fixed_' + k, a.clone())
        self.register_buffer('head_bias', m.quant(m.bias, 4)[0].detach().clone())
        self.register_buffer('gain', m.loggain.half().float().exp().detach().clone())
        self.register_buffer('head_u', m.quant(m.u, m.bits)[0].detach().clone())
        self.register_buffer('head_v', m.quant(m.v, m.bits)[0].detach().clone())

    def basis(self, n):
        return getattr(self, 'basis_' + n)

    def core(self, n):
        return getattr(self, 'core_' + s.key(n))

    def fixed(self, n):
        return getattr(self, 'fixed_' + s.key(n), None)

    def proj(self, n, z, emb=False):
        l, r = s.sides(n)
        a, b = (self.basis(l), self.basis(r))
        c = self.core(n)
        if emb:
            return F.linear(F.linear(F.embedding(z, a), c.T), b)
        return F.linear(F.linear(F.linear(z, b.T), c, self.fixed(n + '.bias_coord')), a, self.fixed(n + '.bias'))

    def norm(self, n, z):
        return F.layer_norm(z, (128,), self.fixed(n + '.weight'), self.fixed(n + '.bias'))

    def expand(self, z):
        if self.mode == 'matrix':
            return torch.einsum('bth,fdh->bftd', z, self.transform)
        return torch.cat((z[:, None] * self.diag[None, :, None, :], torch.einsum('bth,frh->bftr', z, self.low)), dim=-1)

    def reduce(self, a):
        if self.mode == 'matrix':
            return torch.einsum('bftd,fdh->bth', a, self.transform)
        return (a[..., :self.H] * self.diag[None, :, None, :]).sum(1) + torch.einsum('bftr,frh->bth', a[..., self.H:], self.low)

    def forward(self, x):
        T = x.shape[1]
        r = self.basis('R')
        x = self.proj('emb', x, True) + self.proj('pos', torch.arange(T, device=x.device), True)
        for i in range(4):
            n = f'blocks.{i}.'
            z = F.linear(self.norm(n + 'ln1', x), r.T)
            q, k, v = (self.expand(F.linear(z, self.core(n + p))) for p in ('q', 'k', 'v'))
            a = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=1 / math.sqrt(32))
            x = x + F.linear(F.linear(self.reduce(a), self.core(n + 'proj')), r)
            x = x + self.proj(n + 'out', F.gelu(self.proj(n + 'fc', self.norm(n + 'ln2', x))))
        f = self.norm('ln', x)
        z = self.proj('head', f) * self.gain + self.head_bias
        if self.head_u.numel():
            z = z + F.linear(F.linear(f, self.head_v), self.head_u.T)
        return z

def storage(m):
    return sum((t.numel() * t.element_size() for t in list(m.parameters()) + list(m.buffers())))

class Latent(nn.Module):

    @torch.no_grad()
    def __init__(self, m, mode='gram'):
        super().__init__()
        self.mode = mode
        self.H = m.base.ranks['H']
        self.R = m.base.ranks['R']
        self.rank = m.rank
        p = Prepared(m, 'diagonal')
        r = p.basis('R')
        rc = r - r.mean(0, keepdim=True)
        self.register_buffer('diag', p.diag.clone())
        self.register_buffer('low', p.low.clone())
        for k in ('E', 'F', 'P'):
            self.register_buffer('basis_' + k, p.basis(k).clone())
        if mode == 'compact':
            self.register_buffer('Rbasis', r.clone())
        elif mode == 'gram':
            self.register_buffer('var_gram', rc.T @ rc / r.shape[0])
        else:
            raise ValueError(mode)
        for n in ('emb', 'pos', 'head'):
            self.register_buffer('core_' + n, p.core(n).clone())
        for i in range(4):
            n = f'blocks.{i}.'
            self.register_buffer(f'qkv_{i}', torch.cat([p.core(n + k) for k in ('q', 'k', 'v')], dim=0))
            for k in ('proj', 'fc', 'out'):
                self.register_buffer(f'{k}_{i}', p.core(n + k).clone())
            for k in ('fc', 'out'):
                self.register_buffer(f'{k}_bias_{i}', p.fixed(n + k + '.bias_coord').clone())
        for name in ('head_bias', 'gain', 'head_u'):
            self.register_buffer(name, getattr(p, name).clone())
        if mode == 'compact':
            self.register_buffer('head_v', p.head_v.clone())
        for k in [f'blocks.{i}.ln{j}' for i in range(4) for j in (1, 2)] + ['ln']:
            name = k.replace('.', '_')
            gamma = p.fixed(k + '.weight')
            beta = p.fixed(k + '.bias')
            if mode == 'compact':
                self.register_buffer(name + '_gamma', gamma.clone())
                self.register_buffer(name + '_beta', beta.clone())
            else:
                target = r if k != 'ln' or not self.rank else torch.cat((r, p.head_v.T), dim=1)
                self.register_buffer(name + '_mat', rc.T @ (gamma[:, None] * target))
                self.register_buffer(name + '_bias', beta @ target)

    def get(self, name):
        return getattr(self, name)

    def norm_project(self, key, x):
        name = key.replace('.', '_')
        if self.mode == 'compact':
            y = F.layer_norm(F.linear(x, self.get('Rbasis')), (128,), getattr(self, name + '_gamma'), getattr(self, name + '_beta'))
            a = y @ self.get('Rbasis')
            return torch.cat((a, F.linear(y, self.get('head_v'))), dim=-1) if key == 'ln' and self.rank else a
        var = (x @ self.var_gram * x).sum(-1, keepdim=True).clamp_min(0.0)
        return x @ getattr(self, name + '_mat') * torch.rsqrt(var + 1e-05) + getattr(self, name + '_bias')

    def expand(self, z):
        return torch.cat((z[:, None] * self.diag[None, :, None, :], torch.einsum('bth,frh->bftr', z, self.low)), dim=-1)

    def reduce(self, a):
        return (a[..., :self.H] * self.diag[None, :, None, :]).sum(1) + torch.einsum('bftr,frh->bth', a[..., self.H:], self.low)

    def forward(self, tokens):
        T = tokens.shape[1]
        x = F.embedding(tokens, self.get('basis_E')) @ self.get('core_emb') + F.embedding(torch.arange(T, device=tokens.device), self.get('basis_P')) @ self.get('core_pos')
        for i in range(4):
            z = self.norm_project(f'blocks.{i}.ln1', x)
            q, k, v = (self.expand(a) for a in F.linear(z, self.get(f'qkv_{i}')).chunk(3, -1))
            a = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=1 / math.sqrt(32))
            x = x + F.linear(self.reduce(a), self.get(f'proj_{i}'))
            z = self.norm_project(f'blocks.{i}.ln2', x)
            a = F.gelu(F.linear(F.linear(z, self.get(f'fc_{i}'), getattr(self, f'fc_bias_{i}')), self.get('basis_F')))
            x = x + F.linear(a @ self.get('basis_F'), self.get(f'out_{i}'), getattr(self, f'out_bias_{i}'))
        z = self.norm_project('ln', x)
        logits = F.linear(F.linear(z[..., :self.R], self.get('core_head')), self.get('basis_E')) * self.gain + self.get('head_bias')
        if self.rank:
            logits = logits + F.linear(z[..., self.R:], self.get('head_u').T)
        return logits

class PackedLatent(Latent):

    @torch.no_grad()
    def __init__(self, m, mode='all'):
        super().__init__(m, 'compact')
        self.packed = {}
        self.hot_mode = mode
        self._session = None
        if mode not in ('all', 'hot_basis'):
            raise ValueError(mode)
        n = torch.arange(243, dtype=torch.int16)[:, None]
        p = torch.tensor([1, 3, 9, 27, 81], dtype=torch.int16)
        self.register_buffer('trit_lut', (n // p % 3 - 1).to(torch.int8))
        names = ['core_emb', 'core_pos', 'core_head'] + [f'{k}_{i}' for i in range(4) for k in ('qkv', 'proj', 'fc', 'out')]
        if mode == 'all':
            names += ['Rbasis', 'basis_E', 'basis_F']
        for name in names:
            x = getattr(self, name)
            scale = x.abs().amax(-1, keepdim=True)
            safe = scale.clamp_min(1e-30)
            q = (x / safe).round().to(torch.int16)
            if not torch.equal(q.float() * scale, x) or not bool((q.abs() <= 1).all()):
                raise ValueError(f'not exactly ternary: {name}')
            v = F.pad(q.reshape(-1) + 1, (0, -q.numel() % 5), value=1).reshape(-1, 5)
            codes = (v * p).sum(-1).to(torch.uint8)
            self.packed[name] = tuple(x.shape)
            self.register_buffer(name + '_codes', codes)
            self.register_buffer(name + '_scale', scale.clone())
            delattr(self, name)

    def get(self, name):
        if name not in self.packed:
            return super().get(name)
        if self._session is not None and name in self._session:
            return self._session[name]
        shape = self.packed[name]
        n = shape[0] * shape[1]
        codes = getattr(self, name + '_codes')
        scale = getattr(self, name + '_scale')
        q = self.trit_lut[codes.long()].reshape(-1)[:n].reshape(shape).float() * scale
        if self._session is not None and name in ('Rbasis', 'basis_E', 'basis_F'):
            self._session[name] = q
        return q

    def forward(self, tokens):
        self._session = {}
        try:
            return super().forward(tokens)
        finally:
            self._session = None
class FastPackedLatent(PackedLatent):
    """CPU packed runtime: native decode when explicitly configured, algebraic T=1 shortcut."""

    def __init__(self, m):
        super().__init__(m, 'all')
        from .fast import native_fast
        self.native = native_fast()

    def get(self, name):
        if name not in self.packed:
            return Latent.get(self, name)
        if self._session is not None and name in self._session:
            return self._session[name]
        shape = self.packed[name]
        codes = getattr(self, name + '_codes')
        scale = getattr(self, name + '_scale')
        if self.native is not None:
            q = self.native.decode(codes, self.trit_lut, scale, shape)
        else:
            q = torch.index_select(self.trit_lut, 0, codes.to(torch.int32)).flatten()[:shape[0]*shape[1]].reshape(shape).float() * scale
        if self._session is not None and name in ('Rbasis', 'basis_E', 'basis_F'):
            self._session[name] = q
        return q

    def expand(self, z):
        # Flatten the four low-rank metrics into one ordinary matrix projection.
        low = F.linear(z, self.low.flatten(0, 1)).reshape(*z.shape[:2], 4, self.low.shape[1]).transpose(1, 2)
        return torch.cat((z[:, None] * self.diag[None, :, None, :], low), dim=-1)

    def reduce(self, a):
        low = a[..., self.H:].transpose(1, 2).flatten(-2)
        return (a[..., :self.H] * self.diag[None, :, None, :]).sum(1) + low @ self.low.flatten(0, 1)

    def forward(self, tokens):
        if tokens.shape[1] != 1:
            return super().forward(tokens)
        # With one key, softmax is exactly one. Sum the four T_f^T T_f
        # metrics once per call instead of repeating expand/attention/reduce.
        # This is algebraically equivalent, not guaranteed bitwise equivalent.
        self._session = {}
        try:
            low = self.low.flatten(0, 1)
            metric = low.T @ low
            metric.diagonal().add_(self.diag.square().sum(0))
            x = F.embedding(tokens, self.get('basis_E')) @ self.get('core_emb') + F.embedding(torch.arange(1, device=tokens.device), self.get('basis_P')) @ self.get('core_pos')
            for i in range(4):
                z = self.norm_project(f'blocks.{i}.ln1', x)
                v = F.linear(z, self.get(f'qkv_{i}')[2*self.H:])
                x = x + F.linear(F.linear(v, metric), self.get(f'proj_{i}'))
                z = self.norm_project(f'blocks.{i}.ln2', x)
                a = F.gelu(F.linear(F.linear(z, self.get(f'fc_{i}'), getattr(self, f'fc_bias_{i}')), self.get('basis_F')))
                x = x + F.linear(a @ self.get('basis_F'), self.get(f'out_{i}'), getattr(self, f'out_bias_{i}'))
            z = self.norm_project('ln', x)
            logits = F.linear(F.linear(z[..., :self.R], self.get('core_head')), self.get('basis_E')) * self.gain + self.get('head_bias')
            if self.rank:
                logits = logits + F.linear(z[..., self.R:], self.get('head_u').T)
            return logits
        finally:
            self._session = None

class BinaryPackedLatent(FastPackedLatent):
    """Opt-in direct ternary bitplanes; multi-token windows retain v1.3."""
    def __init__(self,m):
        super().__init__(m);self.binary=None
    def forward(self,tokens):
        # Small independent windows benefit from the direct kernel; larger
        # batches benefit from vectorized PyTorch matmul. The threshold is a
        # performance policy, not a change to the model or KV-cache semantics.
        limit=4 if getattr(self,'plane_layout',False) else 1
        if tokens.shape[1]!=1 or self.native is None or tokens.shape[0]>limit:
            return super().forward(tokens)
        if self.binary is None:
            from .binary import BinarySingle
            self.binary=BinarySingle(self)
        return self.binary(tokens)

class BitplanePackedLatent(BinaryPackedLatent):
    """Store positive/negative 8-bit masks instead of base-3 codes when native is available."""
    def __init__(self,m):
        super().__init__(m);self.plane_layout=False
        if self.native is None:return
        from .binary import PlaneDecoder
        self.decoder=PlaneDecoder(self.native)
        bits=(1<<torch.arange(8,dtype=torch.int16))
        for name,(r,c) in self.packed.items():
            v=getattr(self,name+'_codes');q=self.trit_lut[v.long()].flatten()[:r*c].reshape(r,c)
            q=F.pad(q,(0,-c%8),value=0).reshape(r,-1,8)
            planes=torch.stack((((q>0)*bits).sum(-1),((q<0)*bits).sum(-1)),dim=-1).to(torch.uint8).contiguous().flatten()
            setattr(self,name+'_codes',planes)
        del self.trit_lut
        self.plane_layout=True
        # Already quantized during export: retain int8 codes and the exact
        # row scales, avoiding a second, persistent FP32 copy.
        for name,param,width in (('head_bias',m.bias,4),('head_u',m.u,m.bits),('head_v',m.v,m.bits)):
            if not param.numel():continue
            v,q,sc=m.quant(param,width);original=getattr(self,name)
            if torch.equal(q.float()*sc,original):
                self.register_buffer(name+'_int8',q.contiguous());self.register_buffer(name+'_qscale',sc.detach().float().contiguous());delattr(self,name)
    def get(self,name):
        if name in ('head_bias','head_u','head_v') and name+'_int8' in self._buffers:
            return getattr(self,name+'_int8').float()*getattr(self,name+'_qscale')
        if not self.plane_layout:return super().get(name)
        if name not in self.packed:return Latent.get(self,name)
        if self._session is not None and name in self._session:return self._session[name]
        q=self.decoder.decode(getattr(self,name+'_codes'),getattr(self,name+'_scale'),self.packed[name])
        if self._session is not None and name in ('Rbasis','basis_E','basis_F'):self._session[name]=q
        return q

MODES = ('prepared', 'latent', 'gram', 'hot_basis', 'packed', 'packed_fast', 'packed_binary', 'packed_bitplanes')

def build_runtime(decoded, mode='packed'):
    if mode == 'prepared':
        m = Prepared(decoded, 'diagonal')
    elif mode == 'latent':
        m = Latent(decoded, 'compact')
    elif mode == 'gram':
        m = Latent(decoded, 'gram')
    elif mode == 'packed_fast':
        m = FastPackedLatent(decoded)
    elif mode == 'packed_binary':
        m = BinaryPackedLatent(decoded)
    elif mode == 'packed_bitplanes':
        m = BitplanePackedLatent(decoded)
    elif mode in ('packed', 'hot_basis'):
        m = PackedLatent(decoded, 'all' if mode == 'packed' else 'hot_basis')
    else:
        raise ValueError('unknown runtime mode')
    return m.eval()

def build_archive_runtime(data,mode='packed'):
    from .codec import decode
    from .auxiliary import unwrap,CorrectedRuntime,FastCorrectedRuntime
    base,correction=unwrap(data)
    rt=build_runtime(decode(base),mode)
    if correction is None:return rt
    # Stored scales are FP16; retain exact representable scales in their original
    # dtype rather than expanding every scale into FP32. Multiplication promotes
    # to FP32, so no additional quantization is introduced.
    if isinstance(rt,PackedLatent):
        for name in rt.packed:
            key=name+'_scale';a=getattr(rt,key);h=a.half()
            if torch.equal(h.float(),a):setattr(rt,key,h)
    return (FastCorrectedRuntime(rt,correction) if mode in ('packed_fast','packed_binary', 'packed_bitplanes') else CorrectedRuntime(rt,correction)).eval()

class Runtime:
    """CPU model without original weights. Thread-safe serial forward via a lock.
    `resident_bytes` counts persistent tensor payloads only, not RSS/VRAM.
    """

    def __init__(self, archive, mode='packed'):
        from pathlib import Path
        from threading import RLock
        self._lock = RLock()
        self.mode = mode
        self._model = build_archive_runtime(bytes(archive) if isinstance(archive, (bytes, bytearray, memoryview)) else Path(archive).read_bytes(), mode)

    @property
    def resident_bytes(self):
        return storage(self._model)

    @property
    def backend(self):
        base = getattr(self._model, 'base', self._model)
        return ('native_bitplanes' if getattr(base,'plane_layout',False) else 'native_binary' if isinstance(base,BinaryPackedLatent) else 'native_fast') if getattr(base, 'native', None) is not None else 'torch'

    @torch.inference_mode()
    def __call__(self, tokens):
        if tokens.device.type != 'cpu' or tokens.dtype != torch.long or tokens.ndim != 2 or (not tokens.shape[0]) or (not 1 <= tokens.shape[1] <= 64) or bool(((tokens < 0) | (tokens > 255)).any()):
            raise ValueError('expected CPU int64 [B,1..64] byte tokens')
        with self._lock:
            return self._model(tokens)
