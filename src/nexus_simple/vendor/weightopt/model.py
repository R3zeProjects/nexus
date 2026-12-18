"""Supported architecture: 4-layer byte transformer, WOC4-compatible."""
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .mathops import QMatrix, dct, fixed_quant
D = 128
heads = 4
ctx = 64

class Block(nn.Module):

    def __init__(self):
        super().__init__()
        self.ln1 = nn.LayerNorm(D)
        self.ln2 = nn.LayerNorm(D)
        self.qkv = nn.Linear(D, 3 * D, bias=False)
        self.proj = nn.Linear(D, D, bias=False)
        self.fc = nn.Linear(D, 4 * D)
        self.out = nn.Linear(4 * D, D)

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(self.ln1(x)).chunk(3, -1)
        q, k, v = (z.view(B, T, heads, D // heads).transpose(1, 2) for z in (q, k, v))
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).contiguous().view(B, T, D)
        x = x + self.proj(a)
        return x + self.out(F.gelu(self.fc(self.ln2(x))))

class LM(nn.Module):

    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(256, D)
        self.pos = nn.Embedding(ctx, D)
        self.blocks = nn.Sequential(*[Block() for _ in range(4)])
        self.ln = nn.LayerNorm(D)
        self.head = nn.Linear(D, 256, bias=False)

    def forward(self, x):
        return self.head(self.ln(self.blocks(self.emb(x) + self.pos(torch.arange(x.shape[1])))))

class SplitBlock(nn.Module):

    def __init__(self):
        super().__init__()
        self.ln1 = nn.LayerNorm(D)
        self.ln2 = nn.LayerNorm(D)
        self.q = nn.Linear(D, D, bias=False)
        self.k = nn.Linear(D, D, bias=False)
        self.v = nn.Linear(D, D, bias=False)
        self.proj = nn.Linear(D, D, bias=False)
        self.fc = nn.Linear(D, 4 * D)
        self.out = nn.Linear(4 * D, D)

    def forward(self, x):
        B, T, C = x.shape
        z = self.ln1(x)
        q, k, v = (p(z).view(B, T, heads, D // heads).transpose(1, 2) for p in (self.q, self.k, self.v))
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).contiguous().view(B, T, D)
        x = x + self.proj(a)
        return x + self.out(F.gelu(self.fc(self.ln2(x))))

class SplitLM(LM):

    def __init__(self):
        super().__init__()
        self.blocks = nn.Sequential(*[SplitBlock() for _ in range(4)])
NAMES = ['emb', 'pos'] + [f'blocks.{i}.{n}' for i in range(4) for n in ('q', 'k', 'v', 'proj', 'fc', 'out')] + ['head']
DIMS = {'R': 128, 'H': 128, 'F': 512, 'E': 256}
ROLES = {'emb': ('E', 'R'), 'pos': ('P', 'R'), 'head': ('E', 'R'), 'q': ('H', 'R'), 'k': ('H', 'R'), 'v': ('H', 'R'), 'proj': ('R', 'H'), 'fc': ('F', 'R'), 'out': ('R', 'F')}

def key(n):
    return n.replace('.', '_')

def sides(n):
    return ROLES[n.rsplit('.', 1)[-1]]

def q8(x, offset):
    a = x - offset
    s = (a.detach().abs().max() / 127).clamp_min(2 ** (-24)).half().float()
    q = (a.detach() / s).round().clamp(-127, 127)
    return (x + (q * s + offset - x).detach(), q.to(torch.int8), s)

class Shared(nn.Module):

    def __init__(self, ranks, teacher=None, bits=2, corebits=3):
        super().__init__()
        self.ranks = dict(ranks)
        self.bits = bits
        self.corebits = corebits
        self.bases = nn.ModuleDict()
        self.cores = nn.ModuleDict()
        self.fixed = nn.ParameterDict()
        self.fixed_offsets = {}
        weights = {n: teacher.get_submodule(n).weight.detach() for n in NAMES} if teacher is not None else None
        for role, d in DIMS.items():
            r = ranks[role]
            if teacher is None:
                w = torch.zeros(d, r)
            else:
                cov = torch.zeros(d, d)
                for n, W in weights.items():
                    l, rr = sides(n)
                    if l == role:
                        cov += W @ W.T / W.square().sum().clamp_min(1e-08)
                    if rr == role:
                        cov += W.T @ W / W.square().sum().clamp_min(1e-08)
                _, vec = torch.linalg.eigh(cov)
                w = vec[:, -r:].flip(1) @ dct(r)
            self.bases[role] = QMatrix(w, bits, True)
        self.register_buffer('pos_basis', dct(64)[:, :ranks['P']].contiguous(), persistent=False)
        with torch.no_grad():
            bs = {k: b() for k, b in self.bases.items()}
            bs['P'] = self.pos_basis
            inv = {k: torch.linalg.pinv(b) for k, b in bs.items()} if teacher is not None else None
        for n in NAMES:
            l, r = sides(n)
            W = inv[l] @ weights[n] @ inv[r].T if teacher is not None else torch.zeros(ranks[l], ranks[r])
            self.cores[key(n)] = QMatrix(W, corebits, True)
        ref = SplitLM() if teacher is None else teacher
        for n, p in ref.named_parameters():
            if n.endswith('.weight') and n[:-7] in NAMES:
                continue
            off = 1.0 if 'ln' in n and n.endswith('.weight') else 0.0
            self.fixed[key(n)] = nn.Parameter(p.detach().clone())
            self.fixed_offsets[key(n)] = off

    def forward(self, x):
        bs = {k: m() for k, m in self.bases.items()}
        bs['P'] = self.pos_basis
        cs = {k: m() for k, m in self.cores.items()}
        fs = {k: q8(v, self.fixed_offsets[k])[0] for k, v in self.fixed.items()}

        def proj(n, z, emb=False):
            l, r = sides(n)
            a, b = (bs[l], bs[r])
            cc = cs[key(n)]
            if emb:
                return F.linear(F.linear(F.embedding(z, a), cc.T), b)
            bias = fs.get(key(n + '.bias'))
            return F.linear(F.linear(F.linear(z, b.T), cc), a, bias)

        def norm(n, z):
            return F.layer_norm(z, (128,), fs[key(n + '.weight')], fs[key(n + '.bias')])
        T = x.shape[1]
        x = proj('emb', x, True) + proj('pos', torch.arange(T, device=x.device), True)
        for i in range(4):
            n = f'blocks.{i}.'
            z = norm(n + 'ln1', x)
            B, T, D = z.shape
            q, k, v = (proj(n + p, z).reshape(B, T, 4, 32).transpose(1, 2) for p in ('q', 'k', 'v'))
            a = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).contiguous().view(B, T, D)
            x = x + proj(n + 'proj', a)
            x = x + proj(n + 'out', F.gelu(proj(n + 'fc', norm(n + 'ln2', x))))
        return proj('head', norm('ln', x))

class MetricShared(Shared):

    def __init__(self, ranks, bits=2, corebits=2, metric_rank=2, source=None, bias_substitution=False):
        super().__init__(ranks, None, bits, corebits)
        self.metric_rank = metric_rank
        self.bias_substitution = bias_substitution
        H = ranks['H']
        if source is not None:
            self.load_state_dict(source.state_dict())
            with torch.no_grad():
                h = source.bases['H']().reshape(4, 32, H)
                g = h.transpose(-1, -2) @ h
                vals, vec = torch.linalg.eigh(g)
                u = vals[:, -metric_rank:].clamp_min(0).sqrt()[:, :, None] * vec[:, :, -metric_rank:].transpose(-1, -2) if metric_rank else torch.zeros(4, 0, H)
                d = (g.diagonal(dim1=-2, dim2=-1) - u.square().sum(1)).clamp_min(1e-08).sqrt()
        else:
            u = torch.zeros(4, metric_rank, H)
            d = torch.ones(4, H)
        del self.bases['H']
        if metric_rank:
            self.bases['metric'] = QMatrix(u.reshape(4 * metric_rank, H), bits, True)
        self.fixed['metric_diag'] = nn.Parameter(d)
        self.fixed_offsets['metric_diag'] = 0.0
        if bias_substitution:
            for i in range(4):
                for leaf, role in [('fc', 'F'), ('out', 'R')]:
                    name = f'blocks_{i}_{leaf}_bias'
                    b = self.fixed[name].detach()
                    B = self.bases[role]().detach()
                    coeff = torch.linalg.lstsq(B, b[:, None]).solution[:, 0] if source is not None else torch.zeros(ranks[role])
                    del self.fixed[name]
                    del self.fixed_offsets[name]
                    self.fixed[name + '_coord'] = nn.Parameter(coeff)
                    self.fixed_offsets[name + '_coord'] = 0.0

    def forward(self, x, return_features=False):
        bs = {k: m() for k, m in self.bases.items()}
        bs['P'] = self.pos_basis
        cs = {k: m() for k, m in self.cores.items()}
        fs = {k: (fixed_quant(v, self.fixed_offsets[k], self.export_fixed_bits) if getattr(self, 'export_fixed_bits', None) else q8(v, self.fixed_offsets[k]))[0] for k, v in self.fixed.items()}
        t = torch.diag_embed(fs['metric_diag'])
        u = bs.get('metric')
        if u is not None:
            t = torch.cat((t, u.reshape(4, self.metric_rank, -1)), dim=1)

        def proj(n, z, emb=False):
            l, r = sides(n)
            a, b = (bs[l], bs[r])
            cc = cs[key(n)]
            if emb:
                return F.linear(F.linear(F.embedding(z, a), cc.T), b)
            latent = F.linear(F.linear(z, b.T), cc, fs.get(key(n + '.bias') + '_coord'))
            return F.linear(latent, a, fs.get(key(n + '.bias')))

        def norm(n, z):
            return F.layer_norm(z, (128,), fs[key(n + '.weight')], fs[key(n + '.bias')])
        T = x.shape[1]
        x = proj('emb', x, True) + proj('pos', torch.arange(T, device=x.device), True)
        r = bs['R']
        for i in range(4):
            n = f'blocks.{i}.'
            z = F.linear(norm(n + 'ln1', x), r.T)
            q, k, v = (torch.einsum('bth,fdh->bftd', F.linear(z, cs[key(n + p)]), t) for p in ('q', 'k', 'v'))
            a = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=1 / math.sqrt(32))
            latent = torch.einsum('bftd,fdh->bth', a, t)
            x = x + F.linear(F.linear(latent, cs[key(n + 'proj')]), r)
            x = x + proj(n + 'out', F.gelu(proj(n + 'fc', norm(n + 'ln2', x))))
        h = norm('ln', x)
        z = proj('head', h)
        return (z, h) if return_features else z

class HeadComp(nn.Module):

    def __init__(self, base, rank, bits):
        super().__init__()
        self.base = base
        self.base.requires_grad_(False)
        self.rank = rank
        self.bits = bits
        self.u = nn.Parameter(torch.zeros(rank, 256))
        self.v = nn.Parameter(torch.zeros(rank, 128))
        self.bias = nn.Parameter(torch.zeros(256))
        self.loggain = nn.Parameter(torch.zeros(()))

    def quant(self, x, bits):
        n = (1 << bits - 1) - 1
        s = (x.detach().abs().amax(dim=-1, keepdim=True) / n).clamp_min(2 ** (-24)).half().float()
        q = (x.detach() / s).round().clamp(-n, n)
        return (x + (q * s - x).detach(), q.to(torch.int8), s)

    def correction(self, z, h):
        b = self.quant(self.bias, 4)[0]
        g = self.loggain + (self.loggain.half().float() - self.loggain).detach()
        z = z * g.exp() + b
        if self.rank:
            z = z + F.linear(F.linear(h, self.quant(self.v, self.bits)[0]), self.quant(self.u, self.bits)[0].T)
        return z

    def forward(self, x):
        z, h = self.base(x, return_features=True)
        return self.correction(z, h)
