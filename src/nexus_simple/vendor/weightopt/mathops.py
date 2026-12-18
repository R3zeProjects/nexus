"""Matrix factorization and per-matrix quantization; adapted from v0.5/v0.11."""
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

def dct(n):
    i = torch.arange(n, dtype=torch.float64)[:, None]
    j = torch.arange(n, dtype=torch.float64)[None, :]
    r = torch.cos(math.pi * (i + 0.5) * j / n) * math.sqrt(2 / n)
    r[:, 0] /= math.sqrt(2)
    return r.float()

def levels(bits, gauss):
    if bits == 2:
        return torch.tensor([-1.0, 0.0, 1.0])
    if bits == 3 and gauss:
        return torch.tensor([-1.0, -0.58, -0.264, 0.0, 0.264, 0.58, 1.0])
    return torch.linspace(-1, 1, (1 << bits) - 1)

class QMatrix(nn.Module):

    def __init__(self, w, bits, gauss):
        super().__init__()
        self.values = nn.Parameter(w.clone())
        self.bits = bits
        self.gauss = gauss
        self.register_buffer('levels', levels(bits, gauss), persistent=False)
        scale = w.abs().amax(1, keepdim=True).clamp_min(1e-06)
        best = scale
        err = torch.full_like(scale, float('inf'))
        with torch.no_grad():
            for f in (1.0, 0.75, 0.5, 0.3):
                s = scale * f
                for _ in range(3):
                    q = self.levels[self.ids(w, s)]
                    s = ((w * q).sum(1, keepdim=True) / q.square().sum(1, keepdim=True).clamp_min(1e-12)).clamp_min(1e-06)
                q = self.levels[self.ids(w, s)]
                e = (w - q * s).square().sum(1, keepdim=True)
                best = torch.where(e < err, s, best)
                err = torch.minimum(e, err)
        self.log_scale = nn.Parameter(best.log())

    def ids(self, w, s):
        if self.bits == 2:
            return (w / s).round().clamp(-1, 1).long() + 1
        if self.bits == 3 and self.gauss:
            return torch.bucketize((w / s).contiguous(), (self.levels[1:] + self.levels[:-1]) / 2)
        k = (len(self.levels) - 1) // 2
        return (w / s * k).round().clamp(-k, k).long() + k

    def forward(self):
        if getattr(self, 'export_scale_bits', None) is not None:
            return export_forward(self)
        s = self.log_scale.exp().clamp(6e-08, 20.0)
        sf = s.half().float()
        q = self.levels[self.ids(self.values, sf)]
        dq = q * sf
        return self.values + (dq - self.values).detach() + q.detach() * (s - s.detach())

    @torch.no_grad()
    def packed(self):
        sf = self.log_scale.exp().clamp(6e-08, 20.0).half().float()
        return (self.ids(self.values, sf).byte().numpy(), sf.half().numpy().astype('<f2'))

@torch.no_grad()
def factor(w, cov, r, weighted, rotate):
    c = (cov.float() + cov.float().T) / 2
    lam = max(1e-05, float(c.diag().mean()) * 0.03)
    L = torch.linalg.cholesky(c + lam * torch.eye(c.shape[0])) if weighted else torch.eye(w.shape[1])
    u, s, v = torch.linalg.svd(w @ L, full_matrices=False)
    sq = s[:r].sqrt()
    A = u[:, :r] * sq
    B = torch.linalg.solve_triangular(L.T, (sq[:, None] * v[:r]).T, upper=True).T
    if rotate:
        R = dct(r)
        A = A @ R
        B = R.T @ B
    return (A, B, L)

class Factored(nn.Module):

    def __init__(self, src, cov, rank, bits, gauss=True, weighted=True, rotate=True, compensate=True):
        super().__init__()
        self.emb = isinstance(src, nn.Embedding)
        w = src.weight.detach().float()
        self.rows, self.cols = w.shape
        self.rank = min(rank, *w.shape)
        A, B, L = factor(w, cov, self.rank, weighted, rotate)
        self.right = QMatrix(B, bits, gauss)
        if compensate:
            with torch.no_grad():
                b = self.right()
                g = b @ L
                t = w @ L
                ridge = max(1e-08, float((g @ g.T).diag().mean()) * 0.0001)
                A = torch.linalg.solve(g @ g.T + ridge * torch.eye(self.rank), g @ t.T).T
        self.left = QMatrix(A, bits, gauss)
        self.bias = nn.Parameter(src.bias.detach().clone()) if not self.emb and src.bias is not None else None

    def forward(self, x):
        A, B = (self.left(), self.right())
        if self.emb:
            return F.linear(F.embedding(x, A), B.T)
        return F.linear(F.linear(x, B), A, self.bias)

def fixed_quant(x, offset, bits):
    a = x - offset
    level = (1 << bits - 1) - 1
    sc = (a.detach().abs().max() / level).clamp_min(2 ** (-24)).half().float()
    q = (a.detach() / sc).round().clamp(-level, level)
    return (x + (q * sc + offset - x).detach(), q.to(torch.int8), sc)

def export_forward(self):
    scale = self.log_scale.exp().clamp(6e-08, 20.0)
    sf = scale.half().float()
    q = self.levels[self.ids(self.values, sf)]
    bits = self.export_scale_bits
    n = sf.numel()
    if (8 + (n + 1) // 2 if bits == 4 else 8 + n) < 2 * n:
        with torch.no_grad():
            v = sf.log2()
            lo = v.min()
            step = (v.max() - lo) / ((1 << bits) - 1)
            codes = ((v - lo) / step.clamp_min(1e-12)).round().clamp(0, (1 << bits) - 1)
            rec = (lo + step * codes).exp2().half().float()
    else:
        rec = sf
    dq = q * rec
    return self.values + (dq - self.values).detach() + q.detach() * (scale - scale.detach())
