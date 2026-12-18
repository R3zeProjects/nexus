"""Training-only objectives from v0.13-v0.15; not all beat control."""
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

def electric_energy(z, t, T=1.0):
    p = (t / T).softmax(-1)
    d = z - t
    d = d - (p * d).sum(-1, keepdim=True)
    return 0.5 * (p * d.square()).sum(-1).mean()

def kd(z, t, T=1.0):
    return F.kl_div((z / T).log_softmax(-1), (t / T).softmax(-1), reduction='none').sum(-1).mean() * T * T

def temperature(step, steps):
    return 1.0 + 2.0 * (0.5 + 0.5 * math.cos(math.pi * step / max(1, steps - 1)))

def center(x, p):
    return x - (p * x).sum(-1, keepdim=True)

def residual(z, t):
    p = t.softmax(-1)
    return center(z - t, p) * p.sqrt()

def damping(z, t):
    r = residual(z, t)
    if r.shape[-2] < 2:
        return r.square().sum(-1).mean() * 0.0
    return 0.25 * (r[..., 1:, :] - r[..., :-1, :]).square().sum(-1).mean()

def resonance(z, t):
    r = residual(z, t)
    n = r.shape[-2]
    energy = torch.fft.fft(r, dim=-2, norm='ortho').abs().square().sum(-1)
    f = torch.fft.fftfreq(n, device=z.device, dtype=z.dtype).abs()
    with torch.no_grad():
        peak = energy.masked_fill(f == 0, -1).argmax(-1)
        center_f = f[peak].unsqueeze(-1)
        gain = 1.0 + 1.5 / (1.0 + ((f - center_f) / 0.0625).square())
        gain = gain / gain.mean(-1, keepdim=True)
    return 0.5 * (energy * gain).mean()

def elastic(z, t):
    tv, ix = t.topk(min(8, t.shape[-1]), dim=-1)
    zv = z.gather(-1, ix)
    d = zv[..., 1:] - zv[..., :1] - (tv[..., 1:] - tv[..., :1])
    w = tv[..., 1:].softmax(-1)
    return (w * F.huber_loss(d, torch.zeros_like(d), reduction='none', delta=1.0)).sum(-1).mean()

def interference(m, z0, feat, t):
    p = t.softmax(-1)
    zbase = z0.detach()
    features = feat.detach()
    c = m.correction(zbase, features) - zbase
    return 0.5 * (p * (center(zbase - t, p) + center(c, p)).square()).sum(-1).mean()

def pressure(z, t, y):
    nll = -z.log_softmax(-1).gather(-1, y.unsqueeze(-1)).squeeze(-1)
    tnll = -t.log_softmax(-1).gather(-1, y.unsqueeze(-1)).squeeze(-1)
    w = 1.0 + (nll.detach() - tnll).clamp(0, 2.0)
    w = w / w.mean()
    return (w * nll).mean()

def dense_att(b, x):
    z = b.ln1(x)
    B, T, D = z.shape
    q, k, v = (p(z).reshape(B, T, 4, 32).transpose(1, 2) for p in (b.q, b.k, b.v))
    return b.proj(F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(B, T, D))

def dense_ffn(b, x):
    return b.out(F.gelu(b.fc(b.ln2(x))))

def dense_trace(m, x):
    x = m.emb(x) + m.pos(torch.arange(x.shape[1], device=x.device))
    states = [x]
    for b in m.blocks:
        x = x + dense_att(b, x)
        states.append(x)
        x = x + dense_ffn(b, x)
        states.append(x)
    return (m.head(m.ln(x)), states)

def trace(m, x, teacher=None, replace=None):
    b = m.base
    bs = {k: a() for k, a in b.bases.items()}
    bs['P'] = b.pos_basis
    cs = {k: a() for k, a in b.cores.items()}
    fs = {k: (fixed_quant(a, b.fixed_offsets[k], b.export_fixed_bits) if getattr(b, 'export_fixed_bits', None) else s.q8(a, b.fixed_offsets[k]))[0] for k, a in b.fixed.items()}
    t = torch.diag_embed(fs['metric_diag'])
    u = bs.get('metric')
    if u is not None:
        t = torch.cat((t, u.reshape(4, b.metric_rank, -1)), dim=1)

    def proj(n, z, emb=False):
        l, r = s.sides(n)
        a, bb = (bs[l], bs[r])
        cc = cs[s.key(n)]
        if emb:
            return F.linear(F.linear(F.embedding(z, a), cc.T), bb)
        return F.linear(F.linear(F.linear(z, bb.T), cc, fs.get(s.key(n + '.bias') + '_coord')), a, fs.get(s.key(n + '.bias')))

    def norm(n, z):
        return F.layer_norm(z, (128,), fs[s.key(n + '.weight')], fs[s.key(n + '.bias')])
    T = x.shape[1]
    r = bs['R']
    states = []
    local = {}

    def record(name, a, ref):
        local[name] = (a, ref)
        return ref if replace == name else a
    emb = proj('emb', x, True) + proj('pos', torch.arange(T, device=x.device), True)
    with torch.no_grad():
        ref = teacher.emb(x) + teacher.pos(torch.arange(T, device=x.device)) if teacher is not None else None
    x = record('embedding', emb, ref)
    states.append(x)
    for i in range(4):
        n = f'blocks.{i}.'
        z = F.linear(norm(n + 'ln1', x), r.T)
        q, k, vv = (torch.einsum('bth,fdh->bftd', F.linear(z, cs[s.key(n + p)]), t) for p in ('q', 'k', 'v'))
        a = F.scaled_dot_product_attention(q, k, vv, is_causal=True, scale=1 / math.sqrt(32))
        latent = torch.einsum('bftd,fdh->bth', a, t)
        a = F.linear(F.linear(latent, cs[s.key(n + 'proj')]), r)
        with torch.no_grad():
            ref = dense_att(teacher.blocks[i], x.detach()) if teacher is not None else None
        x = x + record(f'{i}.attention', a, ref)
        states.append(x)
        a = proj(n + 'out', F.gelu(proj(n + 'fc', norm(n + 'ln2', x))))
        with torch.no_grad():
            ref = dense_ffn(teacher.blocks[i], x.detach()) if teacher is not None else None
        x = x + record(f'{i}.ffn', a, ref)
        states.append(x)
    feat = norm('ln', x)
    z = m.correction(proj('head', feat), feat)
    with torch.no_grad():
        ref = teacher.head(teacher.ln(x.detach())) if teacher is not None else None
    z = record('head', z, ref)
    return (z, states, local)

def relative_mse(a, b):
    return (a - b).square().mean() / b.square().mean().clamp_min(1e-06)

def geometry(a, b):
    a = F.normalize(a - a.mean(-2, keepdim=True), dim=-1, eps=1e-06)
    b = F.normalize(b - b.mean(-2, keepdim=True), dim=-1, eps=1e-06)
    return (a @ a.transpose(-1, -2) - b @ b.transpose(-1, -2)).square().mean()
from . import model as s
from .mathops import fixed_quant
