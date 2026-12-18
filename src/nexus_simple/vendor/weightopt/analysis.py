"""Local spectral audit + global sensitivity, no mutation of input model."""
import math
import torch
from torch.nn import functional as F
from .adapters import reference
from .model import NAMES
from .metrics import score

@torch.no_grad()
def spectral_audit(model,eps=1e-5):
    if not math.isfinite(eps) or eps<=0:raise ValueError('eps')
    m=reference(model);rows=[]
    for name in NAMES:
        w=m.get_submodule(name).weight;sig=torch.linalg.svdvals(w.double());energy=sig.square();total=energy.sum();norm=energy/(energy.mean().clamp_min(1e-30));cum=energy.cumsum(0);r99=int((cum<.99*total).sum())+1 if float(total)>0 else 0
        rows.append(dict(name=name,shape=list(w.shape),rank=int((sig>sig.max()*max(w.shape)*torch.finfo(w.dtype).eps).sum()),rank_energy99=r99,normalized_logdet=float(torch.log(norm+eps).sum()),frobenius=float(total.sqrt())))
    return rows

@torch.no_grad()
def local_sensitivity(model,dataset,relative_change=.01):
    if not 0<relative_change<1:raise ValueError('relative_change')
    m=reference(model);base=score(m,dataset);rows=[]
    for name in NAMES:
        w=m.get_submodule(name).weight;original=w.clone()
        try:
            w.mul_(1+relative_change);plus=score(m,dataset).ce;w.copy_(original*(1-relative_change));minus=score(m,dataset).ce
        finally:w.copy_(original)
        rows.append(dict(name=name,ce_base=base.ce,ce_plus=plus,ce_minus=minus,absolute_ce_change=max(abs(plus-base.ce),abs(minus-base.ce))))
    return sorted(rows,key=lambda a:a['absolute_ce_change'],reverse=True)

def suggest_profiles(model,target):
    """Finite heuristic rank allocation, not an optimality certificate.
    Prefer the known shared-basis family, then transfer rank budget using spectral energy.
    """
    from .contracts import Profile
    from .model import sides
    base=(48,32,28,32,16);caps=(128,128,255,255,64);roles=('R','H','F','E','P');ratio=math.sqrt(100./target.compression)
    rows=spectral_audit(model);groups={k:[] for k in roles}
    for r in rows:
        l,rr=sides(r['name'])
        for k in (l,rr):groups[k].append(r['rank_energy99']/min(r['shape']))
    scores=[sum(groups[k])/max(1,len(groups[k])) for k in roles];mean=sum(scores)/len(scores)
    def ranks(scale,adaptive=False):
        return tuple(max(1,min(cap,round(b*ratio*scale*(max(.8,min(1.2,1.+.4*(sc-mean))) if adaptive else 1.)))) for b,cap,sc in zip(base,caps,scores))
    rr=[ranks(1.),ranks(.90),ranks(1.02,True),ranks(.80,True)]
    return tuple(Profile(r,metric_rank=min(2,r[1])) for r in dict.fromkeys(rr))
