"""Dense model adapter; unknown architectures are rejected, never silently approximated."""
import copy
from pathlib import Path
import torch
from .model import LM, SplitLM

class UnsupportedModel(ValueError): pass

def reference(model):
    if type(model) not in (LM,SplitLM):raise UnsupportedModel('v1 supports weightopt.model.LM or SplitLM only (128/4/64/256)')
    if any(p.device.type!='cpu' for p in model.parameters()):raise UnsupportedModel('CPU model required')
    with torch.random.fork_rng(devices=[]):m=SplitLM()
    sd={}
    for k,v in model.state_dict().items():
        if '.qkv.weight' in k:
            for name,t in zip(('q','k','v'),v.chunk(3,dim=0)):sd[k.replace('qkv',name)]=t.detach().float().clone()
        else:sd[k]=v.detach().float().clone()
    try:m.load_state_dict(sd,strict=True)
    except RuntimeError as exc:raise UnsupportedModel('incompatible parameter shapes') from exc
    if not all(bool(torch.isfinite(p).all()) for p in m.parameters()):raise UnsupportedModel('nonfinite weights')
    return m.eval().requires_grad_(False)

def load_reference(path):
    p = Path(path)
    with torch.random.fork_rng(devices=[]):
        m = SplitLM()
        if p.suffix.lower() == '.safetensors':
            from safetensors.torch import load_file
            sd = load_file(str(p), device='cpu')
        else:
            sd = torch.load(p, map_location='cpu', weights_only=True)
        m.load_state_dict(sd, strict=True)
        return reference(m)
