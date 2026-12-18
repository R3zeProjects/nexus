"""Inference-only staging for immutable, eval-mode experts and streamed layers."""
import torch
from torch import nn


class ExpertMaster:
    def __init__(self, module):
        # Hold original CPU Parameter/Buffer objects; never call .to() on the master.
        self.slots = []
        for m in module.modules():
            for is_param, table in ((True,m._parameters),(False,m._buffers)):
                for key,t in table.items():
                    if t is not None:
                        self.slots.append((table,key,t,is_param))

    def stage(self, device):
        staged = {}
        for table,key,t,param in self.slots:
            ident = (id(t),param)
            if ident not in staged:
                v = t.detach().to(device,non_blocking=True)
                staged[ident] = nn.Parameter(v,requires_grad=False) if param else v
            table[key] = staged[ident]

    def restore(self):
        for table,key,t,_ in self.slots:
            table[key] = t


def routed(cache, layer, ids):
    stream = cache._expert_stream
    if stream is None:
        for eid in ids:
            yield eid,cache.get_expert(layer,int(eid))
        return
    main = torch.cuda.current_stream(cache.device)
    pending = None
    try:
        for i,eid in enumerate(ids):
            if pending is None:
                mod = cache.get_expert(layer,int(eid))
            else:
                mod,event = pending
                main.wait_event(event)
                for t in (*mod.parameters(),*mod.buffers()):
                    if t.is_cuda:
                        t.record_stream(main)
                pending = None
            if i+1<len(ids):
                key = (layer,int(ids[i+1]))
                master = cache._masters.get(key)
                if master is not None and key not in cache._gpu_cache:
                    size = cache._master_bytes[key]
                    # Never evict the expert about to compute in order to prefetch.
                    if cache._used_bytes+size <= cache.max_vram_bytes:
                        with torch.cuda.stream(stream):
                            nxt = cache.get_expert(*key)
                            event = torch.cuda.Event()
                            event.record(stream)
                        pending = (nxt,event)
            yield eid,mod
    finally:
        if pending is not None:
            main.wait_event(pending[1])
            for t in (*pending[0].parameters(),*pending[0].buffers()):
                if t.is_cuda:
                    t.record_stream(main)


class LayerSlots:
    """One reusable device-side Parameter handle per leaf, without retaining device weights."""
    def __init__(self):
        self.host = {}
        self.gpu = {}
        self.park = {}

    def bind(self, key, t):
        if t.is_cuda:
            handle = self.gpu.get(key)
            if handle is None:
                handle = self.gpu[key] = nn.Parameter(t,requires_grad=False)
                if (t.device,t.dtype) not in self.park:
                    self.park[t.device,t.dtype] = torch.empty(0,device=t.device,dtype=t.dtype)
            else:
                handle.data = t
            return handle
        handle = self.gpu.get(key)
        if handle is not None and handle.numel():
            handle.data = self.park[(handle.device,handle.dtype)]
        old = self.host.get(key)
        if old is None or old[0] is not t:
            old = self.host[key] = (t,nn.Parameter(t,requires_grad=False))
        return old[1]


class PackedBudget:
    """Retain only known weight-derived caches, never activation or arbitrary module state."""
    def __init__(self, limit):
        self.limit = limit
        self.used = 0
        self.entries = {}

    def save(self, module):
        from .packed_layers import PackedLinear
        if type(module) is not PackedLinear or module.training or not self.limit:
            return
        state = {k:v for k,v in vars(module).items() if k.startswith('_cached_') or k=='_fast_path'}
        tensors = [v for v in state.values() if isinstance(v,torch.Tensor) and v.is_cuda]
        if not tensors:
            return
        # Count entire backing storages, including aliased transposes/views.
        storages = {v.untyped_storage().data_ptr():v.untyped_storage().nbytes() for v in tensors}
        size = sum(storages.values())
        if size > self.limit-self.used:
            return
        event = torch.cuda.Event()
        event.record(torch.cuda.current_stream(tensors[0].device))
        self.entries[module] = state,size,event
        self.used += size

    def restore(self, modules, device):
        stream = torch.cuda.current_stream(device)
        for m in modules:
            cached = self.entries.pop(m,None)
            if cached is not None:
                state,size,event = cached
                self.used -= size
                stream.wait_event(event)
                for k,v in state.items():
                    if isinstance(v,torch.Tensor) and v.is_cuda:
                        v.record_stream(stream)
                    setattr(m,k,v)
