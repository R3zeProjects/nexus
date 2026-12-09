"""BPCN-Dev: CPU reference experiment in structural developmental training.
Reduced differentiable surrogate, not HH or full BPCN biophysics.
"""
import argparse, json, math, platform, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

VARIANTS = ('dense', 'dense_budget', 'static', 'develop', 'state_static', 'state_develop', 'gru_budget')

def delay_data(n, seed, length=20):
    r=np.random.default_rng(seed)
    y=r.integers(0,4,n)
    x=r.normal(0,.6,(n,length,4)).astype(np.float32)
    x[:,:,3]=0
    x[:,0,0]=2*(y//2)-1; x[:,1,1]=2*(y%2)-1
    x[:,:2,3]=1
    return torch.from_numpy(x),torch.tensor(y,dtype=torch.long)

def data(task):
    if task == 'digits':
        from sklearn.datasets import load_digits
        from sklearn.model_selection import train_test_split
        d = load_digits()
        x = torch.tensor(d.images / 16., dtype=torch.float32)
        y = torch.tensor(d.target, dtype=torch.long)
        tr, te = train_test_split(np.arange(len(y)), test_size=.25, random_state=2026, stratify=y.numpy())
        return (x[tr], y[tr]), (x[te], y[te]), 8, 10
    if task == 'delay':
        return delay_data(2048,720),delay_data(1024,721),4,4
    raise ValueError(task)

def budget(epoch, epochs):
    t = epoch / (epochs - 1)
    if t < .35:
        return .10 + .20 * t / .35
    if t < .75:
        return .30 - .10 * (t - .35) / .40
    return .20

class Recurrent(nn.Module):
    def __init__(self, inputs, n, outputs, variant, seed):
        super().__init__()
        self.n, self.variant = n, variant
        self.dynamic = variant in ('develop', 'state_develop')
        self.stateful = variant in ('state_static', 'state_develop')
        self.sparse = variant not in ('dense', 'dense_budget')
        self.rng = torch.Generator().manual_seed(seed + 7000)
        self.input = nn.Linear(inputs, n)
        self.output = nn.Linear(n, outputs)
        self.w = nn.Parameter(torch.empty(n, n))
        nn.init.orthogonal_(self.w, gain=1.)
        group = torch.arange(n) * 4 // n
        allowed = ~torch.eye(n, dtype=torch.bool)
        self.register_buffer('local', (group[:,None] == group[None,:]) & allowed)
        self.register_buffer('far', (group[:,None] != group[None,:]) & allowed)
        self.register_buffer('mask', allowed.clone())
        self.register_buffer('protected', torch.zeros_like(allowed))
        if self.sparse:
            # Directed local cycle: at least one recurrent input/output per unit.
            for g in range(4):
                nodes = torch.where(group == g)[0]
                self.protected[nodes, nodes.roll(1)] = True
            self.mask.copy_(self.protected)
            self.resize_initial(.10 if self.dynamic else .20)
        self.register_buffer('beta', torch.exp(torch.linspace(math.log(.025), math.log(.25), n)))
        self.register_buffer('activity', torch.ones(n))
        self.effective = None
        self.changes = []
        with torch.no_grad():
            fan = self.mask.sum(dim=1).clamp(min=1).float()
            self.w.mul_(torch.sqrt(n / fan)[:,None]); self.w.mul_(self.mask)

    def quotas(self, density):
        total = round(density * (self.n * (self.n - 1)))
        near = round(.7 * total)
        if near < int(self.protected.sum()) or near > int(self.local.sum()) or total-near > int(self.far.sum()):
            raise ValueError('infeasible local/far budget')
        return near, total-near

    @torch.no_grad()
    def resize_initial(self, density):
        for region, target in zip((self.local, self.far), self.quotas(density)):
            pool = torch.where((region & ~self.mask).flatten())[0]
            k = target - int((region & self.mask).sum())
            pick = pool[torch.randperm(len(pool), generator=self.rng)[:k]]
            self.mask.flatten()[pick] = True

    def forward(self, x, capture=False):
        h = x.new_zeros(x.shape[0], self.n)
        s = torch.zeros_like(h) if self.stateful else None
        w = self.w * self.mask
        if capture:
            w.retain_grad(); self.effective = w
        u = self.input(x)
        activity = torch.zeros_like(self.activity) if capture else None
        for t in range(x.shape[1]):
            a = u[:,t] + F.linear(h, w)
            if self.stateful:
                a = a + .50*s
                h = .25*h + .75*torch.tanh(a)
                s = (1-self.beta)*s + self.beta*h
            else:
                h = torch.tanh(a)
            if capture:
                activity += h.detach().square().mean(0)
        if capture:
            self.activity.mul_(.9).add_(.1*(activity/x.shape[1]).sqrt())
        return self.output(h)

    @torch.no_grad()
    def develop(self, density, turnover, opt):
        grad = self.effective.grad.detach().abs()
        assert torch.isfinite(grad).all()
        old = self.mask.clone()
        utility = self.w.abs() * self.activity.clamp_min(.01)[None,:]
        for region, target in zip((self.local, self.far), self.quotas(density)):
            current = int((old & region).sum())
            eligible = torch.where((old & region & ~self.protected).flatten())[0]
            dormant = torch.where((~old & region).flatten())[0]
            required_drop = max(0,current-target)
            extra = max(0,min(round(turnover*min(current,target)),len(eligible)-required_drop,len(dormant)-max(0,target-current)))
            drop = required_drop+extra; grow = target-current+drop
            if drop:
                ids = eligible[torch.topk(utility.flatten()[eligible],drop,largest=False).indices]
                self.mask.flatten()[ids] = False
            if grow:
                ids = dormant[torch.topk(grad.flatten()[dormant],grow).indices]
                self.mask.flatten()[ids] = True
        changed = old ^ self.mask
        self.w[changed] = 0.
        for v in opt.state.get(self.w,{}).values():
            if isinstance(v,torch.Tensor) and v.shape == self.w.shape:
                v[changed] = 0.
        self.check(density)
        self.changes.append({'born':int((self.mask&~old).sum()),'removed':int((old&~self.mask).sum()),'active':int(self.mask.sum())})

    @torch.no_grad()
    def check(self,density):
        assert not bool(torch.diag(self.mask).any())
        assert bool(self.mask.any(0).all() and self.mask.any(1).all())
        if self.sparse:
            assert (int((self.mask&self.local).sum()),int((self.mask&self.far).sum())) == self.quotas(density)
            assert bool(self.mask[self.protected].all())
        assert bool((self.w[~self.mask]==0).all())

def evaluate(m,x,y):
    m.eval()
    with torch.no_grad():
        pred=torch.cat([m(chunk) for chunk in x.split(256)])
        return (pred.argmax(1)==y).float().mean().item(), F.cross_entropy(pred,y).item()

def dense_width(n,inputs,outputs):
    target=round(.20*n*(n-1))+n*(inputs+outputs+1)+outputs
    return min(range(4,n+1),key=lambda k:abs(k*(k-1)+k*(inputs+outputs+1)+outputs-target))

class GRUBaseline(nn.Module):
    def __init__(self,inputs,n,outputs):
        super().__init__(); self.rnn=nn.GRU(inputs,n,batch_first=True); self.output=nn.Linear(n,outputs)
    def forward(self,x):
        y,_=self.rnn(x); return self.output(y[:,-1])

def stress(m,task):
    if task!='delay':return {}
    return {str(t):evaluate(m,*delay_data(1024,721+t,t))[0] for t in (40,80)}

def train_gru(task,n,epochs,seed):
    (x,y),(xt,yt),inputs,outputs=data(task)
    target=round(.20*n*(n-1))+n*(inputs+outputs+1)+outputs
    width=min(range(1,n+1),key=lambda k:abs(3*k*(inputs+k)+6*k+outputs*k+outputs-target))
    torch.manual_seed(seed); m=GRUBaseline(inputs,width,outputs)
    opt=torch.optim.Adam(m.parameters(),lr=.003); order=torch.Generator().manual_seed(seed+999)
    start=time.perf_counter(); hist=[];steps=0
    for epoch in range(epochs):
        m.train()
        for idx in torch.randperm(len(y),generator=order).split(128):
            opt.zero_grad(set_to_none=True); loss=F.cross_entropy(m(x[idx]),y[idx]); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step();steps+=1
        hist.append({'epoch':epoch+1,'train_last_batch_loss':loss.item()})
    train_sec=time.perf_counter()-start
    acc,test_loss=evaluate(m,xt,yt);tr_acc,tr_loss=evaluate(m,x,y)
    with torch.no_grad():
        batch=xt[:128]
        for _ in range(5):m(batch)
        start=time.perf_counter()
        for _ in range(50):m(batch)
        inference_ms=(time.perf_counter()-start)/50*1000
    params=sum(p.numel() for p in m.parameters())
    return {'task':task,'variant':'gru_budget','seed':seed,'neurons':width,'accuracy':acc,'test_loss':test_loss,'train_accuracy':tr_acc,'train_loss':tr_loss,
            'active_recurrent':3*width*width,'local_recurrent':None,'far_recurrent':None,'active_trainable':params,'allocated_trainable':params,
            'mean_active_recurrent':3*width*width,'active_forward_macs':len(y)*epochs*(x.shape[1]*3*width*(inputs+width)+outputs*width),
            'train_seconds':train_sec,'batch128_inference_ms':inference_ms,'steps':steps,'new_final_edges':0,'births':0,'deletions':0,'history':hist,'changes':[], 'stress_accuracy':stress(m,task)}

def train(task,variant,n,epochs,seed):
    if variant=='gru_budget':return train_gru(task,n,epochs,seed)
    (x,y),(xt,yt),inputs,outputs=data(task)
    torch.manual_seed(seed)
    width=dense_width(n,inputs,outputs) if variant=='dense_budget' else n
    m=Recurrent(inputs,width,outputs,variant,seed)
    opt=torch.optim.Adam(m.parameters(),lr=.003)
    order=torch.Generator().manual_seed(seed+999)
    init=m.mask.clone(); hist=[]; cumulative_edges=0; cumulative_macs=0; steps=0; train_sec=0.
    for epoch in range(epochs):
        start=time.perf_counter(); m.train()
        indices=torch.randperm(len(y),generator=order).split(128)
        e=int(m.mask.sum()); cumulative_edges+=e
        for k,idx in enumerate(indices):
            opt.zero_grad(set_to_none=True)
            capture=m.dynamic and k==len(indices)-1 and epoch+1<epochs and epoch/(epochs-1)<.75
            pred=m(x[idx],capture=capture); loss=F.cross_entropy(pred,y[idx]); loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(),1.); opt.step()
            with torch.no_grad(): m.w.mul_(m.mask)
            if capture:
                t=(epoch+1)/(epochs-1); turn=.12*max(0.,1-t/.75)
                m.develop(budget(epoch+1,epochs),turn,opt); m.effective=None
            cumulative_macs+=len(idx)*(x.shape[1]*(e+inputs*width)+outputs*width)
            steps+=1
        train_sec+=time.perf_counter()-start
        hist.append({'epoch':epoch+1,'active_before':e,'active_after':int(m.mask.sum()),'train_last_batch_loss':loss.item()})
    m.check(.20)
    acc,test_loss=evaluate(m,xt,yt); tr_acc,tr_loss=evaluate(m,x,y)
    with torch.no_grad():
        batch=xt[:128]
        for _ in range(5): m(batch)
        start=time.perf_counter()
        for _ in range(50): m(batch)
        inference_ms=(time.perf_counter()-start)/50*1000
    active=int(m.mask.sum()); local=int((m.mask&m.local).sum())
    return {'task':task,'variant':variant,'seed':seed,'neurons':width,'accuracy':acc,'test_loss':test_loss,'train_accuracy':tr_acc,'train_loss':tr_loss,
            'active_recurrent':active,'local_recurrent':local,'far_recurrent':active-local,
            'active_trainable':active+sum(p.numel() for name,p in m.named_parameters() if name!='w'),
            'allocated_trainable':sum(p.numel() for p in m.parameters()),'mean_active_recurrent':cumulative_edges/epochs,
            'active_forward_macs':cumulative_macs,'train_seconds':train_sec,'batch128_inference_ms':inference_ms,'steps':steps,
            'new_final_edges':int((m.mask&~init).sum()),'births':sum(c['born'] for c in m.changes),'deletions':sum(c['removed'] for c in m.changes),'history':hist,'changes':m.changes,'stress_accuracy':stress(m,task)}

def main():
    p=argparse.ArgumentParser();p.add_argument('--neurons',type=int,default=64);p.add_argument('--epochs',type=int,default=24);p.add_argument('--seeds',type=int,nargs='+',default=[11,22,33]);p.add_argument('--tasks',nargs='+',choices=['digits','delay'],default=['digits','delay']);p.add_argument('--variants',nargs='+',choices=VARIANTS,default=list(VARIANTS));p.add_argument('--out',type=Path,default=Path(__file__).with_name('results.json'));args=p.parse_args()
    if args.neurons<32 or args.neurons%4 or args.epochs<8:p.error('neurons >=32 and divisible by 4; epochs>=8')
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    results=[]
    for task in args.tasks:
        for seed in args.seeds:
            for variant in args.variants:
                r=train(task,variant,args.neurons,args.epochs,seed);results.append(r)
                print(task,seed,variant,round(r['accuracy']*100,2),round(r['train_seconds'],2),r['active_recurrent'],r['births'],flush=True)
                args.out.write_text(json.dumps({'config':vars(args)|{'out':str(args.out)},'environment':{'torch':torch.__version__,'python':platform.python_version(),'platform':platform.platform(),'threads':1},'results':results},indent=2))

if __name__=='__main__':main()
