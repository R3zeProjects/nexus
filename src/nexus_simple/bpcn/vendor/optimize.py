"""ACC v0.7: reference-equivalent batching and learned isolated operators.
Arithmetic/rule labels enter training loss only; no hardcoded rule in forward.
"""
import argparse, concurrent.futures as cf, json, platform, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from compute import ComputeBrain, counts, intermediate
from brain import get_data, loss, evaluate
from benchmark import init

class Transition(nn.Module):
    """Learned full-rank transitions selected by observed operator symbol."""
    def __init__(self,d):
        super().__init__()
        self.start=nn.Linear(5,d)
        self.ops=nn.Parameter(torch.empty(3,d,d))
        self.bias=nn.Parameter(torch.zeros(3,d))
        for w in self.ops: nn.init.orthogonal_(w,gain=1.4)
    def prepare(self,c):
        return self.start(c[:,:,:5]).tanh(),c[:,:,5:8]
    def trajectory(self,c):
        # Compact the event sequence. No operation is evaluated on idle ticks.
        b,t,_=c.shape;initial,op=self.prepare(c)
        mask=(c[:,:,8]>0)|(c[:,:,9]>0)
        times=torch.arange(t,device=c.device).expand(b,t)
        count=mask.long().cumsum(1)
        k=int(count[:,-1].max())
        idx=torch.where(mask,times,t).sort(1).values[:,:k]
        prev=c.new_zeros(b,self.start.out_features);states=[prev]
        for i in range(k):
            valid=idx[:,i]<t;pos=idx[:,i].clamp_max(t-1);row=torch.arange(b,device=c.device)
            work=self.step(prev,initial[row,pos],op[row,pos],c[row,pos,9:10]>0)
            prev=prev+valid[:,None]*(work-prev);states.append(prev)
        return torch.stack(states,1).gather(1,count[:,:,None].expand(-1,-1,prev.shape[-1]))
    def step(self,prev,initial,op,init):
        candidates=F.linear(prev,self.ops.flatten(0,1),self.bias.flatten()).reshape(prev.shape[0],3,-1)
        changed=(candidates*op.unsqueeze(-1)).sum(1).tanh()
        return torch.where(init,initial,changed)

class FastACC(ComputeBrain):
    def __init__(self,n,seed,variant):
        super().__init__(24,n,'own',seed)
        self.optimization=variant
        if variant in ('operator','event'):
            d=self.ranges[1][1]-self.ranges[1][0]
            self.cells[1]=Transition(d)
    def forward(self,x,steps=False):
        b,t,_=x.shape;h=x.new_zeros(b,self.n);m=torch.zeros_like(h);w=self.w*self.mask
        u=F.linear(x,self.input.weight*self.input_route,self.input.bias)
        gw=self.write(x);gr=self.role(x)
        key=F.normalize(self.key(x),dim=-1,eps=1e-6);val=torch.tanh(self.value(x));gate=self.mem_gate(x)+5.*x[:,:,8:9]-5.*(1.-x[:,:,8:9]);mem=x.new_zeros(b,self.dk,self.dv)
        aux=x.new_zeros(());h0,h1=self.hip;b0,b1=self.bg;c0,c1=self.cb
        prepared=[]
        for q,(a,end,i0,i1) in enumerate(self.ranges):
            c=x[:,:,i0:i1];cell=self.cells[q]
            if isinstance(cell,Transition):prepared.append(cell.trajectory(c) if self.optimization=='event' else cell.prepare(c))
            else:prepared.append((cell.inp(c),cell.selector(c).softmax(-1),F.linear(c,cell.gate.weight[:,:c.shape[-1]],cell.gate.bias),cell.gate.weight[:,c.shape[-1]:]))
        states=[]
        for j in range(t):
            drive=u[:,j]+F.linear(h,w)+.5*m
            k=key[:,j];g=torch.sigmoid(gate[:,j]+self.bg_gate(h[:,b0:b1]));old=torch.bmm(k[:,None,:],mem).squeeze(1)
            mem=self.fast_decay*mem+g[:,:,None]*k[:,:,None]*(val[:,j]-old)[:,None,:]
            drive=drive+F.pad(self.read(old),(h0,self.n-h1))
            if j>0:
                err=x[:,j]-self.prediction(h[:,c0:c1]);aux=aux+err.square().mean();drive=drive+F.pad(self.correction(err),(c0,self.n-c1))
            z=.25*h+.75*torch.tanh(drive);gg=torch.sigmoid(gw[:,j]+self.write_h*h+self.write_m*m);r=torch.sigmoid(gr[:,j]+self.role_h*h+self.role_m*m)
            mnew=(1-gg)*m+gg*z;hnew=r*z+(1-r)*mnew
            parts=[];mp=[];last=0
            for q,(a,end,i0,i1) in enumerate(self.ranges):
                event=x[:,j,11:12] if q==0 else torch.maximum(x[:,j,21:22],x[:,j,22:23]);prev=h[:,a:end];cell=self.cells[q]
                if isinstance(cell,Transition):
                    if self.optimization=='event':work=prepared[q][:,j]
                    else:
                        initial,op=prepared[q];work=cell.step(prev,initial[:,j],op[:,j],x[:,j,22:23]>0)
                else:
                    inp,weights,gate0,gh=prepared[q]
                    delta=(cell.up(cell.down(prev)).reshape(b,cell.experts,cell.d)*weights[:,j,:,None]).sum(1)
                    candidate=torch.tanh(inp[:,j]+delta+drive[:,a:end]);g=torch.sigmoid(gate0[:,j]+F.linear(prev,gh))
                    work=prev+g*(candidate-prev)
                memory=(1-gg[:,a:end])*m[:,a:end]+gg[:,a:end]*work
                parts.extend((hnew[:,last:a],work if isinstance(cell,Transition) and self.optimization=='event' else prev+event*(work-prev)));mp.extend((mnew[:,last:a],m[:,a:end]+event*(memory-m[:,a:end])));last=end
            h=torch.cat((*parts,hnew[:,last:]),1);m=torch.cat((*mp,mnew[:,last:]),1)
            if steps:states.append(h)
        self.aux=aux/max(1,t-1)
        if not steps:return self.logits(h)
        hs=torch.stack(states,1)
        return torch.cat((self.output(hs),*(head(hs[:,:,a:z]) for head,(a,z,_,_) in zip(self.heads,self.ranges))),-1)

def stress_data(n,seed,length,ops):
    """Same task distribution but additional meaningful rule operations."""
    x,y=get_data('triple',n,seed,length);rng=np.random.default_rng(seed+900123)
    x[:,:,21]=0
    v=x[:,0,13:18].argmax(1).numpy().copy()
    for j in range(n):
        for k in sorted(rng.choice(np.arange(1,length-1),ops,replace=False)):
            x[j,k,21]=1;op=int(x[j,k,18:21].argmax());a=v[j]
            v[j]=(a+1)%5 if op==0 else (2*a)%5 if op==1 else (1-a)%5
    y[:,2]=torch.from_numpy(v);intermediate(x,y)
    return x,y

def verify():
    init();torch.manual_seed(17);ref=ComputeBrain(24,256,'own',17);fast=FastACC(256,17,'fast');fast.load_state_dict(ref.state_dict());x,y=get_data('triple',16,7001,24)
    p=ref(x,steps=True);q=fast(x,steps=True);assert torch.allclose(p,q,atol=2e-6,rtol=1e-5);a=loss(p[:,-1],y,'triple')+.05*ref.aux;b=loss(q[:,-1],y,'triple')+.05*fast.aux;a.backward();b.backward()
    errors=[]
    for (name,v),(name2,w) in zip(ref.named_parameters(),fast.named_parameters()):
        assert name==name2
        if v.grad is None:assert w.grad is None;continue
        assert torch.allclose(v.grad,w.grad,atol=2e-6,rtol=2e-4),name
        errors.append(float((v.grad-w.grad).abs().max()))
    print('Equivalent fast path max logit error',float((p-q).detach().abs().max()),'max grad error',max(errors),flush=True)
    for kind in ('fast','operator'):
        m=FastACC(256,22,kind);p=m(x,steps=True);assert torch.allclose(p[:,-1],m(x),atol=2e-6,rtol=1e-5)
        for sl,marker in ((slice(4,11),x[:,1:,11]>0),(slice(11,16),(x[:,1:,21]+x[:,1:,22])>0)):
            assert torch.equal(p[:,1:,sl][~marker],p[:,:-1,sl][~marker])
        loss(p[:,-1],y,'triple').backward();assert all(p.grad is None or torch.isfinite(p.grad).all() for p in m.parameters());m.check(.2)
    for l,o in [(48,8),(96,16)]:stress_data(16,21,l,o)
    print('PASS: forward/backward equivalence, state hold, labels, finite gradients, edge quotas',flush=True)

def run(spec):
    kind,seed,n,epochs,train_n=spec;torch.manual_seed(seed)
    model=ComputeBrain(24,n,'own',seed) if kind=='reference' else FastACC(n,seed,kind)
    x,y=get_data('triple',train_n,41001,24);s,r=intermediate(x,y)
    tests={str(l):get_data('triple',768,51000+l,l) for l in (24,48,96)}
    tests.update({'48_8ops':stress_data(768,95048,48,8),'96_16ops':stress_data(768,95096,96,16)})
    opt=torch.optim.Adam(model.parameters(),lr=.003);order=torch.Generator().manual_seed(seed+999);hist=[];start=time.process_time()
    for ep in range(epochs):
        model.train();total=0.
        for idx in torch.randperm(len(x),generator=order).split(128):
            opt.zero_grad(set_to_none=True);xx=x[idx];p=model(xx,steps=True)
            sm=xx[:,:,11]>0;rm=(xx[:,:,21]+xx[:,:,22])>0
            l=loss(p[:,-1],y[idx],'triple')+.25*(F.cross_entropy(p[:,:,4:11][sm],s[idx][sm])+F.cross_entropy(p[:,:,11:][rm],r[idx][rm]))+.05*model.aux
            assert torch.isfinite(l);l.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step();model.project();total+=float(l.detach())*len(idx)
        hist.append(total/len(x))
    sec=time.process_time()-start;metrics={k:evaluate(model,*d,'triple') for k,d in tests.items()};alloc,active=counts(model)
    with torch.no_grad():
        batch=tests['24'][0][:128]
        for _ in range(2):model(batch)
        ts=[]
        for _ in range(8):
            st=time.process_time();model(batch);ts.append((time.process_time()-st)*1000)
    model.check(.2)
    return dict(kind=kind,seed=seed,n=n,epochs=epochs,train_n=train_n,active=active,allocated=alloc,cpu_s=sec,inference_ms=float(np.median(ts)),metrics=metrics,history=hist)

def main():
    p=argparse.ArgumentParser();p.add_argument('--modes',nargs='+',choices=['reference','fast','operator','event'],default=['reference','fast','operator']);p.add_argument('--seeds',nargs='+',type=int,default=[11,22]);p.add_argument('--n',type=int,default=256);p.add_argument('--epochs',type=int,default=20);p.add_argument('--train-n',type=int,default=1024);p.add_argument('--workers',type=int,default=4);p.add_argument('--out',type=Path,default=Path('results.json'));args=p.parse_args();verify();specs=[(m,s,args.n,args.epochs,args.train_n) for m in args.modes for s in args.seeds];rows=[]
    with cf.ProcessPoolExecutor(max_workers=args.workers,initializer=init) as pool:
        for f in cf.as_completed([pool.submit(run,s) for s in specs]):
            z=f.result();rows.append(z);print(len(rows),len(specs),z['kind'],z['seed'],[(k,round(v['recall']*100,2),round(v['sum']*100,2),round(v['rule']*100,2),round(v['accuracy']*100,2)) for k,v in z['metrics'].items()],round(z['cpu_s'],2),round(z['inference_ms'],2),flush=True)
            tmp=args.out.with_suffix('.tmp');tmp.write_text(json.dumps(dict(environment=dict(torch=torch.__version__,python=platform.python_version(),threads=1),config=vars(args)|{'out':str(args.out)},expected=len(specs),results=rows),indent=2));tmp.replace(args.out)
if __name__=='__main__':main()
