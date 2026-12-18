"""BPCN v0.6: learnable computational bank and GRU hybrid.
Static topology; arithmetic labels only enter the training objective.
"""
import argparse, json, time, platform, concurrent.futures as cf
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from brain import Brain, get_data, objectives, loss, evaluate
from benchmark import init
MODES=('v05','routed','own','hybrid','gru')

class OwnCell(nn.Module):
    """Learned input-conditioned low-rank transitions. No arithmetic hardcoded."""
    def __init__(self,d,i,rank=12,experts=4):
        super().__init__();self.rank=rank;self.experts=experts;self.d=d
        self.inp=nn.Linear(i,d);self.down=nn.Linear(d,rank,bias=False)
        self.selector=nn.Linear(i,experts);self.up=nn.Linear(rank,experts*d,bias=False)
        nn.init.normal_(self.up.weight,std=.15)
        self.gate=nn.Linear(i+d,d);nn.init.constant_(self.gate.bias,1.)
    def forward(self,c,h,drive):
        weights=self.selector(c).softmax(-1)
        delta=(self.up(self.down(h)).reshape(-1,self.experts,self.d)*weights[:,:,None]).sum(1)
        candidate=torch.tanh(self.inp(c)+delta+drive)
        g=torch.sigmoid(self.gate(torch.cat((c,h),1)))
        return h+g*(candidate-h)

class ComputeBrain(Brain):
    def __init__(self,i,n,mode,seed):
        super().__init__(i,n,sum(objectives('triple')),'predict',seed,16)
        self.variant=mode
        ids=torch.where(self.group==1)[0];a=int(ids[0]);b=int(ids[-1])+1;mid=(a+b)//2
        self.ranges=[(a,mid,10,13),(mid,b,13,24)]
        if mode!='v05':
            self.output=nn.Linear(n,4)
            self.heads=nn.ModuleList(nn.Linear(z-a,classes) for (a,z,_,_),classes in zip(self.ranges,(7,5)))
        if mode=='own':self.cells=nn.ModuleList(OwnCell(z-a,j-i) for a,z,i,j in self.ranges)
        elif mode=='hybrid':self.cells=nn.ModuleList(nn.GRUCell((j-i)+(z-a),z-a) for a,z,i,j in self.ranges)
        route=torch.ones(n,i)
        if mode!='v05':
            for a,z,i0,j in self.ranges:
                route[a:z,:]=0;route[a:z,i0:j]=1
        self.register_buffer('input_route',route)
    def logits(self,h):
        if self.variant=='v05':return self.output(h)
        return torch.cat((self.output(h),*(head(h[:,a:z]) for head,(a,z,_,_) in zip(self.heads,self.ranges))),1)
    def forward(self,x,steps=False):
        b,t,_=x.shape;h=x.new_zeros(b,self.n);m=torch.zeros_like(h);w=self.w*self.mask
        u=F.linear(x,self.input.weight*self.input_route,self.input.bias);gw=self.write(x);gr=self.role(x)
        key=F.normalize(self.key(x),dim=-1,eps=1e-6);val=torch.tanh(self.value(x));gate=self.mem_gate(x)+5.*x[:,:,8:9]-5.*(1.-x[:,:,8:9]);mem=x.new_zeros(b,self.dk,self.dv)
        aux=x.new_zeros(());h0,h1=self.hip;b0,b1=self.bg;c0,c1=self.cb;out=[]
        for j in range(t):
            drive=u[:,j]+F.linear(h,w)+.5*m
            k=key[:,j];g=torch.sigmoid(gate[:,j]+self.bg_gate(h[:,b0:b1]));old=torch.bmm(k[:,None,:],mem).squeeze(1)
            mem=self.fast_decay*mem+g[:,:,None]*k[:,:,None]*(val[:,j]-old)[:,None,:]
            drive=drive+F.pad(self.read(old),(h0,self.n-h1))
            if j>0:
                err=x[:,j]-self.prediction(h[:,c0:c1]);aux=aux+err.square().mean();drive=drive+F.pad(self.correction(err),(c0,self.n-c1))
            z=.25*h+.75*torch.tanh(drive);gg=torch.sigmoid(gw[:,j]+self.write_h*h+self.write_m*m);r=torch.sigmoid(gr[:,j]+self.role_h*h+self.role_m*m)
            mnew=(1-gg)*m+gg*z;hnew=r*z+(1-r)*mnew
            if self.variant!='v05':
                parts=[];m_parts=[];last=0
                for q,(a,end,i0,i1) in enumerate(self.ranges):
                    # Existing input markers specify events, not answers.
                    event=x[:,j,11:12] if q==0 else torch.maximum(x[:,j,21:22],x[:,j,22:23])
                    prev=h[:,a:end];c=x[:,j,i0:i1]
                    if self.variant=='routed':work=hnew[:,a:end];memory=mnew[:,a:end]
                    elif self.variant=='own':
                        work=self.cells[q](c,prev,drive[:,a:end]);memory=(1-gg[:,a:end])*m[:,a:end]+gg[:,a:end]*work
                    else:
                        work=self.cells[q](torch.cat((c,drive[:,a:end]),1),prev);memory=(1-gg[:,a:end])*m[:,a:end]+gg[:,a:end]*work
                    parts.extend((hnew[:,last:a],prev+event*(work-prev)))
                    m_parts.extend((mnew[:,last:a],m[:,a:end]+event*(memory-m[:,a:end])));last=end
                hnew=torch.cat((*parts,hnew[:,last:]),1);mnew=torch.cat((*m_parts,mnew[:,last:]),1)
            h,m=hnew,mnew
            if steps:out.append(self.logits(h))
        self.aux=aux/max(1,t-1)
        return torch.stack(out,1) if steps else self.logits(h)

class GRU(nn.Module):
    def __init__(self,i,n,o):
        super().__init__();self.rnn=nn.GRU(i,n,batch_first=True);self.output=nn.Linear(n,o)
    def forward(self,x,steps=False):
        h=self.rnn(x)[0];return self.output(h if steps else h[:,-1])

def intermediate(x,y):
    # Labels from training sequences only. Plus count equals final sum class.
    sum_t=((x[:,:,10]>0)&(x[:,:,11]>0)).long().cumsum(1)
    v=x[:,0,13:18].argmax(1);vs=[]
    for j in range(x.shape[1]):
        op=x[:,j,18:21].argmax(1);new=torch.where(op==0,(v+1)%5,torch.where(op==1,2*v%5,(1-v)%5))
        v=torch.where(x[:,j,21]>0,new,v);vs.append(v)
    rule_t=torch.stack(vs,1)
    assert torch.equal(sum_t[:,-1],y[:,1]) and torch.equal(rule_t[:,-1],y[:,2])
    return sum_t,rule_t

def counts(m):
    alloc=sum(p.numel() for p in m.parameters());active=alloc
    if isinstance(m,ComputeBrain):
        active+=int(m.mask.sum())-m.w.numel()-int((m.input_route==0).sum())
        # Work-role gate is not used by substituted FPN cells.
        if m.variant in ('own','hybrid'):active-=sum(z-a for a,z,_,_ in m.ranges)*(m.role.in_features+3)
    return alloc,active

def run(spec):
    mode,seed,n,epochs,train_n,alpha=spec;torch.manual_seed(seed)
    x,y=get_data('triple',train_n,41001,24);s,r=intermediate(x,y)
    tests={l:get_data('triple',768,51000+l,l) for l in (24,48,96)}
    if mode=='gru':
        target=counts(ComputeBrain(24,n,'hybrid',seed))[1];torch.manual_seed(seed)
        width=min(range(1,n+1),key=lambda k:abs(3*k*(24+k)+6*k+16*k+16-target));model=GRU(24,width,16)
    else:width=n;model=ComputeBrain(24,n,mode,seed)
    opt=torch.optim.Adam(model.parameters(),lr=.003);order=torch.Generator().manual_seed(seed+999);hist=[]
    start=time.process_time()
    for ep in range(epochs):
        model.train();total=0.
        for idx in torch.randperm(len(x),generator=order).split(128):
            opt.zero_grad(set_to_none=True);xx=x[idx];p=model(xx,steps=alpha>0)
            l=loss(p[:,-1] if alpha>0 else p,y[idx],'triple')
            if alpha>0:
                sm=xx[:,:,11]>0;rm=(xx[:,:,21]+xx[:,:,22])>0
                l=l+alpha*.5*(F.cross_entropy(p[:,:,4:11][sm],s[idx][sm])+F.cross_entropy(p[:,:,11:][rm],r[idx][rm]))
            if isinstance(model,ComputeBrain):l=l+.05*model.aux
            assert torch.isfinite(l);l.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
            if isinstance(model,ComputeBrain):model.project()
            total+=float(l.detach())*len(idx)
        hist.append(total/len(x))
    sec=time.process_time()-start;metrics={str(l):evaluate(model,*d,'triple') for l,d in tests.items()}
    alloc,active=counts(model)
    with torch.no_grad():
        batch=tests[24][0][:128];model(batch);t=time.process_time()
        for _ in range(4):model(batch)
        ms=(time.process_time()-t)*250
    if isinstance(model,ComputeBrain):model.check(.2)
    return dict(mode=mode,seed=seed,n=n,width=width,epochs=epochs,train_n=train_n,alpha=alpha,active=active,allocated=alloc,cpu_s=sec,inference_ms=ms,metrics=metrics,history=hist)

def verify():
    x,y=get_data('triple',16,7,24);intermediate(x,y)
    for v in MODES[:-1]:
        m=ComputeBrain(24,256,v,5);p=m(x,steps=True);assert p.shape==(16,24,16)
        assert torch.allclose(p[:,-1],m(x),atol=1e-6,rtol=1e-5)
        loss(p[:,-1],y,'triple').backward();assert all(p.grad is None or torch.isfinite(p.grad).all() for p in m.parameters())
        if v!='v05':
            for sl,marker in ((slice(4,11),x[:,1:,11]>0),(slice(11,16),(x[:,1:,21]+x[:,1:,22])>0)):
                assert torch.equal(p[:,1:,sl][~marker],p[:,:-1,sl][~marker])
        m.check(.2)
    print('PASS: labels, shapes, matching final output, finite gradients, exact hold, quotas',flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--n',type=int,default=256);p.add_argument('--modes',nargs='+',choices=MODES,default=list(MODES));p.add_argument('--seeds',nargs='+',type=int,default=[11,22]);p.add_argument('--epochs',type=int,default=20);p.add_argument('--train-n',type=int,default=1024);p.add_argument('--alpha',type=float,default=.5);p.add_argument('--workers',type=int,default=4);p.add_argument('--out',type=Path,required=True);a=p.parse_args();init();verify();specs=[(m,s,a.n,a.epochs,a.train_n,a.alpha) for m in a.modes for s in a.seeds];rows=[]
    with cf.ProcessPoolExecutor(max_workers=a.workers,initializer=init) as pool:
        for f in cf.as_completed([pool.submit(run,s) for s in specs]):
            z=f.result();rows.append(z);print(f'{len(rows)}/{len(specs)}',z['mode'],z['seed'],[(l,round(d['recall']*100,2),round(d['sum']*100,2),round(d['rule']*100,2),round(d['accuracy']*100,2)) for l,d in z['metrics'].items()],round(z['cpu_s'],2),flush=True)
            tmp=a.out.with_suffix('.tmp');tmp.write_text(json.dumps(dict(environment=dict(torch=torch.__version__,python=platform.python_version(),threads=1),config=vars(a)|{'out':str(a.out)},expected=len(specs),results=rows),indent=2));tmp.replace(a.out)
if __name__=='__main__':main()
