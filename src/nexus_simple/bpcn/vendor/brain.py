"""Brain-inspired BPCN benchmark: reduced neural model, not biological simulation."""
import argparse,concurrent.futures as cf,json,platform,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from banks import Banks,make_data
from benchmark import check_data,init
from test_density import DegreeCell
from reference_v01 import GRUBaseline,budget
NAMES=('DMN','FPN','semantic','attention','salience','hippocampus','basal_ganglia','thalamus','cerebellum','modulation')
ROUTES=((1,2,4,5,7,8,9),(0,2,3,4,5,6,7,8,9),(0,1,5,7,9),(1,4,6,7,9),(0,1,2,3,5,7,9),(0,1,2,6,7,9),(1,3,4,5,7,8,9),(0,1,2,3,4,5,6,8,9),(1,6,7,9),(4,6,7))
MODES=('gru','v04','banks','cls','gated','predict','develop')
RATIOS=(6,6,4,2,2,3,2,2,4,1)
class Brain(DegreeCell):
    def __init__(self,inputs,n,outputs,mode,seed,k=16):
        super().__init__(inputs,n,outputs,'develop' if mode=='develop' else 'static',seed,k,.7)
        self.mode=mode;self.has_memory=mode in ('cls','gated','predict','develop');self.has_gate=mode in ('gated','predict','develop');self.has_prediction=mode in ('predict','develop')
        group=torch.repeat_interleave(torch.arange(10),torch.tensor(RATIOS)*(n//32));assert len(group)==n
        allowed=~torch.eye(n,dtype=torch.bool);local=(group[:,None]==group[None,:])&allowed
        routes=torch.zeros(10,10,dtype=torch.bool)
        for d,s in enumerate(ROUTES):routes[d,list(s)]=True
        self.register_buffer('group',group);self.local.copy_(local);self.far.copy_((~local)&allowed&routes[group[:,None],group[None,:]])
        layer=torch.full((n,),-1,dtype=torch.long);self.protected.zero_()
        for i in range(10):
            idx=torch.where(group==i)[0];self.protected[idx,idx.roll(1)]=True
            if i<5:layer[idx]=torch.arange(len(idx))*6//len(idx)
        self.register_buffer('layer',layer);self.mask.copy_(self.protected)
        # Layer-aware initialization preference, not a hard anatomical model.
        favored=torch.ones(n,n)
        for d,s in ((0,5),(1,0),(1,3),(2,1),(2,3),(3,5),(4,1),(4,2),(5,4)):
            favored[(layer[:,None]==d)&(layer[None,:]==s)&local]=3.
        cortical_far=(layer[:,None]>=0)&(layer[None,:]>=0)&self.far
        relay=((layer[:,None]==0)|(layer[:,None]==1)|(layer[:,None]==3))&((layer[None,:]==2)|(layer[None,:]==4)|(layer[None,:]==5))
        favored[cortical_far&relay]=3.
        den=.10 if self.dynamic else .20
        for region,q in zip((self.local,self.far),self.quotas(den)):
            pool=torch.where((region&~self.mask).flatten())[0];take=q-int((region&self.mask).sum())
            pick=pool[torch.multinomial(favored.flatten()[pool],take,replacement=False,generator=self.rng)];self.mask.flatten()[pick]=True
        with torch.no_grad():
            self.w.normal_(generator=self.rng);self.w.mul_(self.mask);self.w.div_(self.mask.sum(1).clamp_min(1).sqrt()[:,None])
        self.register_buffer('role0',torch.where(group==5,.20,.85));self.register_buffer('write0',torch.where(group==5,.10,.18))
        self.write=nn.Linear(inputs,n);self.role=nn.Linear(inputs,n);nn.init.zeros_(self.write.weight);nn.init.zeros_(self.role.weight)
        with torch.no_grad():self.write.bias.copy_(torch.logit(self.write0));self.role.bias.copy_(torch.logit(self.role0))
        self.write_h=nn.Parameter(torch.zeros(n));self.write_m=nn.Parameter(torch.zeros(n));self.role_h=nn.Parameter(torch.zeros(n));self.role_m=nn.Parameter(torch.zeros(n))
        self.hip=(int((group<5).sum()),int((group<=5).sum()));self.bg=(int((group<6).sum()),int((group<=6).sum()));self.cb=(int((group<8).sum()),int((group<=8).sum()));self.extra_state=0
        if self.has_memory:
            d=self.hip[1]-self.hip[0];self.dk=max(4,d//3);self.dv=d-self.dk
            self.key=nn.Linear(inputs,self.dk);self.value=nn.Linear(inputs,self.dv);self.read=nn.Linear(self.dv,d,bias=False)
            self.mem_gate=nn.Linear(inputs,1);nn.init.zeros_(self.mem_gate.weight);nn.init.constant_(self.mem_gate.bias,-2.)
            self.extra_state=self.dk*self.dv;self.fast_decay=.995
            if self.has_gate:
                self.bg_gate=nn.Linear(self.bg[1]-self.bg[0],1,bias=False);nn.init.zeros_(self.bg_gate.weight)
        if self.has_prediction:
            d=self.cb[1]-self.cb[0];self.prediction=nn.Linear(d,inputs);self.correction=nn.Linear(inputs,d,bias=False);nn.init.normal_(self.correction.weight,std=.02)
        self.aux=None;self.lesion=None;self.check(den)
    def forward(self,x,capture=False):
        b,t,_=x.shape;h=x.new_zeros(b,self.n);m=torch.zeros_like(h);w=self.w*self.mask
        if capture:w.retain_grad();self.effective=w
        u=self.input(x);gw=self.write(x);gr=self.role(x);act=torch.zeros_like(self.activity) if capture else None
        if self.has_memory:
            key=F.normalize(self.key(x),dim=-1,eps=1e-6);value=torch.tanh(self.value(x));gate=self.mem_gate(x);mem=x.new_zeros(b,self.dk,self.dv)
            # Explicit prior using the write flag available to all models; no target leakage.
            if self.has_gate:gate=gate+5.*x[:,:,8:9]-5.*(1.-x[:,:,8:9])
        aux=x.new_zeros(());h0,h1=self.hip;b0,b1=self.bg;c0,c1=self.cb
        for j in range(t):
            drive=u[:,j]+F.linear(h,w)+.5*m
            if self.has_memory:
                k=key[:,j];v=value[:,j];g=gate[:,j]
                if self.has_gate:g=g+self.bg_gate(h[:,b0:b1])
                g=torch.sigmoid(g);old=torch.bmm(k[:,None,:],mem).squeeze(1)
                mem=self.fast_decay*mem+g[:,:,None]*k[:,:,None]*(v-old)[:,None,:];read=self.read(old)
                if self.lesion==5:read=read*0.;mem=mem*0.
                drive=drive+F.pad(read,(h0,self.n-h1))
            if self.has_prediction and j>0:
                err=x[:,j]-self.prediction(h[:,c0:c1]);aux=aux+err.square().mean();drive=drive+F.pad(self.correction(err),(c0,self.n-c1))
            z=.25*h+.75*torch.tanh(drive);gg=torch.sigmoid(gw[:,j]+self.write_h*h+self.write_m*m);r=torch.sigmoid(gr[:,j]+self.role_h*h+self.role_m*m)
            m=(1-gg)*m+gg*z;h=r*z+(1-r)*m
            if self.lesion is not None:
                keep=(self.group!=self.lesion).to(h.dtype);h=h*keep;m=m*keep
            if capture:act+=h.detach().square().mean(0)
        self.aux=aux/max(1,t-1)
        if capture:self.activity.mul_(.9).add_(.1*(act/t).sqrt())
        return self.output(h)
    def check(self,density):
        super().check(density);assert not bool((self.mask&~(self.local|self.far)).any())

def rule_data(n,seed,length):
    rng=np.random.default_rng(seed);x=np.zeros((n,length,11),np.float32);y=rng.integers(0,5,n)
    x[np.arange(n),0,y]=1;ops=rng.integers(0,3,(n,length));x[np.arange(n)[:,None],np.arange(length)[None,:],5+ops]=1;x[:,0,9]=1
    for i in range(n):
        for j in sorted(rng.choice(np.arange(1,length-1),4,replace=False)):
            x[i,j,8]=1;a=ops[i,j];v=y[i];y[i]=(v+1)%5 if a==0 else ((2*v)%5 if a==1 else (1-v)%5)
    x[:,-1,:]=0;x[:,-1,10]=1
    return torch.from_numpy(x),torch.from_numpy(y.astype(np.int64))
def get_data(task,n,seed,length):
    if task=='joint':return make_data(task,n,seed,length)
    x,y=make_data('joint',n,seed,length);a,b=rule_data(n,seed+200003,length)
    return torch.cat((x,a),-1),torch.cat((y,b[:,None]),1)
def objectives(task):return (4,7) if task=='joint' else (4,7,5)
def loss(p,y,task):return torch.stack([F.cross_entropy(a,y[:,i]) for i,a in enumerate(p.split(objectives(task),1))]).mean()
@torch.no_grad()
def evaluate(model,x,y,task):
    model.eval();p=torch.cat([model(b) for b in x.split(128)]);assert torch.isfinite(p).all();ok=torch.stack([a.argmax(1)==y[:,i] for i,a in enumerate(p.split(objectives(task),1))],1)
    out=dict(accuracy=float(ok.all(1).float().mean()),recall=float(ok[:,0].float().mean()),sum=float(ok[:,1].float().mean()),loss=float(loss(p,y,task)))
    if task=='triple':out['rule']=float(ok[:,2].float().mean())
    return out

def run(spec):
    task,n,mode,seed,epochs,train_n=spec;torch.manual_seed(seed)
    x,y=get_data(task,train_n,41001,24);tests={l:get_data(task,768,51000+l,l) for l in (24,48,96)};i=x.shape[-1];o=sum(objectives(task));k=16
    if mode=='gru':
        probe=Brain(i,n,o,'predict',seed,k);target=sum(p.numel() for p in probe.parameters())-probe.w.numel()+int(probe.mask.sum());del probe;torch.manual_seed(seed)
        width=min(range(1,n+1),key=lambda j:abs(3*j*(i+j)+6*j+o*j+o-target));model=GRUBaseline(i,width,o)
    elif mode=='v04':width=n;model=Banks(i,n,o,'switch_static',seed,k)
    else:width=n;model=Brain(i,n,o,mode,seed,k)
    opt=torch.optim.Adam(model.parameters(),lr=.003);order=torch.Generator().manual_seed(seed+999);hist=[];edge_history=[]
    initial=int(model.mask.sum()) if isinstance(model,DegreeCell) else None;start=time.process_time()
    for ep in range(epochs):
        model.train();total=0.;batches=torch.randperm(len(y),generator=order).split(128)
        if isinstance(model,DegreeCell):edge_history.append(int(model.mask.sum()))
        for j,idx in enumerate(batches):
            opt.zero_grad(set_to_none=True);capture=mode=='develop' and j==len(batches)-1 and ep/(epochs-1)<.75 and ep+1<epochs
            p=model(x[idx],capture=capture) if isinstance(model,DegreeCell) else model(x[idx]);l=loss(p,y[idx],task)
            if isinstance(model,Brain) and model.has_prediction:l=l+.05*model.aux
            assert torch.isfinite(l);l.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step();total+=float(l.detach())*len(idx)
            if isinstance(model,DegreeCell):
                model.project()
                if capture:
                    progress=(ep+1)/(epochs-1);model.develop(budget(ep+1,epochs),.10*max(0.,1-progress/.75),opt);model.effective=None
        hist.append(total/len(y))
    sec=time.process_time()-start;metrics={str(l):evaluate(model,*d,task) for l,d in tests.items()}
    allocated=sum(p.numel() for p in model.parameters());active=allocated;edges=near=None;born=removed=0
    if isinstance(model,DegreeCell):
        model.check(.2);edges=int(model.mask.sum());near=int((model.mask&model.local).sum());active=allocated-model.w.numel()+edges;born=sum(z['born'] for z in model.changes);removed=sum(z['removed'] for z in model.changes);assert initial+born-removed==edges
    lesion=None
    if isinstance(model,Brain) and mode in ('gated','predict','develop'):
        model.lesion=5;lesion=evaluate(model,*tests[96],task);model.lesion=None
    with torch.no_grad():
        batch=tests[24][0][:128];model(batch);start=time.process_time()
        for _ in range(5):model(batch)
        ms=(time.process_time()-start)*200
    return dict(task=task,n=n,mode=mode,seed=seed,width=width,epochs=epochs,train_n=train_n,active=active,allocated=allocated,state_floats=width*(1 if mode=='gru' else 2)+getattr(model,'extra_state',0),edges=edges,near=near,initial=initial,born=born,removed=removed,cpu_s=sec,inference_ms=ms,metrics=metrics,loss_history=hist,edge_history=edge_history,hippocampus_lesion_96=lesion)
def verify():
    check_data();a,b=rule_data(32,777,24)
    for row,target in zip(a,b):
        v=int(row[0,:5].argmax());assert int(row[:,8].sum())==4
        for j in torch.where(row[:,8]>0)[0]:
            op=int(row[j,5:8].argmax());v=(v+1)%5 if op==0 else ((2*v)%5 if op==1 else (1-v)%5)
        assert v==int(target)
    for mode in MODES[2:]:
        m=Brain(24,256,16,mode,5);x,y=get_data('triple',8,7,24);p=m(x,capture=m.dynamic);assert p.shape==(8,16);loss(p,y,'triple').backward();assert all(p.grad is None or torch.isfinite(p.grad).all() for p in m.parameters())
        if m.dynamic:
            opt=torch.optim.Adam(m.parameters());m.develop(.30,.1,opt);m.check(.30);m.develop(.20,.1,opt);m.check(.20)
    print('PASS: data labels, shape, finite gradients, routes and rewiring quotas',flush=True)
def main():
    p=argparse.ArgumentParser();p.add_argument('--n',type=int,default=256);p.add_argument('--tasks',nargs='+',choices=['joint','triple'],default=['joint']);p.add_argument('--modes',nargs='+',choices=MODES,default=list(MODES));p.add_argument('--seeds',nargs='+',type=int,default=[11,22,33]);p.add_argument('--epochs',type=int,default=20);p.add_argument('--train-n',type=int,default=1024);p.add_argument('--workers',type=int,default=4);p.add_argument('--out',type=Path,required=True);a=p.parse_args();init();verify()
    specs=[(t,a.n,m,s,a.epochs,a.train_n) for t in a.tasks for m in a.modes for s in a.seeds];rows=[];config=vars(a)|{'out':str(a.out)};env={'torch':torch.__version__,'python':platform.python_version(),'platform':platform.platform(),'threads_per_worker':1,'workers':a.workers,'train_seed':41001,'test_seeds':[51024,51048,51096],'test_n':768}
    with cf.ProcessPoolExecutor(max_workers=a.workers,initializer=init) as pool:
        for f in cf.as_completed([pool.submit(run,spec) for spec in specs]):
            z=f.result();rows.append(z);print(f"{len(rows)}/{len(specs)} {z['task']} {z['n']} {z['mode']} {z['seed']} "+' '.join(f'{v["accuracy"]*100:.2f}' for v in z['metrics'].values())+f" cpu={z['cpu_s']:.2f}",flush=True)
            tmp=a.out.with_suffix('.tmp');tmp.write_text(json.dumps({'environment':env,'config':config,'expected':len(specs),'results':rows},indent=2));tmp.replace(a.out)
if __name__=='__main__':main()
