"""BPCN bank and adaptive memory experiment. Reduced CPU model, not full biology."""
import argparse, concurrent.futures as cf, json, platform, time
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from reference_v01 import Recurrent, GRUBaseline, budget
from test_density import DegreeCell
from benchmark import dataset, check_data, init
BANKS=('task','processing','compute','memory','optimization','verification','coordination')
MODES=('old','bank','fixed','switch','switch_static','gru','rnn')
ROUTES=((1,3,6),(0,3,6),(0,1,3,4,5,6),(0,1,2,6),(0,2,3,5,6),(0,2,3,4,6),(0,1,2,3,4,5))

def groups(n):
    assert n%16==0
    return torch.repeat_interleave(torch.arange(7),torch.tensor([1,2,4,4,2,2,1])*(n//16))

class Banks(DegreeCell):
    def __init__(self,inputs,n,outputs,mode,seed,k=16):
        super().__init__(inputs,n,outputs,'static' if mode=='switch_static' else 'develop',seed,k,.7)
        self.kind=mode
        group=groups(n);allowed=~torch.eye(n,dtype=torch.bool)
        local=(group[:,None]==group[None,:])&allowed
        routes=torch.zeros(7,7,dtype=torch.bool)
        for dst,srcs in enumerate(ROUTES):routes[dst,list(srcs)]=True
        self.register_buffer('group',group)
        self.local.copy_(local);self.far.copy_((~local)&allowed&routes[group[:,None],group[None,:]])
        self.protected.zero_()
        for g in range(7):
            idx=torch.where(group==g)[0];self.protected[idx,idx.roll(1)]=True
        self.mask.copy_(self.protected);self.resize_initial(.10 if self.dynamic else .20)
        with torch.no_grad():
            self.w.normal_(generator=self.rng);self.w.mul_(self.mask)
            self.w.div_(self.mask.sum(1).clamp_min(1).sqrt()[:,None])
        self.register_buffer('role0',torch.where(group==3,.20,.85))
        self.register_buffer('write0',torch.where(group==3,.10,.18))
        if mode in ('fixed','switch','switch_static'):
            self.write=nn.Linear(inputs,n)
            nn.init.zeros_(self.write.weight);self.write.bias.data.copy_(torch.logit(self.write0))
            self.write_h=nn.Parameter(torch.zeros(n));self.write_m=nn.Parameter(torch.zeros(n))
        if mode in ('switch','switch_static'):
            self.role=nn.Linear(inputs,n)
            nn.init.zeros_(self.role.weight);self.role.bias.data.copy_(torch.logit(self.role0))
            self.role_h=nn.Parameter(torch.zeros(n));self.role_m=nn.Parameter(torch.zeros(n))
        self.trace=None;self.lesion=None;self.trace_switch_fraction=None;self.check(.10 if self.dynamic else .20)
    def forward(self,x,capture=False,trace=False):
        if self.kind=='bank':return super().forward(x,capture)
        h=x.new_zeros(x.shape[0],self.n);m=torch.zeros_like(h);w=self.w*self.mask
        if capture:w.retain_grad();self.effective=w
        u=self.input(x);gw=self.write(x);gr=self.role(x) if self.kind!='fixed' else None
        act=torch.zeros_like(self.activity) if capture else None;tr=[]
        if trace:rmin=torch.ones_like(h);rmax=torch.zeros_like(h)
        for t in range(x.shape[1]):
            z=.25*h+.75*torch.tanh(u[:,t]+F.linear(h,w)+.5*m)
            g=torch.sigmoid(gw[:,t]+self.write_h*h+self.write_m*m)
            r=self.role0 if gr is None else torch.sigmoid(gr[:,t]+self.role_h*h+self.role_m*m)
            m=(1-g)*m+g*z;h=r*z+(1-r)*m
            if self.lesion is not None:
                keep=(self.group!=self.lesion).to(h.dtype);h=h*keep;m=m*keep
            if capture:act+=h.detach().square().mean(0)
            if trace:
                rr=r.expand_as(h);rmin=torch.minimum(rmin,rr);rmax=torch.maximum(rmax,rr);tr.append(torch.stack([rr.detach().mean(0),g.detach().mean(0)]))
        if capture:self.activity.mul_(.9).add_(.1*(act/x.shape[1]).sqrt())
        if trace:
            self.trace=torch.stack(tr).cpu()
            self.trace_switch_fraction=[float(((rmin[:,self.group==i]<.5)&(rmax[:,self.group==i]>=.5)).float().mean()) for i in range(7)]
        return self.output(h)
    def check(self,density):
        super().check(density);assert not bool((self.mask&~(self.local|self.far)).any())

class DenseRNN(nn.Module):
    def __init__(self,i,n,o):
        super().__init__();self.rnn=nn.RNN(i,n,batch_first=True);self.output=nn.Linear(n,o)
    def forward(self,x):return self.output(self.rnn(x)[0][:,-1])

def make_data(task,n,seed,length):
    if task!='joint':return dataset(task,n,seed,length)
    a,ya=dataset('recall',n,seed,length);b,yb=dataset('sum',n,seed+99997,length)
    return torch.cat([a,b],-1),torch.stack([ya,yb],1)

def loss_fn(pred,y,task):
    if task=='joint':return .5*(F.cross_entropy(pred[:,:4],y[:,0])+F.cross_entropy(pred[:,4:],y[:,1]))
    return F.cross_entropy(pred,y)

@torch.no_grad()
def assess(m,x,y,task):
    m.eval();p=torch.cat([m(z) for z in x.split(128)]);assert bool(torch.isfinite(p).all())
    if task=='joint':
        a=p[:,:4].argmax(1)==y[:,0];b=p[:,4:].argmax(1)==y[:,1]
        return dict(accuracy=float((a&b).float().mean()),recall=float(a.float().mean()),sum=float(b.float().mean()),loss=float(loss_fn(p,y,task)))
    return dict(accuracy=float((p.argmax(1)==y).float().mean()),loss=float(loss_fn(p,y,task)))

def run(spec):
    task,n,k,mode,seed,epochs,train_n=spec
    x,y=make_data(task,train_n,41001,24);tests={l:make_data(task,768,51000+l,l) for l in (24,48,96)}
    inp=x.shape[-1];out={'recall':4,'sum':7,'joint':11}[task]
    target=n*k+n*(inp+out+1)+out+2*n*(inp+3)
    torch.manual_seed(seed)
    if mode=='gru':
        width=min(range(1,n+1),key=lambda j:abs(3*j*(inp+j)+6*j+out*j+out-target));m=GRUBaseline(inp,width,out)
    elif mode=='rnn':
        width=min(range(1,n+1),key=lambda j:abs(j*(inp+j)+2*j+out*j+out-target));m=DenseRNN(inp,width,out)
    elif mode=='old':width=n;m=DegreeCell(inp,n,out,'develop',seed,k,.7)
    else:width=n;m=Banks(inp,n,out,mode,seed,k)
    opt=torch.optim.Adam(m.parameters(),lr=.003);order=torch.Generator().manual_seed(seed+999)
    hist=[];edge_history=[];initial=int(m.mask.sum()) if isinstance(m,Recurrent) else None
    start=time.process_time()
    for epoch in range(epochs):
        m.train();batches=torch.randperm(len(y),generator=order).split(128);total=0.
        if isinstance(m,Recurrent):edge_history.append(int(m.mask.sum()))
        for j,idx in enumerate(batches):
            opt.zero_grad(set_to_none=True)
            capture=isinstance(m,DegreeCell) and m.dynamic and j==len(batches)-1 and epoch+1<epochs and epoch/(epochs-1)<.75
            pred=m(x[idx],capture=capture) if isinstance(m,Recurrent) else m(x[idx])
            loss=loss_fn(pred,y[idx],task);assert bool(torch.isfinite(loss));loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step();total+=float(loss.detach())*len(idx)
            if isinstance(m,DegreeCell):
                m.project()
                if capture:
                    t=(epoch+1)/(epochs-1);m.develop(budget(epoch+1,epochs),.12*max(0.,1-t/.75),opt);m.effective=None
        hist.append(total/len(y))
    sec=time.process_time()-start;metrics={str(l):assess(m,*v,task) for l,v in tests.items()}
    allocated=sum(p.numel() for p in m.parameters());active=allocated;edges=local=None;born=removed=0;trace=None;bank_matrix=None;lesions=None;switch_fraction=None
    if isinstance(m,Recurrent):
        m.check(.2);edges=int(m.mask.sum());local=int((m.mask&m.local).sum());active=allocated-m.w.numel()+edges
        born=sum(z['born'] for z in m.changes);removed=sum(z['removed'] for z in m.changes);assert initial+born-removed==edges
    if isinstance(m,Banks):
        bank_matrix=[[int(m.mask[m.group==i][:,m.group==j].sum()) for j in range(7)] for i in range(7)]
        if mode!='bank':
            with torch.no_grad():
                m(tests[24][0][:128],trace=True);tr=m.trace
                trace={name:{'work_mean':float(tr[:,0,m.group==i].mean()),'write_mean':float(tr[:,1,m.group==i].mean()),'work_time_range':float(tr[:,0,m.group==i].mean(1).max()-tr[:,0,m.group==i].mean(1).min()),'work_min':float(tr[:,0,m.group==i].min()),'work_max':float(tr[:,0,m.group==i].max())} for i,name in enumerate(BANKS)}
                switch_fraction=dict(zip(BANKS,m.trace_switch_fraction))
            if task=='joint' and mode in ('fixed','switch','switch_static'):
                lesions={}
                for i,name in enumerate(BANKS):
                    m.lesion=i;lesions[name]=assess(m,*tests[24],task)
                m.lesion=None
    with torch.no_grad():
        b=tests[24][0][:128]
        for _ in range(2):m(b)
        start=time.process_time()
        for _ in range(5):m(b)
        ms=(time.process_time()-start)*200
    return dict(task=task,n=n,k=k,mode=mode,seed=seed,epochs=epochs,train_n=train_n,width=width,active=active,allocated=allocated,edges=edges,local=local,initial=initial,born=born,removed=removed,cpu_s=sec,inference_ms=ms,metrics=metrics,loss_history=hist,edge_history=edge_history,bank_matrix=bank_matrix,trace=trace,switch_fraction=switch_fraction,lesions=lesions)

def verify():
    check_data();init()
    for mode in ('bank','fixed','switch','switch_static'):
        m=Banks(13,256,11,mode,55,16);x,y=make_data('joint',16,56,24);p=m(x,capture=m.dynamic)
        assert p.shape==(16,11);loss_fn(p,y,'joint').backward()
        for p in m.parameters():assert p.grad is not None and bool(torch.isfinite(p.grad).all())
        if m.dynamic:
            opt=torch.optim.Adam(m.parameters());m.develop(.30,.1,opt);m.check(.30);m.develop(.20,.1,opt);m.check(.20)
        if mode!='bank':
            with torch.no_grad():m(x,trace=True);assert bool(((m.trace>=0)&(m.trace<=1)).all())
    print('Contracts PASS: data, gradients, quotas, routing, gates',flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--n',type=int,default=256);p.add_argument('--k',type=int,default=16);p.add_argument('--tasks',nargs='+',choices=['recall','sum','joint'],default=['recall','sum','joint']);p.add_argument('--modes',nargs='+',choices=MODES,default=list(MODES));p.add_argument('--seeds',type=int,nargs='+',default=[11,22,33]);p.add_argument('--epochs',type=int,default=20);p.add_argument('--train-n',type=int,default=1024);p.add_argument('--workers',type=int,default=4);p.add_argument('--out',type=Path,default=Path('results.json'));a=p.parse_args()
    verify();specs=[(t,a.n,a.k,m,s,a.epochs,a.train_n) for t in a.tasks for s in a.seeds for m in a.modes];rows=[]
    with cf.ProcessPoolExecutor(max_workers=a.workers,initializer=init) as pool:
        for f in cf.as_completed([pool.submit(run,s) for s in specs]):
            r=f.result();rows.append(r);print(len(rows),len(specs),r['task'],r['mode'],r['seed'],*[round(v['accuracy']*100,2) for v in r['metrics'].values()],round(r['cpu_s'],2),flush=True)
            a.out.write_text(json.dumps(dict(environment=dict(torch=torch.__version__,python=platform.python_version(),platform=platform.platform(),threads_per_worker=1),config=vars(a)|{'out':str(a.out)},expected=len(specs),results=rows),indent=2))
if __name__=='__main__':main()
