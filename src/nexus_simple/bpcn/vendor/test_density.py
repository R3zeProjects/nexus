"""Controlled v0.3 experiment with unchanged v0.2 cell, variable edge budget.
Rate controls add nonnegative presynaptic activity and optional Dale constraints.
Dense masked reference, NOT a sparse execution backend.
"""
import argparse,json,time,platform,concurrent.futures as cf
from pathlib import Path
import torch
from torch.nn import functional as F
from reference_v01 import Recurrent,GRUBaseline,budget
from benchmark import dataset,check_data,init,evaluate

class DegreeCell(Recurrent):
    def __init__(self,inputs,n,outputs,mode,seed,k,ratio=.7):
        self.target=round(.2*n*(n-1)) if k==0 else n*k
        self.ratio=ratio
        self.rate_mode=mode in ('rate_free','rate_ei')
        self.dale=mode=='rate_ei'
        super().__init__(inputs,n,outputs,'state_static' if mode=='static' else 'state_develop',seed)
        sign=torch.ones(n)
        for g in range(4):
            inds=torch.arange(g*n//4,(g+1)*n//4)
            sign[inds[torch.randperm(len(inds),generator=self.rng)[:round(.2*len(inds))]]]=-1
        self.register_buffer('sign',sign)
        if self.rate_mode:
            with torch.no_grad():
                w=self.w.abs();pos=w*(sign>0);neg=w*(sign<0)
                both=(pos.sum(1)>0)&(neg.sum(1)>0)
                scale=torch.ones(n);scale[both]=pos.sum(1)[both]/neg.sum(1)[both]
                self.w.copy_(pos-neg*scale[:,None])
                self.w.div_(self.w.norm(dim=1,keepdim=True).clamp_min(1e-8))
    def quotas(self,density):
        total=round(self.target*density/.2);near=round(self.ratio*total)
        if not (int(self.protected.sum())<=near<=int(self.local.sum()) and 0<=total-near<=int(self.far.sum())):raise ValueError('infeasible quota')
        return near,total-near
    def forward(self,x,capture=False):
        if not self.rate_mode:return super().forward(x,capture)
        h=x.new_zeros(x.shape[0],self.n);s=torch.zeros_like(h);w=self.w*self.mask
        if capture:w.retain_grad();self.effective=w
        u=self.input(x);activity=torch.zeros_like(self.activity) if capture else None
        for t in range(x.shape[1]):
            r=(h+1)*.5
            h=.25*h+.75*torch.tanh(u[:,t]+F.linear(r,w)+.5*s)
            s=(1-self.beta)*s+self.beta*h
            if capture:activity+=r.detach().square().mean(0)
        if capture:self.activity.mul_(.9).add_(.1*(activity/x.shape[1]).sqrt())
        return self.output(h)
    @torch.no_grad()
    def project(self):
        if self.dale:self.w.copy_((self.w*self.sign).clamp_min(0)*self.sign)
        self.w.mul_(self.mask)
    @torch.no_grad()
    def develop(self,density,turnover,opt):
        if self.dale:self.effective.grad.copy_((-self.effective.grad*self.sign).clamp_min(0))
        super().develop(density,turnover,opt)
    def check(self,density):
        super().check(density)
        if self.dale:assert bool((self.w*self.sign>=0).all())

def run(spec):
    task,n,k,mode,ratio,seed,epochs,train_n=spec
    x,y=dataset(task,train_n,20261,24);tests={l:dataset(task,768,20262+l,l) for l in (24,48,96)}
    inp=x.shape[-1];out=4 if task=='recall' else 7
    target=(round(.2*n*(n-1)) if k==0 else n*k)+n*(inp+out+1)+out
    torch.manual_seed(seed)
    if mode=='gru':
        width=min(range(1,n+1),key=lambda j:abs(3*j*(inp+j)+6*j+out*j+out-target));m=GRUBaseline(inp,width,out)
    elif mode=='rnn':
        width=min(range(4,n+1),key=lambda j:abs(j*(j-1)+j*(inp+out+1)+out-target));m=Recurrent(inp,width,out,'dense',seed)
    else:width=n;m=DegreeCell(inp,n,out,mode,seed,k,ratio)
    opt=torch.optim.Adam(m.parameters(),lr=.003);order=torch.Generator().manual_seed(seed+999)
    initial=int(m.mask.sum()) if isinstance(m,Recurrent) else None
    hist=[];edge_history=[];start=time.process_time()
    for epoch in range(epochs):
        m.train();batches=torch.randperm(len(y),generator=order).split(128);total=0
        if isinstance(m,Recurrent):edge_history.append(int(m.mask.sum()))
        for j,idx in enumerate(batches):
            opt.zero_grad(set_to_none=True)
            capture=isinstance(m,DegreeCell) and m.dynamic and j==len(batches)-1 and epoch+1<epochs and epoch/(epochs-1)<.75
            pred=m(x[idx],capture=capture) if isinstance(m,Recurrent) else m(x[idx])
            loss=F.cross_entropy(pred,y[idx]);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step();total+=float(loss.detach())*len(idx)
            if isinstance(m,DegreeCell):
                m.project()
                if capture:
                    t=(epoch+1)/(epochs-1);m.develop(budget(epoch+1,epochs),.12*max(0.,1-t/.75),opt);m.effective=None
            elif isinstance(m,Recurrent):
                with torch.no_grad():m.w.mul_(m.mask)
        hist.append(total/len(y))
    sec=time.process_time()-start;metrics={str(k):evaluate(m,*v) for k,v in tests.items()}
    with torch.no_grad():
        batch=tests[24][0][:128]
        for _ in range(2):m(batch)
        start=time.process_time()
        for _ in range(5):m(batch)
        ms=(time.process_time()-start)*200
    allocated=sum(p.numel() for p in m.parameters());active=allocated;edges=near=None;birth=death=0;signs=None
    if isinstance(m,Recurrent):
        m.check(.2);edges=int(m.mask.sum());near=int((m.mask&m.local).sum());active=allocated-m.w.numel()+edges
        birth=sum(c['born'] for c in m.changes);death=sum(c['removed'] for c in m.changes)
        assert initial+birth-death==edges
        if isinstance(m,DegreeCell):signs={'inhibitory_units':int((m.sign<0).sum()),'dale':m.dale,'nonzero_weights':int((m.w!=0).sum()),'wrong_sign_weights':int((m.w*m.sign<0).sum())}
    return dict(task=task,n=n,k=k,mode=mode,ratio=ratio,seed=seed,epochs=epochs,train_n=train_n,width=width,active=active,allocated=allocated,edges=edges,near=near,initial=initial,births=birth,deaths=death,signs=signs,cpu_s=sec,inference_ms=ms,metrics=metrics,loss_history=hist,edge_history=edge_history)

def main():
    p=argparse.ArgumentParser();p.add_argument('--phase',choices=['density','controls','scale'],default='density');p.add_argument('--epochs',type=int,default=16);p.add_argument('--train-n',type=int,default=1024);p.add_argument('--seeds',nargs='+',type=int,default=[11,22]);p.add_argument('--workers',type=int,default=4);a=p.parse_args();init();check_data()
    if a.phase=='density':cfg=[(512,k,'develop',.7) for k in (0,64,32,16,8)]
    elif a.phase=='controls':cfg=[(512,32,m,.7) for m in ('static','rate_free','rate_ei','rnn','gru')]+[(512,32,'develop',r) for r in (.25,.9)]
    else:cfg=[(1024,32,'develop',.7)]
    specs=[(t,n,k,m,r,s,a.epochs,a.train_n) for n,k,m,r in cfg for t in ('recall','sum') for s in a.seeds]
    rows=[];output=Path(__file__).with_name('results_'+a.phase+'.json')
    with cf.ProcessPoolExecutor(max_workers=a.workers,initializer=init) as pool:
        for f in cf.as_completed([pool.submit(run,spec) for spec in specs]):
            row=f.result();rows.append(row);print(len(rows),len(specs),row['task'],row['n'],row['k'],row['mode'],row['ratio'],row['seed'],*[round(v['accuracy']*100,2) for v in row['metrics'].values()],round(row['cpu_s'],2),flush=True)
            output.write_text(json.dumps({'environment':{'torch':torch.__version__,'python':platform.python_version(),'platform':platform.platform(),'threads_per_worker':1,'workers':a.workers},'config':vars(a),'expected':len(specs),'results':rows},indent=2))
if __name__=='__main__':main()
