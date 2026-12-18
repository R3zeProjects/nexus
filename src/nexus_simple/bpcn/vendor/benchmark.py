"""Controlled scaling experiment using unchanged v0.1 recurrent cell and rewiring.
CPU-only synthetic tasks; no claim of biological realism or physical sparse speedup.
"""
import argparse, concurrent.futures as cf, json, platform, time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from reference_v01 import Recurrent, GRUBaseline, dense_width, budget
VARIANTS=('dense','dense_budget','develop','state_static','state_develop','gru_budget','gru_full')

def dataset(task,n,seed,length):
    r=np.random.default_rng(seed)
    if task=='recall':
        # Four key-value bindings, each value in 0..3. Query at final step.
        x=np.zeros((n,length,10),np.float32)
        rows=np.arange(n)[:,None]; times=np.arange(length)[None,:]
        x[rows,times,r.integers(0,4,(n,length))]=1
        x[rows,times,4+r.integers(0,4,(n,length))]=1
        values=r.integers(0,4,(n,4)); queries=r.integers(0,4,n)
        for i in range(n):
            pos=np.sort(r.choice(length//3,4,replace=False)); keys=r.permutation(4)
            x[i,pos,:]=0; x[i,pos,keys]=1; x[i,pos,4+values[i,keys]]=1; x[i,pos,8]=1
        x[:,-1,:]=0; x[np.arange(n),-1,queries]=1; x[:,-1,9]=1
        y=values[np.arange(n),queries]
    elif task=='sum':
        # Six marked +/-1 operands. Other operands are distractors.
        x=np.zeros((n,length,3),np.float32); x[:,:,0]=r.choice([-1.,1.],(n,length))
        y=r.integers(0,7,n)
        for i in range(n):
            pos=np.sort(r.choice(length-1,6,replace=False)); signs=np.array([1]*y[i]+[-1]*(6-y[i])); r.shuffle(signs)
            x[i,pos,0]=signs; x[i,pos,1]=1
        x[:,-1,:]=0; x[:,-1,2]=1
    else: raise ValueError(task)
    return torch.from_numpy(x),torch.from_numpy(y.astype(np.int64))

def check_data():
    for length in (24,48,96):
        x,y=dataset('recall',64,23,length)
        for a,b in zip(x,y):
            m=a[a[:,8]==1]; assert len(m)==4 and len(torch.unique(m[:,:4].argmax(1)))==4
            q=a[-1,:4].argmax(); assert m[m[:,:4].argmax(1)==q,4:8].argmax().item()==b.item()
        x,y=dataset('sum',64,23,length); assert torch.all(x[:,:,1].sum(1)==6)
        assert torch.equal(((x[:,:,0]*x[:,:,1]).sum(1)+6).long()//2,y)

def init():
    torch.set_num_threads(1); torch.use_deterministic_algorithms(True)

def evaluate(m,x,y):
    m.eval()
    with torch.no_grad():
        logits=torch.cat([m(z) for z in x.split(128)])
        assert bool(torch.isfinite(logits).all())
        return {'accuracy':float((logits.argmax(1)==y).float().mean()),'loss':float(F.cross_entropy(logits,y))}

def run(spec):
    task,n,variant,seed,epochs,train_n=spec
    x,y=dataset(task,train_n,20261,24)
    tests={l:dataset(task,768,20262+l,l) for l in (24,48,96)}
    inputs=x.shape[-1]; outputs=4 if task=='recall' else 7
    target=round(.2*n*(n-1))+n*(inputs+outputs+1)+outputs
    torch.manual_seed(seed)
    if variant.startswith('gru'):
        width=n if variant=='gru_full' else min(range(1,n+1),key=lambda k:abs(3*k*(inputs+k)+6*k+outputs*k+outputs-target))
        m=GRUBaseline(inputs,width,outputs)
    else:
        width=dense_width(n,inputs,outputs) if variant=='dense_budget' else n
        m=Recurrent(inputs,width,outputs,variant,seed)
    opt=torch.optim.Adam(m.parameters(),lr=.003); order=torch.Generator().manual_seed(seed+999)
    begin=time.process_time(); history=[]; mean_edges=0.
    for epoch in range(epochs):
        m.train(); batches=torch.randperm(len(y),generator=order).split(128); total_loss=0.
        if isinstance(m,Recurrent): mean_edges+=int(m.mask.sum())/epochs
        for j,idx in enumerate(batches):
            opt.zero_grad(set_to_none=True)
            if isinstance(m,Recurrent):
                capture=m.dynamic and j==len(batches)-1 and epoch+1<epochs and epoch/(epochs-1)<.75
                pred=m(x[idx],capture=capture)
            else: pred=m(x[idx]); capture=False
            loss=F.cross_entropy(pred,y[idx]); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step()
            total_loss+=float(loss.detach())*len(idx)
            if isinstance(m,Recurrent):
                with torch.no_grad(): m.w.mul_(m.mask)
                if capture:
                    t=(epoch+1)/(epochs-1); m.develop(budget(epoch+1,epochs),.12*max(0.,1-t/.75),opt);m.effective=None
        history.append(total_loss/len(y))
    train_cpu=time.process_time()-begin
    alloc=sum(p.numel() for p in m.parameters()); active=alloc; edges=None; near=None; births=0;deaths=0
    if isinstance(m,Recurrent):
        m.check(.2); edges=int(m.mask.sum()); near=int((m.mask&m.local).sum());active=alloc-m.w.numel()+edges
        births=sum(c['born'] for c in m.changes);deaths=sum(c['removed'] for c in m.changes)
    metrics={str(k):evaluate(m,*v) for k,v in tests.items()}
    with torch.no_grad():
        batch=tests[24][0][:128]
        for _ in range(3): m(batch)
        begin=time.process_time()
        for _ in range(8): m(batch)
        inference_cpu_ms=(time.process_time()-begin)/8*1000
    return dict(task=task,n=n,variant=variant,seed=seed,epochs=epochs,train_n=train_n,width=width,active_parameters=active,allocated_parameters=alloc,edges=edges,local_edges=near,births=births,deaths=deaths,mean_edges=mean_edges,train_cpu_seconds=train_cpu,inference_cpu_ms=inference_cpu_ms,metrics=metrics,loss_history=history)

def main():
    p=argparse.ArgumentParser();p.add_argument('--sizes',type=int,nargs='+',default=[128,256]);p.add_argument('--seeds',type=int,nargs='+',default=[11,22]);p.add_argument('--tasks',nargs='+',choices=['recall','sum'],default=['recall','sum']);p.add_argument('--variants',nargs='+',choices=VARIANTS,default=list(VARIANTS));p.add_argument('--epochs',type=int,default=20);p.add_argument('--train-n',type=int,default=1536);p.add_argument('--workers',type=int,default=3);p.add_argument('--out',type=Path,default=Path(__file__).with_name('results.json'));a=p.parse_args()
    if any(n<32 or n%4 for n in a.sizes) or a.epochs<8: p.error('sizes divisible by 4 >=32, epochs>=8')
    init();check_data();print('Data contracts PASS',flush=True)
    specs=[(t,n,v,s,a.epochs,a.train_n) for n in a.sizes for t in a.tasks for s in a.seeds for v in a.variants]
    result=[]; env={'torch':torch.__version__,'python':platform.python_version(),'platform':platform.platform(),'workers':a.workers,'threads_per_worker':1,'timing':'process CPU time (not wall-clock)','test_n_per_length':768,'train_length':24,'train_data_seed':20261,'test_data_seed':'20262+length'}
    with cf.ProcessPoolExecutor(max_workers=a.workers,initializer=init) as pool:
        futures=[pool.submit(run,spec) for spec in specs]
        for f in cf.as_completed(futures):
            z=f.result();result.append(z)
            print(f"{len(result)}/{len(specs)} {z['task']} {z['n']} {z['variant']} {z['seed']} "+' '.join(f'{v["accuracy"]*100:.1f}' for v in z['metrics'].values())+f" cpu={z['train_cpu_seconds']:.2f}",flush=True)
            a.out.write_text(json.dumps({'environment':env,'config':vars(a)|{'out':str(a.out)},'results':result},indent=2))
if __name__=='__main__':main()
