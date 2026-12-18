"""Standalone matrix compressor. Input/output NumPy NPZ, no pickle.
Use Python reference planner for v0.5; inference can use the native library.
"""
import argparse,json,os,tempfile
from pathlib import Path
import numpy as np
from rnc3_codec import F,bf16
from rnc4 import factor,error
from rnc5 import check_h,base_tensors,base_plan,reverse_plan,size,serialize,parse_physical,logical,mapping
from refine5 import polish

def atomic(path,data):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    # Exclusive publication on the same filesystem; never overwrite existing file.
    fd,tmp=tempfile.mkstemp(prefix='.rnc5-',dir=p.parent)
    try:
        with os.fdopen(fd,'wb') as f:f.write(data);f.flush();os.fsync(f.fileno())
        os.link(tmp,p)
    finally:os.unlink(tmp)

def compress(a):
    with np.load(a.input,allow_pickle=False) as f:ws={k:bf16(np.asarray(f[k],F)) for k in f.files}
    if not ws or any(w.ndim!=2 or not w.size or not np.isfinite(w).all() for w in ws.values()):raise ValueError('finite nonempty 2D matrices required')
    hs={n:np.eye(w.shape[1],dtype=F) for n,w in ws.items()}
    if a.covariance:
        with np.load(a.covariance,allow_pickle=False) as f:
            if set(f.files)!=set(ws):raise ValueError('covariance keys must match tensors')
            hs={n:check_h(f[n],ws[n].shape[1]).astype(F) for n in ws}
    fam=json.loads(Path(a.families).read_text()) if a.families else [[n] for n in ws]
    if sorted(n for ns in fam for n in ns)!=sorted(ws) or any(not ns or len({ws[n].shape[1] for n in ns})!=1 for ns in fam):raise ValueError('invalid family partition')
    n=sum(w.size for w in ws.values());budget=int(n*a.bpw/8);imps={n:1. for n in ws};Cs={n:factor(hs[n]) for n in ws};ts=base_tensors(ws,hs,imps,a.seed,rows=a.rows);opts=[]
    def add(tag,z):
        if a.refine:z,_=polish(z,ws,hs,imps,a.refine,a.seed)
        z2=logical(z);loss=sum(error(ws[n],z2[n],Cs[n]) for n in ws);opts.append((loss,size(z),tag,z))
    if a.mode in ('auto','base'):add('base',base_plan(ts,budget,'RNC-HYBRID'))
    if a.mode!='base':
        for frac in (.78,.87):
            try:b=base_plan(ts,int(budget*frac),'RNC-HYBRID')
            except ValueError:continue
            for mode in ('binary','local','independent','shared','combined') if a.mode=='auto' else (a.mode,):
                z,tag=reverse_plan(b,ws,hs,imps,fam,budget,mode,a.seed,ranks=(4,8,16));add(f'{mode}/{frac}/{tag}',z)
    if not opts:raise ValueError('budget infeasible')
    loss,used,tag,z=min(opts,key=lambda x:(x[0],x[1],x[2]));raw=serialize(z);assert len(raw)==used<=budget;parse_physical(raw);atomic(a.output,raw)
    print(json.dumps(dict(bytes=used,parameters=n,bpw=8*used/n,calibration_error=loss,selected=tag,quality='local covariance proxy only'),indent=2))

def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True);c=sub.add_parser('compress');c.add_argument('input');c.add_argument('output');c.add_argument('--bpw',type=float,default=5.12);c.add_argument('--mode',choices=['auto','base','binary','local','independent','shared','combined'],default='auto');c.add_argument('--families');c.add_argument('--covariance');c.add_argument('--seed',type=int,default=11);c.add_argument('--rows',type=int,default=256);c.add_argument('--refine',type=int,choices=[0,1,2],default=1)
    i=sub.add_parser('inspect');i.add_argument('input');d=sub.add_parser('decompress');d.add_argument('input');d.add_argument('output');a=p.parse_args()
    if a.command=='compress':
        if not np.isfinite(a.bpw) or a.bpw<=0 or not 1<=a.rows<=65535:p.error('invalid budget or block size')
        compress(a)
    else:
        raw=Path(a.input).read_bytes();z=parse_physical(raw)
        if a.command=='inspect':print(json.dumps(dict(bytes=len(raw),physical=[dict(name=p.name,shape=p.shape,bytes=p.size) for p in z],logical=mapping(z)),indent=2))
        else:
            import io
            f=io.BytesIO();np.savez(f,**logical(z));atomic(a.output,f.getvalue())
if __name__=='__main__':main()
