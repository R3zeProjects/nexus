"""CLI with explicit data roles. Rejected candidates never become deployable outputs."""
import argparse,json,sys
from pathlib import Path
import torch
from . import Dataset,Profile,Target,SearchBudget,WeightOpt,load_reference,Runtime,spectral_audit
from .codec import load

def main(argv=None):
    p=argparse.ArgumentParser(prog='weightopt');sub=p.add_subparsers(dest='command',required=True)
    q=sub.add_parser('compress');q.add_argument('--reference',required=True);q.add_argument('--train',nargs='*',default=[]);q.add_argument('--cal',nargs='+',required=True);q.add_argument('--verify',nargs='+',required=True);q.add_argument('--warm-start',action='append',default=[]);q.add_argument('--refine-warm',action='store_true');q.add_argument('--profile',action='append',help='R,H,F,E,P');q.add_argument('--objective',default='control');q.add_argument('--compression',type=float,default=100);q.add_argument('--quality',type=float,default=.9);q.add_argument('--max-ppl-ratio',type=float);q.add_argument('--max-resident-bytes',type=int);q.add_argument('--runtime',choices=('packed','packed_fast','packed_binary','packed_bitplanes','latent','gram','prepared','hot_basis'),default='packed');q.add_argument('--steps',type=int,default=200);q.add_argument('--checkpoint',type=int,default=50);q.add_argument('--max-trials',type=int,default=24);q.add_argument('--windows',type=int,default=128);q.add_argument('--threads',type=int,default=1);q.add_argument('--seed',type=int,default=20261203);q.add_argument('--output',required=True);q.add_argument('--report',required=True)
    q=sub.add_parser('auxiliary');q.add_argument('--reference',required=True);q.add_argument('--base',required=True);q.add_argument('--train',nargs='+',required=True);q.add_argument('--cal',nargs='+',required=True);q.add_argument('--verify',nargs='+',required=True);q.add_argument('--compression',type=float,default=98);q.add_argument('--quality',type=float,default=.90);q.add_argument('--max-ppl-ratio',type=float);q.add_argument('--max-resident-bytes',type=int,default=50000);q.add_argument('--auxiliary-bytes',type=int,default=353);q.add_argument('--runtime',default='packed');q.add_argument('--max-trials',type=int,default=24);q.add_argument('--windows',type=int,default=128);q.add_argument('--threads',type=int,default=1);q.add_argument('--seed',type=int,default=20261203);q.add_argument('--output',required=True);q.add_argument('--report',required=True)
    q=sub.add_parser('perplexity');q.add_argument('--reference',required=True);q.add_argument('--base',required=True);q.add_argument('--train',nargs='+',required=True);q.add_argument('--cal',nargs='+',required=True);q.add_argument('--verify',nargs='+',required=True);q.add_argument('--compression',type=float,default=90);q.add_argument('--quality',type=float,default=.90);q.add_argument('--max-ppl-ratio',type=float);q.add_argument('--max-resident-bytes',type=int,default=50000);q.add_argument('--auxiliary-bytes',type=int,default=4096);q.add_argument('--runtime',default='packed');q.add_argument('--max-trials',type=int,default=8);q.add_argument('--windows',type=int,default=128);q.add_argument('--threads',type=int,default=1);q.add_argument('--seed',type=int,default=20261203);q.add_argument('--output',required=True);q.add_argument('--report',required=True)
    q=sub.add_parser('inspect');q.add_argument('archive');q.add_argument('--runtime',default='packed');q.add_argument('--threads',type=int,default=1)
    q=sub.add_parser('audit');q.add_argument('--reference',required=True);q.add_argument('--threads',type=int,default=1)
    args=p.parse_args(argv);torch.set_num_threads(args.threads)
    if args.command=='inspect':
        a=Path(args.archive);from .auxiliary import unwrap;from .codec import decode;data,aux=unwrap(a.read_bytes());m=decode(data);rt=Runtime(a,args.runtime);print(json.dumps(dict(bytes=a.stat().st_size,ranks=m.base.ranks,metric_rank=m.base.metric_rank,correction_rank=m.rank,resident_tensor_bytes=rt.resident_bytes,backend=rt.backend,mode=args.runtime,auxiliary_bytes=0 if aux is None else aux.bytes,auxiliary_records=None if aux is None else dict(unary=len(aux.unary),pair=len(aux.pair),triple=len(aux.triple))),indent=2));return 0
    if args.command=='audit':print(json.dumps(spectral_audit(load_reference(args.reference)),indent=2));return 0
    if Path(args.report).resolve()==Path(args.output).resolve():p.error('report and output must be different paths')
    if Path(args.output).exists():p.error('output already exists: use a new path')
    def d(name,files,seed):return Dataset.from_files(name,files,args.windows,seed)
    train=(d('train',args.train,args.seed),) if args.train else ();cal=(d('cal',args.cal,args.seed+1),);verify=tuple(d(f'verify:{i}',[f],args.seed+2+i) for i,f in enumerate(args.verify))
    if args.command in ('auxiliary','perplexity'):
        target=Target(args.compression,args.quality,args.max_ppl_ratio,args.max_resident_bytes)
        engine=WeightOpt(load_reference(args.reference));fn=engine.optimize_auxiliary if args.command=='auxiliary' else engine.optimize_perplexity
        r=fn(target,args.base,train,cal,verify,max_auxiliary_bytes=args.auxiliary_bytes,budget=SearchBudget(steps=0,max_trials=args.max_trials,batch_size=32,seed=args.seed),runtime_mode=args.runtime)
        report=Path(args.report);report.parent.mkdir(parents=True,exist_ok=True);report.write_text(json.dumps(r.report,indent=2,allow_nan=False),encoding='utf-8');print(r.status)
        if r.accepted:r.save(args.output);return 0
        return 2
    ps=args.profile
    profiles=None if ps is None else tuple(Profile(tuple(map(int,s.split(','))),objective=args.objective) for s in ps)
    reference=load_reference(args.reference)
    if profiles is None and not args.warm_start and args.objective!='control':
        from dataclasses import replace
        from .analysis import suggest_profiles
        profiles=tuple(replace(p,objective=args.objective) for p in suggest_profiles(reference,Target(args.compression,args.quality,args.max_ppl_ratio,args.max_resident_bytes)))
    budget=SearchBudget(steps=args.steps,checkpoint_interval=args.checkpoint,max_trials=args.max_trials,seed=args.seed)
    r=WeightOpt(reference).optimize(Target(args.compression,args.quality,args.max_ppl_ratio,args.max_resident_bytes),cal,verify,training=train,profiles=profiles,warm_starts=args.warm_start,refine_warm=args.refine_warm,budget=budget,runtime_mode=args.runtime)
    report=Path(args.report);report.parent.mkdir(parents=True,exist_ok=True);report.write_text(json.dumps(r.report,indent=2,allow_nan=False),encoding='utf-8');print(r.status)
    if r.accepted:r.save(args.output);return 0
    return 2

if __name__=='__main__':raise SystemExit(main())
