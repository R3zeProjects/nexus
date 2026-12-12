"""Reproducible CPU, RSS, logical SSD usage and exact-output integration benchmark."""
from pathlib import Path
import argparse, os, sys, json, random, time, hashlib, subprocess, tempfile, resource, re, platform
ROOT=Path(__file__).resolve().parent
BASE=Path(os.environ.get('NEXUS_AB_BASELINE', ROOT)).resolve()
CAND=Path(os.environ.get('NEXUS_AB_CANDIDATE', ROOT)).resolve()

def sha(x):return hashlib.sha256(repr(x).encode()).hexdigest()

def timed(fn):
    start=time.perf_counter();cpu=time.process_time();out=fn();return out, (time.perf_counter()-start)*1000,(time.process_time()-cpu)*1000

def files_bytes(path):return sum(x.stat().st_size for x in path.rglob('*') if x.is_file())
def load_model_fixture(base):
    import ast
    source=base/'nexus_simple/native/acsoe/tests/native_reference.py'
    tree=ast.parse(source.read_text());nodes=[]
    # Use only the repo's deterministic fixture declarations, not its CLI test main.
    for node in tree.body:
        if isinstance(node,ast.With):break
        if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='EXE' for t in node.targets):continue
        nodes.append(node)
    env={};exec(compile(ast.Module(body=nodes,type_ignores=[]),str(source),'exec'),env);return env

def worker(profile,case,seed):
    root=BASE if profile=='baseline' else CAND
    sys.path.insert(0,str(root))
    import numpy as np
    from nexus_simple import ACSOEClient
    rng=random.Random(seed)
    if case=='native':
        env=load_model_fixture(BASE);env['rng']=np.random.default_rng(seed)
        env.update(D=128,H=16,KH=4,HD=8,FF=256,L=3,V=128,CTX=256)
        with tempfile.TemporaryDirectory() as d:
            d=Path(d);model=d/'model.gguf';env['make_model'](model);exe=root/'build/acsoe/acsoe_native'
            token=d/'tokens';token.write_text(' '.join(str(rng.randrange(3,128)) for _ in range(160)))
            trace=d/'trace';cmd=[str(exe),'--model',str(model),'--tokens',str(token),'--work',str(d/'work'),'--page','32','--cache','8','--trace-out',str(trace)]
            t=time.perf_counter();before=resource.getrusage(resource.RUSAGE_CHILDREN);run=subprocess.run(cmd,capture_output=True,text=True,check=True);after=resource.getrusage(resource.RUSAGE_CHILDREN)
            return dict(case=case,profile=profile,seed=seed,digest=hashlib.sha256(trace.read_bytes()).hexdigest(),wall_ms=(time.perf_counter()-t)*1000,cpu_ms=((after.ru_utime+after.ru_stime)-(before.ru_utime+before.ru_stime))*1000,kv_read_bytes=int(re.search(r'kv_read_bytes=(\d+)',run.stdout)[1]))
    if case=='retention':
        env=load_model_fixture(BASE);env['rng']=np.random.default_rng(seed)
        with tempfile.TemporaryDirectory() as d:
            d=Path(d);model=d/'model.gguf';env['make_model'](model);exe=root/'build/acsoe/acsoe_native'
            options={'retain_latest':True} if profile=='candidate' else {}
            client=ACSOEClient(model,work_dir=d/'sessions',executable=exe,page_tokens=8,cache_pages=6,**options)
            hashes=[];sizes=[];stats=[]
            before=resource.getrusage(resource.RUSAGE_CHILDREN);t=time.perf_counter()
            for i in range(20):
                out=client.generate('ab a',max_new_tokens=2);cp=Path(out['checkpoint']);hashes.append((out['text'],[(f.name,hashlib.sha256(f.read_bytes()).hexdigest()) for f in sorted(cp.iterdir())]));sizes.append(files_bytes(client.work_dir));stats.append(out['stats'])
            after=resource.getrusage(resource.RUSAGE_CHILDREN)
            return dict(case=case,profile=profile,seed=seed,turns=20,digest=sha(hashes),wall_ms=(time.perf_counter()-t)*1000,cpu_ms=((after.ru_utime+after.ru_stime)-(before.ru_utime+before.ru_stime))*1000,logical_bytes=sizes[-1],retained_sizes=sizes,kv_read_bytes=sum(s['kv_read_bytes'] for s in stats),kv_write_bytes=sum(s['kv_write_bytes'] for s in stats))
    raise ValueError(case)

def main():
    if sys.argv[1:2]==['worker']:
        print(json.dumps(worker(sys.argv[2],sys.argv[3],int(sys.argv[4]))));return
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--baseline',type=Path,required=True)
    p.add_argument('--candidate',type=Path,default=Path.cwd())
    p.add_argument('--out',type=Path,default=Path('artifacts/native_ab.json'))
    args=p.parse_args()
    if not sys.platform.startswith('linux'):p.error('Linux-only benchmark')
    env={**os.environ,'PYTHONHASHSEED':'0','OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1',
         'NEXUS_AB_BASELINE':str(args.baseline.resolve()),'NEXUS_AB_CANDIDATE':str(args.candidate.resolve())}
    results=[]; failures=[]
    for case in ('native','retention'):
        for seed in (42,43,44):
            pair={};profiles=['baseline','candidate'];random.Random(seed).shuffle(profiles)
            for profile in profiles:
                r=json.loads(subprocess.check_output([sys.executable,__file__,'worker',profile,case,str(seed)],env=env,text=True,timeout=180))
                pair[profile]=r;results.append(r);print(json.dumps(r),flush=True)
            before,after=pair['baseline'],pair['candidate']
            if before['digest']!=after['digest']:failures.append(f'{case} seed {seed}: output mismatch')
            if after['kv_read_bytes']>before['kv_read_bytes']:failures.append(f'{case} seed {seed}: logical KV reads increased')
            if case=='retention':
                if after['logical_bytes']>=before['logical_bytes']:failures.append(f'{case} seed {seed}: retained storage not reduced')
                if after['kv_write_bytes']!=before['kv_write_bytes']:failures.append(f'{case} seed {seed}: logical write bytes changed')
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps({'system':platform.platform(),'note':'Logical KV operations and retained files; not physical SSD traffic. Synthetic GGUF, not language quality.','rows':results,'failures':failures},indent=2),encoding='utf-8')
    if failures:raise SystemExit('\n'.join(failures))
if __name__=='__main__':main()
