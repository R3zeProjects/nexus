"""Independent full-attention reference for a real (synthetic-weight) 3-layer GGUF transformer.
No external model/download required. This is a numerical test, not a language-quality benchmark.
"""
import pathlib, struct, tempfile, subprocess, sys, shutil, re
import numpy as np
EXE = sys.argv[1]
D, H, KH, HD, FF, L, V, CTX = 32, 4, 2, 8, 64, 3, 64, 256
EPS, BASE = np.float32(1e-5), 10000.0
rng = np.random.default_rng(20261204)

def st(s):
    s=s.encode();return struct.pack('<Q',len(s))+s

def make_model(path, mixed=False):
    tokens=['<unk>','<s>','</s>','▁','a','b','▁a','ab','▁ab']+[f't{i}' for i in range(9,V)]
    scores=[0.,0.,0.,0.,0.,0.,1.,2.,3.]+[0.]*(V-9)
    meta={'general.architecture':(8,'llama'),'general.alignment':(4,32), 'llama.context_length':(4,CTX),
          'llama.embedding_length':(4,D),'llama.block_count':(4,L),'llama.feed_forward_length':(4,FF),
          'llama.attention.head_count':(4,H),'llama.attention.head_count_kv':(4,KH),
          'llama.rope.dimension_count':(4,HD),'llama.attention.layer_norm_rms_epsilon':(6,float(EPS)),
          'llama.rope.freq_base':(6,BASE),'tokenizer.ggml.model':(8,'llama'),
          'tokenizer.ggml.tokens':(9,(8,tokens)), 'tokenizer.ggml.scores':(9,(6,scores)),
          'tokenizer.ggml.token_type':(9,(5,[2,3,3]+[1]*(V-3))),
          'tokenizer.ggml.bos_token_id':(4,1),'tokenizer.ggml.eos_token_id':(4,2)}
    def scalar(t,v):return st(v) if t==8 else struct.pack({4:'<I',5:'<i',6:'<f'}[t],v)
    def meta_value(t,v):
        if t!=9:return scalar(t,v)
        subtype,items=v;return struct.pack('<IQ',subtype,len(items))+b''.join(scalar(subtype,x) for x in items)
    weights={}; entries=[]; data=bytearray()
    def add(name,shape,typ=0,norm=False):
        a=(1+rng.normal(0,.1,shape) if norm else rng.normal(0,.16,shape)).astype(np.float32)
        if typ==0:raw=a.astype('<f4').tobytes()
        elif typ==1:raw=a.astype('<f2').tobytes();a=np.frombuffer(raw,'<f2').astype(np.float32).reshape(shape)
        elif typ in (2,8):
            raw=bytearray();new=[]
            for block in a.reshape(-1,32):
                scale=np.float16(.0625 if typ==2 else .00390625); codes=np.clip(np.rint(block/float(scale)), -8 if typ==2 else -128,7 if typ==2 else 127).astype(np.int32)
                raw+=struct.pack('<e',float(scale))
                if typ==2: raw+=bytes(((codes[:16]+8)|((codes[16:]+8)<<4)).tolist())
                else:raw+=codes.astype(np.int8).tobytes()
                new.extend((codes*float(scale)).tolist())
            a=np.array(new,dtype=np.float32).reshape(shape)
        else:raise AssertionError(typ)
        while len(data)%32:data.append(0)
        entries.append(st(name)+struct.pack('<I',len(shape))+b''.join(struct.pack('<Q',n) for n in reversed(shape))+struct.pack('<IQ',typ,len(data)));data.extend(raw);weights[name]=a
    add('token_embd.weight',(V,D),1 if mixed else 0)
    add('output_norm.weight',(D,),norm=True);add('output.weight',(V,D),2 if mixed else 0)
    for i in range(L):
        p=f'blk.{i}.';add(p+'attn_norm.weight',(D,),norm=True);add(p+'ffn_norm.weight',(D,),norm=True)
        for n,shape in [('attn_q',(D,D)),('attn_k',(KH*HD,D)),('attn_v',(KH*HD,D)),('attn_output',(D,D)),('ffn_gate',(FF,D)),('ffn_up',(FF,D)),('ffn_down',(D,FF))]:add(p+n+'.weight',shape,8 if mixed and i%2 else 1 if mixed else 0)
    header=b'GGUF'+struct.pack('<IQQ',3,len(entries),len(meta))+b''.join(st(k)+struct.pack('<I',t)+meta_value(t,v) for k,(t,v) in meta.items())+b''.join(entries)
    path.write_bytes(header+b'\0'*((-len(header))%32)+data)
    return weights

def reference(w,tokens):
    # Full matrix softmax, independent of the C++ online update formula.
    K=np.zeros((L,len(tokens),KH,HD),np.float32);Vs=np.zeros_like(K);output=[]
    def mm(name,x):return (w[name].astype(np.float64)@x.astype(np.float64)).astype(np.float32)
    def norm(name,x):return (w[name].astype(np.float64)*x.astype(np.float64)/np.sqrt(np.mean(x.astype(np.float64)**2)+float(EPS))).astype(np.float32)
    def rot(x,pos):
        x=x.reshape(-1,HD).copy();a=pos*BASE**(-np.arange(0,HD,2)/HD);u=x[:,::2].astype(np.float64);v=x[:,1::2].astype(np.float64)
        x[:,::2]=u*np.cos(a)-v*np.sin(a);x[:,1::2]=u*np.sin(a)+v*np.cos(a);return x
    for pos,t in enumerate(tokens):
        x=w['token_embd.weight'][t].copy()
        for i in range(L):
            p=f'blk.{i}.';h=norm(p+'attn_norm.weight',x);q=rot(mm(p+'attn_q.weight',h),pos);K[i,pos]=rot(mm(p+'attn_k.weight',h),pos);Vs[i,pos]=mm(p+'attn_v.weight',h).reshape(KH,HD)
            # Map query heads to shared KV heads.
            k=np.repeat(K[i,:pos+1],H//KH,axis=1).astype(np.float64);v=np.repeat(Vs[i,:pos+1],H//KH,axis=1).astype(np.float64)
            z=np.einsum('thd,hd->th',k,q.astype(np.float64))/np.sqrt(HD);a=np.exp(z-z.max(axis=0));a/=a.sum(axis=0);att=np.einsum('th,thd->hd',a,v).astype(np.float32).ravel()
            x+=mm(p+'attn_output.weight',att);h=norm(p+'ffn_norm.weight',x);gate=mm(p+'ffn_gate.weight',h).astype(np.float64);up=mm(p+'ffn_up.weight',h).astype(np.float64);x+=mm(p+'ffn_down.weight',(gate/(1+np.exp(-gate))*up).astype(np.float32))
        output.append(mm('output.weight',norm('output_norm.weight',x)))
    return np.array(output)

def run(root,model,name,tokens=None,extra=(),ok=True):
    args=[EXE,'--model',str(model),'--work',str(root/(name+'.work'))]
    if tokens is not None:
        f=root/(name+'.tokens');f.write_text(' '.join(map(str,tokens)));args+=['--tokens',str(f)]
    args+=list(map(str,extra));p=subprocess.run(args,capture_output=True,text=True)
    if (p.returncode==0)!=ok:raise RuntimeError(f'{name}: unexpected status {p.returncode}\n{p.stdout}\n{p.stderr}')
    return p.stdout if ok else p.stderr

def close(a,b,name):
    if a.shape!=b.shape:raise AssertionError((name,a.shape,b.shape))
    err=float(np.max(np.abs(a-b)));np.testing.assert_allclose(a,b,rtol=3e-5,atol=3e-5,err_msg=name)
    if not np.array_equal(a.argmax(axis=-1),b.argmax(axis=-1)):raise AssertionError(name+' argmax mismatch')
    print(name,'max_abs=',err)

with tempfile.TemporaryDirectory(prefix='acsoe-native-') as tmp:
    r=pathlib.Path(tmp);m=r/'model.gguf';w=make_model(m);seq=rng.integers(3,V,size=241).tolist();seq[0]=1;ref=reference(w,seq)
    for page,cache,chunk in [(1,0,1),(7,3,17),(64,0,32),(256,0,241)]:
        name=f'p{page}';trace=r/(name+'.trace');s=run(r,m,name,seq,['--page',page,'--cache',cache,'--chunk',chunk,'--trace-out',trace]);a=np.fromfile(trace,'<f4').reshape(-1,V);close(a,ref,name)
        peak=int(re.search(r'peak_page_bytes=(\d+)',s)[1]);total=int(re.search(r'kv_bytes=(\d+)',s)[1]);assert peak<=page*(cache+1)*KH*HD*2*4;assert total==len(seq)*L*KH*HD*2*4
        if page==7:print('memory metrics:',s.strip());assert int(re.search(r'cache_hits=(\d+)',s)[1])>0
    ck=r/'checkpoint';p1=r/'first.trace';p2=r/'second.trace';split=53
    run(r,m,'save',seq[:split],['--page',9,'--cache',2,'--trace-out',p1,'--checkpoint',ck]);run(r,m,'restore',seq[split:],['--restore',ck,'--page',17,'--cache',0,'--trace-out',p2]);close(np.concatenate([np.fromfile(p1,'<f4').reshape(-1,V),np.fromfile(p2,'<f4').reshape(-1,V)]),ref,'restore different page size')
    generated=r/'greedy.bin';s=run(r,m,'greedy',None,['--restore',ck,'--generate',5,'--logits-out',generated]);ids=[int(x) for x in re.search(r'generated_ids=(.*)',s)[1].split()];x=seq[:split].copy()
    for t in ids:assert t==reference(w,x)[-1].argmax();x.append(t)
    close(np.fromfile(generated,'<f4')[None,:],reference(w,x)[-1:],'greedy logits')
    text=r/'text.txt';text.write_text('ab a');out=r/'text.trace';run(r,m,'spm',None,['--text',text,'--trace-out',out]);close(np.fromfile(out,'<f4').reshape(-1,V),reference(w,[1,8,6]),'SPM BPE subset')
    changed=seq.copy();changed[0]=17;out=r/'changed.bin';run(r,m,'changed',changed,['--page',11,'--cache',0,'--logits-out',out]);a=np.fromfile(out,'<f4')[None,:];b=reference(w,changed)[-1:];close(a,b,'distant first-token dependency');delta=float(np.max(np.abs(a-ref[-1:])));assert delta>1e-5;print('first-token change delta=',delta)
    mixed=r/'mixed.gguf';wm=make_model(mixed,True);out=r/'mixed.trace';run(r,mixed,'mixed',seq[:83],['--page',13,'--trace-out',out]);close(np.fromfile(out,'<f4').reshape(-1,V),reference(wm,seq[:83]),'mixed F16 Q4_0 Q8_0')
    # Explicitly test extrapolation boundary separately; no quality claim.
    extended=seq+seq[:32];run(r,m,'limit',extended,['--page',16],ok=False);out=r/'extended.bin';run(r,m,'extended',extended,['--page',16,'--max-context',len(extended),'--allow-extended','--logits-out',out]);close(np.fromfile(out,'<f4')[None,:],reference(w,extended)[-1:],'explicit unscaled RoPE extrapolation')
    run(r,mixed,'wrong-model',None,['--restore',ck],ok=False)
    bad=r/'bad-checkpoint';shutil.copytree(ck,bad);f=bad/'layer-1.kv';data=bytearray(f.read_bytes());data[10]^=1;f.write_bytes(data);msg=run(r,m,'bad-kv',None,['--restore',bad],ok=False);assert 'checksum' in msg and not (r/'bad-kv.work').exists()
    trunc=r/'truncated.gguf';trunc.write_bytes(m.read_bytes()[:-100]);run(r,trunc,'truncated',[1],ok=False)
    run(r,m,'bad-page',[1],['--page',0],ok=False);run(r,m,'bad-token',[V],ok=False);run(r,m,'bad-extended',[1],['--max-context',CTX+1],ok=False)
    print('PASS native full transformer, checkpoint, generation, tokenizer, distant dependency, quantized inference and rejection paths')
