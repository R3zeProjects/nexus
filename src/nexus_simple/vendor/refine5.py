"""Byte-preserving discrete coordinate optimization after additive compensation.
For scalar quantized groups, exact single-coordinate updates use the full
calibration covariance. Every accepted decoded record must improve its score.
"""
from dataclasses import replace
import struct
import numpy as np
from rnc3_codec import F,Q,BIN,TERN,RAW,ROT,Reader,pack,decode,qencode,bencode,tencode,rawencode,rencode
from rnc5 import mapping,logical,size,shared_basis,coeff,factor_record,binary_cov
from rnc4 import factor,error

def scalar_refine(record,w,H,sweeps=1):
    m,d=w.shape;n=m*d;mode=record[0];C=factor(H);H=(C@C.T).astype(np.float64);target=w.astype(np.float64)
    def loss(p):return error(w,decode(p,w.shape),C)
    if mode not in (Q,BIN,TERN,RAW,ROT):return record
    h=np.diag(H).astype(F);candidates=[record]
    if mode==RAW:candidates.append(rawencode(w)[0])
    elif mode==ROT:
        if record[1]==Q:
            _,_,bits,g=struct.unpack('<BBBH',record[:5]);candidates.append(rencode(w,h,bits,g)[0])
    else:
        r=Reader(record);r.u8();b=r.u8() if mode!=TERN else 2;g=r.u16()
        if mode==Q:candidates.append(qencode(w,h,b,g)[0])
        elif mode==TERN:candidates.append(tencode(w,h,g)[0])
        elif mode==BIN:
            candidates.append(bencode(w,h,b,g)[0])
            if d%g==0:candidates.append(binary_cov(w,H,b,g,1,False)[0])
        # Use the better initializer, then optimize codes at fixed scales.
        p=min((p for p in candidates if len(p)==len(record)),key=loss);r=Reader(p);r.u8();r.u8() if mode!=TERN else None;r.u16();ng=(n+g-1)//g;ix=np.arange(n).reshape(m,d)//g
        sc=[];codes=[];levels=b if mode==BIN else 1;k=(1<<(b-1))-1
        for _ in range(levels):
            sc.append(r.scales(ng).copy());v=r.codes(n,1 if mode==BIN else b).reshape(m,d).astype(np.int16);codes.append(v*2-1 if mode==BIN else v-k)
        scales=[s[ix].astype(np.float64) for s in sc];e=target-sum(q*s for q,s in zip(codes,scales));eh=e@H;diag=np.diag(H)
        for _ in range(sweeps):
            for q,s in zip(codes,scales):
                for j in range(d):
                    if mode==BIN:
                        delta=-2*q[:,j]*s[:,j];better=(-2*delta*eh[:,j]+delta*delta*diag[j]) < -1e-14;new=np.where(better,-q[:,j],q[:,j])
                    else:
                        delta=np.divide(eh[:,j],diag[j]*s[:,j],out=np.zeros(m),where=(diag[j]*s[:,j])>1e-20);new=np.clip(np.rint(q[:,j]+delta),-k,k).astype(np.int16)
                    change=(new-q[:,j])*s[:,j];q[:,j]=new;e[:,j]-=change;eh-=change[:,None]*H[j]
        if mode==BIN:
            p=struct.pack('<BBH',mode,b,g)+b''.join(s.tobytes()+pack(q>0,1) for s,q in zip(sc,codes))
        else:
            p=(struct.pack('<BH',mode,g) if mode==TERN else struct.pack('<BBH',mode,b,g))+sc[0].tobytes()+pack((codes[0]+k).astype(np.uint8),b)
        candidates.append(p)
    return min((p for p in candidates if len(p)==len(record)),key=loss)

def refine_tensor(p,target,H,sweeps=1):
    out=[]
    for i,r in enumerate(p.records):out.append(scalar_refine(r,target[i*p.rows:i*p.rows+min(p.rows,p.shape[0]-i*p.rows)],H,sweeps))
    return replace(p,records=tuple(out))

def polish(items,ws,hs,imps,passes=2,seed=11):
    """Alternate base code updates, shared basis refitting, residual updates.
    Hard invariant: exactly same physical tensor metadata and per-record size.
    All accepted updates reduce regularized calibration covariance SSE.
    """
    mp=mapping(items);cur={p.name:p for p in items};C={n:factor(hs[n]) for n in ws};changed=0
    def objective(q,names):
        needed=set(names)|{k for n in names for a,g in mp[n] for k in ((a,) if g is None else (a,g))}
        dense={k:q[k].dense() for k in needed};total=0.
        for n in names:
            w=dense[n].copy()
            for a,g in mp[n]:w+=dense[a] if g is None else dense[a]@dense[g]
            total+=imps[n]*error(ws[n],w,C[n])
        return total
    # Cache dense physical components inside each pass; for small/medium research models only.
    def rest(n,skip):
        z=cur[n].dense() if skip!=n else np.zeros_like(ws[n])
        for a,g in mp[n]:
            if a==skip or g==skip:continue
            z+=cur[a].dense() if g is None else cur[a].dense()@cur[g].dense()
        return z
    def accept(updates,names):
        nonlocal changed
        if any(cur[k].size!=v.size or cur[k].shape!=v.shape or cur[k].rows!=v.rows for k,v in updates.items()):return
        old={k:cur[k] for k in updates};before=objective(cur,names);cur.update(updates);after=objective(cur,names)
        if after<=before+1e-10:changed+=sum(old[k].records!=cur[k].records for k in old)
        else:cur.update(old)
    for _ in range(passes):
        # Update base against actual decoded compensation, not original unquantized factors.
        for n in ws:accept({n:refine_tensor(cur[n],ws[n]-rest(n,n),hs[n])},[n])
        # Joint refit each shared/individual basis; A fit to the actual quantized G.
        for gid in [k for k in cur if k.startswith('@r5/g/')]:
            links={n:a for n,terms in mp.items() for a,g in terms if g==gid};es={n:ws[n]-rest(n,gid) for n in links};rank=cur[gid].shape[0]
            G=shared_basis(es,hs,imps,rank,seed,iterations=1 if len(links)>1 else 0);gp=factor_record(gid,G);Gq=gp.dense();updates={gid:gp}
            for n,a in links.items():updates[a]=factor_record(a,coeff(es[n],hs[n],Gq))
            accept(updates,list(links))
        for n,terms in mp.items():
            for a,g in terms:
                if g is None:accept({a:refine_tensor(cur[a],ws[n]-rest(n,a),hs[n])},[n])
    result=tuple(cur[p.name] for p in items);assert size(result)==size(items);return result,changed
