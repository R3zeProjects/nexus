"""Budgeted optimization. Selection sees calibration only. Verification is one-shot.
The current native profile family is deliberately limited to the supported transformer.
"""
from dataclasses import asdict,dataclass
import hashlib,math,os,tempfile
from pathlib import Path
import torch
from torch.nn import functional as F
from . import codec,losses
from .adapters import reference
from .contracts import Target,Profile,SearchBudget,gate
from .data import check_splits
from .metrics import score,compare
from .model import Shared,MetricShared,HeadComp
from .runtime import build_runtime,build_archive_runtime,storage,MODES

@dataclass(slots=True)
class Result:
    status:str
    report:dict
    archive:bytes|None
    @property
    def accepted(self):return self.status=='accepted'
    def save(self,path):
        if not self.accepted or self.archive is None:raise RuntimeError('cannot publish rejected result')
        p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
        fd,tmp=tempfile.mkstemp(prefix='.weightopt-',dir=p.parent)
        try:
            with os.fdopen(fd,'wb') as f:f.write(self.archive);f.flush();os.fsync(f.fileno())
            os.replace(tmp,p)
        finally:Path(tmp).unlink(missing_ok=True)
        return p

@torch.no_grad()
def initialize(teacher,profile):
    ranks=dict(zip(('R','H','F','E','P'),profile.ranks));src=Shared(ranks,teacher,2,2);base=MetricShared(ranks,2,2,profile.metric_rank,src,True);m=HeadComp(base,profile.correction_rank,profile.correction_bits);m.base.requires_grad_(True)
    if m.rank:m.v.normal_(0,.02) # U=0, V nonzero: avoids zero-gradient bilinear initialization.
    return m

def export_aware(model,profile):
    model.base.export_fixed_bits=profile.fixed_bits
    for group in (model.base.bases,model.base.cores):
        for matrix in group.values():matrix.export_scale_bits=profile.scale_bits
    model.base.requires_grad_(True)
    return model

def profile_from(model,objective='control'):
    return Profile(tuple(model.base.ranks[k] for k in ('R','H','F','E','P')),model.base.metric_rank,model.rank,model.bits,4,4,objective)

def objective(m,x,y,t,mode,step,steps):
    if mode in ('local','global','joint'):
        z,hs,_=losses.trace(m,x);ref,rs=losses.dense_trace(t,x);kl=losses.kd(z,ref);ce=F.cross_entropy(z.reshape(-1,256),y.reshape(-1));geo=sum(losses.geometry(a,b) for a,b in zip(hs,rs))/len(hs)
        loc=sum(losses.relative_mse(a,b) for a,b in zip(hs,rs))/len(hs)
        return .7*ce+.2*kl+.1*(geo if mode=='global' else loc if mode=='local' else .5*(geo+loc))
    z0,h=m.base(x,return_features=True);z=m.correction(z0,h)
    with torch.no_grad():ref=t(x)
    ce=F.cross_entropy(z.reshape(-1,256),y.reshape(-1));T=losses.temperature(step,steps) if mode=='thermal' else 1.;kl=losses.kd(z,ref,T)
    if mode in ('control','thermal'):return .75*ce+.25*kl
    extra={'electric':lambda:losses.electric_energy(z,ref,T),'damping':lambda:losses.damping(z,ref),'resonance':lambda:losses.resonance(z,ref),'interference':lambda:losses.interference(m,z0,h,ref),'elastic':lambda:losses.elastic(z,ref),'pressure':lambda:losses.pressure(z,ref,y)}[mode]()
    return .75*ce+.125*kl+.125*extra

def train_candidates(teacher,model,profile,training,budget,generator):
    # Yield serialized checkpoints, never the transient training model.
    model=export_aware(model,profile);optim=torch.optim.AdamW(model.parameters(),lr=budget.lr,weight_decay=.002)
    for step in range(budget.steps+1):
        if step==0 or step%budget.checkpoint_interval==0 or step==budget.steps:
            yield step,codec.encode(model,profile.fixed_bits,profile.scale_bits)
        if step==budget.steps:break
        d=training[step%len(training)];idx=torch.randint(0,len(d.x),(budget.batch_size,),generator=generator);x,y=d.x[idx],d.y[idx];optim.zero_grad(set_to_none=True);l=objective(model,x,y,teacher,profile.objective,step,budget.steps)
        if not bool(torch.isfinite(l)):raise ValueError('nonfinite training loss')
        l.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);optim.step()
        for g in optim.param_groups:g['lr']=budget.lr*(.25+.75*(1+math.cos(math.pi*(step+1)/budget.steps))/2)

class WeightOpt:
    def __init__(self,model):
        self._teacher=reference(model);self.parameters=sum(p.numel() for p in self._teacher.parameters());self.reference_bytes=self.parameters*2
        h=hashlib.sha256()
        for name,value in sorted(self._teacher.state_dict().items()):h.update(name.encode());h.update(str(tuple(value.shape)).encode());h.update(value.contiguous().numpy().astype("<f4",copy=False).tobytes())
        self.reference_sha256=h.hexdigest()

    def optimize(self,target:Target,calibration,validation,*,training=(),profiles=None,warm_starts=(),refine_warm=False,budget=SearchBudget(),runtime_mode='packed',improve_over=None):
        calibration=tuple(calibration);validation=tuple(validation);training=tuple(training);warm_starts=tuple(warm_starts)
        if profiles is None:
            from .analysis import suggest_profiles
            profiles=() if warm_starts else suggest_profiles(self._teacher,target)
        profiles=tuple(profiles)
        check_splits(training,calibration,validation)
        if runtime_mode not in MODES:raise ValueError('runtime_mode')
        if (profiles or refine_warm) and budget.steps and not training:raise ValueError('training data required for training steps')
        if not profiles and not warm_starts:raise ValueError('supply rank profiles or warm-start candidates')
        if any(not isinstance(p,Profile) for p in profiles):raise TypeError('Profile required')
        calref={d.name:score(self._teacher,d,budget.batch_size) for d in calibration}
        if any(s.correct==0 for s in calref.values()):raise ValueError('undefined accuracy ratio: reference has zero correct predictions')
        report=dict(version='1.3.0',architecture='byte_transformer_128_4_64',target=asdict(target),reference_parameters=self.parameters,reference_sha256=self.reference_sha256,reference_fp16_bytes=self.reference_bytes,max_archive_bytes=target.budget(self.reference_bytes),runtime_mode=runtime_mode,search_budget=asdict(budget),trials=[],selection_rule='feasible calibration only; minimize token-weighted CE, then maximize min retention, then minimize archive bytes',validation_policy='one frozen candidate; no retry on validation',memory_scope='persistent tensor payload only; not RSS/VRAM or temporary scratch')
        anchor=None;anchor_cal=None
        if improve_over is not None:
            anchor=bytes(improve_over) if isinstance(improve_over,(bytes,bytearray,memoryview)) else Path(improve_over).read_bytes()
            anchor_cal=compare(build_archive_runtime(anchor,runtime_mode),calibration,calref,budget.batch_size)
            report['improve_over_sha256']=hashlib.sha256(anchor).hexdigest();report['baseline_calibration']=asdict(anchor_cal)
        best=None; best_score=None;seen=set();gen=torch.Generator().manual_seed(budget.seed)
        def consider(data,name):
            nonlocal best,best_score
            if len(report['trials'])>=budget.max_trials:return
            digest=hashlib.sha256(data).hexdigest()
            if digest in seen:return
            seen.add(digest);row=dict(name=name,sha256=digest,archive_bytes=len(data),compression=self.reference_bytes/len(data) if data else None,calibration=None,resident_bytes=None,accepted=False,reasons=[])
            if not data or len(data)>target.budget(self.reference_bytes):row['reasons']=['compression'];report['trials'].append(row);return
            try:
                rt=build_archive_runtime(data,runtime_mode);resident=storage(rt);row['resident_bytes']=resident
                if target.max_resident_bytes is not None and resident>target.max_resident_bytes:row['reasons']=['resident_tensor_budget'];report['trials'].append(row);return
                metrics=compare(rt,calibration,calref,budget.batch_size);decision=gate(target,self.reference_bytes,len(data),metrics,resident);reasons=list(decision.reasons)
                if anchor_cal is not None:
                    if metrics.retention<anchor_cal.retention:reasons.append('accuracy_regression')
                    if metrics.ppl>=anchor_cal.ppl:reasons.append('perplexity_not_improved')
                row.update(calibration=asdict(metrics),accepted=not reasons,reasons=reasons)
                if not reasons:
                    key=(metrics.ppl,-metrics.min_retention,len(data),digest)
                    if best_score is None or key<best_score:best_score=key;best=(data,row)
            except (ValueError,RuntimeError,OverflowError,IndexError) as exc:row['reasons']=['candidate_error'];row['error']=str(exc)
            report['trials'].append(row)
        # fork_rng ensures initialization doesn't alter process RNG state.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(budget.seed)
            for source in warm_starts:
                if len(report['trials'])>=budget.max_trials:break
                data=bytes(source) if isinstance(source,(bytes,bytearray,memoryview)) else Path(source).read_bytes();name='warm:'+('bytes' if isinstance(source,(bytes,bytearray,memoryview)) else Path(source).name);consider(data,name)
                if refine_warm and len(report['trials'])<budget.max_trials:
                    try:
                        model=codec.decode(data);pr=profile_from(model)
                        for step,b in train_candidates(self._teacher,model,pr,training,budget,gen):
                            consider(b,f'{name}:step{step}')
                            if len(report['trials'])>=budget.max_trials:break
                    except (ValueError,RuntimeError,IndexError,OverflowError) as exc:report.setdefault('search_errors',[]).append(dict(source=name,error=str(exc)))
            for i,pr in enumerate(profiles):
                if len(report['trials'])>=budget.max_trials:break
                try:
                    for step,b in train_candidates(self._teacher,initialize(self._teacher,pr),pr,training,budget,gen):
                        consider(b,f'profile{i}:step{step}:{pr.objective}')
                        if len(report['trials'])>=budget.max_trials:break
                except (ValueError,RuntimeError,OverflowError) as exc:report.setdefault('search_errors',[]).append(dict(profile=asdict(pr),error=str(exc)))
        if best is None:
            report.update(status='no_calibration_candidate',selected=None,validation=None);return Result(report['status'],report,None)
        data,row=best;report['selected']={k:v for k,v in row.items() if k!='calibration'};report['selected_calibration']=row['calibration']
        # Only here access held-out logits/scores. Do not select alternative based on verification.
        vref={d.name:score(self._teacher,d,budget.batch_size) for d in validation}
        try:
            rt=build_archive_runtime(data,runtime_mode);metrics=compare(rt,validation,vref,budget.batch_size);decision=gate(target,self.reference_bytes,len(data),metrics,storage(rt));report['validation']=asdict(metrics);report['validation_reasons']=list(decision.reasons)
            if anchor is not None:
                before=compare(build_archive_runtime(anchor,runtime_mode),validation,vref,budget.batch_size);report['baseline_validation']=asdict(before)
                if metrics.retention<before.retention:report['validation_reasons'].append('accuracy_regression')
                if metrics.ppl>=before.ppl:report['validation_reasons'].append('perplexity_not_improved')
            report['status']='accepted' if not report['validation_reasons'] else 'validation_rejected'
        except (ValueError,RuntimeError,OverflowError) as exc:report.update(status='validation_rejected',validation=None,validation_reasons=['validation_error'],validation_error=str(exc))
        return Result(report['status'],report,data if report['status']=='accepted' else None)

    def optimize_auxiliary(self, target:Target, archive, training, calibration, validation, *, max_auxiliary_bytes=353, budget=SearchBudget(steps=0,max_trials=24,batch_size=32), runtime_mode='packed'):
        """Learn a bounded WOA1 correction and enforce non-regression against the base.

        Only the training corpus contributes correction values; calibration chooses
        among candidates, and held-out verification is performed once. WOC4 input.
        No corpus or reference network is needed for runtime inference.
        """
        from .auxiliary import wrap,unwrap,HEADER
        from .auxfit import cache,fit_candidates
        training=tuple(training);calibration=tuple(calibration);validation=tuple(validation)
        check_splits(training,calibration,validation)
        if not training:raise ValueError('training corpus required')
        if not isinstance(max_auxiliary_bytes,int) or not HEADER.size<=max_auxiliary_bytes<=4096:raise ValueError('auxiliary byte limit')
        base=bytes(archive) if isinstance(archive,(bytes,bytearray,memoryview)) else Path(archive).read_bytes()
        _,existing=unwrap(base)
        if existing is not None:raise ValueError('supply the original WOC4 base, not WOA1')
        limit=min(max_auxiliary_bytes,target.budget(self.reference_bytes)-len(base))
        if limit<HEADER.size:
            return Result('no_calibration_candidate',{'reason':'insufficient auxiliary byte budget','target':asdict(target),'base_bytes':len(base),'auxiliary_limit':limit},None)
        tr=cache(build_archive_runtime(base,runtime_mode),training,budget.batch_size)
        tt=cache(self._teacher,training,budget.batch_size)
        candidates=[];seen=set()
        for arity,reg,damp,mix in (((2,3),4.,.55,0.),((2,3),4.,.55,.25),((3,),6.,.6,0.)):
            for c in fit_candidates(tr,limit,batch_rounds=3,regularization=reg,damping=damp,arity=arity,teacher_groups=tt,teacher_mix=mix):
                data=wrap(base,c);h=hashlib.sha256(data).digest()
                if h not in seen:candidates.append(data);seen.add(h)
                if len(candidates)>=budget.max_trials:break
            if len(candidates)>=budget.max_trials:break
        del tr,tt
        return self.optimize(target,calibration,validation,training=training,profiles=(),warm_starts=candidates,budget=budget,runtime_mode=runtime_mode,improve_over=base)

    def optimize_perplexity(self,target:Target,archive,training,calibration,validation,*,max_auxiliary_bytes=4096,budget=SearchBudget(steps=0,max_trials=8,batch_size=32),runtime_mode='packed'):
        """Refine an existing WOC4/WOA1 with causal sparse Newton correction.

        The input archive is the non-regression anchor. No original text corpus
        is required during inference. Only serialized candidates are evaluated;
        validation is consulted once by optimize(). Memory policy is unchanged.
        This method does not change the base matrix ranks; the experimental
        rank-expansion/QAT search is provided separately in examples.
        """
        from .auxiliary import wrap,unwrap,Correction,HEADER
        from .auxfit import cache
        from .pplfit import refine
        training=tuple(training);calibration=tuple(calibration);validation=tuple(validation)
        check_splits(training,calibration,validation)
        if not training:raise ValueError('training corpus required')
        if not isinstance(max_auxiliary_bytes,int) or not HEADER.size<=max_auxiliary_bytes<=4096:raise ValueError('auxiliary byte limit')
        anchor=bytes(archive) if isinstance(archive,(bytes,bytearray,memoryview)) else Path(archive).read_bytes()
        base,initial=unwrap(anchor);initial=initial or Correction()
        limit=min(max_auxiliary_bytes,target.budget(self.reference_bytes)-len(base))
        if limit<initial.bytes:return Result('no_calibration_candidate',{'reason':'insufficient auxiliary byte budget','target':asdict(target),'base_bytes':len(base),'auxiliary_limit':limit},None)
        train=cache(build_archive_runtime(base,runtime_mode),training,budget.batch_size)
        teacher=cache(self._teacher,training,budget.batch_size)
        candidates=[];seen=set()
        for mix,ridge in ((0.,6.),(.25,10.)):
            for i,c in enumerate(refine(train,initial,limit,rounds=3,ridge=ridge,damping=.7,teacher_groups=teacher,teacher_mix=mix)):
                if not i:continue
                data=wrap(base,c);digest=hashlib.sha256(data).digest()
                if digest not in seen:seen.add(digest);candidates.append(data)
                if len(candidates)>=budget.max_trials:break
            if len(candidates)>=budget.max_trials:break
        del train,teacher
        if not candidates:return Result('no_calibration_candidate',{'reason':'no unique refinement','target':asdict(target)},None)
        return self.optimize(target,calibration,validation,training=training,profiles=(),warm_starts=candidates,budget=budget,runtime_mode=runtime_mode,improve_over=anchor)
