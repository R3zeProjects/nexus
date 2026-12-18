from dataclasses import dataclass,asdict
import math
import torch
from torch.nn import functional as F

@dataclass(frozen=True, slots=True)
class Score:
    tokens:int
    correct:int
    nll:float
    @property
    def accuracy(self):return self.correct/self.tokens
    @property
    def ce(self):return self.nll/self.tokens
    @property
    def ppl(self):return math.exp(self.ce)

@dataclass(frozen=True, slots=True)
class Quality:
    tokens:int
    reference_accuracy:float
    accuracy:float
    retention:float
    min_retention:float
    ppl:float
    reference_ppl:float
    ppl_ratio:float
    max_ppl_ratio:float
    groups:tuple[dict,...]

@torch.inference_mode()
def score(model,dataset,batch=16):
    n=correct=0;total=0.
    for x,y in zip(dataset.x.split(batch),dataset.y.split(batch)):
        z=model(x)
        if z.shape!=(*y.shape,256) or not bool(torch.isfinite(z).all()):raise ValueError('invalid logits')
        total+=float(F.cross_entropy(z.reshape(-1,256),y.reshape(-1),reduction='sum'));correct+=int((z.argmax(-1)==y).sum());n+=y.numel()
    return Score(n,correct,total)

def compare(model,datasets,baseline,batch=16):
    rows=[];sc=[];ref=[]
    for d in datasets:
        a=score(model,d,batch);b=baseline[d.name]
        if a.tokens!=b.tokens or b.correct==0:raise ValueError('reference score invalid or zero accuracy')
        sc.append(a);ref.append(b);rows.append(dict(name=d.name,tokens=a.tokens,correct=a.correct,reference_correct=b.correct,accuracy=a.accuracy,reference_accuracy=b.accuracy,retention=a.correct/b.correct,ppl=a.ppl,reference_ppl=b.ppl,ppl_ratio=math.exp(a.ce-b.ce),dataset_sha256=d.digest))
    n=sum(v.tokens for v in sc);a=sum(v.correct for v in sc);b=sum(v.correct for v in ref);ce=sum(v.nll for v in sc)/n;rc=sum(v.nll for v in ref)/n
    return Quality(n,b/n,a/n,a/b,min(r['retention'] for r in rows),math.exp(ce),math.exp(rc),math.exp(ce-rc),max(r['ppl_ratio'] for r in rows),tuple(rows))
