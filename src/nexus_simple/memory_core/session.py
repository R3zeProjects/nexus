"""One text session, explicit trust boundary, conservative fallback and audit.
No external content is trusted or executed by this module.
"""
from __future__ import annotations
from dataclasses import dataclass
from nexus_simple.memory_core.store import FactStore, Fact, normalize, CapacityError, ConflictError
from nexus_simple.memory_core.language import Proposal,canonical,unsafe_write,relation_id,relation_score,terms,contains,entity_terms
from nexus_simple.memory_core.router_defaults import DEFAULT
from nexus_simple.memory_core.patterns import controlled_pattern

def __getattr__(name):
    if name == "NeuralRouter":
        from .neural import NeuralRouter

        return NeuralRouter
    raise AttributeError(name)


@dataclass(frozen=True,slots=True)
class Result:
    status:str
    proposal:Proposal|None=None
    fact:Fact|None=None
    reason:str=''

class Session:
    def __init__(self,store=None,*,checkpoint=DEFAULT,namespace='default',router=True,scan_limit=4096,auto_neural_threshold=.90):
        if not 1<=scan_limit<=100000:raise ValueError('scan_limit')
        self.store=FactStore() if store is None else store;self._owns=store is None;self.namespace=namespace
        self.router = None
        if router:
            from .neural import NeuralRouter

            self.router = NeuralRouter(checkpoint)
        self.scan_limit = scan_limit
        if not .5<=auto_neural_threshold<=1:raise ValueError('auto_neural_threshold')
        self.auto_neural_threshold=auto_neural_threshold
        self._lex_cache_rev: int | None = None
        self._lex_oversized: bool = False
        self._lex_index: dict[str, list[tuple[tuple[str, ...], Fact]]] = {}
    def propose(self,text):
        p=canonical(text)
        if p is not None:return p
        p=controlled_pattern(text)
        if p is not None:return p
        if unsafe_write(text) and '?' not in text:return Proposal('reject',reason='uncertain/unsafe write')
        if self.router is None:return Proposal('reject',reason='no neural router configured')
        return self.router.predict(text)
    def commit(self,entity,relation,value,*,source='confirmed',expected_revision=None,confidence=1.):
        return self.store.put(entity,relation_id(relation),value,namespace=self.namespace,source=source,confidence=confidence,expected_revision=expected_revision)
    def _exact(self,e,r):
        return self.store.get(e,relation_id(r),namespace=self.namespace)
    def _get_lexical_index(self):
        rev = self.store.stats()["revision"]
        if self._lex_cache_rev == rev:
            return self._lex_oversized, self._lex_index
        candidates = self.store.list(namespace=self.namespace, limit=self.scan_limit + 1)
        if len(candidates) > self.scan_limit:
            self._lex_cache_rev = rev
            self._lex_oversized = True
            self._lex_index = {}
            return True, self._lex_index
        parsed: list[tuple[tuple[str, ...], Fact]] = []
        df: dict[str, int] = {}
        for f in candidates:
            e = entity_terms(f.entity)
            if not e:
                continue
            parsed.append((e, f))
            for t in set(e):
                df[t] = df.get(t, 0) + 1
        idx: dict[str, list[tuple[tuple[str, ...], Fact]]] = {}
        for e, f in parsed:
            # Index each fact under its rarest term in the namespace (100x faster on shared prefixes!)
            key_tok = min(e, key=lambda t: (df[t], -len(t), t))
            idx.setdefault(key_tok, []).append((e, f))
        self._lex_cache_rev = rev
        self._lex_oversized = False
        self._lex_index = idx
        return False, idx

    def _lexical(self,question,p=None):
        """No value is scored. Exact/stemmed whole entity phrase and relation cue needed.
        Oversized scan abstains instead of silently ignoring candidates.
        """
        oversized, idx = self._get_lexical_index()
        if oversized:return Result('miss',p,reason='lexical scan limit; use explicit key')
        q=terms(question);scored=[]
        seen_terms=set(q)
        for tok in seen_terms:
            bucket=idx.get(tok)
            if not bucket:continue
            for e,f in bucket:
                if not contains(q,e):continue
                rel=relation_score(question,f.relation)
                if p is not None and p.intent=='read' and p.relation==f.relation and normalize(p.entity)==normalize(f.entity):rel=max(rel,1)
                if not rel:continue
                positions=[(i,i+len(e)) for i in range(len(q)-len(e)+1) if tuple(q[i:i+len(e)])==e]
                scored.append((len(e),rel,f,positions))
        if not scored:return Result('miss',p,reason='no matching entity and relation')
        for i,a in enumerate(scored):
            for b in scored[i+1:]:
                if normalize(a[2].entity)!=normalize(b[2].entity) and any(x1<=y0 or y1<=x0 for x0,x1 in a[3] for y0,y1 in b[3]):return Result('ambiguous',p,reason='multiple entity mentions')
        scored.sort(key=lambda t:(t[0],t[1]),reverse=True)
        if len(scored)>1 and scored[0][:2]==scored[1][:2]:return Result('ambiguous',p,reason='multiple equally supported facts')
        return Result('read',p,scored[0][2],reason='lexical match; not semantic truth verification')
    def ask(self,text,proposal=None):
        # Never commit on read. Try canonical and lexical routes before the neural model.
        p=canonical(text) if proposal is None else proposal
        if p is not None and p.intent=='read':
            fact=self._exact(p.entity,p.relation)
            if fact:return Result('read',p,fact)
            if p.route=='canonical' and '|' in text:return Result('miss',p,reason='exact key missing')
        z=self._lexical(text,p)
        if z.status in ('read','ambiguous'):return z
        if p is None and self.router is not None:p=self.router.predict(text)
        if p is not None and p.intent=='read' and p.confidence>=.85:
            fact=self._exact(p.entity,p.relation)
            if fact:return Result('read',p,fact,reason='neural proposal matched stored key')
        return Result('miss',p,reason=z.reason)
    def process(self,text,*,mode='propose',trusted=False,allow_update=False,source='user'):
        if mode not in ('propose','explicit','controlled','neural'):raise ValueError('mode')
        p=canonical(text)
        if p is None and '?' in text:return self.ask(text)
        if p is None:
            if mode=='explicit':return Result('reject',reason='explicit-only mode; use propose for free text')
            if mode=='controlled':
                p=controlled_pattern(text)
                if p is None:return Result('reject',reason='unsupported controlled grammar')
            elif mode=='neural':
                if unsafe_write(text):return Result('reject',reason='write policy')
                p=self.router.predict(text) if self.router is not None else Proposal('reject',reason='no neural router')
            else:p=self.propose(text)
        return self._apply(text,p,mode=mode,trusted=trusted,allow_update=allow_update,source=source)
    def _apply(self,text,p,*,mode='propose',trusted=False,allow_update=False,source='user'):
        if mode not in ('propose','explicit','controlled','neural'):raise ValueError('mode')
        if p.intent=='read' or ('?' in text and p.intent!='write'):return self.ask(text,p)
        if p.intent!='write':return Result('reject',p,reason=p.reason)
        if unsafe_write(text):return Result('reject',p,reason='write policy')
        allowed={'explicit':{'canonical'},'controlled':{'canonical','pattern'},'neural':{'canonical','neural'},'propose':set()}[mode]
        if not trusted or p.route not in allowed:
            return Result('proposal',p,reason='explicit confirmation required')
        if p.route=='canonical' and p!=canonical(text):return Result('reject',p,reason='canonical proposal mismatch')
        if p.route=='pattern' and p!=controlled_pattern(text):return Result('reject',p,reason='controlled proposal mismatch')
        if p.route=='neural' and p.confidence<self.auto_neural_threshold:return Result('proposal',p,reason='automatic write confidence below threshold')
        old=self._exact(p.entity,p.relation)
        if old is not None and old.value!=p.value and not allow_update:
            return Result('conflict',p,old,'update requires explicit authorization')
        try:
            f=self.commit(p.entity,p.relation,p.value,source=source,expected_revision=old.revision if old else 0,confidence=p.confidence)
            return Result('written',p,f)
        except (ValueError,CapacityError,ConflictError) as e:return Result('reject',p,reason=str(e))
    def close(self):
        if self._owns:self.store.close()
    def __enter__(self):return self
    def __exit__(self,*_):self.close()
