"""Unified high-level interface. Persistent trusted facts, document evidence, and
optional trained restricted answer model. Does not implicitly trust retrieved text.
"""
from pathlib import Path
from contextlib import ExitStack
from dataclasses import dataclass
from nexus_simple.memory_core.store import FactStore
from nexus_simple.memory_core.session import Session,Result
from nexus_simple.retrieval.evidence import EvidenceIndex
from nexus_simple.memory_core.router_defaults import DEFAULT
ROOT=Path(__file__).resolve().parents[2]
@dataclass(frozen=True,slots=True)
class NeuralAnswer:
    status:str
    value:str|None
    retrieval:Result
    reason:str=''

class SVYAZ:
    def __init__(self,path=':memory:',*,capacity=4096,payload_budget=16*1024*1024,audit_limit=4096,namespace='default',checkpoint=DEFAULT,router=True,
                 fact_factory=FactStore,evidence_factory=EvidenceIndex,
                 evidence_max_bytes=32*1024*1024,evidence_max_sentences=100000):
        self.store = fact_factory(path, capacity=capacity, payload_budget=payload_budget, audit_limit=audit_limit)
        with ExitStack() as stack:
            stack.callback(self.store.close)
            self.session = Session(self.store, checkpoint=checkpoint, namespace=namespace, router=router)
            self.evidence = evidence_factory(max_bytes=evidence_max_bytes, max_sentences=evidence_max_sentences)
            stack.pop_all()
        self.answer_model = None
        self._closed = False
    def process(self,text,**policy):return self.session.process(text,**policy)
    def commit(self,entity,relation,value,**policy):return self.session.commit(entity,relation,value,**policy)
    def ask(self,text):return self.session.ask(text)
    def add_document(self,source,text):return self.evidence.add(source,text)
    def search_evidence(self,text,top_k=3):return self.evidence.search(text,top_k)
    def prepare_retrieval(self,questions,max_bytes=128):
        from nexus_simple.bpcn.fusion import encode_values
        results=[self.ask(q) for q in questions];ids=encode_values([r.fact.value if r.status=='read' else None for r in results],max_bytes)
        return ids,results
    def load_answer_model(self,seed=11,native=False):
        import torch
        from nexus_simple.bpcn.qa import QuestionTransformer
        model=QuestionTransformer(mode='svyaz',seed=seed)
        ckpt=Path(__file__).resolve().parents[1]/'bpcn'/'weights'/f'qa_svyaz_{seed}.pt'
        model.load_state_dict(torch.load(ckpt,weights_only=True,map_location='cpu'));model.eval()
        if native:model.adapter.enable_native()
        if self.answer_model is not None:self.answer_model.adapter.disable_native()
        self.answer_model=model;return self
    def answer_code(self,question):
        import torch,string
        from nexus_simple.bpcn.fusion import encode_values
        r=self.ask(question)
        if r.status!='read':return NeuralAnswer(r.status,None,r,'no supported fact')
        if len(r.fact.value)!=4 or any(c not in string.ascii_uppercase+string.digits for c in r.fact.value):return NeuralAnswer('unsupported',None,r,'trained QA head only supports 4 ASCII uppercase/digit symbols')
        if self.answer_model is None:raise RuntimeError('load_answer_model first')
        try:q=encode_values([question],self.answer_model.max_query);v=encode_values([r.fact.value],self.answer_model.max_value)
        except ValueError as e:return NeuralAnswer('unsupported',None,r,str(e))
        with torch.no_grad():p,_=self.answer_model(q,v);a=p[0].argmax(-1).tolist()
        if any(not 1<=i<=256 for i in a):return NeuralAnswer('abstain',None,r,'invalid model bytes')
        out=bytes(i-1 for i in a).decode('utf-8','replace')
        if out!=r.fact.value:return NeuralAnswer('abstain',None,r,'model output does not match verified retrieved payload')
        return NeuralAnswer('read',out,r)
    def close(self):
        if self._closed:
            return
        self._closed = True
        with ExitStack() as stack:
            stack.callback(self.store.close)
            close_evidence = getattr(self.evidence, 'close', None)
            if close_evidence is not None:
                stack.callback(close_evidence)
            if self.answer_model is not None:
                self.answer_model.adapter.disable_native()
                self.answer_model = None
    def __enter__(self):return self
    def __exit__(self,*_):self.close()
