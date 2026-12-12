"""Small actual Transformer + memory integration benchmark.
Non-autoregressive 4-byte answer head, not an unrestricted language model.
"""
from __future__ import annotations
import torch
from torch import nn
from .fusion import ContextAdapter

class QuestionTransformer(nn.Module):
    def __init__(self,d=64,layers=2,max_query=96,max_value=16,mode='svyaz',seed=11):
        super().__init__();self.mode=mode;self.max_query=max_query;self.max_value=max_value;self.d=d
        self.embedding=nn.Embedding(257,d,padding_idx=0);self.position=nn.Embedding(max_query+4,d)
        self.answers=nn.Parameter(torch.randn(4,d)*.02)
        self.layers=nn.ModuleList(nn.TransformerEncoderLayer(d,4,4*d,dropout=0.,batch_first=True,norm_first=True) for _ in range(layers))
        self.norm=nn.LayerNorm(d);self.out=nn.Linear(d,257)
        if mode not in ('base','fusion','svyaz'):raise ValueError('mode')
        if mode!='base':self.adapter=ContextAdapter(d,4,max_value,seed=seed,use_core=mode=='svyaz')
    def forward(self,q,facts,state=None,*,memory=True,core=True,reset_core=False):
        if q.shape[1]!=self.max_query:raise ValueError('query window')
        mask=q!=0;b=q.shape[0]
        h=torch.cat((self.embedding(q),self.answers[None].expand(b,-1,-1)),1)+self.position(torch.arange(q.shape[1]+4,device=q.device))[None]
        mask=torch.cat((mask,torch.ones((b,4),dtype=torch.bool,device=q.device)),1)
        for layer in self.layers:h=layer(h,src_key_padding_mask=~mask)
        if self.mode!='base':
            if not memory:facts=torch.zeros_like(facts)
            if core or self.mode=='fusion':h,state=self.adapter(h,facts,state,token_mask=mask,reset_core=reset_core)
            else:h,_=self.adapter.fusion(h,facts)
        return self.out(self.norm(h[:,-4:])),state
