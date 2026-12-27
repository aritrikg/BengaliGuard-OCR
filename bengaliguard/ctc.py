"""Numerically stable CTC prefix beam search and exact forward rescoring."""
from __future__ import annotations
import numpy as np
from scipy.special import logsumexp
from collections import Counter,defaultdict
from .text import min_ctc_steps
NEG=-np.inf

def prefix_beam(logp, width=10, topk=20):
    """logp shape [T,V]. Prune active prefixes and per-frame nonblank classes.
    topk=None is exhaustive over classes, but prefix beam remains approximate.
    """
    logp=np.asarray(logp,dtype=np.float64)
    if logp.ndim!=2 or not len(logp) or width<1:raise ValueError("Invalid CTC matrix/beam width")
    beams={(): (0.,NEG)}
    for frame in logp:
        if topk is None or topk>=len(frame)-1: tokens=list(range(1,len(frame)))
        else:
            k=max(1,min(topk,len(frame)-1))
            tokens=(np.argpartition(frame[1:],-k)[-k:]+1).tolist()
        nxt={}
        def add(prefix,pb=NEG,pnb=NEG):
            old=nxt.get(prefix,(NEG,NEG));nxt[prefix]=(np.logaddexp(old[0],pb),np.logaddexp(old[1],pnb))
        for prefix,(pb,pnb) in beams.items():
            total=np.logaddexp(pb,pnb);add(prefix,pb=total+frame[0])
            options=tokens if not prefix or prefix[-1] in tokens else tokens+[prefix[-1]]
            for c in options:
                if prefix and c==prefix[-1]:
                    add(prefix,pnb=pnb+frame[c]);add(prefix+(c,),pnb=pb+frame[c])
                else:add(prefix+(c,),pnb=total+frame[c])
        beams=dict(sorted(nxt.items(),key=lambda kv:np.logaddexp(*kv[1]),reverse=True)[:width])
    return [(p,float(np.logaddexp(*v))) for p,v in sorted(beams.items(),key=lambda kv:np.logaddexp(*kv[1]),reverse=True)]

def exact_logprob(logp, ids):
    """Sum all alignments for one fixed transcript (blank=0)."""
    a=np.asarray(logp,dtype=np.float64);ids=tuple(ids)
    if min_ctc_steps(ids)>a.shape[0]:return float(NEG)
    if not ids:return float(a[:,0].sum())
    z=np.zeros(2*len(ids)+1,dtype=int);z[1::2]=ids
    S=len(z);prev=np.full(S,NEG);prev[0]=a[0,0];prev[1]=a[0,z[1]]
    skip=np.zeros(S,dtype=bool);skip[2:]=(z[2:]!=0)&(z[2:]!=z[:-2])
    for t in range(1,len(a)):
        p1=np.r_[NEG,prev[:-1]];p2=np.r_[NEG,NEG,prev[:-2]]
        prev=np.logaddexp(np.logaddexp(prev,p1),np.where(skip,p2,NEG))+a[t,z]
    return float(np.logaddexp(prev[-1],prev[-2]))

class BigramLM:
    """Optional training-only character-token LM; no candidate injection."""
    def __init__(self,counts=None,totals=None,vocab_size=2,smoothing=.5):
        self.counts=counts or {};self.totals=totals or {};self.vocab_size=vocab_size;self.smoothing=smoothing
    @classmethod
    def fit(cls,texts,vocab):
        counts=Counter();totals=Counter()
        for text in texts:
            ids=[-1]+vocab.encode(text)+[-2]
            for a,b in zip(ids,ids[1:]):counts[f"{a}:{b}"]+=1;totals[str(a)]+=1
        return cls(dict(counts),dict(totals),len(vocab.tokens))
    def logprob(self,tokens):
        seq=[-1]+list(tokens)+[-2]
        return float(sum(np.log((self.counts.get(f"{a}:{b}",0)+self.smoothing)/
                    (self.totals.get(str(a),0)+self.smoothing*self.vocab_size)) for a,b in zip(seq,seq[1:])))
    def to_dict(self):return dict(counts=self.counts,totals=self.totals,vocab_size=self.vocab_size,smoothing=self.smoothing)
    @classmethod
    def from_dict(cls,d):return cls(**d)

def rerank(candidates,views,lm=None,eta=0.):
    """Score only the supplied image-supported token sequences."""
    results=[]
    for tokens in set(tuple(x) for x in candidates):
        scores=[exact_logprob(v,tokens) for v in views]
        if not all(np.isfinite(scores)):continue
        visual=float(np.mean(scores))
        joint=(visual+(eta*lm.logprob(tokens) if lm and eta else 0.))/max(1,len(tokens))
        results.append((tokens,visual,joint))
    return sorted(results,key=lambda x:(-x[2],x[0]))
