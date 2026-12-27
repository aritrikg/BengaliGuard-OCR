from __future__ import annotations
import math
import numpy as np
from collections import defaultdict
from .text import normalize, clusters, edit_distance

def error_counts(ref,pred):
    ref,pred=normalize(ref),normalize(pred); rg,pg=clusters(ref),clusters(pred)
    return {"ce":edit_distance(ref,pred),"cn":len(ref),"ge":edit_distance(rg,pg),"gn":len(rg),
            "we":edit_distance(ref.split(),pred.split()),"wn":len(ref.split()),"error":int(ref!=pred)}

def ratio(a,b):return float(a/b) if b else None

def recognition(predictions):
    if not predictions:return {"n":0,"CER":None,"GER":None,"WER":None,"exact_match":None}
    counts=[error_counts(r["text"],r["prediction"]) for r in predictions]
    return {"n":len(counts),"CER":ratio(sum(c["ce"] for c in counts),sum(c["cn"] for c in counts)),
            "GER":ratio(sum(c["ge"] for c in counts),sum(c["gn"] for c in counts)),
            "WER":ratio(sum(c["we"] for c in counts),sum(c["wn"] for c in counts)),
            "exact_match":1-float(np.mean([c["error"] for c in counts]))}

def risk_curve(scores,errors):
    s=np.asarray(scores,float); e=np.asarray(errors,int)
    # Stable tie handling; tie groups get common end-of-group risk for threshold curves.
    order=np.argsort(s,kind="stable");o=s[order];ee=e[order]
    if not len(o):return [],[]
    idx=np.flatnonzero(np.r_[np.diff(o)!=0,True])
    return ((idx+1)/len(e)).tolist(),(np.cumsum(ee)[idx]/(idx+1)).tolist()

def calibration_metrics(scores,errors,bins=10):
    from sklearn.metrics import roc_auc_score
    s=np.clip(np.asarray(scores,float),0,1);e=np.asarray(errors,int)
    if not len(s):return {}
    order=np.argsort(s,kind="stable");groups=np.array_split(order,min(bins,len(order)))
    rel=[{"n":len(g),"confidence_error":float(s[g].mean()),"observed_error":float(e[g].mean())} for g in groups if len(g)]
    ece=sum(g["n"]*abs(g["confidence_error"]-g["observed_error"]) for g in rel)/len(s)
    # AURC: average prefix risk, ties resolved in fixed manifest order.
    aurc=float(np.mean(np.cumsum(e[order])/np.arange(1,len(e)+1)))
    result={"ECE":ece,"Brier":float(np.mean((s-e)**2)),"AUROC_error":float(roc_auc_score(e,s)) if len(np.unique(e))>1 else None,
            "AURC":aurc,"reliability":rel}
    for c in (.25,.50,.75,.90):
        k=max(1,int(np.ceil(c*len(e))));result[f"risk_at_{int(c*100)}pct"]=float(e[order[:k]].mean())
    coverages,risks=risk_curve(s,e)
    result["descriptive_coverage_at_5pct_risk"]=max([c for c,r in zip(coverages,risks) if r<=.05],default=0.)
    return result

def selective(preds,threshold):
    selected=[r for r in preds if threshold is not None and float(r["score"])<=threshold]
    errors=sum(normalize(r["text"])!=normalize(r["prediction"]) for r in selected)
    return {"n":len(preds),"accepted":len(selected),"errors":int(errors),"coverage":ratio(len(selected),len(preds)),
            "risk":ratio(errors,len(selected)),"accepted_recognition":recognition(selected)}

def paired_writer_bootstrap(a,b,metric="GER",resamples=2000,seed=17):
    """Paired writer bootstrap for B-A; both predictions must share crop IDs."""
    aa={r["crop_id"]:r for r in a}; bb={r["crop_id"]:r for r in b}
    if aa.keys()!=bb.keys():raise ValueError("Paired sets must contain identical crop IDs.")
    if not aa:return None
    g=defaultdict(list)
    for k,r in aa.items():
        if r["writer_id"]!=bb[k]["writer_id"] or normalize(r["text"])!=normalize(bb[k]["text"]):raise ValueError("Mismatched paired labels/writer.")
        g[r["writer_id"]].append(k)
    keys=sorted(g);rng=np.random.default_rng(seed)
    counts_a={k:error_counts(aa[k]["text"],aa[k]["prediction"]) for k in aa}
    counts_b={k:error_counts(bb[k]["text"],bb[k]["prediction"]) for k in bb}
    numerator,denom={"CER":("ce","cn"),"GER":("ge","gn"),"WER":("we","wn"),"error":("error",None)}[metric]
    def aggregates(counts):
        return np.asarray([[sum(counts[k][numerator] for k in g[w]),sum(counts[k][denom] for k in g[w]) if denom else len(g[w])] for w in keys],float)
    x,y=aggregates(counts_a),aggregates(counts_b)
    def diff(ix):
        p,q=x[ix].sum(0),y[ix].sum(0); return q[0]/q[1]-p[0]/p[1] if p[1] and q[1] else np.nan
    ds=np.array([diff(rng.integers(0,len(keys),len(keys))) for _ in range(resamples)]);ds=ds[np.isfinite(ds)]
    return {"metric":metric,"direction":"B-A","estimate":float(diff(np.arange(len(keys)))),"CI95":[float(z) for z in np.quantile(ds,[.025,.975])] if len(ds) else None,"writers":len(keys),"resamples":resamples}

def holm_adjust(pvalues):
    p=np.asarray(pvalues,float);order=np.argsort(p);out=np.zeros_like(p);last=0.
    for rank,i in enumerate(order):
        last=max(last,(len(p)-rank)*p[i]);out[i]=min(1,last)
    return out.tolist()

def paired_policy_bootstrap(a,b,metric="AURC",coverage=.5,threshold_a=None,threshold_b=None,resamples=2000,seed=17):
    """Paired writer-cluster bootstrap for ranking, matched-coverage GER, fixed-threshold coverage/risk.
    Resampled risk/coverage is descriptive; it is not a second risk certificate.
    """
    A={r["crop_id"]:r for r in a};B={r["crop_id"]:r for r in b}
    if A.keys()!=B.keys() or not A:raise ValueError("Nonempty identical crop sets required.")
    groups=defaultdict(list);keys=sorted(A)
    for k in keys:
        if A[k]["writer_id"]!=B[k]["writer_id"] or A[k]["text"]!=B[k]["text"]:raise ValueError("Paired mismatch.")
        groups[A[k]["writer_id"]].append(k)
    ids=sorted(groups);rng=np.random.default_rng(seed)
    cached={id(A):{k:error_counts(r["text"],r["prediction"]) for k,r in A.items()},id(B):{k:error_counts(r["text"],r["prediction"]) for k,r in B.items()}} if metric=="matched_GER" else {}
    def statistic(mapping,indices,threshold):
        rr=[mapping[k] for k in indices];s=np.array([r["score"] for r in rr]);e=np.array([int(r["text"]!=r["prediction"]) for r in rr])
        order=np.argsort(s,kind="stable")
        if metric=="AURC":return float(np.mean(np.cumsum(e[order])/np.arange(1,len(rr)+1)))
        if metric=="matched_GER":
            n=max(1,int(np.ceil(coverage*len(rr))));counts=[cached[id(mapping)][indices[i]] for i in order[:n]];return ratio(sum(c["ge"] for c in counts),sum(c["gn"] for c in counts))
        accepted=s<=threshold if threshold is not None else np.zeros(len(s),bool)
        if metric=="coverage":return float(accepted.mean())
        if metric=="risk":return float(e[accepted].mean()) if accepted.any() else None
        raise ValueError(metric)
    def diff(indices):
        x,y=statistic(A,indices,threshold_a),statistic(B,indices,threshold_b)
        return y-x if x is not None and y is not None else None
    values=[]
    for _ in range(resamples):
        ix=[k for j in rng.integers(0,len(ids),len(ids)) for k in groups[ids[j]]];d=diff(ix)
        if d is not None:values.append(d)
    return {"metric":metric,"direction":"B-A","matched_coverage":coverage if metric=="matched_GER" else None,
            "estimate":diff(keys),"CI95":np.quantile(values,[.025,.975]).tolist() if values else None,"valid_resamples":len(values),"writers":len(ids)}

def paired_signflip(a,b,metric="GER",replications=9999,seed=17):
    """Monte Carlo paired sign-flip test of writer-level error-rate differences.
    Use only if exchangeability/symmetry is appropriate; descriptive by default.
    """
    aa={r["crop_id"]:r for r in a};bb={r["crop_id"]:r for r in b}
    if aa.keys()!=bb.keys() or not aa:raise ValueError("Matched crop IDs required.")
    group=defaultdict(list)
    for k,r in aa.items():
        if r["writer_id"]!=bb[k]["writer_id"]:raise ValueError("Writer mismatch.")
        group[r["writer_id"]].append(k)
    values=[]
    for w,ids in group.items():
        x=recognition([aa[k] for k in ids])[metric];y=recognition([bb[k] for k in ids])[metric]
        if x is not None and y is not None:values.append(y-x)
    if not values:return None
    v=np.asarray(values);observed=abs(v.mean());rng=np.random.default_rng(seed);exceed=0
    for _ in range(replications):exceed+=int(abs((v*rng.choice([-1,1],size=len(v))).mean())>=observed-1e-12)
    return {"metric":metric,"statistic_mean_writer_delta":float(v.mean()),"p_two_sided":(exceed+1)/(replications+1),"writers":len(v),"replications":replications}
