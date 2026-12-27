"""Sequence score fitting and independent finite-grid exact risk certification."""
from __future__ import annotations
import math,json
import numpy as np
from scipy.special import expit
from scipy.stats import beta
from sklearn.linear_model import LogisticRegression

FEATURES=("surprisal","margin","grapheme_disagreement","aux_unknown","view_disagreement","missing_view",
          "length","contrast","blur","padding_fraction","unknown")
QUALITY={"contrast","blur","padding_fraction"}
DISAGREEMENT={"grapheme_disagreement","aux_unknown","view_disagreement","missing_view"}
def features_for(variant="full"):
    if variant=="no_quality":return [k for k in FEATURES if k not in QUALITY]
    if variant=="no_disagreement":return [k for k in FEATURES if k not in DISAGREEMENT]
    if variant=="confidence":return ["surprisal"]
    if variant=="margin":return ["margin"]
    return list(FEATURES)

def fit_score(records,variant="full"):
    if variant=="temperature":
        from scipy.optimize import minimize_scalar
        x=np.array([raw_confidence(r["features"]) for r in records],float);y=np.array([int(r["text"]!=r["prediction"]) for r in records],float)
        x=np.clip(x,1e-6,1-1e-6);z=np.log(x/(1-x))
        t=float(np.exp(minimize_scalar(lambda lt:float(np.mean(np.logaddexp(0,z/np.exp(lt))-y*z/np.exp(lt))),bounds=(-3,3),method="bounded").x))
        return {"variant":"temperature","temperature":t,"training_n":len(y)}
    keys=features_for(variant)
    X=np.array([[r["features"][k] for k in keys] for r in records],float)
    y=np.array([int(r["text"]!=r["prediction"]) for r in records],int)
    if not len(y):raise ValueError("Score-fit split is empty.")
    if not np.isfinite(X).all():raise ValueError("Nonfinite uncertainty feature.")
    mean=X.mean(0);std=X.std(0);std[std<1e-8]=1
    if len(np.unique(y))<2:
        # Laplace-smoothed constant when logistic fit is not identifiable.
        p=(1+y.sum())/(len(y)+2)
        return {"variant":variant,"keys":keys,"mean":mean.tolist(),"std":std.tolist(),
                "weights":[0.]*len(keys),"bias":float(np.log(p/(1-p))),"training_n":len(y),"constant":True}
    fit=LogisticRegression(C=1.,max_iter=1000,random_state=17).fit((X-mean)/std,y)
    return {"variant":variant,"keys":keys,"mean":mean.tolist(),"std":std.tolist(),
            "weights":fit.coef_[0].tolist(),"bias":float(fit.intercept_[0]),"training_n":len(y),"constant":False}

def predict_score(features,model):
    if model["variant"]=="temperature":
        p=np.clip(raw_confidence(features),1e-6,1-1e-6);return float(expit(np.log(p/(1-p))/model["temperature"]))
    X=np.array([features[k] for k in model["keys"]],float)
    z=(X-np.array(model["mean"]))/np.array(model["std"])
    return float(expit(model["bias"]+z@np.array(model["weights"])))

def raw_confidence(features):return float(1-np.exp(-max(0.,features["surprisal"])))

def cp_upper(k,m,tail):
    if not 0<tail<1 or not 0<=k<=m:raise ValueError("Invalid count/tail.")
    if m==0 or k==m:return 1.
    return float(beta.ppf(1-tail,k+1,m-k))

def certify(scores, errors, *, grid=tuple(i/10 for i in range(1,11)), alpha=.05, delta=.05):
    if not 0<alpha<1 or not 0<delta<1:raise ValueError("alpha and delta must be in (0,1).")
    grid=tuple(sorted(set(float(t) for t in grid)))
    if not grid or any(not 0<=t<=1 for t in grid):raise ValueError("Fixed grid must be within [0,1].")
    s=np.asarray(scores,float); e=np.asarray(errors,int)
    if s.shape!=e.shape or s.ndim!=1 or not np.isfinite(s).all() or ((s<0)|(s>1)).any() or not np.isin(e,[0,1]).all():raise ValueError("Invalid score/error vectors.")
    rows=[]
    for t in grid:
        a=s<=t;m=int(a.sum());k=int(e[a].sum());u=cp_upper(k,m,delta/len(grid))
        rows.append({"threshold":t,"accepted":m,"errors":k,"observed_risk":k/m if m else None,"upper":u,"eligible":bool(m and u<=alpha)})
    passing=[r for r in rows if r["eligible"]];chosen=passing[-1] if passing else None
    return {"threshold":chosen["threshold"] if chosen else None,"selected":chosen,"calibration_n":len(s),
            "alpha":alpha,"delta":delta,"grid":list(grid),"rows":rows,
            "minimum_independent_accepted_zero_errors":math.ceil(math.log(delta/len(grid))/math.log1p(-alpha)),
            "assumptions":"Frozen pipeline and fixed grid; IID independent calibration/deployment writer draws with one random eligible crop each. No transfer guarantee."}
