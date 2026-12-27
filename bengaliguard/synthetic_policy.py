"""Reproduce the manuscript's synthetic Monte Carlo diagnostic, independent of OCR."""
from pathlib import Path
import json,numpy as np
from .risk import certify
def simulate(out=None,seed=20261226):
    rng=np.random.default_rng(seed); grid=tuple(np.round(np.arange(.1,1.01,.1),2))
    def gen(n,shift=0.):
        u=rng.uniform(0,1,n);return u,rng.random(n)<(.01+.35*u*u+shift)
    def assess(u,e,t):
        a=u<=t if t is not None else np.zeros(len(u),bool)
        return {"n":len(u),"accepted":int(a.sum()),"errors":int(e[a].sum()),"coverage":float(a.mean()),"risk":float(e[a].mean()) if a.any() else None}
    uc,ec=gen(2000);cert=certify(uc,ec.astype(int),grid=grid);t=cert["threshold"]
    ut,et=gen(10000);us,es=gen(10000,.08);choices=[];violations=0
    for _ in range(500):
        u,e=gen(2000);a=certify(u,e.astype(int),grid=grid)["threshold"]
        choices.append(a or 0.);violations+=int(a is not None and .01+.35*a*a/3>.05)
    result={"seed":seed,"certificate":cert,"threshold":t,"calibration":assess(uc,ec,t),"test":assess(ut,et,t),"shift":assess(us,es,t),"full":assess(ut,et,1.),
            "replications":{"n":500,"certified":sum(x>0 for x in choices),"mean_population_coverage":float(np.mean(choices)),"true_risk_violations":violations},
            "warning":"Simulated scores/errors, not an OCR benchmark."}
    if out:
        p=Path(out);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(result,indent=2))
    return result
if __name__=="__main__":print(json.dumps(simulate("synthetic_policy_results.json"),indent=2))
