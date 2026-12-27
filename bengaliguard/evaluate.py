"""Full paper-aligned pipeline: score fit, fixed calibration, test, ablations and reports."""
from __future__ import annotations
import csv,json,time,hashlib
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .manifest import partition,one_per_writer,validate_manifest
from .train import load_recognizer,save_json
from .ctc import BigramLM
from .inference import OCR
from .risk import fit_score,predict_score,raw_confidence,certify
from .metrics import recognition,calibration_metrics,selective,risk_curve,paired_writer_bootstrap,paired_policy_bootstrap
from .text import clusters,normalize
CORRUPTIONS=("blur_mild","blur_strong","jpeg_mild","jpeg_strong","rotate_mild","rotate_strong","contrast_mild","contrast_strong")

def write_predictions(records,path):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    # JSON Lines preserves coordinates and the feature dictionary.
    with path.open("w",encoding="utf8") as f:
        for r in records:f.write(json.dumps(r,ensure_ascii=False,allow_nan=False)+"\n")

def read_predictions(path):
    with Path(path).open(encoding="utf8") as f:return [json.loads(line) for line in f if line.strip()]

def attach_scores(rows,model=None):
    return [dict(r,score=predict_score(r["features"],model) if model else raw_confidence(r["features"])) for r in rows]

def latency(rows):
    if not rows:return {}
    x=np.asarray([r["latency_ms"] for r in rows],float)
    return {"median_ms":float(np.median(x)),"p95_ms":float(np.quantile(x,.95)),
            "crops_per_second_serial":float(1000/max(x.mean(),1e-9)),"refined_fraction":float(np.mean([r["refined"] for r in rows]))}

def report(rows,threshold=None):
    e=[int(r["prediction"]!=r["text"]) for r in rows];s=[r["score"] for r in rows]
    return {"recognition":recognition(rows),"calibration":calibration_metrics(s,e),"selective":selective(rows,threshold),"latency":latency(rows)}

def plots(variants,out):
    out=Path(out);fig,ax=plt.subplots(figsize=(7,5));fig2,ar=plt.subplots(figsize=(6,5))
    for name,rows in variants.items():
        if not rows:continue
        s=[r["score"] for r in rows];e=[int(r["prediction"]!=r["text"]) for r in rows]
        c,r=risk_curve(s,e);ax.plot(c,r,label=name)
        rel=calibration_metrics(s,e)["reliability"]
        ar.plot([z["confidence_error"] for z in rel],[z["observed_error"] for z in rel],"-o",ms=3,label=name)
    ax.axhline(.05,color="black",ls=":",label="5% target");ax.set(xlabel="Automatic coverage",ylabel="Exact-match error among accepted",xlim=(0,1));ax.grid(alpha=.2);ax.legend(fontsize=8)
    ar.plot([0,1],[0,1],"--",color="gray");ar.set(xlabel="Mean predicted error probability",ylabel="Observed exact-match error",xlim=(0,1),ylim=(0,1));ar.grid(alpha=.2);ar.legend(fontsize=8)
    fig.tight_layout();fig2.tight_layout();fig.savefig(out/"risk_coverage.png",dpi=170);fig2.savefig(out/"reliability.png",dpi=170);plt.close(fig);plt.close(fig2)

def subgroup_report(rows,cv,gv,threshold):
    # Dataset-defined conjuncts: virama present; computational cluster OOV.
    groups={"contains_virama":[r for r in rows if "\u09cd" in r["text"]],
            "without_virama":[r for r in rows if "\u09cd" not in r["text"]],
            "unseen_grapheme":[r for r in rows if any(g not in gv.index for g in clusters(r["text"]))],
            "seen_graphemes_only":[r for r in rows if all(g in gv.index for g in clusters(r["text"]))],
            "unseen_codepoint":[r for r in rows if any(c not in cv.index for c in r["text"])]}
    if rows:
        lengths=np.array([len(r["text"]) for r in rows]);q=np.quantile(lengths,[.25,.5,.75])
        for i in range(4):groups[f"length_Q{i+1}"]=[r for r,L in zip(rows,lengths) if np.searchsorted(q,L,side="left")==i]
        quality=np.array([r["features"]["blur"] for r in rows]);q=np.quantile(quality,[.25,.5,.75])
        for i in range(4):groups[f"blur_proxy_Q{i+1}"]=[r for r,L in zip(rows,quality) if np.searchsorted(q,L,side="left")==i]
    return {k:{"recognition":recognition(v),"selective":selective(v,threshold),"writers":len({r["writer_id"] for r in v})} for k,v in groups.items()}

def evaluate(rows,checkpoint,out,*,eta=0.,route_threshold=.5,alpha=.05,delta=.05,seed=17,
             grid=tuple(i/10 for i in range(1,11)),beam=10,refine_beam=25,topk=20,
             stress=False,external_rows=None,device=None,confirm_iid=False,bootstrap=2000,refinement=True):
    validate_manifest(rows);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    model,cv,gv,meta,device=load_recognizer(checkpoint,device)
    lm=BigramLM.fit([r["text"] for r in partition(rows,"train")],cv)
    ocr=OCR(model,cv,gv,meta,device,lm=lm,eta=eta,beam=beam,refine_beam=refine_beam,topk=topk)
    # All routing hyperparameters chosen before score_fit/calibration/test.
    dev=ocr.collect(partition(rows,"dev"),allow_refine=False)
    router=fit_score(dev,"full")
    score_rows=partition(rows,"score_fit");cal_rows=partition(rows,"calibration");test_rows=partition(rows,"test")
    # Choose independent writer draws using the fixed seed before reading scores.
    chosen_ids={r["crop_id"] for r in one_per_writer(cal_rows,seed)}
    test_writer_ids={r["crop_id"] for r in one_per_writer(test_rows,seed+1)}
    raw_score=ocr.collect(score_rows,allow_refine=False)
    raw_cal=ocr.collect(cal_rows,allow_refine=False)
    raw_test=ocr.collect(test_rows,allow_refine=False)
    if refinement:
        ref_score=ocr.collect(score_rows,router,route_threshold)
        ref_cal=ocr.collect(cal_rows,router,route_threshold)
        ref_test=ocr.collect(test_rows,router,route_threshold)
    else:ref_score,ref_cal,ref_test=raw_score,raw_cal,raw_test
    # M1 / M0: raw confidence; M2: learned raw uncertainty; M3/M4: refined uncertainty.
    spec={"raw_confidence":(raw_score,raw_cal,raw_test,None),
          "M2_full_raw":(raw_score,raw_cal,raw_test,"full"),
          "M4_full_refined":(ref_score,ref_cal,ref_test,"full"),
          "M4_no_quality":(ref_score,ref_cal,ref_test,"no_quality"),
          "M4_no_disagreement":(ref_score,ref_cal,ref_test,"no_disagreement"),
          "confidence_logistic":(raw_score,raw_cal,raw_test,"confidence"),
          "margin_logistic":(raw_score,raw_cal,raw_test,"margin"),
          "sequence_temperature":(raw_score,raw_cal,raw_test,"temperature")}
    summaries={};variants={};estimators={};certificates={}
    synthetic=rows[0]["dataset"].startswith("SYNTHETIC")
    for name,(fit,cal,test,v) in spec.items():
        est=fit_score(fit,v) if v else None
        c=attach_scores(cal,est);t=attach_scores(test,est)
        c1=[r for r in c if r["crop_id"] in chosen_ids]
        cert=certify([r["score"] for r in c1],[int(r["prediction"]!=r["text"]) for r in c1],grid=grid,alpha=alpha,delta=delta)
        cert["status"]="synthetic_diagnostic" if synthetic else ("conditional_certificate" if confirm_iid and cert["threshold"] is not None else "no_verified_certificate")
        cert["note"]="Conditional only on paper's assumptions. Do not select a winning configuration using calibration outcomes; multiple model selection requires a new calibration set or multiplicity correction."
        threshold=cert["threshold"]
        # Evaluate proposed threshold descriptively regardless; automatic-release actions require verified target and explicit opt-in.
        t=[dict(r,accepted_by_threshold=threshold is not None and r["score"]<=threshold,
                decision="release" if confirm_iid and not synthetic and threshold is not None and r["score"]<=threshold else "review") for r in t]
        summaries[name]=report(t,threshold);summaries[name]["one_per_test_writer"]=selective([r for r in t if r["crop_id"] in test_writer_ids],threshold)
        summaries[name]["calibration_all_crops_descriptive"]=selective(c,threshold)
        variants[name]=t;estimators[name]=est;certificates[name]=cert
        write_predictions(t,out/f"{name}_test.jsonl");write_predictions(c,out/f"{name}_calibration.jsonl")
    primary="M4_full_refined";selected=variants[primary];thr=certificates[primary]["threshold"]
    write_predictions(raw_score,out/"score_fit_raw.jsonl")
    write_predictions(dev,out/"router_development.jsonl");write_predictions(ref_score,out/"score_fit_refined.jsonl")
    save_json({"router":router,"route_threshold":route_threshold,"refinement":refinement,"eta":eta,"beam":beam,
               "refine_beam":refine_beam,"topk":topk,"lm":lm.to_dict(),"estimators":estimators,
               "certificates":certificates,"primary":primary,"training_dataset":rows[0]["dataset"],"unit":rows[0]["unit"],"checkpoint_sha256":hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest()},
              out/"policy.json")
    result={"dataset":rows[0]["dataset"],"unit":rows[0]["unit"],"synthetic":synthetic,"summaries":summaries,
            "certificates":certificates,"subgroups":subgroup_report(selected,cv,gv,thr),
            "refinement_paired_GER":paired_writer_bootstrap(variants["M2_full_raw"],selected,"GER",bootstrap,seed),
            "uncertainty_paired_AURC":paired_policy_bootstrap(variants["raw_confidence"],variants["M2_full_raw"],"AURC",resamples=bootstrap,seed=seed),
            "refinement_matched_coverage_GER":paired_policy_bootstrap(variants["M2_full_raw"],selected,"matched_GER",coverage=.5,resamples=bootstrap,seed=seed)}
    # Hypothetical out-of-domain rule: report scores and threshold coverage, never automatic release.
    stress_summary={}
    for kind in CORRUPTIONS if stress else ():
        collected=ocr.collect(test_rows,router,route_threshold,allow_refine=refinement,corruption=kind)
        scored=attach_scores(collected,estimators[primary]);stress_summary[kind]=report(scored,thr)
        write_predictions([dict(r,decision="review",domain_status="uncertified_shift") for r in scored],out/f"stress_{kind}.jsonl")
    if external_rows:
        if any(r["unit"]!=rows[0]["unit"] for r in external_rows):raise ValueError("Cross-corpus recognition unit must match.")
        shifted=ocr.collect(external_rows,router,route_threshold,allow_refine=refinement);shifted=attach_scores(shifted,estimators[primary])
        stress_summary["external_domain"]=report(shifted,thr)
        write_predictions([dict(r,decision="review",domain_status="uncertified_external") for r in shifted],out/"external_test.jsonl")
    result["shift_descriptive_only"]=stress_summary
    save_json(result,out/"results.json")
    plots({k:variants[k] for k in ("raw_confidence","M2_full_raw","M4_full_refined","M4_no_quality","M4_no_disagreement")},out)
    # Flatten main tables for manuscript use.
    with (out/"results_table.csv").open("w",encoding="utf8",newline="") as f:
        fields=["variant","CER","GER","WER","exact_match","AURC","ECE","Brier","AUROC_error","coverage","risk","threshold","certificate_status","median_ms","p95_ms"]
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for name,d in summaries.items():
            flat={"variant":name,**{k:d["recognition"].get(k) for k in ("CER","GER","WER","exact_match")},
                  **{k:d["calibration"].get(k) for k in ("AURC","ECE","Brier","AUROC_error")},
                  **{k:d["selective"].get(k) for k in ("coverage","risk")},"threshold":certificates[name]["threshold"],
                  "certificate_status":certificates[name]["status"],**{k:d["latency"].get(k) for k in ("median_ms","p95_ms")}}
            w.writerow(flat)
    return result
