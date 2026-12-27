"""Command-line interface. Run python -m bengaliguard.cli --help."""
from __future__ import annotations
import argparse,json
from pathlib import Path
from .manifest import (banglawriting,csv_adapter,assign_splits,write_manifest,read_manifest,validate_manifest,audit_duplicates,partition,cache_word_crops)
from .images import make_smoke

def dump(obj,path):
    Path(path).write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding="utf8")

def main():
    p=argparse.ArgumentParser(prog="bengaliguard");sub=p.add_subparsers(dest="command",required=True)
    s=sub.add_parser("prepare-banglawriting");s.add_argument("--root",required=True);s.add_argument("--manifest",required=True);s.add_argument("--version",default="1");s.add_argument("--seed",type=int,default=17);s.add_argument("--include-overwrites",action="store_true");s.add_argument("--duplicate-audit",action="store_true")
    s=sub.add_parser("prepare-csv");s.add_argument("--csv",required=True);s.add_argument("--image-root",required=True);s.add_argument("--manifest",required=True);s.add_argument("--dataset",default="BN-HTRd");s.add_argument("--version",default="3");s.add_argument("--unit",choices=["word","line"],default="line");s.add_argument("--image-col",default="image");s.add_argument("--text-col",default="text");s.add_argument("--writer-col",default="writer_id");s.add_argument("--page-col",default="page_id");s.add_argument("--bbox-col");s.add_argument("--tsv",action="store_true");s.add_argument("--seed",type=int,default=17);s.add_argument("--duplicate-audit",action="store_true")
    s=sub.add_parser("smoke-data");s.add_argument("--root",required=True);s.add_argument("--manifest",required=True);s.add_argument("--writers",type=int,default=20);s.add_argument("--per-writer",type=int,default=5)
    s=sub.add_parser("train");s.add_argument("--manifest",required=True);s.add_argument("--out",required=True);s.add_argument("--architecture",choices=["transformer","crnn","gated"],default="transformer");s.add_argument("--aux-weight",type=float,default=.3);s.add_argument("--epochs",type=int,default=60);s.add_argument("--batch",type=int,default=32);s.add_argument("--width-budget",type=int,default=8192);s.add_argument("--seed",type=int,default=17);s.add_argument("--workers",type=int,default=0);s.add_argument("--max-width",type=int,default=2048);s.add_argument("--tiny",action="store_true")
    s=sub.add_parser("evaluate");s.add_argument("--manifest",required=True);s.add_argument("--checkpoint",required=True);s.add_argument("--out",required=True);s.add_argument("--route-threshold",type=float,default=.5);s.add_argument("--eta",type=float,default=0.);s.add_argument("--seed",type=int,default=17);s.add_argument("--alpha",type=float,default=.05);s.add_argument("--delta",type=float,default=.05);s.add_argument("--stress",action="store_true");s.add_argument("--external-manifest");s.add_argument("--no-refinement",action="store_true");s.add_argument("--confirm-iid",action="store_true",help="Only if independent writer sampling and same target distribution are justified; otherwise no release decision.")
    s=sub.add_parser("suite");s.add_argument("--manifest",required=True);s.add_argument("--out",required=True);s.add_argument("--epochs",type=int,default=60);s.add_argument("--seeds",type=int,nargs="+",default=[17]);s.add_argument("--models",nargs="+",choices=["M0","M1","CRNN","GATED"],default=["M1","M0","CRNN"]);s.add_argument("--batch",type=int,default=32);s.add_argument("--workers",type=int,default=0);s.add_argument("--stress",action="store_true");s.add_argument("--tiny",action="store_true")
    s=sub.add_parser("predict");s.add_argument("--checkpoint",required=True);s.add_argument("--policy",required=True);s.add_argument("--image",required=True);s.add_argument("--bbox",type=int,nargs=4);s.add_argument("--same-certified-domain",action="store_true")
    sub.choices["prepare-banglawriting"].add_argument("--cache-dir", type=Path)
    sub.choices["train"].add_argument("--patience", type=int, default=8)
    suite = sub.choices["suite"]
    suite.add_argument("--patience", type=int, default=8)
    suite.add_argument("--width-budget", type=int, default=8192)
    suite.add_argument("--max-width", type=int, default=2048)
    suite.add_argument("--no-refinement", action="store_true", help="Use identical raw decoding for all models.")
    args=p.parse_args();c=args.command
    if c.startswith("prepare") or c=="smoke-data":
        if c=="prepare-banglawriting":rows,audit=banglawriting(args.root,args.version,args.include_overwrites)
        elif c=="prepare-csv":rows,audit=csv_adapter(args.csv,args.image_root,dataset=args.dataset,version=args.version,unit=args.unit,
              image_col=args.image_col,text_col=args.text_col,writer_col=args.writer_col,page_col=args.page_col,bbox_col=args.bbox_col,delimiter="\t" if args.tsv else ",")
        else:rows,audit=make_smoke(args.root,args.writers,args.per_writer)
        if c!="smoke-data":rows=assign_splits(rows,args.seed)
        if c=="prepare-banglawriting" and args.cache_dir:
            rows = cache_word_crops(rows, args.cache_dir)
            audit["pre_cropped_lossless"] = True
        summary=validate_manifest(rows, deep=bool(getattr(args, "cache_dir", None)))
        if getattr(args,"duplicate_audit",False):
            conflicts=audit_duplicates(rows);audit["cross_split_exact_duplicates"]=conflicts
            if conflicts:raise ValueError(f"Cross-split crop duplicates require audit: {conflicts[:5]}")
        write_manifest(rows,args.manifest);dump(dict(audit=audit,splits=summary),str(args.manifest)+".audit.json")
        print(json.dumps(dict(audit=audit,splits=summary),indent=2));return
    if c=="train":
        from .train import train
        extra=dict(dim=64,layers=1,heads=4,channels=(16,32,48,64)) if args.tiny else {}
        print(train(read_manifest(args.manifest),args.out,architecture=args.architecture,aux_weight=args.aux_weight,
                    epochs=args.epochs,batch=args.batch,width_budget=args.width_budget,patience=args.patience,seed=args.seed,workers=args.workers,max_width=args.max_width,**extra))
    elif c=="evaluate":
        from .evaluate import evaluate
        external=partition(read_manifest(args.external_manifest),"test") if args.external_manifest else None
        result=evaluate(read_manifest(args.manifest),args.checkpoint,args.out,route_threshold=args.route_threshold,eta=args.eta,seed=args.seed,
                        alpha=args.alpha,delta=args.delta,stress=args.stress,external_rows=external,
                        confirm_iid=args.confirm_iid,refinement=not args.no_refinement)
        print(json.dumps(result["summaries"]["M4_full_refined"],indent=2))
    elif c=="suite":
        from .suite import run_suite
        extra=dict(dim=64,layers=1,heads=4,channels=(16,32,48,64)) if args.tiny else {}
        print(run_suite(read_manifest(args.manifest),args.out,seeds=args.seeds,models=args.models,
                        train_kwargs=dict(epochs=args.epochs, batch=args.batch, workers=args.workers,
                                          patience=args.patience, width_budget=args.width_budget,
                                          max_width=args.max_width, **extra),
                        eval_kwargs=dict(stress=args.stress), include_refinement=not args.no_refinement))
    elif c=="predict":
        from .train import load_recognizer
        from .inference import OCR
        from .ctc import BigramLM
        from .risk import predict_score,raw_confidence
        from PIL import Image
        policy=json.loads(Path(args.policy).read_text())
        import hashlib
        if hashlib.sha256(Path(args.checkpoint).read_bytes()).hexdigest()!=policy.get("checkpoint_sha256"):raise ValueError("Policy/checkpoint mismatch.")
        model,cv,gv,meta,device=load_recognizer(args.checkpoint)
        ocr=OCR(model,cv,gv,meta,device,BigramLM.from_dict(policy["lm"]),policy["eta"],policy["beam"],policy["refine_beam"],policy["topk"])
        with Image.open(args.image) as img:
            im=img.convert("L")
            if args.bbox:im=im.crop(tuple(args.bbox))
        r=ocr.predict(im,policy["router"],policy["route_threshold"],policy["refinement"])
        name=policy["primary"];est=policy["estimators"][name];c=policy["certificates"][name];threshold=c["threshold"]
        r["score"]=predict_score(r["features"],est) if est else raw_confidence(r["features"])
        r["decision"]="release" if args.same_certified_domain and c["status"]=="conditional_certificate" and threshold is not None and r["score"]<=threshold else "review"
        print(json.dumps(r,ensure_ascii=False,indent=2))
if __name__=="__main__":main()
