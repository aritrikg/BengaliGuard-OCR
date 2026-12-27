"""Page transcription using supplied line/word boxes in supplied reading order.
This is not a trained page detector. Require explicit layout boxes.
"""
import argparse,json,hashlib
from pathlib import Path
from PIL import Image
from .train import load_recognizer
from .inference import OCR
from .ctc import BigramLM
from .risk import predict_score

def predict_page(image,boxes,checkpoint,policy_path,same_certified_domain=False):
    policy=json.loads(Path(policy_path).read_text())
    if hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest()!=policy.get("checkpoint_sha256"):raise ValueError("Policy/checkpoint mismatch.")
    model,cv,gv,meta,device=load_recognizer(checkpoint)
    runner=OCR(model,cv,gv,meta,device,BigramLM.from_dict(policy["lm"]),policy["eta"],policy["beam"],policy["refine_beam"],policy["topk"])
    primary=policy["primary"];cert=policy["certificates"][primary];est=policy["estimators"][primary]
    records=[]
    with Image.open(image) as src:
        im=src.convert("L")
        for i,box in enumerate(boxes):
            x1,y1,x2,y2=map(int,box)
            if not (0<=x1<x2<=im.width and 0<=y1<y2<=im.height):raise ValueError(f"Invalid reading-order box {i}.")
            r=runner.predict(im.crop((x1,y1,x2,y2)),policy["router"],policy["route_threshold"],policy["refinement"])
            score=predict_score(r["features"],est);t=cert["threshold"]
            release=same_certified_domain and cert["status"]=="conditional_certificate" and t is not None and score<=t
            records.append(dict(order=i,bbox=[x1,y1,x2,y2],**r,score=score,decision="release" if release else "review"))
    sep="\n" if policy["unit"]=="line" else " "
    return {"unit":policy["unit"],"page_text":sep.join(r["prediction"] if r["decision"]=="release" else "[REVIEW]" for r in records),"records":records,"layout":"Supplied boxes, supplied order; no detector accuracy claim."}
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--image",required=True);p.add_argument("--boxes",required=True,help="JSON array of [x1,y1,x2,y2] in reading order");p.add_argument("--checkpoint",required=True);p.add_argument("--policy",required=True);p.add_argument("--out",required=True);p.add_argument("--same-certified-domain",action="store_true");a=p.parse_args()
    r=predict_page(a.image,json.loads(Path(a.boxes).read_text()),a.checkpoint,a.policy,a.same_certified_domain)
    Path(a.out).write_text(json.dumps(r,ensure_ascii=False,indent=2),encoding="utf8")
