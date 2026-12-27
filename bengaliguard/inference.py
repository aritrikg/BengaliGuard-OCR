"""Frozen two-pass OCR inference with feature extraction. Labels never enter decoding."""
from __future__ import annotations
import math, time, random
import numpy as np
import torch
from .ctc import prefix_beam, exact_logprob, rerank, BigramLM
from .images import prepare,quality,corrupt
from .manifest import crop_image
from .risk import predict_score
from .text import collapse_ctc,disagreement,normalize,REPLACEMENT

class OCR:
    def __init__(self,model,cv,gv,metadata,device,lm=None,eta=0.,beam=10,refine_beam=25,topk=20):
        self.model=model;self.cv=cv;self.gv=gv;self.m=metadata;self.device=device;self.lm=lm;self.eta=eta
        self.beam=beam;self.refine_beam=refine_beam;self.topk=topk
    @torch.inference_mode()
    def logits(self,im,contrast=False):
        a=prepare(im,mean=self.m["mean"],std=self.m["std"],max_width=self.m["max_width"],contrast=contrast)
        w=a.shape[1];pad=4*math.ceil(w/4)
        x=np.full((1,1,48,pad),(1-self.m["mean"])/self.m["std"],dtype=np.float32);x[0,0,:,:w]=a
        cp,gr,L=self.model(torch.from_numpy(x).to(self.device),torch.tensor([w],device=self.device))
        T=int(L.item())
        p=cp[0,:T].float().log_softmax(-1).cpu().numpy()
        g=gr[0,:T].float().log_softmax(-1).cpu().numpy() if gr is not None else None
        return p,g,(pad-w)/pad
    def get_features(self,im,candidate,visual,margin,aux,view=None,padding=0.):
        txt=self.cv.decode(candidate);c,b=quality(im)
        no_aux=aux is None or REPLACEMENT in aux
        return {"surprisal":max(0.,-visual/max(1,len(candidate))),"margin":float(np.clip(margin,0,100)),
                "grapheme_disagreement":0. if no_aux else disagreement(txt,aux),"aux_unknown":float(no_aux),
                "view_disagreement":0. if view is None else disagreement(txt,view),"missing_view":float(view is None),
                "length":float(len(candidate)),"contrast":c,"blur":b,"padding_fraction":float(padding),
                "unknown":float(1 in candidate or not candidate)}
    def raw(self,im):
        p,g,padding=self.logits(im);beam=prefix_beam(p,self.beam,self.topk)
        scored=rerank([x[0] for x in beam],[p])
        # Initial transcription uses beam order refined by exact forward logprob per length.
        if not scored:raise RuntimeError("No feasible CTC beam candidates.")
        ids,visual,joint=scored[0];margin=joint-scored[1][2] if len(scored)>1 else 0.
        aux=self.gv.decode(collapse_ctc(g.argmax(-1))) if g is not None else None
        f=self.get_features(im,ids,visual,margin,aux,padding=padding)
        return {"prediction":self.cv.decode(ids),"ids":ids,"features":f,"p":p,"aux":aux,"padding":padding,"candidates":scored}
    def predict(self,im,route_model=None,route_threshold=.5,allow_refine=True):
        if self.device.type=="cuda":torch.cuda.synchronize()
        start=time.perf_counter();raw=self.raw(im);original=raw["prediction"];result=raw
        u0=predict_score(raw["features"],route_model) if route_model else None
        refined=bool(allow_refine and route_model is not None and u0>=route_threshold)
        if refined:
            p2,g2,_=self.logits(im,contrast=True)
            beam1=prefix_beam(raw["p"],self.refine_beam,self.topk);beam2=prefix_beam(p2,self.refine_beam,self.topk)
            c=[x[0] for x in beam1]+[x[0] for x in beam2]+[raw["ids"]]
            scored=rerank(c,[raw["p"],p2],self.lm,self.eta)
            if scored:
                ids,v,j=scored[0];margin=j-scored[1][2] if len(scored)>1 else 0.
                # Independent raw/contrast top candidate disagreement, even if final equals a view.
                alt=self.cv.decode(beam2[0][0])
                f=self.get_features(im,ids,v,margin,raw["aux"],view=alt,padding=raw["padding"])
                f["view_disagreement"]=disagreement(original,alt)
                result={"prediction":self.cv.decode(ids),"features":f,"candidates":scored}
            else:refined=False
        if self.device.type=="cuda":torch.cuda.synchronize()
        return {"original_prediction":original,"prediction":result["prediction"],"features":result["features"],
                "refined":refined,"initial_score":u0,"alternatives":[self.cv.decode(x[0]) for x in result["candidates"][:5]],
                "latency_ms":1000*(time.perf_counter()-start)}
    def collect(self,rows,route_model=None,route_threshold=.5,allow_refine=True,corruption="clean"):
        out=[]
        for i,row in enumerate(rows):
            try:
                im=corrupt(crop_image(row),corruption,random.Random(int.from_bytes(row["crop_id"].encode(),"little")%(2**32)))
                result=self.predict(im,route_model,route_threshold,allow_refine)
            except Exception as e:
                # Fail visibly; do not silently remove hard samples.
                raise RuntimeError(f"Inference failed for {row['crop_id']}") from e
            out.append({"crop_id":row["crop_id"],"writer_id":row["writer_id"],"page_id":row["page_id"],
                        "dataset":row["dataset"],"unit":row["unit"],"text":normalize(row["text"]),
                        "bbox":row.get("bbox"),**result})
            if (i+1)%250==0:print(f"Decoded {i+1}/{len(rows)} ({corruption})",flush=True)
        return out
