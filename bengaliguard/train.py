from __future__ import annotations
import json, math, os, random, time, platform, unicodedata
from pathlib import Path
import numpy as np
import torch
from .manifest import partition, validate_manifest
from .text import Vocab,collapse_ctc, edit_distance
from .images import fit_image_stats
from .data import CropDataset, loader
from .model import Recognizer,ctc_loss

def set_seed(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True

def device_auto():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")

def save_json(obj,path):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf8")

@torch.inference_mode()
def greedy_dev(model,dl,cv,device):
    model.eval();errors=n=0
    for b in dl:
        cp,_,ls=model(b["x"].to(device),b["widths"].to(device))
        ids=cp.argmax(-1).cpu().numpy()
        for r,y,L in zip(b["rows"],ids,ls.cpu().tolist()):
            p=cv.decode(collapse_ctc(y[:L]));errors+=edit_distance(r["text"],p);n+=len(r["text"])
    return float(errors/max(1,n))

def train(rows,out,*,architecture="transformer",aux_weight=.3,epochs=60,patience=8,batch=32,
          width_budget=8192,lr=3e-4,weight_decay=1e-4,seed=17,workers=0,max_width=2048,
          dim=256,layers=4,heads=8,channels=(64,128,192,256),device=None):
    if epochs<1 or batch<1 or patience<1 or aux_weight<0:raise ValueError("Invalid training settings.")
    set_seed(seed);device=torch.device(device) if device else device_auto()
    validate_manifest(rows)
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    tr,dv=partition(rows,"train"),partition(rows,"dev")
    cv=Vocab.build([r["text"] for r in tr]);gv=Vocab.build([r["text"] for r in tr],"grapheme")
    mean,std=fit_image_stats(tr,seed=seed)
    kwargs=dict(architecture=architecture,dim=dim,layers=layers,heads=heads,channels=tuple(channels),dropout=.1,aux=aux_weight>0)
    model=Recognizer(len(cv.tokens),len(gv.tokens),**kwargs).to(device)
    train_ds=CropDataset(tr,cv,gv,mean,std,True,max_width); dev_ds=CropDataset(dv,cv,gv,mean,std,False,max_width)
    tl=loader(train_ds,batch,width_budget,workers,seed); dl=loader(dev_ds,batch,width_budget,workers,seed)
    opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=weight_decay)
    accum=max(1,math.ceil(64/max(1,batch)));accum=min(accum,max(1,len(tl)))
    steps=max(1,epochs*math.ceil(len(tl)/accum));warm=max(1,int(.05*steps))
    def schedule(i):
        if i<warm:return max(.05,(i+1)/warm)
        return .5*(1+math.cos(math.pi*min(1,(i-warm)/max(1,steps-warm))))
    scheduler=torch.optim.lr_scheduler.LambdaLR(opt,schedule)
    amp=device.type=="cuda";scaler=torch.cuda.amp.GradScaler(enabled=amp)
    history=[];best=float("inf");stalled=0;start=time.time()
    if amp:torch.cuda.reset_peak_memory_stats()
    import regex
    from importlib.metadata import version
    metadata=dict(model_kwargs=kwargs,cv=cv.to_dict(),gv=gv.to_dict(),mean=mean,std=std,max_width=max_width,
                  seed=seed,aux_weight=aux_weight,device=str(device),torch=torch.__version__,python=platform.python_version(),
                  unicode_normalization=unicodedata.unidata_version,regex_package=version("regex"),gpu=torch.cuda.get_device_name(device) if amp else None,
                  epochs=epochs,patience=patience,batch=batch,width_budget=width_budget,lr=lr,weight_decay=weight_decay,
                  effective_accumulation_steps=accum,parameter_count=sum(p.numel() for p in model.parameters()))
    for epoch in range(1,epochs+1):
        model.train();opt.zero_grad(set_to_none=True);loss_sum=0.;n=0
        # Materialize expected batches because dynamic sampler lengths can vary between epochs.
        num_batches=len(tl)
        for i,b in enumerate(tl):
            # Scale the final incomplete accumulation window by its actual size.
            window=min(accum,num_batches-(i//accum)*accum)
            with torch.autocast(device_type=device.type,enabled=amp):
                cp,gr,L=model(b["x"].to(device,non_blocking=True),b["widths"].to(device))
                loss,a,g=ctc_loss(cp,gr,L,b,aux_weight)
            if not torch.isfinite(loss):raise FloatingPointError("Nonfinite CTC loss. Inspect alignments/vocabulary.")
            scaler.scale(loss/max(1,window)).backward()
            if (i+1)%accum==0 or i+1==num_batches:
                scaler.unscale_(opt);torch.nn.utils.clip_grad_norm_(model.parameters(),5.)
                scaler.step(opt);scaler.update();opt.zero_grad(set_to_none=True);scheduler.step()
            loss_sum+=float(loss.detach().cpu())*len(b["rows"]);n+=len(b["rows"])
        cer=greedy_dev(model,dl,cv,device)
        record={"epoch":epoch,"train_loss":loss_sum/max(1,n),"dev_CER":cer,"lr":opt.param_groups[0]["lr"]}
        history.append(record);print(json.dumps(record),flush=True)
        if cer<best:
            best=cer;stalled=0
            torch.save({"metadata":metadata,"model":model.state_dict(),"best_dev_CER":best,"epoch":epoch},out/"best.pt")
        else:
            stalled+=1
            if stalled>=patience:break
    metadata["seconds"]=time.time()-start;metadata["peak_GPU_bytes"]=int(torch.cuda.max_memory_allocated()) if amp else None
    metadata["best_dev_CER"]=best
    save_json(history,out/"history.json");save_json(metadata,out/"training_metadata.json")
    return out/"best.pt"

def load_recognizer(path,device=None):
    device=torch.device(device) if device else device_auto()
    # Load only checkpoints you produced or trust.
    d=torch.load(path,map_location="cpu",weights_only=False);m=d["metadata"];cv=Vocab.from_dict(m["cv"]);gv=Vocab.from_dict(m["gv"])
    model=Recognizer(len(cv.tokens),len(gv.tokens),**m["model_kwargs"]);model.load_state_dict(d["model"]);model.to(device).eval()
    return model,cv,gv,m,device
