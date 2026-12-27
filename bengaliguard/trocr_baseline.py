"""Optional script-adapted TrOCR comparator, with train-only code-point vocabulary.
Requires transformers and a separately accessible microsoft/trocr-small-handwritten checkpoint.
It is NOT the official Bengali model or a reproduction of published scores.
"""
from __future__ import annotations
import argparse,json,time
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset,DataLoader
from .manifest import read_manifest,partition,crop_image,validate_manifest
from .text import normalize
from .metrics import recognition
from .train import set_seed,save_json,device_auto
PAD,BOS,EOS,UNK=0,1,2,3
class TrocrData(Dataset):
    def __init__(self,rows,processor,vocab,max_labels):
        self.rows=rows;self.processor=processor;self.vocab=vocab;self.max_labels=max_labels
    def __len__(self):return len(self.rows)
    def __getitem__(self,i):
        r=self.rows[i];pix=self.processor(images=crop_image(r).convert("RGB"),return_tensors="pt").pixel_values[0]
        ids=[self.vocab.get(c,UNK) for c in normalize(r["text"])]+[EOS]
        if len(ids)>self.max_labels:raise ValueError(f"Label too long for max_labels: {r['crop_id']}")
        return pix,ids,r
def collate(samples):
    images=torch.stack([x[0] for x in samples]);L=max(len(x[1]) for x in samples)
    ids=torch.full((len(samples),L),-100,dtype=torch.long)
    for i,x in enumerate(samples):ids[i,:len(x[1])]=torch.tensor(x[1])
    return images,ids,[x[2] for x in samples]
@torch.inference_mode()
def predict(model,loader,tokens,device,max_labels):
    model.eval();out=[]
    for x,_,rows in loader:
        generated=model.generate(pixel_values=x.to(device),max_new_tokens=max_labels,num_beams=1)
        for r,y in zip(rows,generated.cpu().tolist()):
            s=[]
            for k in y:
                if k==EOS:break
                if k in (PAD,BOS):continue
                s.append("\ufffd" if k==UNK or k>=len(tokens) else tokens[k])
            out.append(dict(crop_id=r["crop_id"],writer_id=r["writer_id"],text=r["text"],prediction=normalize("".join(s))))
    return out
def run(rows,out,checkpoint="microsoft/trocr-small-handwritten",epochs=10,batch=4,max_labels=160,seed=17):
    from transformers import VisionEncoderDecoderModel,AutoImageProcessor
    validate_manifest(rows);set_seed(seed);device=device_auto();out=Path(out);out.mkdir(parents=True,exist_ok=True)
    tr,dv,te=[partition(rows,k) for k in ("train","dev","test")]
    tokens=["<pad>","<bos>","<eos>","<unk>"]+sorted({c for r in tr for c in normalize(r["text"])})
    vocab={c:i for i,c in enumerate(tokens)}
    processor=AutoImageProcessor.from_pretrained(checkpoint)
    model=VisionEncoderDecoderModel.from_pretrained(checkpoint)
    # Resize decoder embeddings and reinitialize every row: old pretrained token IDs
    # are NOT semantically meaningful under the new Bengali code-point inventory.
    model.decoder.resize_token_embeddings(len(tokens))
    inp=model.decoder.get_input_embeddings()
    torch.nn.init.normal_(inp.weight,mean=0.,std=.02)
    output=model.decoder.get_output_embeddings()
    if output is not None and output.weight.data_ptr()!=inp.weight.data_ptr():
        torch.nn.init.normal_(output.weight,mean=0.,std=.02)
        if getattr(output,"bias",None) is not None:torch.nn.init.zeros_(output.bias)
    model.config.decoder.vocab_size=len(tokens);model.config.vocab_size=len(tokens)
    for cfg in (model.config,model.config.decoder,model.generation_config):
        cfg.pad_token_id=PAD;cfg.bos_token_id=BOS;cfg.eos_token_id=EOS;cfg.decoder_start_token_id=BOS
    model.generation_config.forced_bos_token_id=None;model.generation_config.forced_eos_token_id=None
    model.to(device);opt=torch.optim.AdamW(model.parameters(),lr=2e-5)
    loaders=[DataLoader(TrocrData(s,processor,vocab,max_labels),batch_size=batch,shuffle=(i==0),collate_fn=collate) for i,s in enumerate((tr,dv,te))]
    best=float("inf");history=[]
    for epoch in range(epochs):
        model.train();losses=[]
        for x,y,_ in loaders[0]:
            opt.zero_grad(set_to_none=True);res=model(pixel_values=x.to(device),labels=y.to(device));res.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step();losses.append(float(res.loss.detach().cpu()))
        preds=predict(model,loaders[1],tokens,device,max_labels);metrics=recognition(preds)
        history.append({"epoch":epoch+1,"loss":float(np.mean(losses)),**metrics});print(history[-1],flush=True)
        if metrics["CER"]<best:best=metrics["CER"];model.save_pretrained(out/"best")
    best_model=VisionEncoderDecoderModel.from_pretrained(out/"best").to(device)
    preds=predict(best_model,loaders[2],tokens,device,max_labels);result=recognition(preds)
    processor.save_pretrained(out/"best");save_json(tokens,out/"tokens.json");save_json(history,out/"history.json");save_json(result,out/"test_metrics.json")
    from .evaluate import write_predictions
    write_predictions(preds,out/"test_predictions.jsonl")
    return result
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--manifest",required=True);p.add_argument("--out",required=True);p.add_argument("--checkpoint",default="microsoft/trocr-small-handwritten");p.add_argument("--epochs",type=int,default=10);p.add_argument("--batch",type=int,default=4);p.add_argument("--max-labels",type=int,default=160);a=p.parse_args()
    print(run(read_manifest(a.manifest),a.out,a.checkpoint,a.epochs,a.batch,a.max_labels))
