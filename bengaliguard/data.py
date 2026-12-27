from __future__ import annotations
import random, math
import numpy as np
import torch
from torch.utils.data import Dataset, Sampler, DataLoader
from .manifest import crop_image
from .images import prepare, augment, resized_width
from .text import min_ctc_steps

class CropDataset(Dataset):
    def __init__(self,rows,cv,gv,mean,std,training=False,max_width=2048):
        self.rows=rows;self.cv=cv;self.gv=gv;self.mean=mean;self.std=std
        self.training=training;self.max_width=max_width;self.widths=[]
        # Inspect actual aspect ratio once. Ground truth can increase train width only.
        for r in rows:
            im=crop_image(r);w=resized_width(im)
            if training:
                need=max(min_ctc_steps(cv.encode(r["text"])),min_ctc_steps(gv.encode(r["text"])))
                w=max(w,4*need)
            if w>max_width:raise ValueError(f"{r['crop_id']} width {w}>{max_width}; change max_width.")
            self.widths.append(w)
    def __len__(self):return len(self.rows)
    def __getitem__(self,i):
        r=self.rows[i];im=crop_image(r)
        if self.training:im=augment(im,random.Random(random.randrange(2**63)))
        a=prepare(im,mean=self.mean,std=self.std,min_width=self.widths[i] if self.training else 4,max_width=self.max_width)
        return dict(x=torch.from_numpy(a)[None],cp=self.cv.encode(r["text"]),gr=self.gv.encode(r["text"]),row=r)

class WidthBatchSampler(Sampler):
    """Bucketed dynamic batches; max width × batch size bounded."""
    def __init__(self,widths,max_batch=32,width_budget=8192,shuffle=True,seed=17):
        self.widths=widths;self.max_batch=max_batch;self.width_budget=width_budget;self.shuffle=shuffle;self.seed=seed;self.epoch=0
    def _batches(self):
        rng=random.Random(self.seed+self.epoch)
        order=sorted(range(len(self.widths)),key=lambda i:self.widths[i])
        blocks=[order[i:i+256] for i in range(0,len(order),256)]
        batches=[]
        for block in blocks:
            if self.shuffle:rng.shuffle(block)
            batch=[];mx=0
            for i in block:
                w=4*math.ceil(self.widths[i]/4);new=max(mx,w)
                if batch and (len(batch)>=self.max_batch or (len(batch)+1)*new>self.width_budget):
                    batches.append(batch);batch=[];mx=0
                batch.append(i);mx=max(mx,w)
            if batch:batches.append(batch)
        if self.shuffle:rng.shuffle(batches)
        return batches
    def __iter__(self):
        batches=self._batches();self.epoch+=1;yield from batches
    def __len__(self):return len(self._batches())

def collate(samples,white):
    widths=torch.tensor([s["x"].shape[-1] for s in samples],dtype=torch.long)
    width=4*math.ceil(int(widths.max())/4)
    x=torch.full((len(samples),1,48,width),float(white),dtype=torch.float32)
    for i,s in enumerate(samples):x[i,:,:,:s["x"].shape[-1]]=s["x"]
    out={"x":x,"widths":widths,"rows":[s["row"] for s in samples]}
    for key in ("cp","gr"):
        out[key]=torch.tensor([v for s in samples for v in s[key]],dtype=torch.long)
        out[key+"_len"]=torch.tensor([len(s[key]) for s in samples],dtype=torch.long)
        out[key+"_need"]=torch.tensor([min_ctc_steps(s[key]) for s in samples],dtype=torch.long)
    return out

def loader(ds, batch=32,width_budget=8192,workers=0,seed=17):
    from functools import partial
    return DataLoader(ds,batch_sampler=WidthBatchSampler(ds.widths,batch,width_budget,ds.training,seed),
                      collate_fn=partial(collate,white=(1-ds.mean)/ds.std),
                      num_workers=workers,pin_memory=torch.cuda.is_available())
