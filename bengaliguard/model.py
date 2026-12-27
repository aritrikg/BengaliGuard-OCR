"""Shared CNN + Transformer CTC recognizer and CRNN / compact gated comparators."""
from __future__ import annotations
import math
import torch
from torch import nn
from torch.nn import functional as F

class ConvBlock(nn.Module):
    def __init__(self,ci,co,stride,gated=False):
        super().__init__();self.gated=gated
        self.conv=nn.Conv2d(ci,co*(2 if gated else 1),3,stride=stride,padding=1,bias=False)
        self.bn=nn.BatchNorm2d(co*(2 if gated else 1))
    def forward(self,x):
        z=self.bn(self.conv(x))
        if self.gated:
            a,b=z.chunk(2,dim=1);return F.gelu(a)*torch.sigmoid(b)
        return F.gelu(z)

def positional(T,D,device,dtype):
    p=torch.arange(T,device=device,dtype=torch.float32)[:,None]
    k=torch.exp(torch.arange(0,D,2,device=device,dtype=torch.float32)*(-math.log(10000.)/D))
    pe=torch.zeros(T,D,device=device,dtype=torch.float32);pe[:,0::2]=torch.sin(p*k);pe[:,1::2]=torch.cos(p*k[:D//2]);return pe.to(dtype)

class Recognizer(nn.Module):
    def __init__(self,ncp,ngr,*,architecture="transformer",dim=256,layers=4,heads=8,channels=(64,128,192,256),dropout=.1,aux=True):
        super().__init__()
        if architecture not in ("transformer","crnn","gated"):raise ValueError(architecture)
        assert dim%heads==0 and dim%2==0
        self.architecture=architecture;self.aux=aux;ci=1;blocks=[]
        for i,co in enumerate(channels):
            blocks.append(ConvBlock(ci,co,(2,2 if i<2 else 1),gated=architecture=="gated"));ci=co
        self.cnn=nn.Sequential(*blocks);self.vertical=nn.Conv2d(ci,1,1)
        self.project=nn.Linear(ci,dim)
        if architecture=="transformer":
            layer=nn.TransformerEncoderLayer(dim,heads,4*dim,dropout,batch_first=True,activation="gelu",norm_first=True)
            self.seq=nn.TransformerEncoder(layer,layers,enable_nested_tensor=False)
        else:
            self.seq=nn.LSTM(dim,dim//2,num_layers=2,batch_first=True,bidirectional=True,dropout=dropout)
        self.norm=nn.LayerNorm(dim);self.cp=nn.Linear(dim,ncp);self.gr=nn.Linear(dim,ngr) if aux else None
    def forward(self,x,widths):
        x=self.cnn(x);weights=self.vertical(x).softmax(dim=2)
        x=(x*weights).sum(dim=2).transpose(1,2);x=self.project(x)
        lengths=((widths+3)//4).clamp(max=x.size(1));mask=torch.arange(x.size(1),device=x.device)[None]>=lengths.to(x.device)[:,None]
        if self.architecture=="transformer":x=self.seq(x+positional(x.size(1),x.size(2),x.device,x.dtype),src_key_padding_mask=mask)
        else:
            packed=nn.utils.rnn.pack_padded_sequence(x,lengths.cpu(),batch_first=True,enforce_sorted=False)
            x,_=self.seq(packed);x,_=nn.utils.rnn.pad_packed_sequence(x,batch_first=True,total_length=mask.size(1))
        x=self.norm(x)
        return self.cp(x),self.gr(x) if self.gr is not None else None,lengths

def ctc_loss(cp,gr,lengths,batch,aux_weight):
    # Inputs float32 to CTC even with AMP; lengths on CPU supported on CUDA/CPU.
    if (batch["cp_need"]>lengths.cpu()).any():raise ValueError("CTC code-point alignment infeasible.")
    def loss(logits,k):
        return F.ctc_loss(logits.float().log_softmax(-1).transpose(0,1),batch[k].to(logits.device),
                          lengths.cpu(),batch[k+"_len"].cpu(),blank=0,reduction="mean",zero_infinity=False)
    a=loss(cp,"cp")
    if gr is None or aux_weight==0:return a,a.detach(),a.new_zeros(())
    if (batch["gr_need"]>lengths.cpu()).any():raise ValueError("CTC grapheme alignment infeasible.")
    b=loss(gr,"gr")
    return a+aux_weight*b,a.detach(),b.detach()
