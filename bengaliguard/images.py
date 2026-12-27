"""Image preprocessing and deterministic corruptions, independent of Torch."""
from __future__ import annotations
import io, random, math
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageOps, ImageDraw, ImageFont, features
from pathlib import Path
from .manifest import crop_image, stable_id, assign_splits

HEIGHT=48
def resized_width(im, height=HEIGHT): return max(4,round(im.width*height/max(1,im.height)))

def corrupt(im, kind="clean", rng=None):
    rng=rng or random.Random(0)
    if kind=="clean": return im
    if kind in ("blur_mild","blur_strong"): return im.filter(ImageFilter.GaussianBlur(.7 if kind.endswith("mild") else 1.5))
    if kind in ("jpeg_mild","jpeg_strong"):
        bio=io.BytesIO();im.save(bio,format="JPEG",quality=50 if kind.endswith("mild") else 25);bio.seek(0)
        return Image.open(bio).convert("L").copy()
    if kind in ("rotate_mild","rotate_strong"):
        a=3 if kind.endswith("mild") else 7
        return im.rotate(a if rng.random()<.5 else -a,resample=Image.Resampling.BILINEAR,fillcolor=255)
    if kind in ("contrast_mild","contrast_strong"):
        return ImageEnhance.Contrast(im).enhance(.75 if kind.endswith("mild") else .5)
    raise ValueError(f"Unknown corruption {kind}")

def augment(im,rng):
    if rng.random()<.35: im=im.rotate(rng.uniform(-4,4),resample=Image.Resampling.BILINEAR,fillcolor=255)
    if rng.random()<.35: im=ImageEnhance.Contrast(im).enhance(rng.uniform(.65,1.25))
    if rng.random()<.22: im=im.filter(ImageFilter.GaussianBlur(rng.uniform(.3,1.1)))
    if rng.random()<.15:
        # Tiny non-destructive-style background/ink perturbation; retain labels.
        a=np.asarray(im).astype(np.float32);noise=np.random.default_rng(rng.randrange(2**32)).normal(0,4,a.shape)
        im=Image.fromarray(np.clip(a+noise,0,255).astype(np.uint8))
    if rng.random()<.12: im=corrupt(im,"jpeg_mild",rng)
    return im

def prepare(im, *, mean=.5,std=.5, height=HEIGHT,min_width=4,max_width=2048,contrast=False):
    im=im.convert("L")
    if contrast: im=ImageOps.autocontrast(im,cutoff=1)
    w=max(min_width,resized_width(im,height))
    if w>max_width: raise ValueError(f"Required width {w} exceeds max_width={max_width}; increase width limit or audit long crops.")
    im=im.resize((w,height),Image.Resampling.BICUBIC)
    a=np.asarray(im,dtype=np.float32)/255.
    return (a-mean)/max(std,1e-5)

def fit_image_stats(rows, max_samples=2500, seed=17):
    """Deterministic train-only pixel sample; no held-out images."""
    rng=random.Random(seed);rows=list(rows);rng.shuffle(rows);s=ss=n=0.
    for row in rows[:max_samples]:
        im=crop_image(row);a=np.asarray(im.resize((resized_width(im),HEIGHT)),dtype=np.float64)/255.
        s+=a.sum();ss+=(a*a).sum();n+=a.size
    if not n:raise ValueError("Empty training data")
    mean=s/n;return float(mean),float(max(.05,math.sqrt(max(0,ss/n-mean*mean))))

def quality(im):
    a=np.asarray(im.convert("L").resize((resized_width(im),HEIGHT)),dtype=np.float32)/255
    # Laplacian variance and contrast proxy.
    lap= -4*a[1:-1,1:-1]+a[1:-1,:-2]+a[1:-1,2:]+a[:-2,1:-1]+a[2:,1:-1]
    return float(a.std()),float(np.log1p(1000*lap.var())) if lap.size else 0.

def make_smoke(root,writers=20,per_writer=5,seed=17):
    """Tiny rendered toy dataset for functional testing; never a handwriting benchmark."""
    root=Path(root);root.mkdir(parents=True,exist_ok=True);rng=random.Random(seed)
    paths=["/usr/share/fonts/truetype/noto/NotoSansBengali-Regular.ttf",
           "/usr/share/fonts/truetype/noto/NotoSerifBengali-Regular.ttf"]
    font_path=next((p for p in paths if Path(p).exists()),None)
    bengali=font_path is not None and features.check("raqm")
    if bengali: words=["বাংলা","কলম","বই","কমল","শিক্ষা","নদী","চিঠি","কথা","দেশ","মাটি","অক্ষর","বন্ধু"]
    else:
        words=["alpha","beta","book","hello","letter","test","word","school","river","paper","script","ink"]
        font_path="/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
        if not Path(font_path).exists():font_path=None
    rows=[]
    for w in range(writers):
        for j in range(per_writer):
            word=words[(w+j)%len(words)];sz=rng.randrange(24,32)
            font=ImageFont.truetype(font_path,sz) if font_path else ImageFont.load_default()
            bb=font.getbbox(word);im=Image.new("L",(max(40,bb[2]-bb[0]+22),max(36,bb[3]-bb[1]+20)),255)
            ImageDraw.Draw(im).text((10-bb[0],7-bb[1]),word,font=font,fill=rng.randrange(0,60))
            im=im.rotate(rng.uniform(-3,3),resample=Image.Resampling.BILINEAR,fillcolor=255)
            p=root/f"toy_{w:03d}_{j:02d}.png";im.save(p)
            rows.append(dict(crop_id=stable_id("toy",w,j),dataset="SYNTHETIC_SMOKE",version="1",unit="word",writer_id=f"sim_{w}",page_id=f"toy_{w}",image=str(p.resolve()),text=word,bbox=None,split=""))
    return assign_splits(rows,seed),{"synthetic":True,"rendered_script":"Bengali" if bengali else "Latin fallback","writers":writers,"crops":len(rows)}
