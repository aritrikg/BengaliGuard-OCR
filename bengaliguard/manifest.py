"""Audited crop manifests and leakage-safe writer partitions. No downloading."""
from __future__ import annotations
import csv, hashlib, json, math, re, random
from collections import Counter, defaultdict
from pathlib import Path
from PIL import Image
from .text import normalize

FIELDS=["crop_id","dataset","version","unit","writer_id","page_id","image","text","bbox","split"]
SPLITS=("train","dev","score_fit","calibration","test")
RATIOS=(.55,.10,.10,.15,.10)
IMAGE_EXTS={".jpg",".jpeg",".png",".tif",".tiff",".bmp",".webp"}

def write_manifest(rows, path):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=FIELDS,extrasaction="ignore");w.writeheader()
        for r in rows:
            rr=dict(r)
            if isinstance(rr.get("bbox"),(list,tuple)): rr["bbox"]=json.dumps(rr["bbox"])
            w.writerow(rr)
    return path

def read_manifest(path):
    path=Path(path)
    with path.open(encoding="utf-8-sig",newline="") as f:
        rows=list(csv.DictReader(f))
    if not rows: raise ValueError(f"Manifest empty: {path}")
    for r in rows:
        for k in ("crop_id","writer_id","page_id","image","text","unit"):
            if not r.get(k): raise ValueError(f"Required field {k} missing: {r}")
        q=Path(r["image"])
        r["image"]=str((path.parent/q).resolve() if not q.is_absolute() else q.resolve())
        r["text"]=normalize(r["text"])
        r["bbox"]=json.loads(r["bbox"]) if r.get("bbox") else None
        r.setdefault("split","")
    return rows

def crop_image(row):
    with Image.open(row["image"]) as im:
        im=im.convert("L")
        if row.get("bbox"):
            b=tuple(int(x) for x in row["bbox"])
            if len(b)!=4 or not (0<=b[0]<b[2]<=im.width and 0<=b[1]<b[3]<=im.height):
                raise ValueError(f"Invalid bbox {b} in {row['crop_id']}")
            im=im.crop(b)
        return im.copy()

def stable_id(*values):
    return hashlib.sha256("|".join(map(str,values)).encode()).hexdigest()[:20]

def banglawriting(root, version="1", include_overwrites=False):
    """Read ONE extracted official variant (raw OR converted), not both."""
    root=Path(root); rows=[]; audit=Counter(); seen_pages=set()
    for jf in sorted(root.rglob("*.json")):
        try: d=json.loads(jf.read_text(encoding="utf-8-sig"))
        except (OSError,ValueError): audit["bad_json"]+=1;continue
        shapes=d.get("shapes",d.get("shape")) if isinstance(d,dict) else None
        if not isinstance(shapes,list): audit["non_labelme_json"]+=1;continue
        # Official naming: personIdentifier_age_gender. Use only personIdentifier.
        parts=jf.stem.rsplit("_",2)
        if len(parts)!=3 or not parts[1].isdigit() or parts[2] not in ("0","1"):
            audit["invalid_writer_filename"]+=1;continue
        writer=parts[0]; page=writer
        if page in seen_pages:
            raise ValueError(f"Duplicate writer/page {writer}; select only raw OR converted version.")
        candidate=jf.parent/Path(str(d.get("imagePath",""))).name
        if not candidate.is_file() or candidate.suffix.lower() not in IMAGE_EXTS:
            candidates=[x for x in jf.parent.glob(jf.stem+".*") if x.suffix.lower() in IMAGE_EXTS]
            if len(candidates)!=1: audit["missing_image"]+=1;continue
            candidate=candidates[0]
        try:
            with Image.open(candidate) as im: w,h=im.size
        except (OSError,ValueError): audit["unreadable_image"]+=1;continue
        seen_pages.add(page)
        for i,s in enumerate(shapes):
            raw=str(s.get("label","")); txt=normalize(raw)
            if "*" in txt:
                if not include_overwrites or txt=="*": audit["marked_or_struck"]+=1;continue
                txt=normalize(txt.replace("*",""))
            if not txt: audit["empty"]+=1;continue
            try:
                points=s["points"]; xs=[float(p[0]) for p in points];ys=[float(p[1]) for p in points]
                box=[max(0,math.floor(min(xs))),max(0,math.floor(min(ys))),min(w,math.ceil(max(xs))),min(h,math.ceil(max(ys)))]
                if box[2]<=box[0] or box[3]<=box[1]: raise ValueError()
            except (KeyError,ValueError,TypeError,IndexError,OverflowError): audit["invalid_box"]+=1;continue
            rows.append(dict(crop_id=stable_id("BW",writer,i),dataset="BanglaWriting",version=version,unit="word",writer_id=writer,page_id=stable_id("BW",writer),image=str(candidate.resolve()),text=txt,bbox=box,split=""))
            audit["eligible"]+=1
    if not rows: raise ValueError(f"No supported BanglaWriting annotations found in {root}; audit={dict(audit)}")
    return rows,dict(audit)

def csv_adapter(path, image_root, *, dataset="BN-HTRd",version="3",unit="line",
                image_col="image",text_col="text",writer_col="writer_id",page_col="page_id",bbox_col=None,delimiter=","):
    """Explicit columns; actual writer IDs mandatory. Never infer writer from page number."""
    rows=[]; audit=Counter(); root=Path(image_root)
    with Path(path).open(encoding="utf-8-sig",newline="") as f:
        reader=csv.DictReader(f,delimiter=delimiter)
        required={image_col,text_col,writer_col,page_col}|({bbox_col} if bbox_col else set())
        if not required.issubset(reader.fieldnames or []): raise ValueError(f"Required CSV columns: {required}; got {reader.fieldnames}")
        for i,r in enumerate(reader):
            writer=str(r[writer_col]).strip(); page=str(r[page_col]).strip()
            if not writer or not page: raise ValueError(f"Missing actual writer/page identity at row {i+2}")
            txt=normalize(r[text_col]); im=root/r[image_col]
            if not txt: audit["empty"]+=1;continue
            if not im.is_file(): audit["missing_image"]+=1;continue
            try:
                rawbox=r[bbox_col] if bbox_col else ""
                bbox=json.loads(rawbox) if rawbox else None
                row=dict(crop_id=stable_id(dataset,i,writer,page),dataset=dataset,version=version,unit=unit,writer_id=writer,page_id=page,image=str(im.resolve()),text=txt,bbox=bbox,split="")
                crop_image(row)
            except (OSError,ValueError,TypeError): audit["invalid_crop"]+=1;continue
            rows.append(row);audit["eligible"]+=1
    if not rows: raise ValueError(f"No valid crops: {dict(audit)}")
    return rows,dict(audit)

def assign_splits(rows, seed=17):
    """Writer-level split, deterministic and at least one writer per partition."""
    if len({(r["dataset"],r["unit"]) for r in rows})!=1:
        raise ValueError("Split each dataset/unit separately.")
    writers=sorted({r["writer_id"] for r in rows})
    if len(writers)<5: raise ValueError("At least five distinct writers are required.")
    random.Random(seed).shuffle(writers)
    n=len(writers)
    counts=[max(1,int(n*r)) for r in RATIOS]
    while sum(counts)>n:
        i=max((i for i,c in enumerate(counts) if c>1),key=lambda i:counts[i]-n*RATIOS[i]);counts[i]-=1
    while sum(counts)<n:
        i=max(range(5),key=lambda i:n*RATIOS[i]-counts[i]);counts[i]+=1
    mapping={};offset=0
    for s,k in zip(SPLITS,counts):
        mapping.update({w:s for w in writers[offset:offset+k]});offset+=k
    out=[dict(r,split=mapping[r["writer_id"]]) for r in rows]
    validate_manifest(out)
    return out

def validate_manifest(rows, deep=False):
    if len({(r["dataset"],r["unit"]) for r in rows})!=1: raise ValueError("Use one dataset and recognition unit per experiment.")
    if len({r["crop_id"] for r in rows})!=len(rows): raise ValueError("Duplicate crop IDs.")
    writers=defaultdict(set); pages=defaultdict(set); summary={}
    for r in rows:
        if r.get("split") not in SPLITS: raise ValueError(f"Invalid split for {r['crop_id']}")
        if not normalize(r["text"]): raise ValueError("Empty transcription")
        writers[(r["dataset"],r["writer_id"])].add(r["split"])
        pages[(r["dataset"],r["page_id"])].add(r["split"])
        if deep: crop_image(r)
    if any(len(x)>1 for x in writers.values()) or any(len(x)>1 for x in pages.values()):
        raise ValueError("Writer or page leakage across partitions.")
    for s in SPLITS:
        part=[r for r in rows if r["split"]==s]
        if not part: raise ValueError(f"Empty split: {s}")
        summary[s]={"crops":len(part),"writers":len({r["writer_id"] for r in part})}
    return summary

def partition(rows, name): return [r for r in rows if r["split"]==name]

def one_per_writer(rows, seed=17):
    """Uniformly select one eligible crop per writer without using labels or scores."""
    grouped=defaultdict(list)
    for r in rows: grouped[r["writer_id"]].append(r)
    rng=random.Random(seed)
    return [rng.choice(sorted(grouped[w],key=lambda r:r["crop_id"])) for w in sorted(grouped)]

def audit_duplicates(rows):
    """Exact image/crop pixel hashes. Report cross-split duplicates (not near duplicates)."""
    hashes={}; conflicts=[]
    for r in rows:
        im=crop_image(r); h=hashlib.sha256(im.tobytes()+str(im.size).encode()).hexdigest()
        if h in hashes and hashes[h]["split"]!=r["split"]:
            conflicts.append([hashes[h]["crop_id"],r["crop_id"]])
        else: hashes[h]=r
    return conflicts


def cache_word_crops(rows, crop_dir):
    """Decode each source page once and store equivalent grayscale PNG crops."""
    crop_dir=Path(crop_dir)
    crop_dir.mkdir(parents=True,exist_ok=True)
    groups=defaultdict(list)
    for idx,row in enumerate(rows):
        groups[row["image"]].append((idx,row))
    cached=[None]*len(rows)
    print("Total pages:",len(groups),"| Total crops:",len(rows),flush=True)
    for page_no,(image_path,items) in enumerate(groups.items(),1):
        with Image.open(image_path) as original:
            page=original.convert("L")
        for idx,row in items:
            if row.get("bbox"):
                b=tuple(map(int,row["bbox"]))
                if len(b)!=4 or not (0<=b[0]<b[2]<=page.width and 0<=b[1]<b[3]<=page.height):
                    raise ValueError(f"Invalid bbox for {row['crop_id']}")
                word=page.crop(b)
            else:
                word=page
            dest=crop_dir/f"{row['crop_id']}.png"
            word.save(dest,format="PNG",compress_level=1)
            cached[idx]=dict(row,image=str(dest.resolve()),bbox=None)
        if page_no%20==0 or page_no==len(groups):
            print(f"Processed {page_no}/{len(groups)} pages",flush=True)
    assert all(r is not None for r in cached)
    return cached
