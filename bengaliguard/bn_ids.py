"""Convert BN-HTRd-style segmented crop IDs plus a verified document-to-writer map to CSV.
The document ID is not assumed to be a writer ID.
"""
from pathlib import Path
import csv,argparse
from .manifest import IMAGE_EXTS

def convert(annotation_csv,writer_map_csv,image_root,out,*,id_col="id",text_col="text",doc_col="document_id",
            writer_col="writer_id",unit="line",delimiter=","):
    root=Path(image_root);images={}
    for p in root.rglob("*"):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
            if p.stem in images:raise ValueError(f"Ambiguous crop stem: {p.stem}; select only one segmented-image directory.")
            images[p.stem]=p.relative_to(root)
    docs={}
    with Path(writer_map_csv).open(encoding="utf-8-sig",newline="") as f:
        for r in csv.DictReader(f):
            doc=str(r[doc_col]).strip();writer=str(r[writer_col]).strip()
            if not doc or not writer:raise ValueError("Missing verified document/writer mapping.")
            if doc in docs and docs[doc]!=writer:raise ValueError(f"Inconsistent writer for document {doc}")
            docs[doc]=writer
    result=[];expected=3 if unit=="line" else 4
    with Path(annotation_csv).open(encoding="utf-8-sig",newline="") as f:
        for i,r in enumerate(csv.DictReader(f,delimiter=delimiter),2):
            ident=Path(str(r[id_col]).strip()).stem;parts=ident.split("_")
            if len(parts)!=expected:raise ValueError(f"Malformed {unit} ID at row {i}: {ident}; adapt columns/ID pattern explicitly.")
            doc=parts[0]
            if doc not in docs:raise ValueError(f"Missing verified actual writer for document {doc}")
            if ident not in images:raise ValueError(f"Missing segmented image {ident}")
            result.append({"image":str(images[ident]),"text":r[text_col],"writer_id":docs[doc],"page_id":"_".join(parts[:2])})
    if not result:raise ValueError("No rows converted.")
    out=Path(out);out.parent.mkdir(parents=True,exist_ok=True)
    with out.open("w",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=["image","text","writer_id","page_id"]);w.writeheader();w.writerows(result)
    return out

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--annotations",required=True);p.add_argument("--writer-map",required=True);p.add_argument("--image-root",required=True);p.add_argument("--out",required=True);p.add_argument("--unit",choices=["word","line"],default="line");p.add_argument("--id-col",default="id");p.add_argument("--text-col",default="text");p.add_argument("--doc-col",default="document_id");p.add_argument("--writer-col",default="writer_id");p.add_argument("--tsv",action="store_true");a=p.parse_args()
    print(convert(a.annotations,a.writer_map,a.image_root,a.out,id_col=a.id_col,text_col=a.text_col,doc_col=a.doc_col,writer_col=a.writer_col,unit=a.unit,delimiter="\t" if a.tsv else ","))
