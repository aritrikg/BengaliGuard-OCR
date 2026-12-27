"""Tests with no PyTorch dependency, plus optional Torch shape/loss/beam integration."""
import itertools, tempfile, unittest, math
from pathlib import Path
import numpy as np
from scipy.special import logsumexp
from PIL import Image
from bengaliguard.ctc import prefix_beam,exact_logprob,rerank
from bengaliguard.text import collapse_ctc,min_ctc_steps,edit_distance,normalize,Vocab
from bengaliguard.risk import certify,cp_upper,fit_score,predict_score,FEATURES
from bengaliguard.manifest import assign_splits,validate_manifest,one_per_writer,write_manifest,read_manifest,banglawriting,crop_image
from bengaliguard.images import make_smoke
from bengaliguard.synthetic_policy import simulate

class Core(unittest.TestCase):
    def test_ctc_exact_enumeration(self):
        prob=np.array([[.2,.5,.3],[.6,.3,.1],[.1,.25,.65]])
        lp=np.log(prob)
        totals={}
        for a in itertools.product(range(3),repeat=3):
            b=collapse_ctc(a);totals[b]=totals.get(b,0)+np.prod([prob[t,x] for t,x in enumerate(a)])
        for b,v in totals.items():self.assertAlmostEqual(np.exp(exact_logprob(lp,b)),v,places=10)
        beam=prefix_beam(lp,width=100,topk=None)
        for b,v in beam:
            if np.isfinite(v):self.assertAlmostEqual(np.exp(v),totals[b],places=10)
        self.assertEqual(beam[0][0],max(totals,key=totals.get))
        self.assertEqual(min_ctc_steps([1,1,2,2]),6)
        self.assertEqual(collapse_ctc([1,1,0,1,2,2]),(1,1,2))
    def test_risk(self):
        self.assertAlmostEqual(cp_upper(0,104,.005),1-.005**(1/104))
        a=certify(np.zeros(103),np.zeros(103,int));self.assertIsNone(a["threshold"])
        b=certify(np.zeros(104),np.zeros(104,int));self.assertEqual(b["threshold"],1.)
        self.assertEqual(b["minimum_independent_accepted_zero_errors"],104)
    def test_synthetic_paper(self):
        d=simulate();self.assertEqual(d["threshold"],.4);self.assertEqual(d["test"]["accepted"],4049)
        self.assertEqual(d["test"]["errors"],113);self.assertEqual(d["shift"]["errors"],435)
        self.assertEqual(d["replications"]["certified"],483)
    def test_split_and_adapter(self):
        import json
        with tempfile.TemporaryDirectory() as temp:
            p=Path(temp)
            for i in range(10):
                fn=f"{i:03d}_24_1";Image.new("L",(100,40),255).save(p/(fn+".png"))
                (p/(fn+".json")).write_text(json.dumps({"imagePath":fn+".png","shapes":[{"label":"বাংলা","points":[[4,3],[60,33]]},{"label":"*","points":[[60,2],[80,30]]}]}),encoding="utf8")
            rows,a=banglawriting(p);self.assertEqual(len(rows),10);self.assertEqual(a["marked_or_struck"],10)
            self.assertEqual(crop_image(rows[0]).size,(56,30));rows=assign_splits(rows);validate_manifest(rows,deep=True)
            self.assertEqual(len(one_per_writer(rows)),10)
            f=write_manifest(rows,p/"manifest.csv");self.assertEqual(validate_manifest(read_manifest(f)),validate_manifest(rows))
    def test_smoke_images(self):
        with tempfile.TemporaryDirectory() as t:
            rows,a=make_smoke(t,writers=10,per_writer=2)
            self.assertEqual(len(rows),20);self.assertTrue(a["synthetic"]);validate_manifest(rows,deep=True)
    def test_score(self):
        rows=[]
        for i in range(15):
            f={k:0. for k in FEATURES};f["surprisal"]=float(i)
            rows.append(dict(features=f,text="a",prediction="b" if i>7 else "a"))
        p=fit_score(rows);self.assertGreater(predict_score(rows[-1]["features"],p),predict_score(rows[0]["features"],p))
    def test_text(self):
        self.assertEqual(edit_distance("kitten","sitting"),3)
        self.assertEqual(normalize(" a\u0301 "),"á")
        self.assertEqual(Vocab.build(["a","b"]).encode("bc"),[3,1])

class OptionalTorch(unittest.TestCase):
    def test_model_and_ctc(self):
        try:import torch,regex
        except ImportError:self.skipTest("Torch/regex not installed.")
        from bengaliguard.model import Recognizer,ctc_loss
        from bengaliguard.data import collate
        cv=Vocab.build(["বাংলা","কলম"]);gv=Vocab.build(["বাংলা","কলম"],"grapheme")
        # Explicit Indic conjunct segmentation sanity check.
        from bengaliguard.text import clusters
        self.assertEqual(len(clusters("ক্ত")),1)
        samples=[{"x":torch.randn(1,48,w),"cp":cv.encode(t),"gr":gv.encode(t),"row":{"text":t}} for w,t in [(40,"বাংলা"),(48,"কলম")]]
        b=collate(samples,white=1.)
        for arch in ("transformer","crnn","gated"):
            model=Recognizer(len(cv.tokens),len(gv.tokens),architecture=arch,dim=64,layers=1,heads=4,channels=(16,32,48,64))
            cp,gr,L=model(b["x"],b["widths"]);self.assertEqual(tuple(cp.shape),(2,12,len(cv.tokens)));self.assertEqual(L.tolist(),[10,12])
            loss,_,_=ctc_loss(cp,gr,L,b,.3);self.assertTrue(torch.isfinite(loss));loss.backward()
if __name__=="__main__":unittest.main()
