"""Offline tests and tiny end-to-end training on the selected device."""
import argparse
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace

import numpy as np
import scipy.sparse as sp
import torch

from models import solve, item_model
from run import run, rank, evaluate, complement, decayed, SUITE
from prepare import build, CACHE
from profiles import profile_scores
from fusion import normalize


def check(device, suite=False):
    x = sp.csr_matrix(np.array([[1,1,0],[0,1,1],[0,0,0]],np.float32))
    y = torch.tensor([[1.,2.],[3.,4.],[0.,1.]],device=device)
    found = solve(x,y,2,.5).cpu().numpy()
    for row,actual in zip(x.toarray(),found):
        v = y.cpu().numpy()
        c = np.diag(1+2*row)
        expected = np.linalg.solve(v.T@c@v+.5*np.eye(2), v.T@c@row)
        np.testing.assert_allclose(actual,expected,atol=1e-5)
    assert np.isclose(item_model(x,"cosine")([0])[0,2],1/np.sqrt(2))
    assert np.isclose(item_model(x,"jaccard")([0])[0,2],.5)
    scores = np.zeros((2,510),np.float32)
    scores[:,1:3] = [3,2]
    hist = sp.csr_matrix(([1],([0],[1])),shape=scores.shape)
    ranked,native = rank(scores,hist,np.arange(510),True,np.array([False,True]))
    assert native.tolist()==[1,0] and ranked[0,0]==2 and 1 not in ranked[0]
    assert ranked[1,0]==0 and all(len(set(r))==500 for r in ranked)
    metrics,_ = evaluate(ranked,native,[np.array([2,-1]),np.array([0])],np.array([1,0]),510)
    assert metrics["all"]["recall10"]==.75 and metrics["in_catalog"]["recall10"]==1
    assert metrics["zero"]["before_fill_recall10"]==0
    base = np.arange(500)[None,:]
    added = (base+500)
    test = complement(base,added,[51],[np.array([499,500,550])])
    assert test["union_recall"]==1 and test["gained_pairs"]==test["lost_pairs"]==1
    assert np.isclose(test["fixed_recall"],1/3)
    assert complement(base,added,[0],[np.array([500])])["union_recall"]==0
    weighted = decayed(x,np.array([0,30,60,90]),30)
    np.testing.assert_allclose(weighted.data,[1,.5,.25,.125])
    assert (x.data==1).all()

    scores = profile_scores(x,np.array([0,1,1]),np.ones(3),4)
    np.testing.assert_allclose(scores,[[1,5,5],[1,5,5],[1,1,1]])
    np.testing.assert_allclose(normalize(np.array([[3,2,1],[1,1,0],[0,0,0]]),np.array([3,2,0])),
                               [[1,.5,0],[1,1,0],[0,0,0]])
    CACHE.mkdir(exist_ok=True,parents=True)
    with tempfile.TemporaryDirectory(dir=CACHE) as tmp:
        d = Path(tmp)
        header = "user_id,parent_asin,rating,timestamp\n"
        files = {k:d/f"{k}.csv" for k in ("train","valid")}
        files["train"].write_text(header+"".join(
            f"u{j%100},p{j},5,{j}\n" for j in range(600))+"u1,p2,2,700\nu2,p3,5,710\n")
        files["valid"].write_text(header+"u1,p3,5,800\nu2,missing,4,820\nnew,p4,5,830\n"+
                                  "".join(f"u{j},p{j+1},5,840\n" for j in range(3,20)))
        build(files,d)
        meta = d/"meta.jsonl"
        meta.write_text("".join(json.dumps(dict(parent_asin=f"p{j}",title=f"camera brand{j%10}",
                                 details={"Brand":str(j%10)},categories=["root",str(j%2),str(j%5)]))+"\n"
                                 for j in range(600)))
        args = SimpleNamespace(data=d/"validation.npz",out=d,device=device,meta=meta,threads=2,
                               batch=3,users=20,seed=42,epochs=1,alpha=20,dim=8,reg=.1,layers=2,
                               steps=2,fuse=True,models=["cosine","bm25","jaccard","als","als_30d","lightgcn","tfidf"])
        if suite:
            args.suite = args.learn = True
            args.models = SUITE
        run(args)
        for name in ["recent",*args.models,"rrf","weighted"] + (["lambdarank"] if suite else []):
            report = json.loads((d/f"{name}.json").read_text())
            assert report["metrics"]["zero"]["users"]==1
            assert report["metrics"]["in_catalog"]["users"]==19
        if suite:
            weighted = json.loads((d/"weighted.json").read_text())
            assert report["metrics"]["all"]["recall500"]==weighted["metrics"]["all"]["recall500"]
    print("Phase 2 checks passed on",device)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    p.add_argument("--suite",action="store_true")
    args = p.parse_args()
    check(args.device,args.suite)
