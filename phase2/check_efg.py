"""Deterministic checks for time boundaries, catalog pruning and full-pool ranking."""
import argparse

import numpy as np
import torch

from efg import metrics, semantic_lists
from fullrank import predict
from tuning import DAY, History, normalized, panels, parameters, screen


def check(device):
    rng = np.random.default_rng(91)
    m = 650
    u = np.repeat(np.arange(150),10)
    i = np.concatenate([rng.choice(m,10,replace=False) for _ in range(150)])
    # Include every product once. Product 649 is absent before the inner cutoff.
    i[i==649] = 650
    i = np.r_[i,np.arange(m)]
    u = np.r_[u,150+np.arange(m)]
    t = rng.integers(1,500,len(i))*DAY
    t[-1] = 600*DAY
    vu = np.arange(24)
    vi = np.array([next(j for j in range(m) if j not in i[u==a]) for a in vu])
    data = dict(u=u,i=i,r=np.full(len(i),5),t=t,items=np.arange(m+1),n=801,vu=vu,vi=vi)
    early = History(data,early=True)
    assert early.end<max(t) and 649 not in early.ids and -1 in early.vi
    first,second,confirm,rest = panels(vu,(5,6,7))
    assert len(np.unique(np.concatenate([first,second,confirm,rest])))==24
    assert np.array_equal(first,np.random.default_rng(42).permutation(vu)[:5])
    h = History(data)
    assert h.m==m+1 and len(parameters())==306
    vec = rng.normal(size=(h.m,16)).astype(np.float32)
    vec /= np.linalg.norm(vec,axis=1,keepdims=True)
    configs = [(7,0,0,0),(60,90,4,0),(180,365,8,.4)]
    orders = {c[0]:h.order(c[0]) for c in configs}
    # Set synthetic targets after computing rankings to exercise hits and misses.
    reference = {}
    for c in configs:
        d,half,alpha,threshold = c
        scores = np.tile(h.trend(d),(len(vu),1))
        if half:
            sim = normalized(h.profile(vu,half),vec) @ vec.T
            scores *= 1+alpha*np.where(sim>=threshold,np.minimum(sim,1),0)
        scores[h.seen[vu].nonzero()] = -np.inf
        reference[c] = orders[d][np.argsort(-scores[:,orders[d]],axis=1,kind="stable")[:,:500]]
    h.vi = np.array([reference[configs[j%3]][j,j%14] for j in vu])
    h.vi[-1] = -1
    found = screen(h,vu,vec,configs)
    rows = semantic_lists(h,vu,torch.tensor(vec,device=device),vec,{c:c for c in configs},orders)
    for c in configs:
        assert np.isclose(found[c],metrics(reference[c],h.targets(vu))[:,0].mean())
        np.testing.assert_array_equal(rows[c],reference[c])

    class Fake:
        trend = np.ones(700)
        def batches(self,users):
            for j in users:
                yield np.arange(700),np.arange(700)[:,None],np.arange(500),j==1
        def predict(self,matrix,num_threads):
            return matrix[:,0]

    ranked,recall,sizes = predict(Fake(),Fake(),[0,1],[[699],[2]],1)
    assert ranked[0,0]==699 and ranked[1,0]==0
    assert sizes==[700,700] and recall==[1,1]
    print("E-G checks passed on",device)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--device",default="cpu")
    check(p.parse_args().device)
