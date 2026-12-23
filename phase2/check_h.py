"""Small offline checks specific to the matched comparisons in H."""
import argparse

import numpy as np
import torch

from experiment_h import DAYS, PREVIOUS, best_per_day, grid, split
from efg import metrics, semantic_lists
from tuning import DAY, History, normalized, screen


def check(device):
    configs = grid()
    assert len(set(configs)) == 288 and PREVIOUS in configs
    for n in (1, 5):
        selected = best_per_day(configs, n)
        assert all(sum(c[0] == d for c in selected) == n for d in DAYS)
    vu = np.arange(80000)
    first, second, check_ids = split(vu)
    order = np.random.default_rng(42).permutation(vu)
    np.testing.assert_array_equal(np.r_[first,second],order[:25000])
    np.testing.assert_array_equal(check_ids,order[75000:80000])

    # One returning shopper, one with no positive history.
    rng = np.random.default_rng(8)
    m = 700
    data = dict(u=np.r_[0, np.arange(2,m+2)],i=np.r_[0,np.arange(m)],
                r=np.full(m+1,5),t=rng.integers(1,200*DAY,size=m+1),
                vu=np.array([0,1]),vi=np.array([1,2]),items=np.arange(m),n=m+2)
    h = History(data)
    vec = rng.normal(size=(m,16)).astype(np.float32)
    vec /= np.linalg.norm(vec,axis=1,keepdims=True)
    users = data["vu"]
    controls = [(d,0,0,0) for d in DAYS]
    orders = {d:h.order(d) for d in DAYS}
    choices = {c:c for c in controls + best_per_day(configs,1)}
    lists = semantic_lists(h,users,torch.tensor(vec,device=device),vec,choices,orders)
    h.vi = np.array([lists[best_per_day(configs,1)[2]][0,2],-1])
    scores = screen(h,users,vec,choices)
    for c,picks in lists.items():
        days,half,alpha,threshold = c
        assert 0 not in picks[0]
        np.testing.assert_array_equal(picks[1],orders[days][:500])
        base = h.trend(days).copy()
        if half:
            sim = (normalized(h.profile(users[:1],half),vec) @ vec.T)[0]
            base *= 1+alpha*np.where(sim>=threshold,np.minimum(sim,1),0)
        base[0] = -np.inf
        ref = orders[days][np.argsort(-base[orders[days]],kind="stable")[:500]]
        np.testing.assert_array_equal(picks[0],ref)
        assert np.isclose(scores[c],metrics(picks,h.targets(users))[:,0].mean())
    print("Experiment H checks passed on",device)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device",default="cpu")
    check(parser.parse_args().device)
