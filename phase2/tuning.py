"""Temporal histories and exact NDCG@10 screening for experiments E and G."""
import hashlib
import itertools
import json

import numpy as np
import scipy.sparse as sp

from profiles import encode, metadata

DAY = 86400000
DISCOUNT = 1/np.log2(np.arange(2,12))
DAYS = (7,14,30,60,90,180)
BASE = (60,0,0,0)
ORIGINAL = (60,90,4,0)


def vectors(meta, items, cache, device):
    docs, codes, coverage = metadata(meta,items)
    key = hashlib.sha256(b"all-MiniLM-L6-v2-v1")
    for item,doc in zip(items,docs):
        key.update((item+"\0"+doc+"\0").encode())
    path = cache / (key.hexdigest()+".npy")
    if not path.exists():
        temp = path.with_suffix(".part.npy")
        np.save(temp,encode(docs,"semantic",device))
        temp.replace(path)
    v = np.load(path,mmap_mode="r")
    if v.shape!=(len(items),384):
        raise ValueError("Incorrect cached embedding shape")
    return docs,codes,coverage,v


def panels(vu, sizes):
    order = np.random.default_rng(42).permutation(np.unique(vu))
    if len(order)<sum(sizes) or min(sizes)<1:
        raise ValueError("Panel sizes exceed eligible users or contain an empty panel")
    return np.split(order,np.cumsum(sizes))


class History:
    def __init__(self, data, early=False):
        u,i,r,t = (data[k] for k in ("u","i","r","t"))
        self.n = int(data["n"])
        if early:
            cut = np.quantile(t,.9,method="lower")
            keep = t<=cut
            future = (~keep)&(r>=4)
            self.vu,self.vi = u[future],i[future]
            assert t[keep].max()<t[future].min()
            u,i,r,t = (arr[keep] for arr in (u,i,r,t))
        else:
            self.vu,self.vi = data["vu"],data["vi"]
        self.end = int(t.max())
        self.ids,inverse = np.unique(i,return_inverse=True)
        self.m = len(self.ids)
        self.seen = sp.csr_matrix((np.ones(len(u),np.uint8),(u,inverse)),shape=(self.n,self.m))
        assert self.seen.nnz==len(u)
        pos = r>=4
        ages = (self.end-t[pos])/DAY
        self.age = sp.csr_matrix((ages,(u[pos],inverse[pos])),shape=self.seen.shape)
        self.x = self.age.astype(np.float32)
        self.x.data.fill(1)
        self.freq = np.bincount(self.x.indices,minlength=self.m)
        self.trends = {}
        lookup = np.full(len(data["items"])+1,-1,np.int32)
        lookup[self.ids] = np.arange(self.m)
        self.vi = lookup[self.vi]
        assert np.all(np.diff(self.vu)>=0)
        warm = self.vi>=0
        assert not np.asarray(self.seen[self.vu[warm],self.vi[warm]]).any()
        self.lengths = np.diff(self.seen.indptr)

    def targets(self, users):
        return [self.vi[a:b] for a,b in zip(np.searchsorted(self.vu,users),
                                           np.searchsorted(self.vu,users,side="right"))]

    def trend(self, days):
        if days not in self.trends:
            weights = np.exp2(-self.age.data/days)
            self.trends[days] = np.bincount(self.age.indices,weights,minlength=self.m)
        return self.trends[days]

    def profile(self, users, days):
        p = self.age[users]
        if days:
            # Subtract each shopper's minimum age to avoid underflow. This
            # common factor cancels during profile normalization.
            first = np.minimum.reduceat(np.append(p.data,np.float32(np.inf)),p.indptr[:-1])
            p.data = np.exp2((np.repeat(first,np.diff(p.indptr))-p.data)/days)
        else:
            p.data.fill(1)
        return p.astype(np.float32)

    def order(self, days):
        return np.lexsort((np.arange(self.m),-self.freq,-self.trend(days)))


def normalized(p, vec):
    a = p @ vec
    return a/np.maximum(np.linalg.norm(a,axis=1,keepdims=True),1e-30)


def parameters():
    return [(d,0,0,0) for d in DAYS]+list(itertools.product(
        DAYS,(30,60,90,180,365),(.5,1,2,4,8),(0,.4)))


def screen(h, users, vec, configs):
    # Only items whose *maximum* boosted score can reach the unboosted
    # tenth unseen score can enter the top ten. Compute exact target ranks.
    targets = h.targets(users)
    result = {}
    for d in sorted({c[0] for c in configs}):
        order = h.order(d)
        trend = h.trend(d)
        group = [c for c in configs if c[0]==d]
        totals = dict.fromkeys(group,0.)
        for start in range(0,len(users),128):
            ids = users[start:start+128]
            hist = h.seen[ids]
            bound = 10+np.diff(hist.indptr).max()
            if bound>h.m:
                raise ValueError("Insufficient unseen products")
            cutoff = trend[order[bound-1]]/(1+max(c[2] for c in group))
            # Match ties with the full catalog scorer, using popularity order.
            pool = order[trend[order]>=cutoff]
            base = np.broadcast_to(trend[pool],(len(ids),len(pool))).copy()
            base[hist[:,pool].nonzero()] = -np.inf
            truth = targets[start:start+len(ids)]
            rel = np.stack([np.isin(pool,t) for t in truth])
            ix,jx = np.nonzero(rel)
            if not len(ix):
                continue
            denom = DISCOUNT.cumsum()[np.minimum([len(t) for t in truth],10)-1]
            for days in sorted({c[1] for c in group}):
                sim = normalized(h.profile(ids,days),vec) @ vec[pool].T if days else None
                for config in group:
                    if config[1]!=days:
                        continue
                    _,_,alpha,threshold = config
                    scores = base if not alpha else base*(1+alpha*np.where(sim>=threshold,np.minimum(sim,1),0))
                    chosen = scores[ix,jx,None]
                    ranks = (scores[ix]>chosen).sum(1)
                    ranks += ((scores[ix]==chosen)&(np.arange(len(pool))<jx[:,None])).sum(1)
                    hit = ranks<10
                    totals[config] += (DISCOUNT[ranks[hit]]/denom[ix[hit]]).sum()
        result.update({c:float(v/len(users)) for c,v in totals.items()})
        print("Screened popularity half-life",d,flush=True)
    return result


def tune(h, users, vec, configs, output):
    scores = screen(h,users,vec,configs)
    rows = sorted(scores,key=scores.get,reverse=True)
    output.write_text(json.dumps([dict(config=c,ndcg10=scores[c]) for c in rows],indent=2))
    return rows
