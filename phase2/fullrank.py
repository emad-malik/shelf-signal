"""Experiment F. Generate all seven native lists and score their entire union."""
import numpy as np
import torch
from lightgbm import LGBMRanker

from models import als, lightgcn
from profiles import encode
from run import decayed
from tuning import normalized

K = 500
SOURCES = ["recent","als","als90","lightgcn","category","tfidf","semantic"]


def affinity(p, codes):
    vals = np.zeros((p.shape[0],len(codes)),np.float32)
    for j in range(p.shape[0]):
        sl = slice(p.indptr[j],p.indptr[j+1])
        acc = np.bincount(codes[p.indices[sl]],p.data[sl],minlength=int(codes.max())+1)
        acc[0] = 0
        if acc.sum():
            vals[j] = acc[codes]/acc.sum()
    return vals


def top(scores, seen, positive=True):
    scores[seen.nonzero()] = -np.inf
    # Stable item-id tie break at the top-500 boundary.
    rows = []
    for row in scores:
        ids = np.flatnonzero(row>(0 if positive else -np.inf))
        if len(ids)>K:
            pivot = np.partition(row[ids],-K)[-K]
            greater = ids[row[ids]>pivot]
            ids = np.r_[greater,ids[row[ids]==pivot][:K-len(greater)]]
        rows.append(ids[np.lexsort((ids,-row[ids]))])
    return rows


def factors(h, args):
    out = []
    for model,graph in [(als,h.x),(als,decayed(h.x,h.age.data,90)),(lightgcn,h.x)]:
        torch.manual_seed(args.seed)
        out.append(model(graph,args))
    return out


class Candidates:
    def __init__(self,h,docs,codes,vec,args):
        self.h = h
        self.codes = {k:v[h.ids] for k,v in codes.items()}
        self.vec = vec
        self.gpu_vec = torch.tensor(vec,device=args.device)
        self.latent = factors(h,args)
        self.text = encode([docs[j] for j in h.ids],"tfidf",args.device)
        self.order = h.order(60)
        self.trend = h.trend(60)
        self.device = args.device
        fresh = np.bincount(h.age.indices,weights=h.age.data<30,minlength=h.m)
        previous = np.bincount(h.age.indices,weights=(h.age.data>=30)&(h.age.data<60),minlength=h.m)
        latest = np.full(h.m,np.inf)
        np.minimum.at(latest,h.age.indices,h.age.data)
        self.global_features = np.stack([np.log1p(self.trend),np.log1p(h.freq),
            np.log1p(fresh)-np.log1p(previous),np.log1p(latest)],axis=1).astype(np.float32)
        self.global_features[~np.isfinite(self.global_features)] = np.nan

    def batches(self,users):
        h = self.h
        seen = h.seen[users]
        x = h.x[users]
        p = h.profile(users,90)
        features = []
        for a,b in self.latent:
            scores = (a[torch.as_tensor(users,device=self.device)] @ b.T).cpu().numpy()
            scores[:,h.freq==0] = -np.inf
            scores[np.diff(x.indptr)==0] = -np.inf
            features.append(scores)
        cat = affinity(p,self.codes["l3"])
        brand = affinity(p,self.codes["brand"])
        features.append((1+4*cat)*self.trend)
        features.append(((x @ self.text) @ self.text.T).toarray())
        semantic = torch.as_tensor(normalized(h.profile(users,0),self.vec),device=self.device)
        features.append((semantic @ self.gpu_vec.T).cpu().numpy())
        lists = [top(s,seen,j>=3) for j,s in enumerate(features)]
        for j,u in enumerate(users):
            old = seen.indices[seen.indptr[j]:seen.indptr[j+1]]
            pool = self.order[:K+len(old)]
            recent = pool[~np.isin(pool,old)][:K]
            rows = [recent]+[arr[j] for arr in lists]
            ids = np.unique(np.concatenate(rows))
            assert len(ids)>=K and not np.isin(ids,old).any()
            rank = np.zeros((len(ids),len(rows)),np.float32)
            for q,row in enumerate(rows):
                rank[np.searchsorted(ids,row),q] = 1/(1+np.arange(len(row)))
            scores = np.stack([s[j,ids] for s in features],axis=1)
            scores[~np.isfinite(scores)] = np.nan
            f = np.column_stack([self.global_features[ids],scores,cat[j,ids],brand[j,ids],
                                np.full(len(ids),np.log1p(len(old))), (rank>0).sum(1),rank])
            yield ids,f.astype(np.float32),recent,x.indptr[j]==x.indptr[j+1]


def fit(engine,panel,args):
    parts,labels,groups = [],[],[]
    for start in range(0,len(panel),args.batch):
        users = panel[start:start+args.batch]
        for (ids,f,_,empty),t in zip(engine.batches(users),engine.h.targets(users)):
            y = np.isin(ids,t)
            if not empty and y.any() and not y.all():
                parts.append(f)
                labels.append(y.astype(np.int32))
                groups.append(len(ids))
        if start%(args.batch*50)==0:
            print("Earlier-window training shoppers",start,"informative groups",len(groups),flush=True)
    if len(groups)<2:
        raise ValueError("Insufficient earlier positive groups. Increase --fit-users.")
    model = LGBMRanker(objective="lambdarank",n_estimators=60,num_leaves=15,learning_rate=.05,
                       random_state=42,n_jobs=args.threads,verbosity=-1,lambdarank_truncation_level=13)
    matrix = np.concatenate(parts)
    parts.clear()
    model.fit(matrix,np.concatenate(labels),group=groups)
    return model.booster_,dict(shoppers=len(panel),groups=len(groups),pairs=sum(groups),
                               cutoff_ms=engine.h.end,products=engine.h.m)


def predict(engine,model,users,targets,threads):
    chunks = list(engine.batches(users))
    scores = model.predict(np.concatenate([f for _,f,_,_ in chunks]),num_threads=threads)
    rows,recalls,sizes = [],[],[]
    start = 0
    for (ids,_,recent,empty),truth in zip(chunks,targets):
        s = scores[start:start+len(ids)]
        start += len(ids)
        # Prefer popular items when tree scores tie.
        order = np.lexsort((ids,-engine.trend[ids],-s))
        rows.append(recent if empty else ids[order[:K]])
        recalls.append(np.isin(ids,truth).sum()/len(truth))
        sizes.append(len(ids))
    return np.stack(rows),recalls,sizes
