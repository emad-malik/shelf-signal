"""Combine native lists only. Backfill is represented once by recent popularity."""
import numpy as np


def normalize(values, count):
    valid = np.arange(values.shape[1]) < count[:,None]
    hi = values[:,0:1]
    lo = np.take_along_axis(values,np.maximum(count-1,0)[:,None],axis=1)
    diff = hi-lo
    return np.where(valid,(values-lo)/np.where(diff>0,diff,1) + (diff==0),0).astype(np.float32)


def combine(sources, targets, lengths, learn):
    recent = sources["recent"][0]
    n,k = recent.shape
    rrf = np.empty_like(recent)
    weighted = np.empty_like(recent)
    features = np.empty((n,k,len(sources)*2+1),np.float32) if learn else None
    union = []
    unique = dict.fromkeys(sources,0)
    for j in range(n):
        lists = [ids[j,:count[j]] for ids,count,_ in sources.values()]
        pool, positions = np.unique(np.concatenate(lists),return_inverse=True)
        positions = positions.ravel()
        hits = np.isin(pool,targets[j])
        union.append(hits.sum()/len(targets[j]))
        only = hits & (np.bincount(positions)==1)
        f = np.zeros((len(pool),2*len(sources)),np.float32)
        start = 0
        for col,(name,(_,_,scores)) in enumerate(sources.items()):
            size = len(lists[col])
            ids = positions[start:start+size]
            start += size
            unique[name] += int(only[ids].sum())
            f[ids,2*col] = 1/(61+np.arange(size))
            f[ids,2*col+1] = scores[j,:size]
        order = np.argsort(-f[:,::2].sum(1),kind="stable")[:k]
        rrf[j] = pool[order]
        weight = .5*f[:,1] + .5*f[:,3::2].mean(1)
        order = np.lexsort((pool,-f[:,0],-weight))[:k]
        weighted[j] = pool[order]
        if learn:
            features[j,:,:-1] = f[order]
            features[j,:,-1] = np.log1p(lengths[j])
    result = {"rrf":rrf,"weighted":weighted}
    if learn:
        result["lambdarank"] = crossfit(features,weighted,targets)
    return result,dict(sources=list(sources),union_recall=float(np.mean(union)),
                       exclusive_positive_pairs=unique)


def crossfit(features, ranked, targets):
    """Each panel shopper is scored by a ranker fit on other shoppers only."""
    from lightgbm import LGBMRanker
    labels = np.stack([np.isin(ids,t) for ids,t in zip(ranked,targets)]).astype(np.int32)
    n,k,d = features.shape
    result = np.empty_like(ranked)
    for fold in (0,1):
        held = np.arange(n)%2==fold
        train = (~held) & labels.any(1) & ~labels.all(1)
        if not train.any():
            raise ValueError("No informative training groups in fold. Increase panel size.")
        ranker = LGBMRanker(objective="lambdarank",n_estimators=40,num_leaves=15,
                            learning_rate=.05,random_state=42,n_jobs=4,verbosity=-1,
                            lambdarank_truncation_level=13)
        ranker.fit(features[train].reshape(-1,d),labels[train].ravel(),
                   group=[k]*int(train.sum()))
        scores = ranker.booster_.predict(features[held].reshape(-1,d),num_threads=4).reshape(-1,k)
        result[held] = np.take_along_axis(ranked[held],np.argsort(-scores,kind="stable"),axis=1)
    return result
