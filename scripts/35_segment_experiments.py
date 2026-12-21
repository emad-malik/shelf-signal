"""Compare segment popularity, tune weights and cross-fit adaptive weights on validation."""
import json

import numpy as np
import polars as pl
from scipy.sparse import csr_matrix

import usercf as cf

OUT = cf.ROOT / "results/hybrid"
WEIGHTS = (.1, .25, .5, .75, 1.)
FOLDS = 5
BANDS = cf.BANDS


def preference(hist, labels, n_items):
    """Yield normalized trends by cluster. Noise always uses the full population."""
    pos = hist.filter(pl.col("rating") >= 4)
    item = pos["item_idx"].to_numpy()
    age = (hist["timestamp"].max() - pos["timestamp"].to_numpy()) / 86400000
    mass = np.exp2(-age / 60)
    total = np.bincount(item, weights=mass, minlength=n_items)
    global_p = total / total.sum()
    group = labels[pos["user_idx"].to_numpy()]
    for g in np.unique(labels):
        keep = group == g
        local = np.bincount(item[keep], weights=mass[keep], minlength=n_items)
        yield g, global_p, global_p if g < 0 or not local.sum() else local / local.sum()


def rank(w, users, leaders, first):
    """Select unseen products, retrying deeper in the list for unusually long histories."""
    n = len(users)
    ranked = np.empty((n, 10), dtype=np.int32)
    pending = np.arange(n)
    depth = 16
    while len(pending):
        u = users[pending]
        top = leaders[:depth]
        choices = np.broadcast_to(top, (len(u),len(top)))
        liked = first[pending,None]
        valid = (w.B[u[:,None], choices].toarray() == 0) & (choices != liked)
        candidates = np.column_stack((liked, choices))
        valid = np.column_stack((liked >= 0, valid))
        ok = valid.sum(axis=1) >= 10
        ranked[pending[ok]] = candidates[valid & (valid.cumsum(1) <= 10) & ok[:,None]].reshape(-1,10)
        pending = pending[~ok]
        if len(pending) and depth >= len(leaders):
            raise ValueError("Candidate list exhausted")
        depth *= 2
    return ranked


def metrics(scores, mask):
    ndcg, recall, hits = scores[:,mask]
    return dict(users=len(ndcg), ndcg=ndcg.mean(), recall=recall.mean(),
                precision=hits.mean()/10, hit_users=int((hits>0).sum()))


def compare(scores, bands):
    return {"all":metrics(scores, np.ones(len(bands),bool)),
            **{b:metrics(scores,bands==b) for b in BANDS}}


def select(keys, values, mask, bands):
    # Global trends are eligible even for individual bands. Prefer smaller weights on ties.
    def pick(subset):
        return int(values[:,0,subset].mean(1).argmax())

    fixed = pick(mask)
    adaptive = {}
    best = -1
    for config in sorted({k.split("/")[0] for k in keys[1:]}):
        options = [0] + [j for j,k in enumerate(keys) if k.startswith(config+"/")]
        by_band = {}
        total = 0
        for b in BANDS:
            subset = mask & (bands==b)
            gains = values[options,0][:,subset].sum(1)
            by_band[b] = options[gains.argmax()]
            total += gains.max()
        if total > best:
            adaptive, best = by_band, total
    return fixed, adaptive


def main():
    w = cf.load_window("train")
    hist = pl.read_parquet(cf.window_dir("train")/"history_interactions.parquet")
    pos, _ = cf.load_targets("train")
    users = np.array(sorted(pos))
    bands = cf.band_of(w.n_hist[users])
    n = len(users)
    counts = np.array([len(pos[u]) for u in users])
    truth = csr_matrix((np.ones(counts.sum(),dtype=bool),
                        np.array([i for u in users for i in pos[u]]),
                        np.r_[0,counts.cumsum()]),shape=(n,w.n_items))
    discount = 1/np.log2(np.arange(2,12))
    ideal = discount.cumsum()[np.minimum(counts,10)-1]
    cf_result = cf.run(w,users,[cf.Spec("cf",50,2)],batch_size=250,log=None)["cf"]
    first = np.where(cf_result["n_cf"]>0,cf_result["recs"][:,0],-1)
    report = dict(users=n, half_life_days=60, folds=FOLDS, rows={}, noise={})
    scores = {}

    def record(key, recs, hybrid=True):
        assert not w.B[users[:,None],recs].count_nonzero()
        assert (np.diff(np.sort(recs),axis=1)>0).all()
        assert np.all(w.pop_rank[recs]<w.n_catalog)
        hits = truth[np.arange(n)[:,None],recs].toarray()
        value = np.vstack(((hits*discount).sum(1)/ideal,hits.sum(1)/counts,hits.sum(1)))
        if hybrid:
            scores[key] = value
        report["rows"][key] = compare(value,bands) | {"products":len(np.unique(recs))}

    paths = sorted((cf.window_dir("train")/"user_clusters").glob("*__s0.parquet"))
    assert len(paths)==16, "Run steps 26 and 27 for all seed-zero configurations"
    for path in paths:
        config = path.stem.split("__")[0]
        f = pl.read_parquet(path).sort("user_idx")
        assert np.array_equal(f["user_idx"].to_numpy(),np.arange(w.n_users))
        labels = f["label"].to_numpy()
        report["noise"][config] = float((labels[users]<0).mean())
        out = {a:np.full((n,10),-1,np.int32) for a in WEIGHTS}
        pure = np.full((n,10),-1,np.int32)
        pool = w.pop_order
        for g, global_p, local in preference(hist,labels,w.n_items):
            if not scores:
                order = pool[np.argsort(-global_p[pool],kind="stable")]
                record("trending",rank(w,users,order,np.full(n,-1)),False)
                record("control/0",rank(w,users,order,first))
            idx = np.flatnonzero(labels[users]==g)
            for a in WEIGHTS:
                p = (1-a)*global_p + a*local if g >= 0 else global_p
                order = pool[np.argsort(-p[pool],kind="stable")]
                out[a][idx] = rank(w,users[idx],order,first[idx])
                if a == .5:
                    pure[idx] = rank(w,users[idx],order,np.full(len(idx),-1))
        record(config+"/popularity",pure,False)
        for a in WEIGHTS:
            record(f"{config}/{a:g}",out[a])
        print(config,report["rows"][config+"/0.5"]["all"]["ndcg"],flush=True)

    previous = json.loads((OUT/"train.json").read_text())["rows"]
    for key, old in [("trending","1/60/0"),("control/0","1/60/1"),
                     ("kmeans_k5/0.5","5/60/1"),("kmeans_k5/popularity","5/60/0")]:
        assert np.isclose(report["rows"][key]["all"]["ndcg"],previous[old]["ndcg"],atol=1e-12,rtol=0)
    keys, values = list(scores),np.stack(list(scores.values()))
    folds = np.random.default_rng(42).permutation(n)%FOLDS
    fixed, adaptive = np.empty_like(values[0]), np.empty_like(values[0])
    report["choices"] = []
    for fold in [*range(FOLDS),-1]:
        train = folds!=fold
        one, many = select(keys,values,train,bands)
        report["choices"].append(dict(fold=fold,fixed=keys[one],
                                      adaptive={b:keys[i] for b,i in many.items()}))
        fixed[:,~train] = values[one][:,~train]
        for b,j in many.items():
            mask = ~train & (bands==b)
            adaptive[:,mask] = values[j][:,mask]
    report["held_out_users"] = dict(fixed=compare(fixed,bands),adaptive=compare(adaptive,bands))
    sparse = bands=="1-2"
    report["paired"] = {}
    for name, other in [("control",values[0]),("fixed",fixed)]:
        report["paired"][name] = dict(
            ndcg=cf.paired_bootstrap(adaptive[0],other[0]),
            sparse_recall=cf.paired_bootstrap(adaptive[1,sparse],other[1,sparse]))
    print(report["choices"],report["paired"])
    (OUT/"validation_extensions.json").write_text(json.dumps(report,indent=2))


if __name__=="__main__":
    main()
