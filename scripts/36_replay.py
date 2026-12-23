"""Retrospective replay of the three validation selections. Never tune here."""
import json

import numpy as np
import polars as pl
from sklearn.mixture import GaussianMixture
from threadpoolctl import threadpool_limits

import clustercommon as cc
import usercf as cf

exp = cf.load_script("35_segment_experiments")
OUT = exp.OUT


def export(examples, proc):
    """Publish only recommendation candidates and their catalog labels, no histories."""
    ids = sorted({i for p in examples for items in p.values() for i in items})
    index = pl.read_parquet(proc/"recommendation/item_registry_ids.parquet").filter(
        pl.col("item_idx").is_in(ids))
    meta = pl.read_parquet(proc/"Electronics_sample_items_typed.parquet").with_columns(
        pl.col("parent_asin").cast(pl.String))
    items = index.join(meta, on="parent_asin", how="left")
    titles = {i: t or "Electronics accessory" for i,t in
              items.select("item_idx","title").sort("item_idx").iter_rows()}
    assert sorted(titles) == ids
    (cf.ROOT/"data/processed/dec_demo.json").write_text(json.dumps(
        dict(examples=examples,titles=titles),indent=2),encoding="utf8")


def main():
    validation = json.loads((OUT/"validation_extensions.json").read_text())
    choice = validation["choices"][-1]
    popularity = max((k for k in validation["rows"] if k.endswith("/popularity")),
                     key=lambda k:validation["rows"][k]["all"]["ndcg"])
    assert popularity == "gmm_k5_diag/popularity"
    assert choice["fixed"] == "dec_k10/0.25"
    assert choice["adaptive"] == {"1-2":"dec_k10/0.25","3-5":"dec_k10/0.25","6+":"dec_k10/0.5"}
    history = "train_valid"
    w = cf.load_window(history)
    f = pl.read_parquet(cc.label_dir(history)/"dec_k10__s0.parquet").sort("user_idx")
    assert np.array_equal(f["user_idx"].to_numpy(),np.arange(w.n_users))
    dec = f["label"].to_numpy()
    X, _, _ = cc.load_user_pcs(history)
    with threadpool_limits(limits=2):
        gmm = GaussianMixture(n_components=5,covariance_type="diag",reg_covar=1e-4,
                              n_init=3,max_iter=500,random_state=0).fit_predict(X)
    hist = pl.read_parquet(cf.window_dir(history)/"history_interactions.parquet")
    pos, inside = cf.load_targets(history)
    users = np.array(sorted(pos))
    bands = cf.band_of(w.n_hist[users])
    base = cf.run(w,users,[cf.Spec("cf",50,2)],batch_size=250,log=None)["cf"]
    first = np.where(base["n_cf"]>0,base["recs"][:,0],-1)
    no_cf = np.full(len(users),-1)
    pool = w.pop_order

    def lists(labels, alpha, lead):
        result = np.full((len(users),10),-1,np.int32)
        for g, global_p, local in exp.preference(hist,labels,w.n_items):
            p = (1-alpha)*global_p + alpha*local
            order = pool[np.argsort(-p[pool],kind="stable")]
            idx = np.flatnonzero(labels[users]==g)
            result[idx] = exp.rank(w,users[idx],order,lead[idx])
        return result

    fixed = lists(dec,.25,first)
    adaptive = np.where((bands=="6+")[:,None],lists(dec,.5,first),fixed)
    one = np.zeros(w.n_users,dtype=int)
    trending = lists(one,0,no_cf)
    variants = dict(trending=trending, gmm=lists(gmm,.5,no_cf), control=lists(one,0,first),
                    fixed=fixed, adaptive=adaptive, cf=base["recs"])
    scores, rows = {}, {}
    for name,recs in variants.items():
        assert np.all((recs>=0)&(w.pop_rank[recs]<w.n_catalog))
        assert not w.B[users[:,None],recs].count_nonzero()
        assert (np.diff(np.sort(recs),axis=1)>0).all()
        m = cf.per_user_metrics(users,recs,pos,inside)
        scores[name] = np.stack([m["ndcg_all"],m["recall_all"],10*m["precision_all"]])
        rows[name] = exp.compare(scores[name],bands) | {"products":len(np.unique(recs))}
        print(name,rows[name]["all"],rows[name]["products"],flush=True)
    old = json.loads((OUT/"train_valid.json").read_text())["rows"]
    for name,key in [("control","1/60/1"),("trending","1/60/0"),("cf","CF")]:
        assert abs(rows[name]["all"]["ndcg"]-old[key]["ndcg"]) < 1e-12
    paired = {}
    for a,b in [("gmm","trending"),("fixed","control"),("adaptive","fixed"),("fixed","trending")]:
        sparse = bands=="1-2"
        paired[a+"-"+b] = dict(
            ndcg=cf.paired_bootstrap(scores[a][0],scores[b][0]),
            sparse_recall=cf.paired_bootstrap(scores[a][1,sparse],scores[b][1,sparse]))
    result = dict(selection=choice,popularity=popularity,rows=rows,paired=paired)
    (OUT/"replay.json").write_text(json.dumps(result,indent=2))
    # Round-robin across groups, short histories and neighbor availability.
    # No selection by future hits. Prefer distinct examples for the shopping demo.
    buckets = [np.flatnonzero((dec[users]==g)&mask) for mask in
               (first>=0, bands=="1-2", first<0) for g in np.unique(dec)]
    examples, used = [], set()
    for bucket in buckets:
        for j in bucket:
            key = tuple(fixed[j])
            if key in used:
                continue
            used.add(key)
            k = int(first[j]>=0)
            examples.append(dict(neighbor=fixed[j,:k].tolist(), favorites=fixed[j,k:].tolist(),
                                 recent=trending[j].tolist()))
            break
        if len(examples)==24:
            break
    print("Distinct examples",len(examples))
    export(examples,cf.ROOT/"data/processed")


if __name__=="__main__":
    main()
