"""Diagnose the frozen non-segmented baselines on both original evaluation windows."""
import gc
import json

import numpy as np
import polars as pl

import usercf as cf

OUT = cf.ROOT / "results/diagnostics"
K = 10


def random_expectation(size, relevant, total):
    # Uniform K-subset without replacement. Each rank has marginal hit rate r/N.
    p = relevant / size
    miss = np.ones(len(size))
    for rank in range(K):
        miss *= 1 - relevant / (size-rank)
    discount = 1/np.log2(np.arange(2, K+2))
    return dict(hit=1-miss, precision=p, recall=K*p/total,
                ndcg=p*discount.sum()/discount.cumsum()[np.minimum(total,K)-1])


def avg(metrics, mask):
    return {k:float(np.mean(v[mask])) for k,v in metrics.items()}


def diagnose(window):
    d = cf.window_dir(window)
    w = cf.load_window(window)
    hist = pl.read_parquet(d/"history_interactions.parquet",
                           columns=["user_idx","item_idx","timestamp","rating"])
    pos, inc = cf.load_targets(window)
    users = np.array(sorted(pos))
    count = np.array([len(pos[u]) for u in users])
    available = np.array([len(inc[u]) for u in users])
    lengths = w.n_hist[users]
    catalog = available > 0
    events = np.array([i for u in users for i in pos[u]])
    who = np.repeat(users,count)
    assert not np.asarray(w.B[who,events]).any()
    prior = np.bincount(hist["item_idx"].to_numpy(),minlength=w.n_items)
    idx = hist["item_idx"].to_numpy()
    uidx = hist["user_idx"].to_numpy()
    age = (hist["timestamp"].max()-hist["timestamp"].to_numpy())/86400000
    positive = hist["rating"].to_numpy() >= 4
    pop = np.bincount(idx,positive*np.exp2(-age/60),minlength=w.n_items)
    order = w.pop_order[np.argsort(-pop[w.pop_order],kind="stable")]
    latest = np.full(w.n_items,np.inf)
    np.minimum.at(latest,idx,age)
    recent = np.array([cf.recommend_popular(order,set(w.seen(u)),K) for u in users])
    print(window,len(users),flush=True)
    base = cf.run(w,users,[cf.Spec("cf",50,2)],batch_size=100,log=None)["cf"]
    first = base["n_cf"] > 0
    mixed = recent.copy()
    for j in np.flatnonzero(first):
        lead = base["recs"][j,0]
        mixed[j] = [lead,*recent[j][recent[j]!=lead][:9]]
    methods = {}
    for name, ranked in [("cf",base["recs"]),("recent",recent),("one_neighbor",mixed)]:
        assert (np.diff(np.sort(ranked),axis=1)>0).all()
        assert not w.B[users[:,None],ranked].count_nonzero()
        m = cf.per_user_metrics(users,ranked,pos,inc)
        methods[name] = {view:{k:m[k+"_"+view] for k in ("ndcg","precision","recall")}
                         for view in ("all","cat")}
        for view in ("all","cat"):
            methods[name][view]["hit"] = m["recall_"+view]>0
    size = w.n_catalog-lengths
    methods["uniform_expected"] = dict(all=random_expectation(size,available,count),
                                       cat=random_expectation(size,available,np.maximum(available,1)))
    segments = {}
    for key,keep in {"all":lengths>0,"1":lengths==1,"2":lengths==2,"3-5":(lengths>=3)&(lengths<=5),
                     "6+":lengths>=6,"no_neighbor":~first,"has_neighbor":first}.items():
        segments[key] = dict(users=int(keep.sum()),catalog_users=int((keep&catalog).sum()),
                             no_neighbor=float((~first[keep]).mean()),
                             popularity_fill=float(1-base["n_cf"][keep].mean()/K),
                             ceiling_recall=float((np.minimum(K,available[keep])/count[keep]).mean()),
                             metrics={n:dict(all=avg(m["all"],keep),catalog=avg(m["cat"],keep&catalog))
                                      for n,m in methods.items()})
    # Compare prior categories against actual future positives, never using targets to rank.
    path = d.parent.parent/"features"/window/"Electronics_items_raw.parquet"
    items = pl.read_parquet(d.parent/"item_registry_ids.parquet").join(
        pl.read_parquet(path,columns=["parent_asin","cat_l2","cat_l3","category_source"])
        .with_columns(pl.col("parent_asin").cast(pl.String)),on="parent_asin",how="left").sort("item_idx")
    assert items.height==w.n_items
    categories = {}
    for col in ["cat_l2","cat_l3"]:
        raw = items[col].to_list()
        known = (items["category_source"]=="categories").fill_null(False).to_numpy()
        if col=="cat_l3":
            known = known & np.array([bool(s and not s.endswith("(none)")) for s in raw])
        codes = items[col].rank("dense").fill_null(0).to_numpy().astype(np.int64)
        width = int(codes.max()+1)
        pairs = uidx.astype(np.int64)*width+codes[idx]
        probe = who*width+codes[events]
        valid = known[events]
        match = np.isin(probe,pairs[known[idx]])
        # Chance comparison permutes the item labels over events, preserving category frequency.
        shuffled = np.random.default_rng(42).permutation(events[valid])
        random_match = np.isin(who[valid]*width+codes[shuffled],pairs[known[idx]])
        categories[col] = dict(known_events=int(valid.sum()),repeat=float(match[valid].mean()),
                               shuffled=float(random_match.mean()),
                               repeat_in_catalog=float(match[valid&(prior[events]>0)].mean()))
    rank = np.empty(w.n_items,int)
    rank[order] = np.arange(len(order))+1
    reachable = prior[events]>0
    support = prior[events]
    return dict(catalog=w.n_catalog,positive_events=len(events),segments=segments,
                categories=categories,cold_events=int((support==0).sum()),
                support_counts=np.histogram(support,bins=[0,1,2,6,21,np.inf])[0].tolist(),
                historical_top_n_events={n:int((rank[events[reachable]]<=n).sum()) for n in [10,100,1000]},
                stale_over_year=float((latest[events[reachable]]>365).mean()),
                recent_vs_alltime_top100_overlap=len(set(order[:100])&set(w.pop_order[:100])),
                recent_vs_future_top100_overlap=len(set(order[:100])&set(np.argsort(
                    -np.bincount(events[reachable],minlength=w.n_items),kind="stable")[:100])),
                neighbor_lead_hits=int(sum(base["recs"][j,0] in pos[users[j]] for j in np.flatnonzero(first))),
                paired_one_neighbor_vs_recent=cf.paired_bootstrap(
                    methods["one_neighbor"]["all"]["ndcg"],methods["recent"]["all"]["ndcg"]))


if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    for window in ("train","train_valid"):
        result = diagnose(window)
        (OUT/f"{window}.json").write_text(json.dumps(result,indent=2,allow_nan=False))
        gc.collect()
