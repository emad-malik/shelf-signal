"""Validation sweep and frozen temporal replay. Run from the repository root."""
import json


import numpy as np
import polars as pl
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits

import clustercommon as cc
import usercf as cf

OUT = cf.ROOT / "results/hybrid"
PACK = cf.ROOT / "demo/model.json"


def orders(hist, labels, w, days):
    positive = hist.filter(pl.col("rating") >= 4)
    age = (hist["timestamp"].max() - positive["timestamp"].to_numpy()) / 86400000
    weights = np.exp2(-age / days) if days else np.ones(len(age))
    items = positive["item_idx"].to_numpy()
    total = np.bincount(items, weights, minlength=w.n_items)
    # Mix equal weights of segment and population positive-review distributions.
    result = []
    for group in range(labels.max() + 1):
        mask = labels[positive["user_idx"].to_numpy()] == group
        local = np.bincount(items[mask], weights[mask], minlength=w.n_items)
        score = local / max(local.sum(), 1e-12) + total / total.sum()
        pool = w.pop_order
        result.append(pool[np.argsort(-score[pool], kind="stable")[:w.n_hist.max()+20]])
    return np.array(result)


def combine(w, users, base, labels, ranks, cap):
    output = np.empty((len(users), 10), dtype=int)
    for j, u in enumerate(users):
        front = base["recs"][j, :min(cap, base["n_cf"][j])].tolist()
        exclude = set(w.seen(u)).union(front)
        for item in ranks[labels[u]]:
            if len(front) == 10:
                break
            if item not in exclude:
                front.append(item)
        output[j] = front
    return output


def evaluate(history, choice=None):
    w = cf.load_window(history)
    hist = pl.read_parquet(cf.window_dir(history) / "history_interactions.parquet")
    pos, inside = cf.load_targets(history)
    users = np.array(sorted(pos))
    print(history, len(users), flush=True)
    base = cf.run(w, users, [cf.Spec("cf", 50, 2)], batch_size=250, log=None)["cf"]
    bands = cf.band_of(w.n_hist[users])
    rows, scores = {}, {}

    def record(name, recs):
        assert np.all(w.pop_rank[recs] < w.n_catalog)
        assert (np.diff(np.sort(recs), axis=1) > 0).all()
        assert not w.B[users[:, None], recs].count_nonzero()
        hits = np.array([[i in pos[u] for i in row] for u, row in zip(users, recs)])
        count = np.array([len(pos[u]) for u in users])
        discount = 1 / np.log2(np.arange(2, 12))
        ndcg = (hits * discount).sum(1) / discount.cumsum()[np.minimum(count, 10)-1]
        recall = hits.sum(1) / count
        scores[name] = ndcg
        rows[name] = dict(ndcg=ndcg.mean(), recall=recall.mean(), precision=hits.mean(),
                          coverage=len(np.unique(recs))/w.n_catalog,
                          hit_users=int(hits.any(1).sum()),
                          bands={b:dict(users=int(sum(bands==b)), recall=recall[bands==b].mean(),
                                        ndcg=ndcg[bands==b].mean()) for b in cf.BANDS})
        print(name, round(ndcg.mean(), 7), flush=True)

    record("CF", base["recs"])
    X, profile, _ = cc.load_user_pcs(history)
    for k in ([1, 5, 10] if choice is None else [1, choice[0]]):
        if k == 1:
            labels = np.zeros(w.n_users, dtype=int)
        elif choice is None:
            f = pl.read_parquet(cc.label_dir(history)/f"kmeans_k{k}__s0.parquet").sort("user_idx")
            assert np.array_equal(f["user_idx"].to_numpy(), np.arange(w.n_users))
            labels = f["label"].to_numpy()
        else:
            with threadpool_limits(limits=2):
                labels = KMeans(n_clusters=k, n_init=10, random_state=0).fit_predict(X)
        for days in ([0, 180, 60] if choice is None else sorted({0, choice[1]})):
            ranks = orders(hist, labels, w, days)
            for cap in ([0, 1, 10] if choice is None else sorted({0, choice[2]})):
                name = f"{k}/{days}/{cap}"
                recs = combine(w, users, base, labels, ranks, cap)
                record(name, recs)
                if choice == [k, days, cap]:
                    export(w, users, base, labels, ranks, choice, profile, recs)
    if choice is None:
        best = max((n for n in rows if n.startswith(("5/", "10/")) and not n.endswith("/0")),
                   key=lambda n:rows[n]["ndcg"])
        choice = list(map(int, best.split("/")))
    best = "/".join(map(str,choice))
    comparisons = {n:cf.paired_bootstrap(scores[best], scores[n]) for n in
                   dict.fromkeys(["CF", "1/0/0", f"1/{choice[1]}/{choice[2]}", f"1/{choice[1]}/0"])}
    report = dict(history=history, users=len(users), catalog=w.n_catalog,
                  reachable=sum(map(len,inside.values()))/sum(map(len,pos.values())),
                  selected=best, rows=rows, comparisons=comparisons)
    (OUT/f"{history}.json").write_text(json.dumps(report,indent=2))
    return choice


def export(w, users, base, labels, ranks, choice, profile, recs):
    # Select examples by history only within evaluation cohort, without looking at hits.
    examples, ids = [], set()
    hist = pl.read_parquet(cf.window_dir("train_valid")/"history_interactions.parquet")
    recent = orders(hist, np.zeros(w.n_users, dtype=int), w, choice[1])[0]
    for g, order in enumerate(ranks):
        members = labels == g
        for sparse in [True, False]:
            candidates = np.flatnonzero(members[users] & ((w.n_hist[users]<=2)==sparse))
            for j in candidates[:3]:
                u = users[j]
                seen = w.seen(u).tolist()
                neighbors = base["recs"][j,:base["n_cf"][j]].tolist()
                top = order[:len(seen)+20].tolist()
                control = recent[:len(seen)+10].tolist()
                ids.update(control+seen+neighbors+top+base["recs"][j].tolist())
                examples.append(dict(recent=control, group=g+1, size=int(members.sum()), seen=seen,
                                     positive=float(profile["positive_share"].to_numpy()[members].mean()),
                                     neighbors=neighbors, ranked=top, cf=base["recs"][j].tolist(),
                                     expected=recs[j].tolist()))
    proc = cf.ROOT / "data/processed"
    items = pl.read_parquet(proc/"recommendation/item_registry_ids.parquet").filter(pl.col("item_idx").is_in(list(ids)))
    items = items.join(pl.read_parquet(proc/"Electronics_sample_items_typed.parquet").with_columns(pl.col("parent_asin").cast(pl.String)),on="parent_asin",how="left")
    titles = {i:t or f"Product {i}" for i,t in items.select("item_idx","title").iter_rows()}
    PACK.write_text(json.dumps(dict(choice=choice, examples=examples, titles=titles)), encoding="utf8")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    frozen = evaluate("train")
    evaluate("train_valid", frozen)
