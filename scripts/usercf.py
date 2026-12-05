#!/usr/bin/env python3
"""Shared engine for the clustering comparison (clustering_comparison_plan.md, sections 3-4):
ONE user-based collaborative-filtering implementation, used unchanged for the unrestricted
baseline and for every cluster-restricted variant, plus metrics and the paired user bootstrap.

Fixed recipe (only k_neighbors and min_shared are tuned, on the unrestricted baseline):
  similarity   cosine between full 1-5 rating vectors, shrunk by overlap:
                 s(u,v) = cos(u,v) * n_uv / (n_uv + SIM_SHRINK),  n_uv = items both reviewed
  usable       v != u, n_uv >= min_shared, s > 0, and v has at least one positive review
               (rating >= 4) of an item u has not reviewed, so v can contribute a candidate
  restriction  cluster variants: eligible neighbors must share u's label, applied BEFORE
               the top-k selection
  neighbors    top k_neighbors usable (and eligible) users by s, ties by user_idx asc
  score        score(u, i) = sum of s(u, v) over selected neighbors v with a positive review of i
  candidates   history-window catalog items that u has not reviewed
  ranking      score desc, ties by global popularity rank (positive count desc, item_idx asc)
  fallback     cluster variants: label -1 (HDBSCAN noise) or fewer than
               MIN_RESTRICTED_NEIGHBORS eligible neighbors -> unrestricted CF (same k, min_shared);
               any list shorter than K is filled from global positive-review popularity

Similarities are computed in sparse batches (target users x all users); no dense
user-by-user matrix is ever built. Targets are only read by load_targets(), for scoring.

    py -3.12 scripts/usercf.py --selftest
"""
import argparse
import importlib.util
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
import scipy.sparse as sp

K = 10
POSITIVE = 4
SIM_SHRINK = 5.0
MIN_RESTRICTED_NEIGHBORS = 2
FB_NONE, FB_NOISE, FB_FEW = 0, 1, 2
FALLBACK_NAMES = {FB_NONE: "none", FB_NOISE: "noise_label", FB_FEW: "few_cluster_neighbors"}
BANDS = ["1-2", "3-5", "6+"]
ROOT = Path(__file__).resolve().parents[1]


def load_script(name):
    spec = importlib.util.spec_from_file_location("s_" + name.replace("-", "_"), Path(__file__).with_name(f"{name}.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


_s20 = load_script("20_popularity_baseline")
popularity_table = _s20.popularity_table   # same ranking as the global popularity baseline
user_metrics = _s20.user_metrics           # same Recall/NDCG definitions as Steps 20-23
recommend_popular = _s20.recommend


# ---------------------------------------------------------------- data

class Window:
    """Sparse history matrices and popularity order for one history window."""

    def __init__(self, hist, catalog_items, n_users, n_items):
        u = hist["user_idx"].to_numpy().astype(np.int64)
        i = hist["item_idx"].to_numpy().astype(np.int64)
        r = hist["rating"].to_numpy().astype(np.float64)
        assert len(np.unique(u * n_items + i)) == len(u), "duplicate user-item pairs"
        shape = (n_users, n_items)
        self.R = sp.csr_matrix((r, (u, i)), shape=shape)
        self.R.sort_indices()
        self.B = self.R.copy()
        self.B.data = np.ones_like(self.B.data)
        pos = r >= POSITIVE
        self.P = sp.csr_matrix((np.ones(int(pos.sum())), (u[pos], i[pos])), shape=shape)
        self.Rt, self.Bt, self.Pt = self.R.T.tocsr(), self.B.T.tocsr(), self.P.T.tocsr()
        self.norm = np.sqrt(np.asarray(self.R.multiply(self.R).sum(axis=1)).ravel())
        self.npos = np.diff(self.P.indptr)
        self.n_hist = np.diff(self.R.indptr)
        pop = popularity_table(hist.select("item_idx", "rating"), pl.DataFrame({"item_idx": np.asarray(catalog_items, np.int64)}))
        self.pop_order = pop["item_idx"].to_numpy()
        self.pop_rank = np.full(n_items, n_items + 1, np.int64)
        self.pop_rank[self.pop_order] = np.arange(len(self.pop_order))
        self.n_users, self.n_items, self.n_catalog = n_users, n_items, len(self.pop_order)
        assert set(np.unique(i).tolist()) <= set(self.pop_order.tolist()), "history item outside the catalog"

    def seen(self, u):
        return self.R.indices[self.R.indptr[u]:self.R.indptr[u + 1]]


def window_dir(history, data_dir=None):
    return (data_dir or ROOT / "data") / "processed" / "recommendation" / history


def load_window(history, data_dir=None):
    rec = window_dir(history, data_dir).parent
    wdir = window_dir(history, data_dir)
    hist = pl.read_parquet(wdir / "history_interactions.parquet", columns=["user_idx", "item_idx", "rating"])
    catalog = pl.read_parquet(wdir / "candidate_catalog.parquet", columns=["item_idx"])["item_idx"].to_numpy()
    n_users = pl.read_parquet(rec / "user_registry.parquet").height
    n_items = pl.read_parquet(rec / "item_registry_ids.parquet").height
    return Window(hist, catalog, n_users, n_items)


def load_targets(history, data_dir=None):
    """positives: user -> set of positive target items (all-target view);
    in_cat: user -> the subset inside the history catalog (catalog-only view)."""
    tg = pl.read_parquet(window_dir(history, data_dir) / "targets.parquet",
                         columns=["user_idx", "item_idx", "is_positive", "in_catalog"])
    pos = tg.filter(pl.col("is_positive"))
    positives = {u: set(i) for u, i in pos.group_by("user_idx").agg(pl.col("item_idx")).iter_rows()}
    inc = {u: set(i) for u, i in pos.filter(pl.col("in_catalog")).group_by("user_idx").agg(pl.col("item_idx")).iter_rows()}
    return positives, {u: inc.get(u, set()) for u in positives}


# ---------------------------------------------------------------- engine

@dataclass(eq=False)
class Spec:
    name: str
    k_neighbors: int = 0
    min_shared: int = 1
    labels: np.ndarray | None = None   # cluster label per user_idx, -1 = noise; None = unrestricted
    popularity_only: bool = False


def top_neighbors(v, s, mask, k):
    """Indices (into v) of the top k masked neighbors by s desc, ties by user id asc."""
    idx = np.flatnonzero(mask)
    if len(idx) > k:
        idx = idx[np.lexsort((v[idx], -s[idx]))[:k]]
    return idx


def rank_items(items, scores, seen, pop_rank, k):
    """Top k unseen items by score desc, ties by popularity rank asc."""
    keep = (scores > 0) & ~np.isin(items, seen)
    items, scores = items[keep], scores[keep]
    if len(items) > k:
        kth = np.partition(scores, -k)[-k]
        m = scores >= kth
        items, scores = items[m], scores[m]
    return items[np.lexsort((pop_rank[items], -scores))[:k]]


def fill_popular(w, cf, u, k):
    if len(cf) >= k:
        return cf[:k]
    exclude = set(w.seen(u).tolist()) | set(cf.tolist())
    return np.concatenate([cf, np.asarray(recommend_popular(w.pop_order, exclude, k - len(cf)), np.int64)])


def run(w, users, specs, k=K, batch_size=1000, min_restricted=MIN_RESTRICTED_NEIGHBORS, log=print):
    """Recommend k items to every user in `users` under every spec, sharing one similarity
    computation per batch. Returns {spec.name: {recs, n_cf, n_neighbors, fallback}} with
    rows aligned to `users`, plus a '_runtime' entry."""
    users = np.asarray(users, np.int64)
    n = len(users)
    out = {s.name: {"recs": np.full((n, k), -1, np.int32), "n_cf": np.zeros(n, np.int16),
                    "n_neighbors": np.zeros(n, np.int32), "fallback": np.zeros(n, np.int8)} for s in specs}
    assert len(out) == len(specs), "duplicate spec names"
    t0 = time.time()
    t_sim = t_sel = t_score = 0.0
    for b0 in range(0, n, batch_size):
        bu = users[b0:b0 + batch_size]
        ta = time.time()
        Bb = w.B[bu]
        D = (w.R[bu] @ w.Rt).tocsr()   # rating dot products
        O = (Bb @ w.Bt).tocsr()        # shared reviewed items
        Q = (Bb @ w.Pt).tocsr()        # v's positive items that u has reviewed
        for M in (D, O, Q):
            M.sort_indices()
        assert np.array_equal(D.indptr, O.indptr) and np.array_equal(D.indices, O.indices)
        tb = time.time()
        rows_v, rows_s, rows_u = [], [], []
        assign = []   # per (j, spec): (row or None, fallback, n_neighbors)
        for j, u in enumerate(bu):
            a, b = O.indptr[j], O.indptr[j + 1]
            v, ov, dot = O.indices[a:b], O.data[a:b], D.data[a:b]
            qa, qb = Q.indptr[j], Q.indptr[j + 1]
            q = np.zeros(len(v))
            q[np.searchsorted(v, Q.indices[qa:qb])] = Q.data[qa:qb]
            s = dot / (w.norm[u] * w.norm[v]) * ov / (ov + SIM_SHRINK)
            base = (v != u) & (w.npos[v] - q > 0.5) & (s > 0)
            masks, unres = {}, {}
            per = []
            for spec in specs:
                if spec.popularity_only:
                    per.append((None, FB_NONE, 0))
                    continue
                m = spec.min_shared
                if m not in masks:
                    masks[m] = base & (ov >= m - 0.5)
                key = (spec.k_neighbors, m)
                if key not in unres:
                    sel = top_neighbors(v, s, masks[m], spec.k_neighbors)
                    unres[key] = (len(rows_v), len(sel))
                    rows_v.append(v[sel]); rows_s.append(s[sel]); rows_u.append(u)
                if spec.labels is None:
                    per.append((*unres[key][:1], FB_NONE, unres[key][1]))
                    continue
                lu = spec.labels[u]
                if lu < 0:
                    per.append((unres[key][0], FB_NOISE, unres[key][1]))
                    continue
                em = masks[m] & (spec.labels[v] == lu)
                if em.sum() < min_restricted:
                    per.append((unres[key][0], FB_FEW, unres[key][1]))
                    continue
                sel = top_neighbors(v, s, em, spec.k_neighbors)
                per.append((len(rows_v), FB_NONE, len(sel)))
                rows_v.append(v[sel]); rows_s.append(s[sel]); rows_u.append(u)
            assign.append(per)
        tc = time.time()
        lens = np.array([len(x) for x in rows_v], np.int64)
        W = sp.csr_matrix((np.concatenate(rows_s) if rows_v else np.zeros(0),
                           np.concatenate(rows_v) if rows_v else np.zeros(0, np.int64),
                           np.r_[0, np.cumsum(lens)]), shape=(len(rows_v), w.n_users))
        S = (W @ w.P).tocsr()
        row_list = {}
        for r, u in enumerate(rows_u):
            a, b = S.indptr[r], S.indptr[r + 1]
            cf = rank_items(S.indices[a:b], S.data[a:b], w.seen(u), w.pop_rank, k)
            row_list[r] = (fill_popular(w, cf, u, k), len(cf))
        for j, u in enumerate(bu):
            pop_only = None
            for spec, (row, fb, nnb) in zip(specs, assign[j]):
                if row is None or lens[row] == 0:
                    if pop_only is None:
                        pop_only = fill_popular(w, np.zeros(0, np.int64), u, k)
                    rec, ncf = pop_only, 0
                else:
                    rec, ncf = row_list[row]
                o = out[spec.name]
                o["recs"][b0 + j, :len(rec)] = rec
                o["n_cf"][b0 + j], o["n_neighbors"][b0 + j], o["fallback"][b0 + j] = ncf, nnb, fb
        td = time.time()
        t_sim, t_sel, t_score = t_sim + tb - ta, t_sel + tc - tb, t_score + td - tc
        if log:
            done = min(b0 + batch_size, n)
            log(f"  {done:>7}/{n} users  {td - t0:7.1f}s  (rate {done / (td - t0):.0f} users/s)")
    out["_runtime"] = {"seconds": time.time() - t0, "similarity_s": t_sim, "selection_s": t_sel,
                       "scoring_s": t_score, "users": n, "specs": len(specs), "batch_size": batch_size}
    return out


# ---------------------------------------------------------------- metrics

def per_user_metrics(users, recs, positives, in_cat, k=K):
    """NDCG/Recall/Precision@k in the all-target and catalog-only views; NaN where the
    user has no relevant item in that view."""
    n = len(users)
    m = {f"{x}_{v}": np.full(n, np.nan) for x in ("ndcg", "recall", "precision") for v in ("all", "cat")}
    for j, u in enumerate(users):
        ranked = [int(x) for x in recs[j] if x >= 0]
        for v, rel in (("all", positives[u]), ("cat", in_cat[u])):
            if rel:
                rc, nd, _ = user_metrics(ranked, rel, k)
                m[f"recall_{v}"][j], m[f"ndcg_{v}"][j] = rc, nd
                m[f"precision_{v}"][j] = rc * len(rel) / k
    return m


def band_of(n_hist):
    return np.where(n_hist <= 2, "1-2", np.where(n_hist <= 5, "3-5", "6+"))


def view_means(met, mask=None):
    res = {}
    for v, name in (("all", "all_target"), ("cat", "catalog_only")):
        ok = ~np.isnan(met[f"ndcg_{v}"])
        if mask is not None:
            ok &= mask
        res[name] = {"users": int(ok.sum())} | {x: (float(np.mean(met[f"{x}_{v}"][ok])) if ok.any() else None)
                                                for x in ("ndcg", "recall", "precision")}
    return res


def summarise(w, users, r, met, k=K):
    """Accuracy by view and history band, coverage and fallback for one spec."""
    recs, n_cf, fb = r["recs"], r["n_cf"].astype(np.int64), r["fallback"]
    bands = band_of(w.n_hist[users])
    cf_items = {int(x) for j in range(len(users)) for x in recs[j, :n_cf[j]]}
    return {
        "views": view_means(met),
        "by_history_band": {b: view_means(met, bands == b) for b in BANDS},
        "catalog_coverage": len(np.unique(recs[recs >= 0])) / w.n_catalog,
        "cf_catalog_coverage": len(cf_items) / w.n_catalog,
        "popularity_fill_slot_share": float(1 - n_cf.sum() / (len(users) * k)),
        "users_without_cf_items": float((n_cf == 0).mean()),
        "mean_neighbors": float(r["n_neighbors"].mean()),
        "fallback_to_unrestricted": {FALLBACK_NAMES[c]: float((fb == c).mean()) for c in (FB_NOISE, FB_FEW)}
        | {"total": float((fb != FB_NONE).mean())},
    }


def paired_bootstrap(a, b, n_boot=2000, seed=0, chunk=100):
    """Mean of a - b over users present in both, with a 95% percentile interval from
    resampling users with replacement (paired: the same users in both arms)."""
    d = np.asarray(a, np.float64) - np.asarray(b, np.float64)
    d = d[~np.isnan(d)]
    rng = np.random.default_rng(seed)
    means = []
    for s0 in range(0, n_boot, chunk):
        idx = rng.integers(0, len(d), size=(min(chunk, n_boot - s0), len(d)))
        means.append(d[idx].mean(axis=1))
    means = np.concatenate(means)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"users": int(len(d)), "gain": float(d.mean()), "ci95": [float(lo), float(hi)],
            "ci_excludes_zero": bool(lo > 0 or hi < 0)}


def user_frame(users, r, met, w):
    return pl.DataFrame({"user_idx": users, "history_band": band_of(w.n_hist[users]),
                         "fallback": r["fallback"], "n_cf": r["n_cf"], "n_neighbors": r["n_neighbors"]}
                        | {k: v for k, v in met.items()})


# ---------------------------------------------------------------- self-tests

def selftest():
    """Toy window (hand-checkable):
        u0: i0=5 i1=4    u1: i0=5 i2=5    u2: i0=4 i1=4 i3=5    u3: i4=5    u4: i0=5
    popularity (positive counts): i0=4, i1=2, i2=i3=i4=1 -> order [0, 1, 2, 3, 4]
    For u0: u1 shares 1 item, s = 25/(sqrt41 sqrt50) * 1/6 = 0.092
            u2 shares 2,      s = 36/(sqrt41 sqrt57) * 2/7 = 0.213
            u4 shares 1 but has no positive item u0 lacks -> not usable."""
    hist = pl.DataFrame({"user_idx": [0, 0, 1, 1, 2, 2, 2, 3, 4], "item_idx": [0, 1, 0, 2, 0, 1, 3, 4, 0],
                         "rating": [5, 4, 5, 5, 4, 4, 5, 5, 5]})
    w = Window(hist, np.arange(5), 5, 5)
    assert w.pop_order.tolist() == [0, 1, 2, 3, 4]
    lab = np.array([0, 0, 1, 1, 0])
    noise = lab.copy(); noise[0] = -1
    specs = [Spec("pop", popularity_only=True), Spec("u_k2_m1", 2, 1), Spec("u_k2_m2", 2, 2),
             Spec("c_k2_m1", 2, 1, lab), Spec("n_k2_m1", 2, 1, noise)]
    r = run(w, [0, 3], specs, k=3, batch_size=1, log=None)
    rr = run(w, [0], [Spec("c1", 2, 1, lab)], k=3, min_restricted=1, log=None)
    g = lambda name, j=0: r[name]["recs"][j].tolist()
    # unrestricted: neighbors u2 (0.213) and u1 (0.092); u4 excluded as unusable
    assert g("u_k2_m1") == [3, 2, 4] and r["u_k2_m1"]["n_cf"][0] == 2 and r["u_k2_m1"]["n_neighbors"][0] == 2
    # min_shared=2: only u2, CF gives [3], popularity fills 2 then 4
    assert g("u_k2_m2") == [3, 2, 4] and r["u_k2_m2"]["n_cf"][0] == 1 and r["u_k2_m2"]["n_neighbors"][0] == 1
    # cluster 0 holds u1 and u4 (unusable): one eligible neighbor < 2 -> unrestricted fallback
    assert g("c_k2_m1") == g("u_k2_m1") and r["c_k2_m1"]["fallback"][0] == FB_FEW
    # with min_restricted=1 the restriction applies before top-k: only u1, CF gives [2]
    assert rr["c1"]["recs"][0].tolist() == [2, 3, 4] and rr["c1"]["fallback"][0] == FB_NONE and rr["c1"]["n_cf"][0] == 1
    # noise label -> unrestricted fallback
    assert g("n_k2_m1") == g("u_k2_m1") and r["n_k2_m1"]["fallback"][0] == FB_NOISE
    # popularity only, and a user with no co-raters falls to popularity
    assert g("pop") == [2, 3, 4] and r["pop"]["n_cf"][0] == 0
    assert g("u_k2_m1", 1) == [0, 1, 2] and r["u_k2_m1"]["n_cf"][1] == 0
    # ranking ties broken by popularity rank; seen and zero-score items removed
    pr = np.array([5, 6, 7, 0, 9, 2, 8, 1])
    assert rank_items(np.array([7, 3, 5, 1]), np.array([1.0, 1.0, 2.0, 3.0]), np.array([1]), pr, 3).tolist() == [5, 3, 7]
    assert rank_items(np.array([7, 3]), np.array([0.0, 1.0]), np.array([], np.int64), pr, 3).tolist() == [3]
    # neighbor ties broken by user id
    assert top_neighbors(np.array([9, 4, 6]), np.array([0.5, 0.5, 0.9]), np.array([True] * 3), 2).tolist() == [2, 1]
    # metrics: precision = hits / k
    m = per_user_metrics([0], np.array([[9, 2, 8]]), {0: {1, 2, 3}}, {0: set()}, k=3)
    assert abs(m["precision_all"][0] - 1 / 3) < 1e-12 and abs(m["recall_all"][0] - 1 / 3) < 1e-12
    assert np.isnan(m["ndcg_cat"][0])
    # bootstrap: identical arms -> zero gain, zero-width interval; NaNs dropped
    bs = paired_bootstrap(np.array([0.1, 0.2, np.nan]), np.array([0.1, 0.2, 0.3]), n_boot=50)
    assert bs["gain"] == 0 and bs["ci95"] == [0.0, 0.0] and bs["users"] == 2
    print("usercf self-tests passed")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--selftest", action="store_true")
    if p.parse_args().selftest:
        selftest()
