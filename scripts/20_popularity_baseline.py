#!/usr/bin/env python3
"""Step 4, B4/B5: history-only popularity counts, the popularity baseline and the
evaluation metrics, with hand-checkable self-tests.

    py -3.12 scripts/20_popularity_baseline.py --selftest
    py -3.12 scripts/20_popularity_baseline.py --history train          # validation run
    py -3.12 scripts/20_popularity_baseline.py --history train_valid    # final window; run only after settings are frozen

Counts come from history_interactions.parquet only. targets.parquet is read only by
the scoring step, after recommendations have been produced.
Writes <history>/item_popularity.parquet and results/recommendation/Electronics_20_popularity_<history>.json.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import polars as pl

K = 10
POSITIVE = 4


# ---------- counts and ranking ----------

def popularity_table(hist, catalog):
    """Positive and total review counts for every catalog item, in ranked order
    (positive count desc, ties by integer item id asc)."""
    counts = hist.group_by("item_idx").agg(
        (pl.col("rating") >= POSITIVE).sum().alias("positive_reviews"),
        pl.len().alias("total_reviews"),
    )
    table = catalog.select("item_idx").join(counts, on="item_idx", how="left")
    assert table["total_reviews"].null_count() == 0, "catalog item without history count"
    return table.sort(["positive_reviews", "item_idx"], descending=[True, False])


def recommend(order, seen, k=K, eligible=None):
    """First k items of the global `order` that the user has not seen (and that are
    in `eligible`, if given). Returns fewer than k if the catalog runs out."""
    out = []
    for item in order:
        if item in seen:
            continue
        if eligible is not None and item not in eligible:
            continue
        out.append(int(item))
        if len(out) == k:
            break
    return out


# ---------- metrics (binary relevance) ----------

def user_metrics(ranked, relevant, k=K):
    """Recall@k, NDCG@k, hit@k for one user. `relevant` is a set of distinct item ids."""
    top = ranked[:k]
    gains = [1.0 if i in relevant else 0.0 for i in top]
    dcg = sum(g / math.log2(r + 2) for r, g in enumerate(gains))
    idcg = sum(1.0 / math.log2(r + 2) for r in range(min(k, len(relevant))))
    hits = sum(gains)
    return hits / len(relevant), dcg / idcg, float(hits > 0)


def evaluate(recs, positives, in_catalog_positives, k=K):
    """recs: user -> ranked list. positives: user -> set of all positive targets.
    in_catalog_positives: user -> set of positive targets inside the history catalog.
    Returns both views from the same ranked lists."""
    views = {}
    for name, rel in [("all_target", positives), ("catalog_only", in_catalog_positives)]:
        rows = [user_metrics(recs.get(u, []), r, k) for u, r in rel.items() if r]
        arr = np.array(rows)
        views[name] = {"users": len(rows), "recall": float(arr[:, 0].mean()), "ndcg": float(arr[:, 1].mean()),
                       "hit_rate": float(arr[:, 2].mean())}
    return views


def selftest():
    # relevant {1,2,3}; list hits 2 at rank 2 and 9 is irrelevant
    r, n, h = user_metrics([9, 2, 8], {1, 2, 3}, k=3)
    assert abs(r - 1 / 3) < 1e-12 and h == 1.0
    assert abs(n - (1 / math.log2(3)) / (1 + 1 / math.log2(3) + 1 / math.log2(4))) < 1e-12
    # perfect single-relevant list at rank 1
    assert user_metrics([5, 1], {5}, k=2) == (1.0, 1.0, 1.0)
    # cold target: relevant item 99 not in catalog, so never recommended; all-target view scores 0
    recs = {0: [1, 2, 3]}
    v = evaluate(recs, {0: {99, 1}}, {0: {1}}, k=3)
    assert abs(v["all_target"]["recall"] - 0.5) < 1e-12 and v["catalog_only"]["recall"] == 1.0
    assert v["all_target"]["users"] == v["catalog_only"]["users"] == 1
    # user with only a cold positive: in all-target view, excluded from catalog-only view
    v = evaluate({0: [1], 1: [1]}, {0: {1}, 1: {99}}, {0: {1}, 1: set()}, k=1)
    assert v["all_target"]["users"] == 2 and v["catalog_only"]["users"] == 1
    assert v["all_target"]["recall"] == 0.5 and v["catalog_only"]["recall"] == 1.0
    # fewer than K candidates: only 2 eligible items remain, both returned
    assert recommend([5, 4, 3, 2], {5, 4}, k=10) == [3, 2]
    # seen items excluded, ties handled by given order, no duplicates
    assert recommend([5, 4, 3, 2], {4}, k=2) == [5, 3]
    # tie-break: equal positive counts resolved by ascending item id
    hist = pl.DataFrame({"item_idx": [7, 7, 3, 3, 9], "rating": [5, 4, 5, 4, 1]})
    cat = pl.DataFrame({"item_idx": [3, 7, 9]})
    assert popularity_table(hist, cat)["item_idx"].to_list() == [3, 7, 9]
    print("self-tests passed")


def main():
    root = Path(__file__).resolve().parents[1]
    p = argparse.ArgumentParser()
    p.add_argument("--history", choices=["train", "train_valid"])
    p.add_argument("--selftest", action="store_true")
    p.add_argument("--category", default="Electronics")
    p.add_argument("--data-dir", type=Path, default=root / "data")
    p.add_argument("--report-dir", type=Path, default=root / "results" / "recommendation")
    a = p.parse_args()
    if a.selftest:
        selftest()
        return
    assert a.history, "--history required"
    selftest()
    wdir = a.data_dir / "processed" / "recommendation" / a.history
    hist = pl.read_parquet(wdir / "history_interactions.parquet")
    catalog = pl.read_parquet(wdir / "candidate_catalog.parquet")

    pop = popularity_table(hist, catalog)
    assert pop["total_reviews"].sum() == hist.height, "total counts differ from history rows"
    assert pop["positive_reviews"].sum() == hist.filter(pl.col("rating") >= POSITIVE).height
    assert pop.height == catalog.height
    pop.write_parquet(wdir / "item_popularity.parquet")
    order = pop["item_idx"].to_numpy()

    # recommendations for every user that has targets (history only is used to build them)
    tg = pl.read_parquet(wdir / "targets.parquet")
    users = tg["user_idx"].unique().to_list()
    seen = {u: set(items) for u, items in hist.group_by("user_idx").agg(pl.col("item_idx")).iter_rows()}
    recs = {u: recommend(order, seen[u]) for u in users}

    cat_items = set(order.tolist())
    for u, r in recs.items():
        assert len(r) == len(set(r)) and not (set(r) & seen[u]) and set(r) <= cat_items

    pos = tg.filter(pl.col("is_positive"))
    positives = {u: set(i) for u, i in pos.group_by("user_idx").agg(pl.col("item_idx")).iter_rows()}
    inc = pos.filter(pl.col("in_catalog"))
    in_cat = {u: set(i) for u, i in inc.group_by("user_idx").agg(pl.col("item_idx")).iter_rows()}
    in_cat = {u: in_cat.get(u, set()) for u in positives}

    views = evaluate(recs, positives, in_cat)
    lens = np.array([len(r) for r in recs.values()])
    n_hist = hist.group_by("user_idx").len()
    band = {u: ("1-2" if n <= 2 else "3-5" if n <= 5 else "6+") for u, n in n_hist.iter_rows()}
    by_band = {}
    for b in ["1-2", "3-5", "6+"]:
        sub = {u for u in positives if band[u] == b}
        by_band[b] = evaluate({u: recs[u] for u in sub}, {u: positives[u] for u in sub}, {u: in_cat[u] for u in sub})
    report = {
        "history_window": a.history, "k": K, "score": "positive history review count; ties by item_idx asc",
        "catalog_items": catalog.height, "target_users": len(users), "users_with_positive_target": len(positives),
        "users_with_in_catalog_positive": sum(1 for r in in_cat.values() if r),
        "avg_list_length": float(lens.mean()), "users_with_fewer_than_k": int((lens < K).sum()),
        "distinct_items_recommended": len({i for r in recs.values() for i in r}),
        "catalog_coverage_of_recommendations": len({i for r in recs.values() for i in r}) / catalog.height,
        "views": views, "by_history_band": by_band,
        "note": "all_target and catalog_only use different user populations and denominators",
    }
    path = a.report_dir / f"{a.category}_20_popularity_{a.history}.json"
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
