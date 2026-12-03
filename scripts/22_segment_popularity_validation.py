#!/usr/bin/env python3
"""Step 4, B3/B5: segment-popularity recommenders against the global popularity
baseline, same catalog, seen-item rule, K and metrics. Window train, targets valid.

Methods per user-segmentation config:
    global         global positive-review popularity (baseline)
    segment_all    every user ranked by their segment's popularity, filled from global
    hybrid_low     users with 1-2 history reviews use segment_all, everyone else global

Refuses to score the train_valid window: test is scored once, after the settings are frozen.

    py -3.12 scripts/22_segment_popularity_validation.py
"""
import importlib.util
import json
from pathlib import Path

import numpy as np
import polars as pl

K = 10


def load_baseline(path):
    spec = importlib.util.spec_from_file_location("pop", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def segment_orders(seg_pop, catalog_items):
    """segment -> item ids with a positive count there, ordered by (positive desc, item_idx asc)."""
    t = (seg_pop.filter((pl.col("positive_reviews") > 0) & pl.col("item_idx").is_in(catalog_items.implode()))
         .sort(["segment", "positive_reviews", "item_idx"], descending=[False, True, False]))
    return {s: g["item_idx"].to_numpy() for s, g in t.partition_by("segment", as_dict=True, maintain_order=True).items()} if False else \
           {int(k[0]): g["item_idx"].to_numpy() for k, g in t.partition_by("segment", as_dict=True, maintain_order=True).items()}


def recommend_with_fallback(primary, fallback, seen, pop_mod, k=K):
    out = pop_mod.recommend(primary, seen, k) if primary is not None else []
    if len(out) < k:
        chosen = set(out)
        out += pop_mod.recommend(fallback, seen | chosen, k - len(out))
    return out


def main():
    root = Path(__file__).resolve().parents[1]
    wdir = root / "data" / "processed" / "recommendation" / "train"
    pop_mod = load_baseline(Path(__file__).with_name("20_popularity_baseline.py"))
    hist = pl.read_parquet(wdir / "history_interactions.parquet")
    catalog = pl.read_parquet(wdir / "candidate_catalog.parquet")
    pop = pl.read_parquet(wdir / "item_popularity.parquet")
    support = pl.read_parquet(wdir / "user_support.parquet")
    seg_pop = pl.read_parquet(wdir / "segment_popularity.parquet")
    order = pop["item_idx"].to_numpy()
    cat_set = set(order.tolist())
    seen = {u: set(i) for u, i in hist.group_by("user_idx").agg(pl.col("item_idx")).iter_rows()}

    tg = pl.read_parquet(wdir / "targets.parquet")  # evaluation only, read after all tables are built
    users = tg["user_idx"].unique().to_list()
    pos = tg.filter(pl.col("is_positive"))
    positives = {u: set(i) for u, i in pos.group_by("user_idx").agg(pl.col("item_idx")).iter_rows()}
    inc = {u: set(i) for u, i in pos.filter(pl.col("in_catalog")).group_by("user_idx").agg(pl.col("item_idx")).iter_rows()}
    in_cat = {u: inc.get(u, set()) for u in positives}
    low = dict(zip(support["user_idx"].to_list(), support["low_activity"].to_list()))
    n_rev = dict(zip(support["user_idx"].to_list(), support["n_reviews"].to_list()))
    glob = {u: pop_mod.recommend(order, seen[u]) for u in users}

    results = {"global": {"views": pop_mod.evaluate(glob, positives, in_cat)}}
    low_users = [u for u in positives if low[u]]
    results["global"]["low_activity_users"] = pop_mod.evaluate(
        {u: glob[u] for u in low_users}, {u: positives[u] for u in low_users}, {u: in_cat[u] for u in low_users})

    seg_cols = [c for c in support.columns if c.startswith("segment_")]
    for col in seg_cols:
        cfg = col[len("segment_"):]
        orders = segment_orders(seg_pop.filter(pl.col("config") == cfg), catalog["item_idx"])
        seg_of = dict(zip(support["user_idx"].to_list(), support[col].to_list()))
        seg_recs = {}
        short = 0
        for u in users:
            r = recommend_with_fallback(orders.get(seg_of[u]), order, seen[u], pop_mod)
            assert len(r) == len(set(r)) and not (set(r) & seen[u]) and set(r) <= cat_set
            seg_recs[u] = r
            short += len(r) < K
        hybrid = {u: (seg_recs[u] if low[u] else glob[u]) for u in users}
        entry = {"segment_sizes": np.bincount(support[col].to_numpy()).tolist(), "users_with_fewer_than_k": short}
        for name, recs in [("segment_all", seg_recs), ("hybrid_low", hybrid)]:
            lens = [len(r) for r in recs.values()]
            entry[name] = {
                "views": pop_mod.evaluate(recs, positives, in_cat),
                "low_activity_users": pop_mod.evaluate({u: recs[u] for u in low_users}, {u: positives[u] for u in low_users}, {u: in_cat[u] for u in low_users}),
                "distinct_items": len({i for r in recs.values() for i in r}),
                "catalog_coverage": len({i for r in recs.values() for i in r}) / catalog.height,
                "avg_list_length": float(np.mean(lens)),
            }
        # users with no positive count in their segment for the primary list would use fallback; record how many
        entry["segments_with_fewer_than_k_eligible"] = [int(s) for s, o in orders.items() if len(o) < K]
        results[cfg] = entry

    report = {"history_window": "train", "targets": "valid", "k": K, "users_with_positive_target": len(positives),
              "users_with_in_catalog_positive": sum(1 for r in in_cat.values() if r), "low_activity_positive_users": len(low_users),
              "results": results,
              "note": "validation only; all_target and catalog_only views use different user populations"}
    out = root / "results" / "recommendation" / "Electronics_22_segment_popularity_validation_train.json"
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    def line(name, v):
        a, c = v["all_target"], v["catalog_only"]
        return f"{name:48s} all R={a['recall']:.4f} N={a['ndcg']:.4f} | cat R={c['recall']:.4f} N={c['ndcg']:.4f}"
    for cfg, r in results.items():
        if cfg == "global":
            print(line("global", r["views"]))
            print(line("global (low-activity users)", r["low_activity_users"]))
            continue
        for m in ["segment_all", "hybrid_low"]:
            print(line(f"{cfg} {m}", r[m]["views"]))
            print(line(f"{cfg} {m} (low-activity users)", r[m]["low_activity_users"]))
            print(f"    distinct items {r[m]['distinct_items']}, catalog coverage {r[m]['catalog_coverage']:.4f}")


if __name__ == "__main__":
    main()
