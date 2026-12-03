#!/usr/bin/env python3
"""Step 4, B6: the single final evaluation. History = train + valid, targets = test.

Uses only the selection frozen in Electronics_23_selection.json (chosen on validation).
Scores the frozen candidate and the global popularity baseline once, on the same users,
catalog, seen-item rule and metrics, with a paired user bootstrap. Refuses to run twice.

    py -3.12 scripts/24_final_test_evaluation.py
"""
import importlib.util
import json
from pathlib import Path

import numpy as np
import polars as pl

K = 10
B = 2000
SEED = 0


def load(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def main():
    root = Path(__file__).resolve().parents[1]
    res = root / "results" / "recommendation"
    out_path = res / "Electronics_24_final_test_train_valid.json"
    assert not out_path.exists(), "the test window was already scored; it is a one-shot evaluation"
    sel = json.loads((res / "Electronics_23_selection.json").read_text(encoding="utf-8"))["selection"]
    assert sel["method"] == "segmentation", "validation selected global popularity"
    cfg, variant = sel["candidate"].split("|")
    assert variant == "segment_all"

    wdir = root / "data" / "processed" / "recommendation" / "train_valid"
    pm, sv = load("20_popularity_baseline"), load("22_segment_popularity_validation")
    hist = pl.read_parquet(wdir / "history_interactions.parquet")
    catalog = pl.read_parquet(wdir / "candidate_catalog.parquet")
    pop = pl.read_parquet(wdir / "item_popularity.parquet") if (wdir / "item_popularity.parquet").exists() else pm.popularity_table(hist, catalog)
    pop = pm.popularity_table(hist, catalog)  # always recomputed from train+valid history
    support = pl.read_parquet(wdir / "user_support.parquet")
    seg_pop = pl.read_parquet(wdir / "segment_popularity.parquet").filter(pl.col("config") == cfg)
    order = pop["item_idx"].to_numpy()
    cat_set = set(order.tolist())
    seen = {u: set(i) for u, i in hist.group_by("user_idx").agg(pl.col("item_idx")).iter_rows()}

    tg = pl.read_parquet(wdir / "targets.parquet")  # test, evaluation only
    pos = tg.filter(pl.col("is_positive"))
    positives = {u: set(i) for u, i in pos.group_by("user_idx").agg(pl.col("item_idx")).iter_rows()}
    inc = {u: set(i) for u, i in pos.filter(pl.col("in_catalog")).group_by("user_idx").agg(pl.col("item_idx")).iter_rows()}
    in_cat = {u: inc.get(u, set()) for u in positives}
    users = sorted(tg["user_idx"].unique().to_list())
    low = dict(zip(support["user_idx"].to_list(), support["low_activity"].to_list()))

    glob = {u: pm.recommend(order, seen[u]) for u in users}
    orders = sv.segment_orders(seg_pop, catalog["item_idx"])
    seg_of = dict(zip(support["user_idx"].to_list(), support[f"segment_{cfg}"].to_list()))
    seg = {u: sv.recommend_with_fallback(orders.get(seg_of[u]), order, seen[u], pm) for u in users}
    for r_, u in ((seg[u], u) for u in users):
        assert len(r_) == len(set(r_)) and not (set(r_) & seen[u]) and set(r_) <= cat_set

    views = {}
    rng = np.random.default_rng(SEED)
    for name, recs in [("global", glob), ("segment_all", seg)]:
        views[name] = pm.evaluate(recs, positives, in_cat)
        views[name]["low_activity_users"] = pm.evaluate(
            {u: recs[u] for u in positives if low[u]}, {u: positives[u] for u in positives if low[u]},
            {u: in_cat[u] for u in positives if low[u]})
        lens = [len(recs[u]) for u in users]
        views[name]["avg_list_length"] = float(np.mean(lens))
        views[name]["users_with_fewer_than_k"] = int(sum(l < K for l in lens))
        views[name]["distinct_items"] = len({i for r in recs.values() for i in r})
    paired = {}
    for view, rel in [("all_target", positives), ("catalog_only", in_cat)]:
        us = [u for u in sorted(rel) if rel[u]]
        dr = np.array([pm.user_metrics(seg[u], rel[u], K)[0] - pm.user_metrics(glob[u], rel[u], K)[0] for u in us])
        dn = np.array([pm.user_metrics(seg[u], rel[u], K)[1] - pm.user_metrics(glob[u], rel[u], K)[1] for u in us])
        idx = rng.integers(0, len(us), size=(B, len(us)))
        paired[view] = {"users": len(us), "recall_gain": float(dr.mean()),
                        "recall_ci95": [float(np.percentile(dr[idx].mean(axis=1), 2.5)), float(np.percentile(dr[idx].mean(axis=1), 97.5))],
                        "ndcg_gain": float(dn.mean()),
                        "ndcg_ci95": [float(np.percentile(dn[idx].mean(axis=1), 2.5)), float(np.percentile(dn[idx].mean(axis=1), 97.5))]}
    report = {"history_window": "train_valid", "targets": "test", "k": K, "frozen_candidate": sel["candidate"],
              "catalog_items": catalog.height, "target_users": len(users), "users_with_positive_target": len(positives),
              "users_with_in_catalog_positive": sum(1 for r in in_cat.values() if r),
              "results": views, "paired_gain_over_global": paired,
              "note": "one-shot evaluation; views use different user populations"}
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for n in views:
        v = views[n]
        print(f"{n:12s} all R={v['all_target']['recall']:.4f} N={v['all_target']['ndcg']:.4f} | cat R={v['catalog_only']['recall']:.4f} N={v['catalog_only']['ndcg']:.4f}")
    print(json.dumps(paired, indent=1))


if __name__ == "__main__":
    main()
