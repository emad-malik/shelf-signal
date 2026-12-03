#!/usr/bin/env python3
"""Step 4, B6: frozen selection rule on the validation window, with a paired user bootstrap.

Rule (fixed before the test window is touched):
  a segment method replaces global popularity only if, in BOTH the all-target and
  catalog-only views, its Recall@10 gain over global is positive and the 95% paired
  bootstrap interval (resampling users) excludes zero. Among passing candidates the
  one with the higher all-target Recall@10 wins, NDCG@10 breaking ties. If none pass,
  global popularity is the result.
Candidates: segment_all and hybrid_low for each user-segmentation config. Item 70% and
user 70% sensitivities were skipped by decision.

    py -3.12 scripts/23_validation_selection.py
Writes results/recommendation/Electronics_23_selection.json (the frozen choice).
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
    wdir = root / "data" / "processed" / "recommendation" / "train"
    pm, sv = load("20_popularity_baseline"), load("22_segment_popularity_validation")
    hist = pl.read_parquet(wdir / "history_interactions.parquet")
    catalog = pl.read_parquet(wdir / "candidate_catalog.parquet")
    pop = pl.read_parquet(wdir / "item_popularity.parquet")
    support = pl.read_parquet(wdir / "user_support.parquet")
    seg_pop = pl.read_parquet(wdir / "segment_popularity.parquet")
    order = pop["item_idx"].to_numpy()
    seen = {u: set(i) for u, i in hist.group_by("user_idx").agg(pl.col("item_idx")).iter_rows()}
    tg = pl.read_parquet(wdir / "targets.parquet")
    pos = tg.filter(pl.col("is_positive"))
    positives = {u: set(i) for u, i in pos.group_by("user_idx").agg(pl.col("item_idx")).iter_rows()}
    inc = {u: set(i) for u, i in pos.filter(pl.col("in_catalog")).group_by("user_idx").agg(pl.col("item_idx")).iter_rows()}
    users = sorted(positives)
    low = dict(zip(support["user_idx"].to_list(), support["low_activity"].to_list()))

    glob = {u: pm.recommend(order, seen[u]) for u in users}

    def per_user(recs, rel):
        return {u: pm.user_metrics(recs[u], rel[u], K)[:2] for u in rel if rel[u]}

    def metrics(recs):
        return {"all_target": per_user(recs, positives), "catalog_only": per_user(recs, {u: inc.get(u, set()) for u in users})}

    base = metrics(glob)
    rng = np.random.default_rng(SEED)
    candidates = {}
    for col in [c for c in support.columns if c.startswith("segment_")]:
        cfg = col[len("segment_"):]
        orders = sv.segment_orders(seg_pop.filter(pl.col("config") == cfg), catalog["item_idx"])
        seg_of = dict(zip(support["user_idx"].to_list(), support[col].to_list()))
        seg = {u: sv.recommend_with_fallback(orders.get(seg_of[u]), order, seen[u], pm) for u in users}
        for name, recs in [("segment_all", seg), ("hybrid_low", {u: (seg[u] if low[u] else glob[u]) for u in users})]:
            m = metrics(recs)
            res = {}
            for view in ["all_target", "catalog_only"]:
                us = sorted(base[view])
                d_r = np.array([m[view][u][0] - base[view][u][0] for u in us])
                d_n = np.array([m[view][u][1] - base[view][u][1] for u in us])
                idx = rng.integers(0, len(us), size=(B, len(us)))
                br, bn = d_r[idx].mean(axis=1), d_n[idx].mean(axis=1)
                res[view] = {"users": len(us),
                             "recall_gain": float(d_r.mean()), "recall_ci95": [float(np.percentile(br, 2.5)), float(np.percentile(br, 97.5))],
                             "ndcg_gain": float(d_n.mean()), "ndcg_ci95": [float(np.percentile(bn, 2.5)), float(np.percentile(bn, 97.5))],
                             "recall": float(np.mean([m[view][u][0] for u in us])), "ndcg": float(np.mean([m[view][u][1] for u in us]))}
            passes = all(res[v]["recall_gain"] > 0 and res[v]["recall_ci95"][0] > 0 for v in res)
            candidates[f"{cfg}|{name}"] = {"passes_rule": passes, **res}

    passing = {k: v for k, v in candidates.items() if v["passes_rule"]}
    if passing:
        best = max(passing, key=lambda k: (passing[k]["all_target"]["recall"], passing[k]["all_target"]["ndcg"]))
        choice = {"method": "segmentation", "candidate": best}
    else:
        choice = {"method": "global_popularity", "candidate": None}
    out = {"rule": __doc__.split("Rule")[1].split("Candidates")[0].strip(), "bootstrap_resamples": B, "seed": SEED,
           "k": K, "candidates": candidates, "selection": choice,
           "global_baseline": {v: {"recall": float(np.mean([r for r, _ in base[v].values()])), "ndcg": float(np.mean([n for _, n in base[v].values()]))} for v in base}}
    (root / "results" / "recommendation" / "Electronics_23_selection.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    for k, v in candidates.items():
        a, c = v["all_target"], v["catalog_only"]
        print(f"{k:50s} pass={v['passes_rule']} all dR={a['recall_gain']:+.5f} CI[{a['recall_ci95'][0]:+.5f},{a['recall_ci95'][1]:+.5f}] "
              f"cat dR={c['recall_gain']:+.5f} CI[{c['recall_ci95'][0]:+.5f},{c['recall_ci95'][1]:+.5f}]")
    print("SELECTION:", choice)


if __name__ == "__main__":
    main()
