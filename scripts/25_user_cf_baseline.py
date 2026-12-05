#!/usr/bin/env python3
"""Clustering comparison, plan step 1: unrestricted user-based CF baseline on the
validation window (history = train, targets = valid).

Tunes ONLY k_neighbors in {30, 50} x min_shared in {1, 2}; everything else is the fixed
recipe in usercf.py. Global positive-review popularity is scored alongside as the
reference. Evaluation users: everyone with at least one positive validation target.

Selection rule (fixed before running): highest mean all-target NDCG@10; ties by
catalog-only NDCG@10, then smaller k_neighbors, then smaller min_shared. The chosen
recipe is frozen for every cluster-restricted variant (script 28).

    py -3.12 scripts/usercf.py --selftest
    py -3.12 scripts/25_user_cf_baseline.py --sample 3000   # correctness + timing run; freezes nothing
    py -3.12 scripts/25_user_cf_baseline.py                 # full validation run; freezes the recipe

Writes results/recommendation/Electronics_25_user_cf_baseline_train[_sample].json and, for
the full run, per-user metrics under data/processed/recommendation/train/cf_eval/.
The test window is not read.
"""
import argparse
import json
import platform
from pathlib import Path

import numpy as np
import scipy
import sklearn

import usercf as U

HISTORY = "train"
GRID_K = [30, 50]
GRID_MIN_SHARED = [1, 2]
POP = "global_popularity"


def main():
    root = Path(__file__).resolve().parents[1]
    p = argparse.ArgumentParser()
    p.add_argument("--sample", type=int, default=0, help="evaluate a random subset of users (smoke/timing run)")
    p.add_argument("--batch-size", type=int, default=1000)
    p.add_argument("--n-boot", type=int, default=2000)
    a = p.parse_args()
    U.selftest()

    w = U.load_window(HISTORY)
    positives, in_cat = U.load_targets(HISTORY)
    users = np.array(sorted(positives), np.int64)
    if a.sample:
        users = np.sort(np.random.default_rng(0).choice(users, a.sample, replace=False))
    print(f"users evaluated: {len(users)}  catalog: {w.n_catalog}")

    specs = [U.Spec(POP, popularity_only=True)] + [U.Spec(f"ucf_k{k}_m{m}", k, m) for k in GRID_K for m in GRID_MIN_SHARED]
    res = U.run(w, users, specs, batch_size=a.batch_size)
    runtime = res.pop("_runtime")

    met, summary = {}, {}
    for s in specs:
        r = res[s.name]
        for j, u in enumerate(users):   # integrity: unique, unseen, catalog items only, full lists
            rec = r["recs"][j]
            assert (rec >= 0).all() and len(set(rec.tolist())) == U.K and not np.isin(rec, w.seen(u)).any()
        assert (w.pop_rank[r["recs"]] < w.n_catalog).all()
        met[s.name] = U.per_user_metrics(users, r["recs"], positives, in_cat)
        summary[s.name] = {"k_neighbors": s.k_neighbors, "min_shared": s.min_shared} | U.summarise(w, users, r, met[s.name])

    cf = [s for s in specs if not s.popularity_only]
    key = lambda s: (summary[s.name]["views"]["all_target"]["ndcg"], summary[s.name]["views"]["catalog_only"]["ndcg"],
                     -s.k_neighbors, -s.min_shared)
    best = max(cf, key=key)
    vs_pop = {v: {x: U.paired_bootstrap(met[best.name][f"{x}_{v}"], met[POP][f"{x}_{v}"], a.n_boot)
                  for x in ("ndcg", "recall", "precision")} for v in ("all", "cat")}

    report = {
        "history_window": HISTORY, "target_split": "valid", "k": U.K,
        "sample_run": bool(a.sample), "users_evaluated": int(len(users)),
        "fixed_recipe": {"similarity": "cosine on full 1-5 rating vectors x n/(n+sim_shrink)",
                         "sim_shrink": U.SIM_SHRINK, "positive_rating": U.POSITIVE,
                         "score": "sum of neighbor similarity over neighbors' positive reviews",
                         "usable_neighbor": "shares >= min_shared items and has a positive review of an item the user has not reviewed",
                         "ranking_ties": "global popularity rank", "fill": "global positive-review popularity",
                         "min_restricted_neighbors": U.MIN_RESTRICTED_NEIGHBORS},
        "grid": {"k_neighbors": GRID_K, "min_shared": GRID_MIN_SHARED},
        "selection_rule": "max all-target NDCG@10; ties: catalog-only NDCG@10, smaller k, smaller min_shared",
        "results": summary,
        "selected": best.name,
        "selected_vs_global_popularity": vs_pop,
        "runtime": runtime,
        "versions": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
                     "scikit-learn": sklearn.__version__},
    }
    if not a.sample:
        report["frozen_recipe"] = {"k_neighbors": best.k_neighbors, "min_shared": best.min_shared,
                                   "sim_shrink": U.SIM_SHRINK, "min_restricted_neighbors": U.MIN_RESTRICTED_NEIGHBORS,
                                   "k": U.K, "positive_rating": U.POSITIVE}
        out = U.window_dir(HISTORY) / "cf_eval"
        out.mkdir(parents=True, exist_ok=True)
        for s in specs:
            U.user_frame(users, res[s.name], met[s.name], w).write_parquet(out / f"{s.name}.parquet")
    suffix = "_sample" if a.sample else ""
    path = root / "results" / "recommendation" / f"Electronics_25_user_cf_baseline_{HISTORY}{suffix}.json"
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(f"\n{'system':22s} {'NDCG all':>9s} {'NDCG cat':>9s} {'R@10 all':>9s} {'P@10 all':>9s} {'no-CF users':>11s} {'pop slots':>9s}")
    for s in specs:
        v = summary[s.name]
        print(f"{s.name:22s} {v['views']['all_target']['ndcg']:9.5f} {v['views']['catalog_only']['ndcg']:9.5f} "
              f"{v['views']['all_target']['recall']:9.5f} {v['views']['all_target']['precision']:9.5f} "
              f"{v['users_without_cf_items']:11.3f} {v['popularity_fill_slot_share']:9.3f}")
    g = vs_pop["all"]["ndcg"]
    print(f"\nselected {best.name}; all-target NDCG gain over popularity {g['gain']:+.5f} CI {g['ci95']}")
    print(f"runtime {runtime['seconds']:.1f}s; report: {path}")


if __name__ == "__main__":
    main()
