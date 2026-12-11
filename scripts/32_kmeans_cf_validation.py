#!/usr/bin/env python3
"""Evaluate saved K=5 clusters against the frozen user-CF baseline on validation.

This script does not select a model or read test targets. It uses the shared CF
engine but writes only dedicated kmeans_cf_validation files. Smoke and full runs
have separate names; --overwrite replaces only this script's own output.
"""
import argparse
import json
import platform
from pathlib import Path

import numpy as np
import scipy
import sklearn

import clustercommon as C
import usercf as U


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sample", type=int, default=0, help="fixed random validation-user sample; 0 means all")
    p.add_argument("--batch-size", type=int, default=250)
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args()
    if a.sample < 0 or a.batch_size < 1 or a.n_boot < 100:
        p.error("sample must be nonnegative, batch size positive, and n-boot at least 100")

    root = Path(__file__).resolve().parents[1]
    suffix = f"_sample{a.sample}" if a.sample else "_full"
    output = root / "results" / "recommendation" / f"kmeans_cf_validation{suffix}.json"
    if output.exists() and not a.overwrite:
        raise FileExistsError(f"{output} exists; use --overwrite to replace this report")
    baseline_path = root / "results" / "recommendation" / "Electronics_25_user_cf_baseline_train.json"
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    recipe = baseline["frozen_recipe"]
    assert baseline["history_window"] == "train" and baseline["target_split"] == "valid"
    assert not baseline["sample_run"]
    assert recipe["sim_shrink"] == U.SIM_SHRINK and recipe["min_restricted_neighbors"] == U.MIN_RESTRICTED_NEIGHBORS
    assert recipe["k"] == U.K and recipe["positive_rating"] == U.POSITIVE
    U.selftest()
    w = U.load_window("train")
    positive, in_catalog = U.load_targets("train")
    users = np.array(sorted(positive), dtype=np.int64)
    if a.sample:
        if a.sample > len(users):
            p.error(f"sample exceeds {len(users)} eligible users")
        users = np.sort(np.random.default_rng(0).choice(users, a.sample, replace=False))
    labels = {}
    for seed in range(3):
        path = C.label_dir("train") / f"kmeans_k5__s{seed}.parquet"
        labels[f"kmeans_k5__s{seed}"] = C.load_labels(path, w.n_users)
        assert set(np.unique(labels[f"kmeans_k5__s{seed}"])) == set(range(5))

    kn, ms = recipe["k_neighbors"], recipe["min_shared"]
    specs = [U.Spec("popularity", popularity_only=True), U.Spec("unrestricted", kn, ms)]
    specs += [U.Spec(name, kn, ms, lab) for name, lab in labels.items()]
    result = U.run(w, users, specs, batch_size=a.batch_size)
    runtime = result.pop("_runtime")
    metrics = {}
    for spec in specs:
        recs = result[spec.name]["recs"]
        assert recs.shape == (len(users), U.K)
        for j, u in enumerate(users):
            row = recs[j]
            assert (row >= 0).all() and len(set(row.tolist())) == U.K
            assert not np.isin(row, w.seen(u)).any()
        assert (w.pop_rank[recs] < w.n_catalog).all()
        metrics[spec.name] = U.per_user_metrics(users, recs, positive, in_catalog)
    ref = result["unrestricted"]
    systems = {}
    bands = U.band_of(w.n_hist[users])
    for spec in specs:
        name, r = spec.name, result[spec.name]
        systems[name] = U.summarise(w, users, r, metrics[name])
        if name != "unrestricted":
            comparisons = {}
            for view in ("all", "cat"):
                comparisons[view] = {}
                for metric in ("ndcg", "recall", "precision"):
                    key = f"{metric}_{view}"
                    comparisons[view][metric] = U.paired_bootstrap(metrics[name][key], metrics["unrestricted"][key],
                                                                  n_boot=a.n_boot, chunk=10)
            systems[name]["vs_unrestricted"] = comparisons
        if spec.labels is not None:
            fallback = r["fallback"] != U.FB_NONE
            assert (r["recs"][fallback] == ref["recs"][fallback]).all(), "fallback must match unrestricted"
            changed = (r["recs"] != ref["recs"]).any(axis=1)
            diff = metrics[name]["ndcg_all"] - metrics["unrestricted"]["ndcg_all"]
            def subgroup(mask):
                count = int(mask.sum())
                return {"users": count,
                        "fallback_share": float(fallback[mask].mean()) if count else None,
                        "changed_list_share": float(changed[mask].mean()) if count else None,
                        "ndcg_gain": float(diff[mask].mean()) if count else None}
            systems[name]["effects"] = {
                "using_cluster_neighbors_share": float((~fallback).mean()),
                "changed_list_share": float(changed.mean()),
                "ndcg_gain_among_changed": float(diff[changed].mean()) if changed.any() else None,
                "by_history_band": {b: subgroup(bands == b) for b in U.BANDS},
                "by_cluster": {str(g): subgroup(spec.labels[users] == g) for g in range(5)},
                "note": "Subgroup and changed-list gains are descriptive, selected after assignment; not causal effects. Cluster IDs may differ across seeds."}

    expected = baseline["results"][baseline["selected"]]["views"]["all_target"]["ndcg"]
    actual = systems["unrestricted"]["views"]["all_target"]["ndcg"]
    parity = {"saved_baseline_ndcg": expected, "rerun_ndcg": actual,
              "difference": float(actual - expected) if not a.sample else None,
              "note": "Full-run comparison is a smoke check, not proof that inputs and code are identical. Sample values use different users."}
    report = {"history_window": "train", "target_split": "valid", "sample_users": a.sample,
              "sample_seed": 0, "users_evaluated": int(len(users)), "frozen_recipe": recipe,
              "baseline_parity": parity, "bootstrap_resamples": a.n_boot, "bootstrap_seed": 0,
              "systems": systems, "runtime": runtime,
              "versions": {"python": platform.python_version(), "numpy": np.__version__,
                           "scipy": scipy.__version__, "sklearn": sklearn.__version__},
              "caveats": ["Existing validation results and previous test use make this a repeated exploratory evaluation.",
                          "Users require at least one positive validation target; catalog-only excludes users with none in catalog.",
                          "Global popularity fills unfilled slots; fallback to unrestricted occurs with fewer than two usable same-cluster neighbors.",
                          "Per-seed bootstrap intervals are not an interval for the mean across seeds; no automatic selection rule is applied."]}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"\nSaved {output}")
    for name in systems:
        d = systems[name]
        print(f"{name}: NDCG@10={d['views']['all_target']['ndcg']:.6f}, fallback={d['fallback_to_unrestricted']['total']:.1%}")
    if not a.sample and not np.isclose(actual, expected, rtol=0, atol=1e-12):
        print("WARNING: unrestricted baseline differs from the saved baseline; investigate before drawing conclusions.")


if __name__ == "__main__":
    main()
