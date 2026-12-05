#!/usr/bin/env python3
"""Clustering comparison, plan sections 3-4 and step 4: cluster-restricted user-CF on the
validation window, against unrestricted user-CF (the primary baseline) and global
positive-review popularity (reference and final fallback).

Every label set in data/processed/recommendation/train/user_clusters/ (scripts 26, 27)
becomes one restricted variant using the recipe frozen by script 25 unchanged. All
systems are scored on the same users (>= 1 positive validation target) and candidates.

Reported per label set: NDCG/Recall/Precision@10 in the all-target and catalog-only
views, history bands 1-2 / 3-5 / 6+, paired user-bootstrap gains over unrestricted CF
(NDCG and Recall, 2,000 resamples), gain among users who actually used within-cluster
neighbors, fallback rates (noise, too few cluster neighbors), popularity-fill share,
catalog coverage, and the clustering diagnostics. Per config: mean over seeds, seed ARI.

Selection rule (fixed before running): within each family, the configuration with the
highest mean all-target NDCG@10 over its available seeds; ties by catalog-only NDCG@10.
Screen with seed 0, refit the selected stochastic configs with seeds 1 and 2, then re-run
this script so the reported means cover three seeds. A restricted method "improves" on
unrestricted CF only if its all-target NDCG@10 gain interval excludes zero on the high
side; no improvement is a valid outcome.

    py -3.12 scripts/28_cluster_cf_validation.py --sample 3000          # smoke/timing; separate report
    py -3.12 scripts/28_cluster_cf_validation.py                        # every saved label set
    py -3.12 scripts/28_cluster_cf_validation.py --configs kmeans_k5 dec_k5

The test window is not read.
"""
import argparse
import csv
import json
from itertools import combinations
from pathlib import Path

import numpy as np
from sklearn.metrics import adjusted_rand_score

import clustercommon as C
import usercf as U

HISTORY = "train"
POP, UNRES = "global_popularity", "ucf_unrestricted"


def main():
    root = Path(__file__).resolve().parents[1]
    p = argparse.ArgumentParser()
    p.add_argument("--configs", nargs="*", help="only these configs (all seeds)")
    p.add_argument("--sample", type=int, default=0)
    p.add_argument("--batch-size", type=int, default=1000)
    p.add_argument("--n-boot", type=int, default=2000)
    a = p.parse_args()
    U.selftest()

    base = json.loads((root / "results" / "recommendation" / f"Electronics_25_user_cf_baseline_{HISTORY}.json").read_text(encoding="utf-8"))
    recipe = base.get("frozen_recipe")
    assert recipe, "run the full script 25 first: no frozen CF recipe"
    assert recipe["sim_shrink"] == U.SIM_SHRINK and recipe["min_restricted_neighbors"] == U.MIN_RESTRICTED_NEIGHBORS \
        and recipe["k"] == U.K, "usercf.py constants changed since the recipe was frozen"
    kn, ms = recipe["k_neighbors"], recipe["min_shared"]

    w = U.load_window(HISTORY)
    positives, in_cat = U.load_targets(HISTORY)
    users = np.array(sorted(positives), np.int64)
    if a.sample:
        users = np.sort(np.random.default_rng(0).choice(users, a.sample, replace=False))

    sets = C.list_label_sets(HISTORY)
    if a.configs:
        sets = [s for s in sets if s[0] in a.configs]
    assert sets, "no label sets found; run scripts 26 / 27 first"
    labels = {C.set_name(c, s): C.load_labels(path, w.n_users) for c, s, path in sets}
    print(f"recipe k={kn} min_shared={ms}; users {len(users)}; label sets {len(sets)}")

    specs = [U.Spec(POP, popularity_only=True), U.Spec(UNRES, kn, ms)] + \
            [U.Spec(name, kn, ms, lab) for name, lab in labels.items()]
    res = U.run(w, users, specs, batch_size=a.batch_size)
    runtime = res.pop("_runtime")

    met = {s.name: U.per_user_metrics(users, res[s.name]["recs"], positives, in_cat) for s in specs}
    out_dir = U.window_dir(HISTORY) / "cf_eval"
    if not a.sample:
        out_dir.mkdir(parents=True, exist_ok=True)
    systems = {}
    for s in specs:
        r = res[s.name]
        d = U.summarise(w, users, r, met[s.name])
        if s.name != UNRES and s.name != POP:
            # restricted variants and unrestricted CF must agree exactly on every fallback user
            fb = r["fallback"] != U.FB_NONE
            assert (r["recs"][fb] == res[UNRES]["recs"][fb]).all(), f"{s.name}: fallback differs from unrestricted CF"
        if s.name != UNRES:
            d["vs_unrestricted"] = {
                v: {x: U.paired_bootstrap(met[s.name][f"{x}_{v}"], met[UNRES][f"{x}_{v}"], a.n_boot)
                    for x in ("ndcg", "recall")} | {"precision_gain": float(np.nanmean(met[s.name][f"precision_{v}"] - met[UNRES][f"precision_{v}"]))}
                for v in ("all", "cat")}
            used = r["fallback"] == U.FB_NONE
            changed = (r["recs"] != res[UNRES]["recs"]).any(axis=1)
            dn = met[s.name]["ndcg_all"] - met[UNRES]["ndcg_all"]
            d["restriction_effect"] = {
                "users_using_cluster_neighbors": float(used.mean()) if s.labels is not None else 0.0,
                "users_with_changed_list": float(changed.mean()),
                "ndcg_all_gain_among_changed": float(dn[changed].mean()) if changed.any() else None,
            }
            bands = U.band_of(w.n_hist[users])
            d["ndcg_all_gain_by_band"] = {b: float(np.nanmean(dn[bands == b])) for b in U.BANDS}
        if s.labels is not None:
            c, seed = s.name.rsplit("__s", 1)
            d["config"], d["seed"], d["family"] = c, int(seed), C.family_of(c)
            diag = C.read_diag(HISTORY, c, int(seed))
            if diag:
                cl = diag["clustering"]
                d["clustering"] = {k: cl.get(k) for k in ("n_clusters", "noise_share", "largest_cluster_share",
                                                          "silhouette_sampled", "davies_bouldin", "scores_on")} | {
                    "fit_seconds": diag.get("fit_seconds"),
                    "native_embedding_silhouette_sampled": diag.get("native_embedding_silhouette_sampled"),
                    "converged": diag.get("fit_info", {}).get("converged")}
        systems[s.name] = d
        if not a.sample:
            U.user_frame(users, r, met[s.name], w).write_parquet(out_dir / f"{s.name}.parquet")

    # per config: seed means, seed stability, family selection
    configs = {}
    for c in sorted({s[0] for s in sets}):
        names = [n for n in labels if n.rsplit("__s", 1)[0] == c]
        nd = [systems[n]["views"]["all_target"]["ndcg"] for n in names]
        ndc = [systems[n]["views"]["catalog_only"]["ndcg"] for n in names]
        gains = [systems[n]["vs_unrestricted"]["all"]["ndcg"]["gain"] for n in names]
        aris = [adjusted_rand_score(labels[x], labels[y]) for x, y in combinations(names, 2)]
        configs[c] = {"family": C.family_of(c), "seeds": sorted(systems[n]["seed"] for n in names),
                      "ndcg_all_mean": float(np.mean(nd)), "ndcg_all_sd": float(np.std(nd, ddof=1)) if len(nd) > 1 else None,
                      "ndcg_cat_mean": float(np.mean(ndc)), "ndcg_all_gain_mean": float(np.mean(gains)),
                      "seed_ari_mean": float(np.mean(aris)) if aris else None,
                      "seed_ari_min": float(np.min(aris)) if aris else None,
                      "fallback_total_mean": float(np.mean([systems[n]["fallback_to_unrestricted"]["total"] for n in names]))}
    selection = {}
    for fam in sorted({v["family"] for v in configs.values()}):
        cand = {c: v for c, v in configs.items() if v["family"] == fam}
        best = max(cand, key=lambda c: (cand[c]["ndcg_all_mean"], cand[c]["ndcg_cat_mean"]))
        selection[fam] = {"config": best, "seeds_evaluated": cand[best]["seeds"],
                          "needs_more_seeds": fam not in ("hdbscan",) and len(cand[best]["seeds"]) < 3}

    report = {
        "history_window": HISTORY, "target_split": "valid", "k": U.K, "sample_run": bool(a.sample),
        "users_evaluated": int(len(users)), "frozen_cf_recipe": recipe, "primary_metric": "all-target NDCG@10",
        "bootstrap_resamples": a.n_boot,
        "selection_rule": "per family: max mean all-target NDCG@10 over seeds; ties catalog-only NDCG@10",
        "improvement_rule": "all-target NDCG@10 gain over unrestricted CF with 95% paired bootstrap interval above zero",
        "systems": systems, "configs": configs, "family_selection": selection, "runtime": runtime,
        "notes": ["HDBSCAN clustering scores use assigned users only and are descriptive",
                  "GMM uses highest-posterior labels",
                  "the test window was already used once for the K-Means segment-popularity candidate (Step 24); "
                  "all choices here are made on validation only"],
    }
    suffix = "_sample" if a.sample else ""
    rdir = root / "results" / "recommendation"
    path = rdir / f"Electronics_28_cluster_cf_validation_{HISTORY}{suffix}.json"
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    # main results table (one row per system / label set)
    rows = []
    for name, d in systems.items():
        va, vc = d["views"]["all_target"], d["views"]["catalog_only"]
        g = d.get("vs_unrestricted", {}).get("all", {}).get("ndcg")
        rows.append({"system": name, "ndcg_all": va["ndcg"], "recall_all": va["recall"], "precision_all": va["precision"],
                     "ndcg_cat": vc["ndcg"], "recall_cat": vc["recall"],
                     "ndcg_gain_vs_unrestricted": g["gain"] if g else None,
                     "gain_ci_lo": g["ci95"][0] if g else None, "gain_ci_hi": g["ci95"][1] if g else None,
                     "fallback_total": d["fallback_to_unrestricted"]["total"],
                     "popularity_fill_slots": d["popularity_fill_slot_share"], "catalog_coverage": d["catalog_coverage"],
                     "n_clusters": d.get("clustering", {}).get("n_clusters"),
                     "noise_share": d.get("clustering", {}).get("noise_share"),
                     "silhouette": d.get("clustering", {}).get("silhouette_sampled"),
                     "davies_bouldin": d.get("clustering", {}).get("davies_bouldin")})
    with open(rdir / f"Electronics_28_main_table_{HISTORY}{suffix}.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)

    print(f"\n{'system':30s} {'NDCG all':>9s} {'gain':>9s} {'CI95':>22s} {'fallback':>8s} {'pop slots':>9s}")
    for r in rows:
        ci = f"[{r['gain_ci_lo']:+.5f},{r['gain_ci_hi']:+.5f}]" if r["gain_ci_lo"] is not None else ""
        gain = f"{r['ndcg_gain_vs_unrestricted']:+.5f}" if r["ndcg_gain_vs_unrestricted"] is not None else ""
        print(f"{r['system']:30s} {r['ndcg_all']:9.5f} {gain:>9s} {ci:>22s} {r['fallback_total']:8.3f} {r['popularity_fill_slots']:9.3f}")
    print("\nfamily selection:", json.dumps(selection, indent=1))
    print(f"runtime {runtime['seconds']:.1f}s; report: {path}")


if __name__ == "__main__":
    main()
