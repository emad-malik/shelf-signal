#!/usr/bin/env python3
"""Profile controlled DEC partitions and evaluate them with frozen user-CF.

Writes only a new directory under results/clustering/train/dec_downstream_audit.
See dec_analysis/downstream_audit_plan.md before running.
"""
import argparse
import hashlib
import importlib.util
import itertools
import json
from pathlib import Path

import numpy as np
import polars as pl
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score

import clustercommon as C
import usercf as U

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "results/clustering/train/dec_pretraining_experiment"
OUT = ROOT / "results/clustering/train/dec_downstream_audit"
spec = importlib.util.spec_from_file_location("comparison_helpers", ROOT / "scripts/29_cluster_comparison.py")
comp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(comp)
BUDGETS = {"e100": "full_01", "e200": "longer_200_01"}
DESIGN = [(0, 0, 0), (0, 0, 1), (0, 1, 0), (0, 1, 1), (1, 0, 0), (2, 0, 0)]
N = 115051


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1048576), b""):
            h.update(b)
    return h.hexdigest()


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def load_labels():
    out, provenance = {}, {}
    for budget, folder in BUDGETS.items():
        d = BASE / folder
        manifest = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
        assert manifest["status"] == "complete" and manifest["mode"] == "full" and manifest["users"] == N
        assert manifest["epochs_cap"] == (100 if budget == "e100" else 200)
        provenance[str((d / "manifest.json").relative_to(ROOT))] = digest(d / "manifest.json")
        for s, i, o in DESIGN:
            condition = f"split{s}_init{i}_order{o}"
            path = d / f"{condition}_labels.parquet"
            f = pl.read_parquet(path).sort("user_idx")
            assert f.height == N and np.array_equal(f["user_idx"].to_numpy(), np.arange(N))
            provenance[str(path.relative_to(ROOT))] = digest(path)
            for k in (5, 10):
                for method in ("aekm", "dec"):
                    labels = f[f"{method}_k{k}"].to_numpy().astype(np.int64)
                    assert np.array_equal(np.unique(labels), np.arange(k))
                    out[(budget, condition, k, method)] = labels
    return out, provenance


def profile(labels, dest):
    ctx = comp.load_context("train")
    assert ctx["n"] == N
    rows, anchors, overlap, matched = [], [], [], []
    cache = {}
    for (budget, condition, k, method), lab in labels.items():
        # Profiles do not require a silhouette; use the shared profile implementation.
        pr, cat = comp.profiles(ctx, lab, {})
        cache[(budget, condition, k, method)] = cat
        for g, r in enumerate(pr):
            rows.append({"budget": budget, "condition": condition, "k": k, "method": method,
                         "group": g, "users": r["users"], "group_share": r["share"],
                         "median_reviews": r["n_reviews_median"], "mean_rating_shrunk": r["rating_mean_shrunk"],
                         "low_history_share": r["low_history_share"], "breadth": r["l2_distinct"],
                         "top_category": r["top_l2_category"], "top_category_member_share": r["members_whose_top_l2_matches"]})
        for ci, category in enumerate(ctx["l2_names"]):
            g = int(np.argmax(cat["l2_shares"][:, ci]))
            anchors.append({"budget": budget, "condition": condition, "k": k, "method": method,
                            "category": category, "group": g, "users": pr[g]["users"],
                            "group_share": pr[g]["share"], "category_share": float(cat["l2_shares"][g, ci]),
                            "population_share": float(cat["population_l2"][ci]),
                            "lift": float(cat["l2_lift"][g, ci]) if cat["population_l2"][ci] > 0 else None,
                            "median_reviews": pr[g]["n_reviews_median"], "low_history_share": pr[g]["low_history_share"],
                            "breadth": pr[g]["l2_distinct"]})
    for budget in BUDGETS:
        for k in (5, 10):
            for method in ("aekm", "dec"):
                for a, b in itertools.combinations(DESIGN, 2):
                    changes = [n for n, x, y in zip(("split", "init", "order"), a, b) if x != y]
                    if len(changes) != 1:
                        continue
                    ca, cb = (f"split{s}_init{i}_order{o}" for s, i, o in (a, b))
                    la, lb = labels[(budget, ca, k, method)], labels[(budget, cb, k, method)]
                    tab = np.bincount(la*k + lb, minlength=k*k).reshape(k, k)
                    ia, ib = linear_sum_assignment(-tab)
                    for ga, gb in zip(ia, ib):
                        union = tab[ga].sum() + tab[:, gb].sum() - tab[ga, gb]
                        matched.append({"budget": budget, "k": k, "method": method, "factor": changes[0],
                                        "condition_a": ca, "condition_b": cb, "group_a": int(ga), "group_b": int(gb),
                                        "intersection": int(tab[ga, gb]), "jaccard": float(tab[ga, gb]/union),
                                        "category_total_variation": float(np.abs(cache[(budget, ca, k, method)]["l2_shares"][ga] - cache[(budget, cb, k, method)]["l2_shares"][gb]).sum()/2)})
                    for ci, category in enumerate(ctx["l2_names"]):
                        ga = int(np.argmax(cache[(budget, ca, k, method)]["l2_shares"][:, ci]))
                        gb = int(np.argmax(cache[(budget, cb, k, method)]["l2_shares"][:, ci]))
                        union = tab[ga].sum() + tab[:, gb].sum() - tab[ga, gb]
                        overlap.append({"budget": budget, "k": k, "method": method, "factor": changes[0],
                                        "condition_a": ca, "condition_b": cb, "category": category,
                                        "group_a": ga, "group_b": gb, "intersection": int(tab[ga, gb]),
                                        "jaccard": float(tab[ga, gb]/union)})
    for name, data in (("profiles", rows), ("category_anchors", anchors), ("anchor_overlap", overlap), ("matched_groups", matched)):
        pl.DataFrame(data).write_csv(dest / f"{name}.csv")


def recommend(labels, dest, sample, nboot):
    U.selftest()
    saved = json.loads((ROOT / "results/recommendation/Electronics_25_user_cf_baseline_train.json").read_text(encoding="utf-8"))
    recipe = saved["frozen_recipe"]
    assert recipe["sim_shrink"] == U.SIM_SHRINK and recipe["min_restricted_neighbors"] == U.MIN_RESTRICTED_NEIGHBORS and recipe["k"] == U.K
    w = U.load_window("train")
    assert w.n_users == N
    positives, catalog = U.load_targets("train")
    users = np.array(sorted(positives), dtype=np.int64)
    if sample:
        users = np.sort(np.random.default_rng(0).choice(users, sample, replace=False))
    specs = [U.Spec("pop", popularity_only=True), U.Spec("unrestricted", recipe["k_neighbors"], recipe["min_shared"])]
    names = {}
    for key, lab in labels.items():
        budget, condition, k, method = key
        name = f"{budget}__{condition}__k{k}__{method}"
        names[key] = name
        specs.append(U.Spec(name, recipe["k_neighbors"], recipe["min_shared"], lab))
    result = U.run(w, users, specs, batch_size=1000)
    runtime = result.pop("_runtime")
    metrics = {s.name: U.per_user_metrics(users, result[s.name]["recs"], positives, catalog) for s in specs}
    report = {}
    base = result["unrestricted"]
    for s in specs:
        r, met = result[s.name], metrics[s.name]
        d = U.summarise(w, users, r, met)
        if s.labels is not None:
            fb = r["fallback"] != U.FB_NONE
            assert np.array_equal(r["recs"][fb], base["recs"][fb])
            changed = (r["recs"] != base["recs"]).any(axis=1)
            diff = met["ndcg_all"] - metrics["unrestricted"]["ndcg_all"]
            d["changed_list_users"] = int(changed.sum())
            d["changed_list_mean_gain_descriptive"] = float(diff[changed].mean()) if changed.any() else None
        if s.name != "unrestricted":
            d["vs_unrestricted"] = {v: U.paired_bootstrap(met[f"ndcg_{v}"], metrics["unrestricted"][f"ndcg_{v}"], nboot) for v in ("all", "cat")}
        report[s.name] = d
        U.user_frame(users, r, met, w).write_parquet(dest / f"{s.name}_users.parquet")
    comparisons = []
    for budget in BUDGETS:
        for s, i, o in DESIGN:
            condition = f"split{s}_init{i}_order{o}"
            for k in (5, 10):
                dec, ae = names[(budget, condition, k, "dec")], names[(budget, condition, k, "aekm")]
                for view in ("all", "cat"):
                    comparisons.append({"budget": budget, "condition": condition, "k": k, "view": view,
                                        "dec_vs_aekm": U.paired_bootstrap(metrics[dec][f"ndcg_{view}"], metrics[ae][f"ndcg_{view}"], nboot)})
    budget_pairs = []
    for s, i, o in DESIGN:
        condition = f"split{s}_init{i}_order{o}"
        for k in (5, 10):
            for method in ("aekm", "dec"):
                longer = names[("e200", condition, k, method)]
                original = names[("e100", condition, k, method)]
                for view in ("all", "cat"):
                    budget_pairs.append({"condition": condition, "k": k, "method": method, "view": view,
                                         "longer_vs_original": U.paired_bootstrap(metrics[longer][f"ndcg_{view}"], metrics[original][f"ndcg_{view}"], nboot)})
    dump(dest / "recommendation.json", {"sample_users": sample, "users": len(users), "n_boot": nboot,
                                         "recipe": recipe, "runtime": runtime, "systems": report,
                                         "paired_dec_vs_aekm": comparisons, "paired_200_vs_100": budget_pairs})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-id", required=True)
    p.add_argument("--mode", choices=("profiles", "recommend"), required=True)
    p.add_argument("--sample", type=int, default=0, help="recommendation smoke sample; 0 uses all validation users")
    p.add_argument("--n-boot", type=int, default=2000)
    a = p.parse_args()
    if not a.run_id.isascii() or not a.run_id.replace("-", "").replace("_", "").isalnum():
        p.error("run-id must contain ASCII letters, numbers, hyphens or underscores")
    if a.sample < 0 or a.n_boot < 1 or (a.mode == "profiles" and a.sample):
        p.error("invalid sample or bootstrap count")
    labels, hashes = load_labels()
    dest = OUT / a.run_id
    dest.mkdir(parents=True, exist_ok=False)
    manifest = {"status": "running", "mode": a.mode, "sample": a.sample, "label_and_manifest_sha256": hashes,
                "script_sha256": digest(Path(__file__)), "notes": "no test window; descriptive cohort only"}
    dump(dest / "manifest.json", manifest)
    if a.mode == "profiles":
        profile(labels, dest)
    else:
        recommend(labels, dest, a.sample, a.n_boot)
    manifest["status"] = "complete"
    dump(dest / "manifest.json", manifest)
    print(f"Complete: {dest}", flush=True)


if __name__ == "__main__":
    main()
