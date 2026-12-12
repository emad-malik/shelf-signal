#!/usr/bin/env python3
"""Audit the six SAVED train HDBSCAN fits; never refit or read later targets.

Run: py -3.12 scripts/analyze_hdbscan_train.py
Writes only results/clustering/train/hdbscan_analysis/. Counts and proportions
use the full 115,051-user cohort unless a denominator is explicitly named.
"""
import hashlib
import importlib.util
import json
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import sklearn
from sklearn.metrics import adjusted_rand_score

import clustercommon as C

ROOT = C.ROOT
OUT = ROOT / "results/clustering/train/hdbscan_analysis"
CONFIGS = [f"hdbscan_mcs{mcs}_ms{ms}__s0" for mcs in (500, 1000, 2000) for ms in (5, 15)]


def strength(p):
    return {"p10": float(np.quantile(p, .1)), "median": float(np.median(p)),
            "p90": float(np.quantile(p, .9)), "mean": float(p.mean()),
            **{f"users_ge_{t:g}": int((p >= t).sum()) for t in (.5, .8, .95, 1.)}}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    # Reuse the comparison's checked registry/category alignment, not its conclusions.
    spec = importlib.util.spec_from_file_location("comparison_context", ROOT / "scripts/29_cluster_comparison.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    ctx = mod.load_context("train")
    n, X, P = ctx["n"], ctx["X"], ctx["profile"]
    assert n == 115051 and X.shape == (n, 20)
    ureg = pl.read_parquet(ROOT / "data/processed/recommendation/user_registry.parquet")
    feat = (pl.read_parquet(ROOT / "data/processed/features/train/Electronics_users_features.parquet")
            .with_columns(pl.col("user_id").cast(pl.String)).join(ureg, on="user_id").sort("user_idx"))
    assert feat["user_idx"].to_list() == list(range(n))
    nr = P["n_reviews"].to_numpy()
    shrunk = P["rating_mean_shrunk"].to_numpy()
    raw = feat["rating_mean_raw"].to_numpy()
    pos = P["positive_share"].to_numpy()
    breadth = P["l2_distinct"].to_numpy()
    entropy = P["l2_entropy"].to_numpy()
    pop2 = np.asarray(ctx["L2"].mean(axis=0)).ravel()
    pop3 = np.asarray(ctx["L3"].mean(axis=0)).ravel()
    # Rounded profiles identify numerical copies, not duplicate people or events.
    _, proto, pcnt = np.unique(np.round(X, 10), axis=0, return_inverse=True, return_counts=True)
    _, exact_cnt = np.unique(X, axis=0, return_counts=True)
    train_path = ROOT / "data/processed/Electronics_sample_train.parquet"
    reviews = (pl.read_parquet(train_path, columns=["user_id", "parent_asin", "rating"])
               .with_columns(pl.col("user_id").cast(pl.String)).join(ureg, on="user_id"))
    assert reviews.height == nr.sum() == 676272
    assert reviews["user_idx"].null_count() == 0
    uid = reviews["user_idx"].to_numpy()
    sets, all_groups, histories, runs = {}, [], [], []
    source_paths = [ROOT / "scripts/analyze_hdbscan_train.py", ROOT / "scripts/26_user_clusters.py",
                    ROOT / "scripts/29_cluster_comparison.py", ROOT / "scripts/clustercommon.py",
                    ROOT / "results/clustering/train/comparison/comparison.json",
                    ROOT / "results/preprocessing/Electronics_17_final_features_train.json",
                    ROOT / "results/preprocessing/Electronics_09_item_encoding_train.json",
                    ROOT / "data/processed/features/train/Electronics_users_features.parquet",
                    ROOT / "data/processed/features/train/Electronics_users_raw.parquet",
                    ROOT / "data/processed/features/train/Electronics_users_categories.npz",
                    ROOT / "data/processed/recommendation/user_registry.parquet", train_path]
    comparison = json.loads(source_paths[4].read_text(encoding="utf-8"))

    def describe(mask):
        k = int(mask.sum())
        assert k > 0
        def cats(mat, pop, names):
            shares = np.asarray(mat[mask].mean(axis=0)).ravel()
            top = np.argsort(-shares)[:3]
            return [{"category": names[j], "mean_user_review_share": float(shares[j]),
                     "lift_vs_cohort": float(shares[j] / pop[j])} for j in top]
        d = {"users": k, "cohort_share": k / n, "train_reviews": int(nr[mask].sum()),
             "review_share": float(nr[mask].sum() / nr.sum()),
             "median_reviews": float(np.median(nr[mask])), "mean_reviews": float(nr[mask].mean()),
             "single_review_users": int((nr[mask] == 1).sum()),
             "low_history_users": int((nr[mask] <= 2).sum()), "users_ge3": int((nr[mask] >= 3).sum()),
             "users_ge6": int((nr[mask] >= 6).sum()), "shrunk_rating_mean": float(shrunk[mask].mean()),
             "raw_rating_mean": float(raw[mask].mean()), "positive_share_user_mean": float(pos[mask].mean()),
             "positive_share_review_weighted": float(np.dot(pos[mask], nr[mask]) / nr[mask].sum()),
             "l2_breadth_mean": float(breadth[mask].mean()), "l2_entropy_mean": float(entropy[mask].mean()),
             "top_l2": cats(ctx["L2"], pop2, ctx["l2_names"]),
             "top_l3": cats(ctx["L3"], pop3, ctx["l3_names"])}
        return d

    for name in CONFIGS:
        path = C.label_dir("train") / f"{name}.parquet"
        lf = pl.read_parquet(path).sort("user_idx")
        assert lf["user_idx"].to_list() == list(range(n))
        lab = lf["label"].to_numpy()
        prob = lf["membership_probability"].to_numpy()
        assert np.isfinite(prob).all() and ((prob >= 0) & (prob <= 1)).all()
        assert (prob[lab == -1] == 0).all() and lab.min() == -1
        diagpath = C.diag_dir("train") / f"{name}.json"
        diag = json.loads(diagpath.read_text())
        source_paths += [path, diagpath]
        assigned = lab >= 0
        assert int((~assigned).sum()) == diag["clustering"]["noise_users"]
        assert {str(g): int((lab == g).sum()) for g in np.unique(lab[assigned])} == diag["clustering"]["sizes"]
        sets[name] = {"labels": lab, "prob": prob}
        q = comparison["quality"][name]
        runs.append({"set": name, "min_cluster_size": diag["params"]["min_cluster_size"],
                     "min_samples": diag["params"]["min_samples"], "clusters": int(len(np.unique(lab[assigned]))),
                     "assigned_users": int(assigned.sum()), "assigned_share": float(assigned.mean()),
                     "noise_users": int((~assigned).sum()), "noise_share": float((~assigned).mean()),
                     "largest_users": int(max(np.bincount(lab[assigned]))),
                     "silhouette_assigned_only": q["silhouette"], "silhouette_sample_users": q["silhouette_sample_users"],
                     "davies_bouldin_assigned_only": q["davies_bouldin"],
                     "fit_seconds_recorded": diag["fit_seconds"], "assigned_strength": strength(prob[assigned])})
        for g in np.unique(lab):
            mask = lab == g
            d = {"set": name, "label": int(g), **describe(mask), "strength": strength(prob[mask])}
            _, cnt = np.unique(proto[mask], return_counts=True)
            d.update({"rounded_pc_prototypes": int(len(cnt)), "largest_pc_prototype_users": int(cnt.max()),
                      "within_group_repeated_pc_users": int(cnt[cnt > 1].sum()),
                      "global_repeated_pc_users": int((pcnt[proto[mask]] > 1).sum())})
            ri = reviews.filter(pl.Series(mask[uid]))
            item_counts = ri.group_by("parent_asin").len().sort("len", descending=True)["len"]
            d["distinct_reviewed_items"] = len(item_counts)
            d["most_reviewed_item_users"] = int(item_counts[0])
            d["most_reviewed_item_user_share"] = float(item_counts[0] / mask.sum())
            if (mask & (nr >= 3)).any():
                d["history_ge3"] = describe(mask & (nr >= 3))
            all_groups.append(d)
        for band, mask in [("1-2", nr <= 2), ("3-5", (nr >= 3) & (nr <= 5)), ("6+", nr >= 6)]:
            histories.append({"set": name, "history_band": band, "users": int(mask.sum()),
                              "assigned_users": int((mask & assigned).sum()),
                              "assigned_share_of_band": float(assigned[mask].mean()),
                              "noise_users": int((mask & ~assigned).sum())})
    pairs, overlaps = [], []
    for a, b in combinations(CONFIGS, 2):
        la, lb = sets[a]["labels"], sets[b]["labels"]
        aa, ab = la >= 0, lb >= 0
        both = aa & ab
        ari = float(adjusted_rand_score(la, lb))
        # Independently reproduce shared ARI, without writing the shared table.
        key = "|".join(sorted([a, b]))
        assert abs(ari - comparison["hdbscan_parameter_agreement"][key]) < 1e-12
        pairs.append({"a": a, "b": b, "ari_noise_as_one_label": ari,
                      "both_assigned_users": int(both.sum()), "both_assigned_share": float(both.mean()),
                      "assigned_jaccard": float(both.sum() / (aa | ab).sum()),
                      "ari_both_assigned": float(adjusted_rand_score(la[both], lb[both])),
                      "a_assigned_b_noise": int((aa & ~ab).sum()),
                      "a_noise_b_assigned": int((~aa & ab).sum()), "both_noise_users": int((~aa & ~ab).sum())})
        for ga in np.unique(la):
            for gb in np.unique(lb):
                count = int(((la == ga) & (lb == gb)).sum())
                na, nb = int((la == ga).sum()), int((lb == gb).sum())
                overlaps.append({"a": a, "label_a": int(ga), "b": b, "label_b": int(gb), "users": count,
                                 "share_of_a_group": count / na, "share_of_b_group": count / nb,
                                 "jaccard": count / (na + nb - count)})
    stack = np.column_stack([sets[c]["labels"] >= 0 for c in CONFIGS])
    frequency = stack.sum(axis=1)
    intersections = []
    masks = {"assigned_all_six": frequency == 6, "noise_all_six": frequency == 0,
             "assignment_changes": (frequency > 0) & (frequency < 6)}
    for title, mask in masks.items():
        if mask.any():
            intersections.append({"subset": title, **describe(mask)})
    ref = sets[CONFIGS[1]]["labels"]  # 500/15; labels remain run-specific
    for g in np.unique(ref[frequency == 6]):
        mask = (frequency == 6) & (ref == g)
        intersections.append({"subset": f"assigned_all_six_and_500_15_label_{g}", **describe(mask)})
    result = {"scope": "Electronics train, saved six fits; no refits; no later targets", "users": n,
              "train_reviews": int(nr.sum()), "analysis_sklearn": sklearn.__version__,
              "membership_thresholds": "diagnostic, not calibrated reliability or selection rules",
              "pc_prototype_rule": "all 20 PCs rounded to 10 decimals; numerical profiles, not duplicate users",
              "exact_pc_unique_rows": len(exact_cnt), "exact_pc_repeated_users": int(exact_cnt[exact_cnt > 1].sum()),
              "rounded_pc_unique_rows": len(pcnt), "rounded_pc_repeated_users": int(pcnt[pcnt > 1].sum()),
              "cohort": describe(np.ones(n, dtype=bool)), "runs": runs, "groups": all_groups,
              "history_bands": histories, "pairs": pairs, "intersections": intersections,
              "assigned_settings_frequency": {str(i): int((frequency == i).sum()) for i in range(7)},
              "provenance_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths}}
    (OUT / "diagnostics.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    pl.DataFrame([{k: v for k, v in r.items() if k != "assigned_strength"} | {
        f"strength_{k}": v for k, v in r["assigned_strength"].items()} for r in runs]).write_csv(OUT / "settings.csv")
    flat_groups = []
    for g in all_groups:
        row = {k: v for k, v in g.items() if k not in ("top_l2", "top_l3", "strength", "history_ge3")}
        row.update({f"strength_{k}": v for k, v in g["strength"].items()})
        row["top_l2"] = json.dumps(g["top_l2"])
        row["top_l3"] = json.dumps(g["top_l3"])
        flat_groups.append(row)
    pl.DataFrame(flat_groups).write_csv(OUT / "groups.csv")
    pl.DataFrame(histories).write_csv(OUT / "history_bands.csv")
    pl.DataFrame(pairs).write_csv(OUT / "parameter_pairs.csv")
    pl.DataFrame(overlaps).write_csv(OUT / "group_overlaps.csv")
    fig, ax = plt.subplots(figsize=(10, 4.4), layout="constrained")
    y = np.arange(len(runs))
    assigned = np.array([r["assigned_share"] for r in runs]) * 100
    ax.barh(y, assigned, color="#277da8", label="Assigned")
    ax.barh(y, 100 - assigned, left=assigned, color="#dedede", label="Unassigned (noise)")
    for i, r in enumerate(runs):
        ax.text(assigned[i] / 2, i, f"{assigned[i]:.1f}%", ha="center", va="center", color="white")
        ax.text(assigned[i] + (100 - assigned[i]) / 2, i, f"{r['noise_share']:.1%}", ha="center", va="center")
    ax.set_yticks(y, [f"{r['min_cluster_size']}/{r['min_samples']}  ({r['clusters']} groups)" for r in runs])
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Percent of all 115,051 sampled train users")
    ax.set_title("HDBSCAN assignment by setting\nMinimum cluster size / minimum samples")
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.16), ncol=2, frameon=False)
    fig.savefig(OUT / "coverage.png", dpi=170)
    plt.close(fig)
    # Exact transition counts from the displayed run to 500/15.
    a, b = CONFIGS[:2]
    la, lb = sets[a]["labels"], sets[b]["labels"]
    ga, gb = np.unique(la), np.unique(lb)
    matrix = np.array([[((la == x) & (lb == z)).sum() for z in gb] for x in ga])
    norm = matrix / matrix.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(12, 6), layout="constrained")
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    for i in range(len(ga)):
        for j in range(len(gb)):
            ax.text(j, i, f"{matrix[i,j]:,}\n{norm[i,j]:.1%}" if matrix[i,j] else "0",
                    ha="center", va="center", fontsize=8, color="white" if norm[i,j] > .6 else "#222222")
    ax.set_xticks(range(len(gb)), ["Noise" if x == -1 else f"Group {x}" for x in gb])
    ax.set_yticks(range(len(ga)), [f"{'Noise' if x == -1 else 'Group ' + str(x)} (n={int((la == x).sum()):,})" for x in ga])
    ax.set_xlabel("Groups at 500/15")
    ax.set_ylabel("Groups at 500/5")
    ax.set_title("How assignments change between settings\nUsers and share of the original group")
    fig.colorbar(im, ax=ax, label="Fraction of source group")
    fig.savefig(OUT / "transition_500_5_to_500_15.png", dpi=170)
    plt.close(fig)
    print(f"Wrote HDBSCAN-only audit to {OUT}; {len(all_groups)} group rows, {len(pairs)} parameter pairs.")


if __name__ == "__main__":
    main()
