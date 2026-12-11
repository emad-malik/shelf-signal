#!/usr/bin/env python3
"""Three isolated K-Means checks on the saved Electronics train cohort.

Run from the repository root: py -3.12 scripts/31_kmeans_checks.py
Outputs use dedicated kmeans_check_ filenames. Pass --overwrite to replace only
those files on a later run. No existing features, models, labels or reports are modified.
"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from scipy import sparse
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_samples

import clustercommon as C


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", type=int, default=5000, help="fixed silhouette sample (default: 5000)")
    parser.add_argument("--overwrite", action="store_true", help="replace this script's dedicated outputs")
    args = parser.parse_args()
    if args.sample < 100:
        parser.error("--sample must be at least 100")

    base = C.diag_dir("train")
    figs = base / "comparison" / "figures"
    outputs = [base / "kmeans_check_history.csv", base / "kmeans_check_distributions.csv",
               base / "kmeans_check_silhouette.csv", base / "kmeans_check_sensitivity.csv",
               base / "kmeans_check_sensitivity.json",
               figs / "kmeans_check_history.png", figs / "kmeans_check_distributions.png",
               figs / "kmeans_check_silhouette.png", figs / "kmeans_check_sensitivity.png"]
    existing = [str(p) for p in outputs if p.exists()]
    if existing and not args.overwrite:
        raise FileExistsError("Dedicated outputs already exist; use --overwrite to replace them:\n" + "\n".join(existing))
    figs.mkdir(parents=True, exist_ok=True)

    x, profile, settings = C.load_user_pcs("train")
    n = len(x)
    labels = C.load_labels(C.label_dir("train") / "kmeans_k5__s0.parquet", n)
    assert np.array_equal(np.unique(labels), np.arange(5))
    feat = C.ROOT / "data" / "processed" / "features" / "train"
    registry = pl.read_parquet(C.ROOT / "data" / "processed" / "recommendation" / "user_registry.parquet")
    raw = pl.read_parquet(feat / "Electronics_users_raw.parquet", columns=["user_id"])
    ordered = raw.with_columns(pl.col("user_id").cast(pl.String)).join(registry, on="user_id", how="left")
    assert ordered.height == n and ordered["user_idx"].null_count() == 0
    assert ordered["user_idx"].n_unique() == n
    order = np.argsort(ordered["user_idx"].to_numpy())
    assert np.array_equal(ordered["user_idx"].to_numpy()[order], np.arange(n))
    cats = sparse.load_npz(feat / "Electronics_users_categories.npz").tocsr()[order]
    names = list(json.loads((C.ROOT / "results" / "preprocessing" / "Electronics_09_item_encoding_train.json").read_text(encoding="utf-8"))["history_items_per_column"])
    assert cats.shape == (n, len(names))
    ci = names.index("l2=Computers & Accessories")
    computer = cats[:, ci].toarray().ravel()
    reviews = profile["n_reviews"].to_numpy()
    ratings = profile["rating_mean_shrunk"].to_numpy()
    groups = np.arange(5)

    # 1. Compare cluster 1 with the whole sample within each history band.
    bands = [("1", reviews == 1), ("2", reviews == 2),
             ("3–5", (reviews >= 3) & (reviews <= 5)), ("6+", reviews >= 6)]
    history = []
    for name, band in bands:
        for population, mask in [("All users", band), ("Cluster 1", band & (labels == 1))]:
            count = int(mask.sum())
            history.append({"history_band": name, "population": population, "users": count,
                            "mean_computer_review_share": float(computer[mask].mean()) if count else None})
    pl.DataFrame(history).write_csv(outputs[0])
    fig, ax = plt.subplots(figsize=(8, 5))
    for pop, offset, colour in [("All users", -0.18, "#8c8c8c"), ("Cluster 1", 0.18, "#0072B2")]:
        rows = [r for r in history if r["population"] == pop]
        positions = np.arange(4) + offset
        vals = [r["mean_computer_review_share"] or 0 for r in rows]
        ax.bar(positions, vals, 0.36, label=pop, color=colour)
        for pos, val, row in zip(positions, vals, rows):
            ax.text(pos, val + 0.015, f"n={row['users']:,}", ha="center", fontsize=7, rotation=45)
    ax.set(xticks=np.arange(4), xticklabels=[b[0] for b in bands], ylim=(0, 1.22),
           xlabel="Train reviews per user", ylabel="Mean share of reviews in Computers & Accessories",
           title="Computer-category engagement by history length")
    ax.legend(); fig.tight_layout(); fig.savefig(outputs[5], dpi=160); plt.close(fig)

    # 2. Within-group distributions and sampled silhouettes.
    dist = []
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    for ax, values, title, ylabel in [(axes[0], reviews, "Review activity", "Train reviews (log scale)"),
                                      (axes[1], ratings, "Rating behaviour", "Shrunk mean rating")]:
        ax.boxplot([values[labels == g] for g in groups], showfliers=False, whis=(5, 95))
        ax.set_xticks(np.arange(1, len(groups) + 1), [str(g) for g in groups])
        if title == "Review activity": ax.set_yscale("log")
        ax.set(title=title, xlabel="Cluster", ylabel=ylabel)
        for g in groups:
            q = np.percentile(values[labels == g], [5, 25, 50, 75, 95])
            dist.append({"cluster": int(g), "feature": title, "users": int((labels == g).sum()),
                         **{f"p{p}": float(v) for p, v in zip([5, 25, 50, 75, 95], q)}})
    fig.suptitle("Variation within clusters (whiskers: 5th–95th percentile)")
    fig.tight_layout(); fig.savefig(outputs[6], dpi=160); plt.close(fig)
    pl.DataFrame(dist).write_csv(outputs[1])
    idx = np.sort(np.random.default_rng(0).choice(n, min(args.sample, n), replace=False))
    sampled_labels = labels[idx]
    assert len(np.unique(sampled_labels)) == 5, "sample does not contain all groups"
    sil = silhouette_samples(x[idx], sampled_labels)
    sil_rows = []
    for g in groups:
        s = sil[sampled_labels == g]
        sil_rows.append({"cluster": int(g), "sample_users": int(len(s)), "mean_silhouette": float(s.mean()),
                         "negative_share": float((s < 0).mean()), "median_silhouette": float(np.median(s))})
    pl.DataFrame(sil_rows).write_csv(outputs[2])
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.boxplot([sil[sampled_labels == g] for g in groups], showfliers=False)
    ax.set_xticks(np.arange(1, len(groups) + 1), [str(g) for g in groups])
    ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
    ax.set(title=f"Cluster overlap in a sample of {len(idx):,} users", xlabel="Cluster", ylabel="Silhouette score")
    fig.tight_layout(); fig.savefig(outputs[7], dpi=160); plt.close(fig)

    # 3. Reweight the existing 50% matrix and refit PCA and K-Means in isolation.
    # 50% means equal block variances; sqrt(0.7/0.3) changes the ratio to 70%.
    assert settings["user_category_share"] == 0.5
    scaled = sparse.load_npz(feat / "Electronics_users_scaled.npz").tocsr()[order]
    assert scaled.shape[0] == n and scaled.shape[1] == 3 + cats.shape[1]
    changed = sparse.hstack([scaled[:, :3], scaled[:, 3:] * np.sqrt(7 / 3)], format="csr").toarray()
    pca = PCA(n_components=20, svd_solver="full", random_state=42)
    x70 = pca.fit_transform(changed)
    model = KMeans(n_clusters=5, n_init=10, random_state=0).fit(x70)
    alt = model.labels_
    table = np.zeros((5, 5), dtype=int)
    np.add.at(table, (labels, alt), 1)
    row, col = linear_sum_assignment(-table)
    mapping = {int(c): int(r) for r, c in zip(row, col)}
    matched = np.array([mapping[int(v)] for v in alt])
    rows = [{"baseline_cluster": int(g), "baseline_users": int((labels == g).sum()),
             "matched_70_cluster": next(c for c, r in mapping.items() if r == g),
             "retained_users": int(((labels == g) & (matched == g)).sum()),
             "retained_share": float((matched[labels == g] == g).mean())} for g in groups]
    pl.DataFrame(rows).write_csv(outputs[3])
    payload = {"baseline": "saved 50% category, seed 0", "alternative": "70% category, refitted 20-PC PCA and K-Means, seed 0",
               "users": n, "ari": float(adjusted_rand_score(labels, alt)),
               "matched_agreement": float((matched == labels).mean()),
               "alternative_pca_variance_retained": float(pca.explained_variance_ratio_.sum()),
               "alternative_inertia": float(model.inertia_), "alternative_iterations": int(model.n_iter_),
               "silhouette_sample_size": int(len(idx)), "silhouette_sample_seed": 0,
               "note": "One alternative seed; sensitivity is descriptive, not a causal test or temporal validation."}
    outputs[4].write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    reordered = table[:, [next(c for c, r in mapping.items() if r == g) for g in groups]]
    proportions = reordered / reordered.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(proportions, vmin=0, vmax=1, cmap="Blues")
    for i in groups:
        for j in groups:
            ax.text(j, i, f"{proportions[i, j]:.0%}\n({reordered[i, j]:,})", ha="center", va="center",
                    fontsize=8, color="white" if proportions[i, j] > 0.55 else "black")
    ax.set(xticks=groups, yticks=groups, xlabel="70% category: matched cluster", ylabel="50% category: original cluster",
           title=f"Membership after changing category weight\nARI = {payload['ari']:.3f}; rows sum to 100%")
    fig.colorbar(im, ax=ax, label="Share of original cluster")
    fig.tight_layout(); fig.savefig(outputs[8], dpi=160); plt.close(fig)
    print(json.dumps(payload, indent=2))
    print("\nCreated:")
    for path in outputs: print(path)


if __name__ == "__main__":
    main()
