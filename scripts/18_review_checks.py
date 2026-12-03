#!/usr/bin/env python3
"""Step 3: checks answering the critical review points C1 to C3, from saved files only.

C1  training activity of the sampled users (who is in the sample)
C2  how closely the saved item clusters (train window, history items only)
    reproduce Amazon's own category groups: ARI, NMI and purity against the
    level-2 and level-3 groups, for every category-share variant
C3  how the between-cluster spread of the saved user clusters (K = 10) splits
    between the numeric features and the category block, taken from the A7 note

    python scripts/18_review_checks.py
"""
import json
from pathlib import Path

import numpy as np
import polars as pl
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

ITEM_VARIANTS = ["base", "share70", "share85"]
KS = [10, 20]


def purity(clusters, groups):
    table = pl.DataFrame({"c": clusters, "g": groups}).group_by("c", "g").len()
    return float(table.group_by("c").agg(pl.col("len").max())["len"].sum() / len(clusters))


def main():
    root = Path(__file__).resolve().parents[1]
    d = root / "data" / "processed" / "features" / "train"
    out = root / "results" / "preprocessing"
    report = {}

    users = pl.read_parquet(d / "Electronics_users_raw.parquet")
    n = users["n_reviews"]
    report["C1_train_activity_of_sampled_users"] = {
        "users": users.height,
        "median_train_reviews": float(n.median()),
        "train_reviews_4_or_fewer": int((n <= 4).sum()),
        "train_reviews_8_or_more": int((n >= 8).sum()),
    }

    items = pl.read_parquet(d / "Electronics_items_encoded.parquet")
    hist = pl.read_parquet(d / "Electronics_items_raw.parquet")["history_reviews"].to_numpy() > 0
    labels = np.load(out / "Electronics_15_a7_items_train_labels.npz")
    c2 = {"history_items": int(hist.sum())}
    for level in ["group_l2", "group_l3"]:
        g = items[level].to_numpy()[hist]
        for v in ITEM_VARIANTS:
            for k in KS:
                lab = labels[f"{v}|{k}"][hist]
                c2[f"{level}|{v}|K={k}"] = {
                    "ari": round(float(adjusted_rand_score(g, lab)), 3),
                    "nmi": round(float(normalized_mutual_info_score(g, lab)), 3),
                    "purity": round(purity(lab, g), 3),
                }
    report["C2_item_clusters_vs_taxonomy"] = c2

    from scipy import sparse
    x = sparse.load_npz(d / "Electronics_users_scaled.npz").toarray()
    cols = json.loads((out / "Electronics_13_user_scaling_train.json").read_text(encoding="utf-8"))["columns"]
    lab = np.load(out / "Electronics_15_a7_users_train_labels.npz")["base|10"]
    overall = x.mean(axis=0)
    between = np.zeros(x.shape[1])
    for c in np.unique(lab):
        m = lab == c
        between += m.sum() * (x[m].mean(axis=0) - overall) ** 2
    between /= between.sum()
    numeric = [i for i, c in enumerate(cols) if "=" not in c]
    block = {cols[i]: round(float(between[i]), 3) for i in numeric}
    block["category_block"] = round(float(between.sum() - sum(between[i] for i in numeric)), 3)
    a7 = json.loads((out / "Electronics_15_a7_users_train.json").read_text(encoding="utf-8"))["variants"]["base"]["k"]["10"]
    report["C3_user_base_k10"] = {
        "share_of_between_cluster_spread": block,
        "silhouette": round(a7["silhouette_sample"], 3),
        "window_agreement_ari": round(a7["window_agreement_ari"], 3),
    }

    # R1: price missingness per final cluster (85%, K = 20) and agreement with the no-price run
    raw = pl.read_parquet(d / "Electronics_items_raw.parquet")
    sens = np.load(out / "Electronics_15_a7_items_train_share85_labels.npz")
    lab = sens["base|20"]
    pm = raw["price_missing"].to_numpy().astype(float)
    rates = [float(pm[hist & (lab == c)].mean()) for c in np.unique(lab[hist])]
    report["R1_price"] = {
        "missing_price_share_history_items": round(float(pm[hist].mean()), 3),
        "missing_rate_per_cluster_k20_min_max": [round(min(rates), 3), round(max(rates), 3)],
        "ari_with_and_without_price": {
            f"K={k}": round(float(adjusted_rand_score(sens[f"base|{k}"][hist], sens[f"no_price|{k}"][hist])), 3) for k in [10, 20]
        },
    }

    # R4: cluster composition of users by training-review band (plain 50%, K = 10)
    ulab = np.load(out / "Electronics_15_a7_users_train_labels.npz")["base|10"]
    nn = n.to_numpy()
    band = np.where(nn <= 2, "1-2", np.where(nn <= 5, "3-5", "6+"))
    r4 = {}
    for b in ["1-2", "3-5", "6+"]:
        m = band == b
        shares = np.bincount(ulab[m], minlength=10) / m.sum()
        r4[b] = {"users": int(m.sum()), "largest_cluster": int(shares.argmax()), "largest_cluster_share": round(float(shares.max()), 3),
                 "clusters_holding_over_10pct": [int(i) for i in np.flatnonzero(shares > 0.10)]}
    low_cluster = int(np.bincount(ulab[nn <= 2], minlength=10).argmax())
    r4["cluster_with_most_low_activity"] = {"cluster": low_cluster, "share_of_all_users": round(float((ulab == low_cluster).mean()), 3),
                                            "low_activity_share_inside": round(float((nn[ulab == low_cluster] <= 2).mean()), 3)}
    report["R4_user_history_bands"] = r4

    # R3: variance held by the duplicated level-2 / level-3 columns
    names = json.loads((out / "Electronics_13_user_scaling_train.json").read_text(encoding="utf-8"))["columns"]
    cat = __import__("scipy.sparse", fromlist=["load_npz"]).load_npz(d / "Electronics_items_categories.npz").tocsc()[np.flatnonzero(hist)]
    cnames = json.loads((out / "Electronics_09_item_encoding_train.json").read_text(encoding="utf-8")).get("columns")
    if cnames is None:
        cnames = [c for c in names if "=" in c]
    dense_var = np.asarray(cat.power(2).mean(axis=0)).ravel() - np.asarray(cat.mean(axis=0)).ravel() ** 2
    dup = []
    l2 = {c[3:]: i for i, c in enumerate(cnames) if c.startswith("l2=")}
    for i, c in enumerate(cnames):
        if c.startswith("l3="):
            j = l2.get(c[3:].split(" > ")[0])
            if j is not None and (cat[:, i] != cat[:, j]).nnz == 0:
                dup.append((cnames[j], c))
    # one copy of each pair is redundant
    report["R3_duplicates"] = {"pairs": len(dup), "redundant_share_of_category_variance": round(float(sum(dense_var[cnames.index(b)] for a, b in dup) / dense_var.sum()), 4), "examples": dup[:11]}

    # R6: non-product groups
    t = raw.with_columns(pl.Series("cluster", lab))
    w = t.filter(pl.col("cat_l2") == "Electronics Warranties")
    if w.height:
        top = w["cluster"].mode()[0]
        report["R6_warranties"] = {"items": w.height, "history_items": int((w["history_reviews"] > 0).sum()), "top_cluster": int(top),
                                   "share_in_top_cluster": round(float((w["cluster"] == top).mean()), 3),
                                   "share_of_that_cluster": round(float(w.filter(pl.col("cluster") == top).height / (lab == top).sum()), 3),
                                   "sample_titles": w["title"].head(5).to_list()}
    path = out / "Electronics_18_review_checks_train.json"
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
