#!/usr/bin/env python3
"""Step 4, B3: fit K-Means on history entities of one window, export keyed
assignments (cold items included), a user support table, and segment / item-cluster
popularity tables built from history only.

Models (starting configurations from the plan, provisional):
    items: K-Means on the 20 PCA scores of the 85% category-share features, fitted on history items only
    users: K-Means on the 20 PCA scores of the plain 50% profile, fitted on history users (all sampled users)
Cold items (no history in the window) get a metadata-assisted assignment: the nearest
fitted centroid in the window's PCA space. Their vector includes defaulted numeric
values, so this is not a category-only assignment.

    py -3.12 scripts/21_cluster_assignments_and_segment_popularity.py --history train
    py -3.12 scripts/21_cluster_assignments_and_segment_popularity.py --history train_valid

Never reads targets.parquet.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl
from sklearn.cluster import KMeans

POSITIVE = 4
N_COMP = 20
ITEM_KS = [20]
USER_KS = [5, 10]
SEED = 0
N_INIT = 10


def pc_cols(frame):
    return [f"pc{i}" for i in range(1, N_COMP + 1)]


def main():
    root = Path(__file__).resolve().parents[1]
    p = argparse.ArgumentParser()
    p.add_argument("--history", choices=["train", "train_valid"], required=True)
    p.add_argument("--category", default="Electronics")
    p.add_argument("--data-dir", type=Path, default=root / "data")
    p.add_argument("--report-dir", type=Path, default=root / "results" / "recommendation")
    a = p.parse_args()
    cat, h = a.category, a.history
    proc = a.data_dir / "processed"
    wdir = proc / "recommendation" / h
    feat = proc / "features" / h

    ureg = pl.read_parquet(proc / "recommendation" / "user_registry.parquet")
    ireg = pl.read_parquet(proc / "recommendation" / "item_registry_ids.parquet")
    hist = pl.read_parquet(wdir / "history_interactions.parquet")
    item_reg = pl.read_parquet(wdir / "item_registry.parquet")

    settings = json.loads((a.report_dir.parent / "preprocessing" / f"{cat}_17_final_features_{h}.json").read_text(encoding="utf-8"))["settings"]
    assert settings["item_category_share"] == 0.85 and settings["user_category_share"] == 0.5 and settings["user_profile"] == "plain", settings

    # ---- items ----
    items = pl.read_parquet(feat / f"{cat}_items_features.parquet", columns=["parent_asin", "in_history"] + pc_cols(None))
    items = items.with_columns(pl.col("parent_asin").cast(pl.String)).join(ireg, on="parent_asin", how="left").join(
        item_reg.select("item_idx", "in_history").rename({"in_history": "in_hist_reg"}), on="item_idx", how="left")
    assert items["item_idx"].null_count() == 0
    assert (items["in_history"] == items["in_hist_reg"]).all(), "Step 3 in_history differs from the registry"
    xi = items.select(pc_cols(None)).to_numpy()
    fit_i = items["in_history"].to_numpy()
    rows, models = [], {}
    item_labels = {}
    for k in ITEM_KS:
        cfg = f"item_kmeans_k{k}_pc{N_COMP}_share85"
        km = KMeans(n_clusters=k, n_init=N_INIT, random_state=SEED).fit(xi[fit_i])
        lab = km.predict(xi)  # history items reproduce their fitted labels
        assert (lab[fit_i] == km.labels_).all()
        item_labels[cfg] = lab
        models[cfg] = {"k": k, "inertia": float(km.inertia_), "sizes_history": np.bincount(km.labels_, minlength=k).tolist()}
        rows.append(pl.DataFrame({
            "window": h, "entity": "item", "entity_idx": items["item_idx"], "entity_id": items["parent_asin"],
            "config": cfg, "label": lab.astype(np.int32),
            "method": np.where(fit_i, "kmeans_fit", "kmeans_nearest_centroid_metadata"),
            "status": np.where(fit_i, "assigned", "assigned_metadata"),
        }))

    # ---- users ----
    users = pl.read_parquet(feat / f"{cat}_users_features.parquet",
                            columns=["user_id", "n_reviews", "single_review", "low_activity"] + pc_cols(None))
    users = users.with_columns(pl.col("user_id").cast(pl.String)).join(ureg, on="user_id", how="left")
    assert users["user_idx"].null_count() == 0
    xu = users.select(pc_cols(None)).to_numpy()
    support = users.select("user_idx", "user_id", "n_reviews", "single_review", "low_activity")
    # recompute support from history and check it against Step 3
    n_hist = hist.group_by("user_idx").len().rename({"len": "n_hist"})
    chk = support.join(n_hist, on="user_idx", how="left")
    assert (chk["n_reviews"] == chk["n_hist"]).all(), "n_reviews differs from history count"
    assert ((chk["n_hist"] <= 2) == chk["low_activity"]).all() and ((chk["n_hist"] == 1) == chk["single_review"]).all()
    user_labels = {}
    for k in USER_KS:
        cfg = f"user_kmeans_k{k}_pc{N_COMP}_plain50"
        km = KMeans(n_clusters=k, n_init=N_INIT, random_state=SEED).fit(xu)
        user_labels[cfg] = km.labels_
        models[cfg] = {"k": k, "inertia": float(km.inertia_), "sizes": np.bincount(km.labels_, minlength=k).tolist()}
        rows.append(pl.DataFrame({
            "window": h, "entity": "user", "entity_idx": users["user_idx"], "entity_id": users["user_id"],
            "config": cfg, "label": km.labels_.astype(np.int32), "method": "kmeans_fit", "status": "assigned",
        }))
        support = support.with_columns(pl.Series(f"segment_{cfg}", km.labels_.astype(np.int32)))
    assigns = pl.concat(rows)
    assigns.write_parquet(wdir / "cluster_assignments.parquet")
    support.write_parquet(wdir / "user_support.parquet")

    # ---- popularity tables, history only ----
    hp = hist.select("user_idx", "item_idx", "rating").with_columns((pl.col("rating") >= POSITIVE).alias("pos"))
    seg_tables, item_tables = [], []
    for cfg, lab in user_labels.items():
        m = pl.DataFrame({"user_idx": users["user_idx"], "segment": lab.astype(np.int32)})
        t = (hp.join(m, on="user_idx").group_by("segment", "item_idx")
             .agg(pl.col("pos").sum().alias("positive_reviews"), pl.len().alias("total_reviews"))
             .with_columns(pl.lit(cfg).alias("config")))
        assert t["total_reviews"].sum() == hist.height and t["positive_reviews"].sum() == int(hp["pos"].sum())
        seg_tables.append(t)
    pl.concat(seg_tables).write_parquet(wdir / "segment_popularity.parquet")
    for cfg, lab in item_labels.items():
        m = pl.DataFrame({"item_idx": items["item_idx"], "item_cluster": lab.astype(np.int32)})
        t = (hp.join(m, on="item_idx").group_by("item_cluster")
             .agg(pl.col("pos").sum().alias("positive_reviews"), pl.len().alias("total_reviews"),
                  pl.col("item_idx").n_unique().alias("history_items"))
             .join(m.join(item_reg.select("item_idx", "is_cold"), on="item_idx").group_by("item_cluster")
                   .agg(pl.len().alias("all_items"), pl.col("is_cold").sum().alias("cold_items")), on="item_cluster")
             .with_columns(pl.lit(cfg).alias("config")).sort("item_cluster"))
        assert t["total_reviews"].sum() == hist.height
        item_tables.append(t)
    pl.concat(item_tables).write_parquet(wdir / "item_cluster_totals.parquet")

    # ---- report ----
    cov = {}
    for cfg in item_labels:
        s = assigns.filter(pl.col("config") == cfg)
        cov[cfg] = {"items": s.height, "assigned": int((s["status"] == "assigned").sum()),
                    "assigned_metadata": int((s["status"] == "assigned_metadata").sum()), "unassigned_or_noise": 0}
    for cfg in user_labels:
        cov[cfg] = {"users": users.height, "assigned": users.height, "unassigned_or_noise": 0}
    report = {
        "history_window": h, "seed": SEED, "n_init": N_INIT, "components": N_COMP, "settings_from_step3": settings,
        "models": models, "assignment_coverage": cov,
        "low_activity_users": int(support["low_activity"].sum()), "single_review_users": int(support["single_review"].sum()),
        "label_note": "cluster ids are arbitrary and specific to this window and configuration",
        "outputs": ["cluster_assignments.parquet", "user_support.parquet", "segment_popularity.parquet", "item_cluster_totals.parquet"],
    }
    path = a.report_dir / f"{cat}_21_clusters_{h}.json"
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: report[k] for k in ["models", "assignment_coverage", "low_activity_users"]}, indent=2))


if __name__ == "__main__":
    main()
