#!/usr/bin/env python3
"""Step 4, B1/B2/B7: identifier registries, history interactions, item registry,
history-only candidate catalog and tagged targets for one evaluation window.

    --history train        history = train,          targets = valid  (tuning)
    --history train_valid  history = train + valid,  targets = test   (final)

Writes under data/processed/recommendation/:
    user_registry.parquet, item_registry_ids.parquet   (shared, bookkeeping only)
    <history>/history_interactions.parquet
    <history>/item_registry.parquet      every sampled item, in_history, is_cold
    <history>/candidate_catalog.parquet  in_history items only
    <history>/targets.parquet            next-split rows, tagged for evaluation only
and results/recommendation/Electronics_19_interactions_<history>.json (integrity report).

Targets are read here only to tag them; nothing fitted or counted uses them.

    py -3.12 scripts/19_recsys_interactions_and_targets.py --history train
    py -3.12 scripts/19_recsys_interactions_and_targets.py --history train_valid
"""
import argparse
import json
from pathlib import Path

import polars as pl

WINDOWS = {"train": (["train"], "valid"), "train_valid": (["train", "valid"], "test")}
EXPECTED_COVERAGE = {  # (all target reviews, positive target reviews), from the EDA report
    "train": (0.693, 0.690),
    "train_valid": (0.648, 0.627),
}
POSITIVE = 4


def read_split(d, cat, split):
    return (
        pl.read_parquet(d / f"{cat}_sample_{split}.parquet")
        .select(
            pl.col("user_id").cast(pl.String),
            pl.col("parent_asin").cast(pl.String),
            pl.col("rating").cast(pl.Int8),
            pl.col("timestamp").cast(pl.Int64),
        )
        .with_columns(pl.lit(split).alias("source_split"))
    )


def build_registries(splits, out):
    users = sorted(set().union(*[set(s["user_id"].unique()) for s in splits.values()]))
    items = sorted(set().union(*[set(s["parent_asin"].unique()) for s in splits.values()]))
    ureg = pl.DataFrame({"user_id": users}).with_row_index("user_idx")
    ireg = pl.DataFrame({"parent_asin": items}).with_row_index("item_idx")
    ureg.write_parquet(out / "user_registry.parquet")
    ireg.write_parquet(out / "item_registry_ids.parquet")
    return ureg, ireg


def main():
    root = Path(__file__).resolve().parents[1]
    p = argparse.ArgumentParser()
    p.add_argument("--history", choices=list(WINDOWS), required=True)
    p.add_argument("--category", default="Electronics")
    p.add_argument("--data-dir", type=Path, default=root / "data")
    p.add_argument("--report-dir", type=Path, default=root / "results" / "recommendation")
    a = p.parse_args()
    cat, h = a.category, a.history
    hist_splits, target_split = WINDOWS[h]
    proc = a.data_dir / "processed"
    out = proc / "recommendation"
    wdir = out / h
    wdir.mkdir(parents=True, exist_ok=True)
    a.report_dir.mkdir(parents=True, exist_ok=True)
    checks = {}

    splits = {s: read_split(proc, cat, s) for s in ["train", "valid", "test"]}
    ureg, ireg = build_registries(splits, out)
    checks["registry"] = {"users": ureg.height, "items": ireg.height}
    # round trip and one-to-one
    assert ureg["user_id"].n_unique() == ureg.height and ireg["parent_asin"].n_unique() == ireg.height
    assert ureg["user_id"].is_sorted() and ireg["parent_asin"].is_sorted()
    assert ureg["user_idx"].to_list() == list(range(ureg.height))

    def add_idx(df):
        df = df.join(ureg, on="user_id", how="left").join(ireg, on="parent_asin", how="left")
        assert df["user_idx"].null_count() == 0 and df["item_idx"].null_count() == 0, "unmapped id"
        return df.with_columns(pl.col("user_idx").cast(pl.Int64), pl.col("item_idx").cast(pl.Int64))

    # B1 history interactions
    hist = add_idx(pl.concat([splits[s] for s in hist_splits])).select(
        "user_id", "parent_asin", "user_idx", "item_idx", "rating", "timestamp", "source_split"
    )
    assert hist.select(pl.all().null_count()).row(0) == (0,) * hist.width, "nulls in history"
    assert hist["rating"].is_between(1, 5).all(), "rating outside 1-5"
    dup = hist.height - hist.select("user_idx", "item_idx").unique().height
    assert dup == 0, f"{dup} duplicate user-item pairs in history"
    expected_rows = sum(splits[s].height for s in hist_splits)
    assert hist.height == expected_rows
    hist.write_parquet(wdir / "history_interactions.parquet")
    checks["history"] = {"splits": hist_splits, "rows": hist.height, "users": hist["user_idx"].n_unique(),
                         "items": hist["item_idx"].n_unique(), "duplicate_pairs": dup,
                         "timestamp_min": int(hist["timestamp"].min()), "timestamp_max": int(hist["timestamp"].max())}

    # B1 item registry and catalog
    hist_items = hist.select("item_idx").unique().with_columns(pl.lit(True).alias("in_history"))
    ireg_w = (
        ireg.with_columns(pl.col("item_idx").cast(pl.Int64))
        .join(hist_items, on="item_idx", how="left")
        .with_columns(pl.col("in_history").fill_null(False))
        .with_columns((~pl.col("in_history")).alias("is_cold"))
    )
    ireg_w.write_parquet(wdir / "item_registry.parquet")
    catalog = ireg_w.filter(pl.col("in_history"))
    assert not catalog["is_cold"].any()
    assert set(catalog["item_idx"]) == set(hist["item_idx"].unique())
    catalog.write_parquet(wdir / "candidate_catalog.parquet")
    checks["catalog"] = {"registry_items": ireg_w.height, "catalog_items": catalog.height,
                         "cold_items": int(ireg_w["is_cold"].sum()),
                         "cold_share": round(float(ireg_w["is_cold"].mean()), 4)}

    # B2 targets (evaluation only)
    tg = add_idx(splits[target_split]).join(
        ireg_w.select("item_idx", "in_history"), on="item_idx", how="left"
    )
    tg = tg.with_columns(
        (pl.col("rating") >= POSITIVE).alias("is_positive"),
        pl.col("in_history").alias("in_catalog"),
        (~pl.col("in_history")).alias("is_cold_item"),
    ).select("user_id", "parent_asin", "user_idx", "item_idx", "rating", "timestamp",
             "is_positive", "in_catalog", "is_cold_item", pl.lit(target_split).alias("source_split"))
    assert tg.select("user_idx", "item_idx").unique().height == tg.height, "duplicate target pairs"
    # direct-join reproduction of membership flags
    direct = tg["item_idx"].is_in(catalog["item_idx"].implode())
    assert direct.equals(tg["in_catalog"]), "in_catalog flag differs from a direct join"
    # every target user has history
    users_wo_hist = tg.filter(~pl.col("user_idx").is_in(hist["user_idx"].unique().implode()))["user_idx"].n_unique()
    assert users_wo_hist == 0, f"{users_wo_hist} target users without history"
    tg.write_parquet(wdir / "targets.parquet")

    # B7.1 provenance and timestamp boundary
    hmax, tmin = int(hist["timestamp"].max()), int(tg["timestamp"].min())
    assert hmax <= tmin, "history later than targets"
    pos = tg.filter(pl.col("is_positive"))
    cov_all, cov_pos = float(tg["in_catalog"].mean()), float(pos["in_catalog"].mean())
    exp = EXPECTED_COVERAGE[h]
    checks["targets"] = {
        "split": target_split, "rows": tg.height, "users": tg["user_idx"].n_unique(),
        "positive_targets": pos.height, "positive_users": pos["user_idx"].n_unique(),
        "in_catalog_targets": int(tg["in_catalog"].sum()), "cold_targets": int(tg["is_cold_item"].sum()),
        "in_catalog_positive_targets": int(pos["in_catalog"].sum()), "cold_positive_targets": int(pos["is_cold_item"].sum()),
        "users_with_in_catalog_positive": pos.filter(pl.col("in_catalog"))["user_idx"].n_unique(),
        "history_max_timestamp": hmax, "target_min_timestamp": tmin,
        "history_strictly_before_targets": hmax < tmin,
        "coverage_all": round(cov_all, 4), "coverage_positive": round(cov_pos, 4),
        "expected_coverage": {"all": exp[0], "positive": exp[1]},
    }
    assert abs(cov_all - exp[0]) < 0.0015 and abs(cov_pos - exp[1]) < 0.0015, "coverage does not reproduce EDA figures"

    # B7.2 agreement with Step 3 feature IDs
    feat = proc / "features" / h
    fi = pl.read_parquet(feat / f"{cat}_items_features.parquet", columns=["parent_asin"])["parent_asin"].cast(pl.String)
    fu = pl.read_parquet(feat / f"{cat}_users_features.parquet", columns=["user_id"])["user_id"].cast(pl.String)
    assert fi.n_unique() == fi.len() and fu.n_unique() == fu.len()
    assert set(fi) == set(ireg_w["parent_asin"]), "item ids differ from Step 3 feature file"
    assert set(fu) == set(hist["user_id"].unique()), "user ids differ from Step 3 feature file"
    checks["step3_agreement"] = {"feature_items": fi.len(), "feature_users": fu.len(), "match": True}

    # user support (history review bands) for the report
    n = hist.group_by("user_idx").len()["len"]
    checks["history_user_bands"] = {"1-2": int((n <= 2).sum()), "3-5": int(((n >= 3) & (n <= 5)).sum()), "6+": int((n >= 6).sum())}

    report = {"history_window": h, "target_split": target_split,
              "outputs": str(wdir.relative_to(a.data_dir.parent)), "checks": checks, "all_assertions_passed": True}
    path = a.report_dir / f"{cat}_19_interactions_{h}.json"
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(checks, indent=2))
    print(f"report written to {path}")


if __name__ == "__main__":
    main()
