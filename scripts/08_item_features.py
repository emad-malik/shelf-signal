#!/usr/bin/env python3
"""Step 3, A1: raw item feature table for one history window.

    --history train        for comparing and tuning methods on valid
    --history train_valid  for the final test run

Review counts and ratings come only from the window's splits; no other split is
read. Every item in the metadata table gets a row, including items with no
history. Nothing is encoded, scaled, imputed or reduced here (A3 to A5), so
log_price stays null where there is no usable price.

    python scripts/08_item_features.py --history train
    python scripts/08_item_features.py --history train_valid
"""
import argparse
import json
from pathlib import Path

import polars as pl

WINDOWS = {"train": ["train"], "train_valid": ["train", "valid"]}
# Rating shrinkage: the strength acts like this many extra reviews at the global
# mean. The default is provisional until it is tuned on valid.
DEFAULT_STRENGTH = 5.0
COMPARE_STRENGTHS = [1.0, 5.0, 10.0, 20.0]
BUCKET_MIN_ITEMS = [50, 100, 500, 1000]  # candidate rare-category cutoffs for A3


def category_columns(items):
    """cat_l2 and cat_l3 (full path). Items without a level 2 fall back to
    main_category, labelled 'main:...' to keep it apart from `categories` names."""
    level = lambda i: pl.col("categories").list.get(i, null_on_oob=True)
    fallback = (
        pl.when(pl.col("main_category").is_not_null())
        .then(pl.lit("main:") + pl.col("main_category").cast(pl.String))
        .otherwise(pl.lit("unknown"))
    )
    has_l2 = level(1).is_not_null()
    return items.with_columns(
        cat_l2=pl.when(has_l2).then(level(1)).otherwise(fallback),
        cat_l3=pl.when(has_l2)
        .then(level(1) + pl.lit(" > ") + level(2).fill_null("(none)"))
        .otherwise(fallback),
        category_source=pl.when(has_l2)
        .then(pl.lit("categories"))
        .when(pl.col("main_category").is_not_null())
        .then(pl.lit("main_category"))
        .otherwise(pl.lit("unknown")),
    )


def shrunk(strength, global_mean):
    return (pl.col("rating_sum") + strength * global_mean) / (pl.col("history_reviews") + strength)


def build(items, history, strength):
    global_mean = history["rating"].mean()
    activity = history.group_by("parent_asin").agg(
        history_reviews=pl.len(),
        rating_sum=pl.col("rating").cast(pl.Int64).sum(),
    )
    table = (
        category_columns(items)
        .join(activity, on="parent_asin", how="left", maintain_order="left")
        .with_columns(pl.col("history_reviews", "rating_sum").fill_null(0))
        .with_columns(
            in_history=pl.col("history_reviews") > 0,
            log_reviews=pl.col("history_reviews").log1p(),
            rating_mean_raw=pl.when(pl.col("history_reviews") > 0).then(
                pl.col("rating_sum") / pl.col("history_reviews")
            ),
            rating_mean_shrunk=shrunk(strength, global_mean),
            log_price=pl.col("price").log(),
            price_missing=pl.col("price").is_null(),
        )
    )
    return table, global_mean


def check(table, items, history):
    assert table.height == items.height, "row count changed"
    assert table["parent_asin"].n_unique() == table.height, "duplicate items"
    assert table["history_reviews"].sum() == history.height, "history reviews lost in the join"
    required = ["cat_l2", "cat_l3", "history_reviews", "log_reviews", "rating_mean_shrunk", "price_missing"]
    assert not any(table[c].null_count() for c in required), "nulls in a required column"
    for c in ["log_reviews", "rating_mean_shrunk", "log_price"]:
        assert table[c].drop_nulls().is_finite().all(), f"non-finite values in {c}"


def category_report(table, column):
    """Group sizes counted over history items only, since A3 fits on those."""
    sizes = table.filter("in_history")[column].value_counts(sort=True)
    total = sizes["count"].sum()
    cutoffs = {}
    for k in BUCKET_MIN_ITEMS:
        kept = sizes.filter(pl.col("count") >= k)
        cutoffs[str(k)] = {
            "groups_kept": kept.height,
            "share_of_history_items_kept": kept["count"].sum() / total,
        }
    return {
        "distinct_in_history": sizes.height,
        "top_10": dict(sizes.head(10).iter_rows()),
        "min_items_cutoffs": cutoffs,
    }


def summary(series):
    s = series.drop_nulls()
    return {
        "count": s.len(),
        "nulls": series.null_count(),
        "mean": s.mean(),
        "std": s.std(),
        "min": s.min(),
        "quantiles": {str(q): s.quantile(q) for q in [0.1, 0.25, 0.5, 0.75, 0.9]},
        "max": s.max(),
    }


def strength_report(table, global_mean):
    """How far the shrunk rating moves between strengths, on history items."""
    rated = table.filter("in_history").select(
        "history_reviews",
        raw=pl.col("rating_mean_raw"),
        **{f"m{m:g}": shrunk(m, global_mean) for m in COMPARE_STRENGTHS},
    )
    reference = f"m{DEFAULT_STRENGTH:g}"
    out = {}
    for name in ["raw"] + [f"m{m:g}" for m in COMPARE_STRENGTHS]:
        gap = (rated[name] - rated[reference]).abs()
        out[name] = {
            "std": rated[name].std(),
            "std_one_review_items": rated.filter(pl.col("history_reviews") == 1)[name].std(),
            "rank_correlation_with_default": rated.select(pl.corr(name, reference, method="spearman")).item(),
            "mean_abs_gap_from_default": gap.mean(),
        }
    return {"compared_against": reference, "by_strength": out}


def main():
    root = Path(__file__).resolve().parents[1]
    p = argparse.ArgumentParser()
    p.add_argument("--history", choices=WINDOWS, required=True)
    p.add_argument("--category", default="Electronics")
    p.add_argument("--data-dir", type=Path, default=root / "data")
    p.add_argument("--out-dir", type=Path, default=root / "results" / "preprocessing")
    p.add_argument("--rating-strength", type=float, default=DEFAULT_STRENGTH)
    a = p.parse_args()
    if a.rating_strength <= 0:
        p.error("--rating-strength must be above 0")

    prefix = a.data_dir / "processed" / f"{a.category}_sample"
    items = pl.read_parquet(f"{prefix}_items_typed.parquet")
    history = pl.concat(
        pl.read_parquet(f"{prefix}_{s}.parquet", columns=["parent_asin", "rating"])
        for s in WINDOWS[a.history]
    )

    table, global_mean = build(items, history, a.rating_strength)
    check(table, items, history)

    output = table.select(
        "parent_asin", "title", "in_history",
        "cat_l2", "cat_l3", "category_source",
        "history_reviews", "log_reviews",
        "rating_mean_raw", "rating_mean_shrunk",
        "price", "log_price", "price_missing",
    )
    table_path = a.data_dir / "processed" / "features" / a.history / f"{a.category}_items_raw.parquet"
    table_path.parent.mkdir(parents=True, exist_ok=True)
    output.write_parquet(table_path)

    in_history = table.filter("in_history")
    report = {
        "history": a.history,
        "splits_read": WINDOWS[a.history],
        "checks_passed": True,
        "items": table.height,
        "items_in_history": in_history.height,
        "items_without_history": table.height - in_history.height,
        "history_reviews": history.height,
        "share_of_history_items_with_one_review": (in_history["history_reviews"] == 1).mean(),
        "global_mean_rating": global_mean,
        "rating_strength": a.rating_strength,
        "category_source": dict(table["category_source"].value_counts(sort=True).iter_rows()),
        "categories": {c: category_report(table, c) for c in ["cat_l2", "cat_l3"]},
        "price_missing_share": {
            "all_items": table["price_missing"].mean(),
            "history_items": in_history["price_missing"].mean(),
        },
        "numeric_on_history_items": {
            c: summary(in_history[c]) for c in ["log_reviews", "rating_mean_shrunk", "log_price"]
        },
        "rating_strength_comparison": strength_report(table, global_mean),
    }
    a.out_dir.mkdir(parents=True, exist_ok=True)
    report_path = a.out_dir / f"{a.category}_08_item_features_{a.history}.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"table written to {table_path}")
    print(f"report written to {report_path}")


if __name__ == "__main__":
    main()
