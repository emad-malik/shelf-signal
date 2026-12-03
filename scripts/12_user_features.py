#!/usr/bin/env python3
"""Step 3, A2: raw user feature table and category profiles for one window.

    --history train        for comparing and tuning methods on valid
    --history train_valid  for the final test run

Only the window's splits are read. Category profiles reuse the same window's
item encoding (A3), so users and items share one category space: a user's
profile is the mean of the one-hot rows of the items they reviewed, which gives
a level-2 block and a level-3 block that each sum to 1. Every review counts,
whatever its rating. Nothing is scaled or reduced here (A4, A5).

Writes, under data/processed/features/<history>/:
    <category>_users_raw.parquet         one row per user
    <category>_users_categories.npz      sparse profiles, rows as in the table,
                                         columns as in the item matrix
and a JSON note with distributions and checks.

    python scripts/12_user_features.py --history train
    python scripts/12_user_features.py --history train_valid
"""
import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl
from scipy import sparse

WINDOWS = {"train": ["train"], "train_valid": ["train", "valid"]}
POSITIVE_MIN_RATING = 4
LOW_ACTIVITY_MAX_REVIEWS = 2  # flagged, never filtered
# Provisional, to be tuned on valid. Same idea as the item rating shrinkage.
DEFAULT_STRENGTH = 5.0
COMPARE_STRENGTHS = [1.0, 5.0, 10.0, 20.0]


def block_entropy(block):
    """Row entropy (natural log) of a row-stochastic sparse matrix."""
    block = block.tocsr()
    terms = block.copy()
    terms.data = -terms.data * np.log(terms.data)
    return np.maximum(np.asarray(terms.sum(axis=1)).ravel(), 0.0)  # drop rounding noise


def summary(values):
    s = pl.Series(values)
    return {
        "mean": s.mean(),
        "std": s.std(),
        "min": s.min(),
        "quantiles": {str(q): s.quantile(q) for q in [0.1, 0.25, 0.5, 0.75, 0.9]},
        "max": s.max(),
    }


def strength_report(table, global_mean):
    frame = table.select(
        "n_reviews",
        raw=pl.col("rating_mean_raw"),
        **{
            f"m{m:g}": (pl.col("rating_sum") + m * global_mean) / (pl.col("n_reviews") + m)
            for m in COMPARE_STRENGTHS
        },
    )
    reference = f"m{DEFAULT_STRENGTH:g}"
    out = {}
    for name in ["raw"] + [f"m{m:g}" for m in COMPARE_STRENGTHS]:
        out[name] = {
            "std": frame[name].std(),
            "std_users_with_up_to_3_reviews": frame.filter(pl.col("n_reviews") <= 3)[name].std(),
            "rank_correlation_with_default": frame.select(pl.corr(name, reference, method="spearman")).item(),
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
    feature_dir = a.data_dir / "processed" / "features" / a.history
    reviews = pl.concat(
        pl.read_parquet(f"{prefix}_{s}.parquet", columns=["user_id", "parent_asin", "rating"])
        for s in WINDOWS[a.history]
    ).with_columns(pl.col("user_id", "parent_asin").cast(pl.String))

    encoded = pl.read_parquet(feature_dir / f"{a.category}_items_encoded.parquet")
    item_matrix = sparse.load_npz(feature_dir / f"{a.category}_items_categories.npz").tocsr()
    note = json.loads(
        (a.out_dir / f"{a.category}_09_item_encoding_{a.history}.json").read_text(encoding="utf-8")
    )
    columns = list(note["history_items_per_column"])
    assert item_matrix.shape == (encoded.height, len(columns)), "item matrix does not match its note"

    items = pl.DataFrame(
        {"parent_asin": encoded["parent_asin"].cast(pl.String), "item_idx": np.arange(encoded.height)}
    )
    user_ids = reviews["user_id"].unique().sort()
    users = pl.DataFrame({"user_id": user_ids, "user_idx": np.arange(user_ids.len())})
    joined = reviews.join(items, on="parent_asin", how="left").join(users, on="user_id", how="left")
    assert joined["item_idx"].null_count() == 0, "reviews on items missing from the item table"
    ui, ii = joined["user_idx"].to_numpy(), joined["item_idx"].to_numpy()
    rating = joined["rating"].to_numpy().astype(np.float64)
    n_users = users.height

    counts = sparse.csr_matrix((np.ones(len(ui)), (ui, ii)), shape=(n_users, encoded.height))
    assert counts.max() == 1, "a user reviewed the same item twice"
    n_reviews = np.bincount(ui, minlength=n_users)
    profile = sparse.diags(1.0 / n_reviews) @ counts @ item_matrix
    profile = sparse.csr_matrix(profile)

    l2_cols = [i for i, c in enumerate(columns) if c.startswith("l2=")]
    l3_cols = [i for i, c in enumerate(columns) if c.startswith("l3=")]
    l2_block, l3_block = profile[:, l2_cols], profile[:, l3_cols]
    l2_distinct = np.diff(l2_block.tocsr().indptr)

    global_mean = float(rating.mean())
    rating_sum = np.bincount(ui, weights=rating, minlength=n_users)
    positive = np.bincount(ui, weights=(rating >= POSITIVE_MIN_RATING).astype(np.float64), minlength=n_users)

    table = users.select("user_id").with_columns(
        n_reviews=pl.Series(n_reviews),
        log_reviews=pl.Series(np.log1p(n_reviews)),
        rating_sum=pl.Series(rating_sum),
        rating_mean_raw=pl.Series(rating_sum / n_reviews),
        rating_mean_shrunk=pl.Series((rating_sum + a.rating_strength * global_mean) / (n_reviews + a.rating_strength)),
        positive_share=pl.Series(positive / n_reviews),
        l2_distinct=pl.Series(l2_distinct),
        l2_entropy=pl.Series(block_entropy(l2_block)),
        single_review=pl.Series(n_reviews == 1),
        low_activity=pl.Series(n_reviews <= LOW_ACTIVITY_MAX_REVIEWS),
    )

    # Checks.
    assert n_reviews.sum() == reviews.height, "reviews lost"
    assert table.height == reviews["user_id"].n_unique(), "user count changed"
    assert np.allclose(np.asarray(l2_block.sum(axis=1)).ravel(), 1), "level-2 profiles do not sum to 1"
    assert np.allclose(np.asarray(l3_block.sum(axis=1)).ravel(), 1), "level-3 profiles do not sum to 1"
    assert profile.shape == (n_users, len(columns)) and np.isfinite(profile.data).all(), "bad profile matrix"
    required = ["n_reviews", "log_reviews", "rating_mean_shrunk", "l2_entropy", "low_activity"]
    assert not any(table[c].null_count() for c in required), "nulls in a required column"
    for c in ["log_reviews", "rating_mean_shrunk", "l2_entropy"]:
        assert table[c].is_finite().all(), f"non-finite values in {c}"
    assert (table["l2_entropy"] >= 0).all() and (table["l2_distinct"] <= table["n_reviews"]).all(), "breadth out of range"

    output = table.drop("rating_sum")
    output.write_parquet(feature_dir / f"{a.category}_users_raw.parquet")
    sparse.save_npz(feature_dir / f"{a.category}_users_categories.npz", profile)

    report = {
        "history": a.history,
        "splits_read": WINDOWS[a.history],
        "checks_passed": True,
        "users": n_users,
        "history_reviews": int(reviews.height),
        "global_mean_rating": global_mean,
        "rating_strength": a.rating_strength,
        "low_activity_max_reviews": LOW_ACTIVITY_MAX_REVIEWS,
        "share_single_review": float((n_reviews == 1).mean()),
        "share_low_activity": float((n_reviews <= LOW_ACTIVITY_MAX_REVIEWS).mean()),
        "share_all_reviews_5_stars": float((rating_sum == 5 * n_reviews).mean()),
        "profile": {
            "columns": len(columns),
            "level2_columns": len(l2_cols),
            "level3_columns": len(l3_cols),
            "nonzero_share": profile.nnz / (profile.shape[0] * profile.shape[1]),
            "level3_distinct_per_user_median": float(np.median(np.diff(l3_block.indptr))),
        },
        "numeric": {c: summary(table[c]) for c in ["n_reviews", "log_reviews", "rating_mean_shrunk", "positive_share", "l2_distinct", "l2_entropy"]},
        "correlation": {
            "entropy_vs_log_reviews": float(np.corrcoef(table["l2_entropy"], table["log_reviews"])[0, 1]),
            "rating_shrunk_vs_log_reviews": float(np.corrcoef(table["rating_mean_shrunk"], table["log_reviews"])[0, 1]),
        },
        "rating_strength_comparison": strength_report(table, global_mean),
    }
    report_path = a.out_dir / f"{a.category}_12_user_features_{a.history}.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"table written to {feature_dir / f'{a.category}_users_raw.parquet'}")
    print(f"report written to {report_path}")


if __name__ == "__main__":
    main()
