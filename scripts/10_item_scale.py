#!/usr/bin/env python3
"""Step 3, A4 (items): impute, standardize and weight the feature blocks.

Fills and scaling values are learned from items with history in one window,
then applied to every item. Each window is fitted on its own.

  log_reviews, rating_mean_shrunk   standardized
  log_price      missing values filled with the median; standardized with the
                 mean and std of the observed prices, so filling does not
                 shrink the spread used for scaling
  price_missing  kept as 0/1
  categories     kept as 0/1, then all multiplied by one weight so the category
                 block holds a chosen share of the total variance. Distances
                 between random items split in about the same proportion.

Writes, under data/processed/features/<history>/:
    <category>_items_numeric_scaled.parquet  numeric block, unweighted
    <category>_items_scaled.npz              [numeric | weighted categories]
and a JSON note with the fitted values and column order.

    python scripts/10_item_scale.py --history train
    python scripts/10_item_scale.py --history train_valid
"""
import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl
from scipy import sparse

WINDOWS = ["train", "train_valid"]
STANDARDIZE = ["log_reviews", "rating_mean_shrunk", "log_price"]
NUMERIC = STANDARDIZE + ["price_missing"]
# Provisional: neither block favoured. To be compared at the A7 smoke test.
DEFAULT_CATEGORY_SHARE = 0.5
COMPARE_SHARES = [0.5, 0.7, 0.85]


def fit_numeric(fit_items):
    params = {}
    for c in STANDARDIZE:
        observed = fit_items[c].drop_nulls()
        mean, std = observed.mean(), observed.std(ddof=0)
        assert std > 0, f"{c} is constant"
        params[c] = {"mean": mean, "std": std}
    params["log_price"]["fill"] = fit_items["log_price"].drop_nulls().median()
    return params


def apply_numeric(table, params):
    columns = []
    for c in STANDARDIZE:
        value = pl.col(c)
        if "fill" in params[c]:
            value = value.fill_null(params[c]["fill"])
        columns.append(((value - params[c]["mean"]) / params[c]["std"]).alias(c))
    columns.append(pl.col("price_missing").cast(pl.Float64))
    return table.select(columns)


def total_variance(matrix):
    """Sum of the column variances (population) of a dense or sparse matrix."""
    if sparse.issparse(matrix):
        mean = np.asarray(matrix.mean(axis=0)).ravel()
        mean_sq = np.asarray(matrix.multiply(matrix).mean(axis=0)).ravel()
        return float((mean_sq - mean**2).sum())
    return float(matrix.var(axis=0).sum())


def category_weight(share, numeric_variance, category_variance):
    return float(np.sqrt(share / (1 - share) * numeric_variance / category_variance))


def column_report(values):
    s = pl.Series(values)
    return {
        "mean": s.mean(),
        "std": s.std(ddof=0),
        "min": s.min(),
        "max": s.max(),
        "skew": s.skew(),
        "share_beyond_3_std": ((s - s.mean()).abs() > 3 * s.std(ddof=0)).mean(),
    }


def main():
    root = Path(__file__).resolve().parents[1]
    p = argparse.ArgumentParser()
    p.add_argument("--history", choices=WINDOWS, required=True)
    p.add_argument("--category", default="Electronics")
    p.add_argument("--data-dir", type=Path, default=root / "data")
    p.add_argument("--out-dir", type=Path, default=root / "results" / "preprocessing")
    p.add_argument("--category-share", type=float, default=DEFAULT_CATEGORY_SHARE)
    a = p.parse_args()
    if not 0 < a.category_share < 1:
        p.error("--category-share must be between 0 and 1")

    feature_dir = a.data_dir / "processed" / "features" / a.history
    prefix = f"{a.category}_items"
    table = pl.read_parquet(feature_dir / f"{prefix}_raw.parquet")
    encoded = pl.read_parquet(feature_dir / f"{prefix}_encoded.parquet")
    categories = sparse.load_npz(feature_dir / f"{prefix}_categories.npz").astype(np.float64)
    encoding_note = json.loads(
        (a.out_dir / f"{a.category}_09_item_encoding_{a.history}.json").read_text(encoding="utf-8")
    )
    category_names = list(encoding_note["history_items_per_column"])

    # The inputs must come from the same A1 and A3 runs.
    assert table["parent_asin"].cast(pl.String).equals(encoded["parent_asin"].cast(pl.String)), "row order differs"
    assert table["in_history"].equals(encoded["in_history"]), "history flags differ"
    assert categories.shape == (table.height, len(category_names)), "category matrix shape mismatch"

    mask = table["in_history"].to_numpy()
    fit_rows = np.flatnonzero(mask)
    params = fit_numeric(table.filter("in_history"))
    scaled = apply_numeric(table, params)
    numeric = scaled.to_numpy()

    numeric_variance = total_variance(numeric[mask])
    raw_category_variance = total_variance(categories[fit_rows])
    weight = category_weight(a.category_share, numeric_variance, raw_category_variance)
    weighted = categories * weight
    matrix = sparse.hstack([sparse.csr_matrix(numeric), weighted], format="csr")

    assert np.isfinite(numeric).all() and np.isfinite(matrix.data).all(), "nulls or non-finite values"
    assert matrix.shape == (table.height, len(NUMERIC) + len(category_names)), "output shape mismatch"
    for i, c in enumerate(STANDARDIZE):
        if "fill" not in params[c]:
            assert abs(numeric[mask, i].mean()) < 1e-9 and abs(numeric[mask, i].std() - 1) < 1e-9, c
    assert (scaled["price_missing"] == table["price_missing"].cast(pl.Float64)).all(), "flag changed"
    achieved = total_variance(weighted[fit_rows])
    achieved_share = achieved / (achieved + numeric_variance)
    assert abs(achieved_share - a.category_share) < 1e-9, "category share not met"

    table.select("parent_asin", "in_history").hstack(scaled).write_parquet(feature_dir / f"{prefix}_numeric_scaled.parquet")
    sparse.save_npz(feature_dir / f"{prefix}_scaled.npz", matrix)

    per_column = {c: float(numeric[mask, i].var()) for i, c in enumerate(NUMERIC)}
    price_variance = per_column["log_price"] + per_column["price_missing"]
    report = {
        "history": a.history,
        "checks_passed": True,
        "fitted_on_items": int(mask.sum()),
        "matrix_shape": list(matrix.shape),
        "columns": NUMERIC + category_names,
        "numeric_params": params,
        "category_share": a.category_share,
        "category_weight": weight,
        "variance_on_history_items": {
            "numeric_columns": per_column,
            "numeric_block": numeric_variance,
            "category_block_unweighted": raw_category_variance,
            "category_share_unweighted": raw_category_variance / (raw_category_variance + numeric_variance),
        },
        "category_weight_by_share": {
            str(s): {
                "with_price": category_weight(s, numeric_variance, raw_category_variance),
                "without_price": category_weight(s, numeric_variance - price_variance, raw_category_variance),
            }
            for s in COMPARE_SHARES
        },
        "numeric_on_history_items": {c: column_report(numeric[mask, i]) for i, c in enumerate(STANDARDIZE)},
        "numeric_on_other_items_mean": {
            c: float(numeric[~mask, i].mean()) if (~mask).any() else None for i, c in enumerate(NUMERIC)
        },
    }
    report_path = a.out_dir / f"{a.category}_10_item_scaling_{a.history}.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "columns"}, indent=2))
    print(f"report written to {report_path}")


if __name__ == "__main__":
    main()
