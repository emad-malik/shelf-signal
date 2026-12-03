#!/usr/bin/env python3
"""Step 3, A4 (users): standardize numeric features and weight the profile.

Scaling values are learned from the users in one window (all of whom have
history there), so each window is fitted on its own.

  log_reviews, rating_mean_shrunk, l2_entropy   standardized
  category profile   level-2 and level-3 proportions from A2, not standardized
                     per column; optionally square-rooted (--profile sqrt), then
                     all multiplied by one weight so the profile holds a chosen
                     share of the total variance.
  flags              single_review and low_activity are not in the matrix: they
                     follow from the review count, which is already a feature.

Writes, under data/processed/features/<history>/ (suffix _sqrt for the sqrt
variant):
    <category>_users_numeric_scaled.parquet
    <category>_users_scaled.npz            [numeric | weighted profile]
and a JSON note with the fitted values and column order.

    python scripts/13_user_scale.py --history train
    python scripts/13_user_scale.py --history train --profile sqrt
"""
import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl
from scipy import sparse

WINDOWS = ["train", "train_valid"]
NUMERIC = ["log_reviews", "rating_mean_shrunk", "l2_entropy"]
# Provisional: neither block favoured. To be compared at the A7 smoke test.
DEFAULT_CATEGORY_SHARE = 0.5
COMPARE_SHARES = [0.5, 0.7, 0.85]


def total_variance(matrix):
    """Sum of the column variances (population) of a dense or sparse matrix."""
    if sparse.issparse(matrix):
        mean = np.asarray(matrix.mean(axis=0)).ravel()
        mean_sq = np.asarray(matrix.multiply(matrix).mean(axis=0)).ravel()
        return float((mean_sq - mean**2).sum())
    return float(matrix.var(axis=0).sum())


def category_weight(share, numeric_variance, category_variance):
    return float(np.sqrt(share / (1 - share) * numeric_variance / category_variance))


def breadth_report(table):
    """How much of the breadth feature is not explained by review count."""
    x, y = table["log_reviews"].to_numpy(), table["l2_entropy"].to_numpy()
    r = float(np.corrcoef(x, y)[0, 1])
    return {
        "correlation_with_log_reviews": r,
        "share_of_variance_independent_of_log_reviews": 1 - r**2,
    }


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
    p.add_argument("--profile", choices=["plain", "sqrt"], default="plain")
    p.add_argument("--no-breadth", action="store_true", help="leave l2_entropy out of the matrix")
    a = p.parse_args()
    if not 0 < a.category_share < 1:
        p.error("--category-share must be between 0 and 1")
    numeric_names = [c for c in NUMERIC if not (a.no_breadth and c == "l2_entropy")]

    feature_dir = a.data_dir / "processed" / "features" / a.history
    prefix = f"{a.category}_users"
    suffix = ("_sqrt" if a.profile == "sqrt" else "") + ("_nobreadth" if a.no_breadth else "")
    table = pl.read_parquet(feature_dir / f"{prefix}_raw.parquet")
    profile = sparse.load_npz(feature_dir / f"{prefix}_categories.npz").tocsr().astype(np.float64)
    note = json.loads(
        (a.out_dir / f"{a.category}_09_item_encoding_{a.history}.json").read_text(encoding="utf-8")
    )
    category_names = list(note["history_items_per_column"])
    assert profile.shape == (table.height, len(category_names)), "profile does not match the user table"

    # Every user in the table has history in this window, so all of them are fitted.
    params = {}
    for c in numeric_names:
        std = table[c].std(ddof=0)
        assert std > 0, f"{c} is constant"
        params[c] = {"mean": table[c].mean(), "std": std}
    scaled = table.select(
        ((pl.col(c) - params[c]["mean"]) / params[c]["std"]).alias(c) for c in numeric_names
    )
    numeric = scaled.to_numpy()

    if a.profile == "sqrt":
        profile.data = np.sqrt(profile.data)
    numeric_variance = total_variance(numeric)
    profile_variance = total_variance(profile)
    weight = category_weight(a.category_share, numeric_variance, profile_variance)
    weighted = profile * weight
    matrix = sparse.hstack([sparse.csr_matrix(numeric), weighted], format="csr")

    assert np.isfinite(numeric).all() and np.isfinite(matrix.data).all(), "nulls or non-finite values"
    assert matrix.shape == (table.height, len(numeric_names) + len(category_names)), "output shape mismatch"
    assert np.allclose(numeric.mean(axis=0), 0, atol=1e-9) and np.allclose(numeric.std(axis=0), 1), "not standardized"
    achieved = total_variance(weighted)
    assert abs(achieved / (achieved + numeric_variance) - a.category_share) < 1e-9, "category share not met"

    table.select("user_id", "single_review", "low_activity").hstack(scaled).write_parquet(
        feature_dir / f"{prefix}_numeric_scaled{suffix}.parquet"
    )
    sparse.save_npz(feature_dir / f"{prefix}_scaled{suffix}.npz", matrix)

    # Variance of the unweighted profile under both treatments, for comparison.
    plain = sparse.load_npz(feature_dir / f"{prefix}_categories.npz").tocsr().astype(np.float64)
    sqrt_profile = plain.copy()
    sqrt_profile.data = np.sqrt(sqrt_profile.data)
    variances = {"plain": total_variance(plain), "sqrt": total_variance(sqrt_profile)}

    report = {
        "history": a.history,
        "profile": a.profile,
        "breadth_in_matrix": not a.no_breadth,
        "checks_passed": True,
        "users": table.height,
        "matrix_shape": list(matrix.shape),
        "columns": numeric_names + category_names,
        "numeric_params": params,
        "category_share": a.category_share,
        "category_weight": weight,
        "variance": {
            "numeric_block": numeric_variance,
            "profile_unweighted": profile_variance,
            "profile_share_unweighted": profile_variance / (profile_variance + numeric_variance),
            "profile_unweighted_by_treatment": variances,
        },
        "category_weight_by_share": {
            str(s): category_weight(s, numeric_variance, profile_variance) for s in COMPARE_SHARES
        },
        "breadth": breadth_report(table),
        "numeric_distributions": {c: column_report(numeric[:, i]) for i, c in enumerate(numeric_names)},
        "low_activity_mean_z": {
            c: float(scaled.filter(table["low_activity"])[c].mean()) for c in numeric_names
        },
    }
    report_path = a.out_dir / f"{a.category}_13_user_scaling_{a.history}{suffix}.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "columns"}, indent=2))
    print(f"report written to {report_path}")


if __name__ == "__main__":
    main()
