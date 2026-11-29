#!/usr/bin/env python3
"""Step 2, EDA task 5: coverage and leakage sanity.

How many valid/test targets are on items seen earlier, counted by reviews, by
unique items and by user. Flags evaluation risks; does not solve them.
Read-only on the data; writes a JSON report.

    python scripts/07_eda_coverage.py
"""
import argparse
import json
from pathlib import Path

import polars as pl

SPLITS = ["train", "valid", "test"]
STEP1 = {"valid": 69.3, "test": 45.7}  # percent of reviews on items seen in train
POSITIVE_MIN_RATING = 4


def coverage(target, history):
    """Share of target reviews (and unique target items) found in the history."""
    seen = history.group_by("parent_asin").len(name="history_reviews")
    joined = target.join(seen, on="parent_asin", how="left").with_columns(
        pl.col("history_reviews").fill_null(0)
    )

    def by_reviews(df):
        return {
            "reviews": df.height,
            **{
                f"share_on_items_with_{k}_plus_history_reviews": (df["history_reviews"] >= k).sum() / df.height
                for k in [1, 2, 5]
            },
        }

    unique = joined.unique("parent_asin")
    positives = joined.filter(pl.col("rating") >= POSITIVE_MIN_RATING)
    per_user = positives.group_by("user_id").agg(
        found=(pl.col("history_reviews") > 0).sum(), targets=pl.len()
    )
    return {
        "all_reviews": by_reviews(joined),
        "positive_reviews": by_reviews(positives),
        "unique_items": {
            "target_items": unique.height,
            "found_in_history": (unique["history_reviews"] > 0).sum(),
            "share_found": (unique["history_reviews"] > 0).mean(),
        },
        "users_with_a_positive_target": {
            "users": per_user.height,
            "share_with_no_positive_target_found": (per_user["found"] == 0).mean(),
            "share_with_some_but_not_all_found": (
                (per_user["found"] > 0) & (per_user["found"] < per_user["targets"])
            ).mean(),
            "share_with_all_found": (per_user["found"] == per_user["targets"]).mean(),
        },
    }


def user_coverage(frames):
    users = {s: set(frames[s]["user_id"].to_list()) for s in SPLITS}
    return {
        "users": {s: len(u) for s, u in users.items()},
        "valid_users_without_train_history": len(users["valid"] - users["train"]),
        "test_users_without_train_history": len(users["test"] - users["train"]),
        "users_in_valid_and_test": len(users["valid"] & users["test"]),
        "users_in_valid_only": len(users["valid"] - users["test"]),
        "users_in_test_only": len(users["test"] - users["valid"]),
    }


def main():
    root = Path(__file__).resolve().parents[1]
    p = argparse.ArgumentParser()
    p.add_argument("--category", default="Electronics")
    p.add_argument("--data-dir", type=Path, default=root / "data")
    p.add_argument("--out-dir", type=Path, default=root / "results" / "eda")
    a = p.parse_args()

    prefix = a.data_dir / "processed" / f"{a.category}_sample"
    frames = {
        s: pl.read_parquet(f"{prefix}_{s}.parquet", columns=["user_id", "parent_asin", "rating"])
        for s in SPLITS
    }
    train, valid, test = (frames[s] for s in SPLITS)

    report = {
        "positive_means_rating_at_least": POSITIVE_MIN_RATING,
        "valid_vs_train": coverage(valid, train),
        "test_vs_train": coverage(test, train),
        "test_vs_train_plus_valid": coverage(test, pl.concat([train, valid])),
        "users": user_coverage(frames),
    }
    found = {
        s: round(report[f"{s}_vs_train"]["all_reviews"]["share_on_items_with_1_plus_history_reviews"] * 100, 1)
        for s in STEP1
    }
    report["matches_step1"] = {"passed": found == STEP1, "found_percent": found, "expected_percent": STEP1}

    a.out_dir.mkdir(parents=True, exist_ok=True)
    out = a.out_dir / f"{a.category}_05_coverage.json"
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"report written to {out}")


if __name__ == "__main__":
    main()
