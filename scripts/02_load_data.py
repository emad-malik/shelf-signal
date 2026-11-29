#!/usr/bin/env python3
"""Step 2, loading: one-time typed conversion of the sample with Polars.

Input is the Step 1 output (the sample drawn from the three split CSVs, plus
metadata for the sampled items). Writes one typed Parquet file per split and
one for items. No rows are cleaned, filtered or re-split.

    .venv/bin/python scripts/02_load_data.py
"""
import argparse
from pathlib import Path

import polars as pl

SPLITS = ["train", "valid", "test"]


def type_interactions(lf):
    return lf.select(
        pl.col("user_id").cast(pl.Categorical),
        pl.col("parent_asin").cast(pl.Categorical),
        pl.col("rating").cast(pl.Int8),
        "timestamp",  # raw milliseconds, kept for exact cutoff comparisons
        pl.from_epoch("timestamp", time_unit="ms").alias("datetime"),
        "split",
    )


def type_items(lf):
    """price_status: 'parsed', 'missing' (null in source) or 'unparseable'
    (e.g. a dash or 'from 55.99'). The raw string is kept as price_raw."""
    price = pl.col("price").str.strip_chars().cast(pl.Float64, strict=False)
    return lf.select(
        pl.col("parent_asin").cast(pl.Categorical),
        "title",
        pl.col("main_category").cast(pl.Categorical),
        "categories",
        pl.col("price").alias("price_raw"),
        price.alias("price"),
        pl.when(pl.col("price").is_null())
        .then(pl.lit("missing"))
        .when(price.is_null())
        .then(pl.lit("unparseable"))
        .otherwise(pl.lit("parsed"))
        .cast(pl.Enum(["parsed", "missing", "unparseable"]))
        .alias("price_status"),
    )


def main():
    root = Path(__file__).resolve().parents[1]
    p = argparse.ArgumentParser()
    p.add_argument("--category", default="Electronics")
    p.add_argument("--data-dir", type=Path, default=root / "data")
    a = p.parse_args()

    out_dir = a.data_dir / "processed"
    prefix = f"{a.category}_sample"
    interactions = pl.scan_parquet(out_dir / f"{prefix}_interactions.parquet")

    # A float to int cast truncates silently, so check the ratings first.
    bad = (
        interactions.filter(~pl.col("rating").is_in([1.0, 2.0, 3.0, 4.0, 5.0]) | pl.col("rating").is_null())
        .select(pl.len())
        .collect()
        .item()
    )
    if bad:
        raise ValueError(f"{bad:,} ratings are not whole numbers from 1 to 5")

    typed = type_interactions(interactions)
    for s in SPLITS:
        path = out_dir / f"{prefix}_{s}.parquet"
        typed.filter(pl.col("split") == s).drop("split").sink_parquet(path)
        n = pl.scan_parquet(path).select(pl.len()).collect().item()
        print(f"{path.name}: {n:,} rows")

    path = out_dir / f"{prefix}_items_typed.parquet"
    type_items(pl.scan_parquet(out_dir / f"{prefix}_items.parquet")).sink_parquet(path)
    items = pl.read_parquet(path)
    print(f"{path.name}: {items.height:,} rows")
    print(items["price_status"].value_counts().sort("price_status"))


if __name__ == "__main__":
    main()
