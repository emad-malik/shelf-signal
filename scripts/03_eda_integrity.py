#!/usr/bin/env python3
"""Step 2, EDA task 1: integrity checks on the typed Parquet files.

Checks row counts against Step 1, nulls in key columns, duplicate user-item
pairs, and that the t_1 / t_2 cutoffs separate the splits. Read-only on the
data; writes a JSON report and exits with status 1 if any check fails.

    .venv/bin/python scripts/03_eda_integrity.py
"""
import argparse
import json
import sys
from pathlib import Path

import polars as pl

SPLITS = ["train", "valid", "test"]
EXPECTED_ROWS = {"train": 676_272, "valid": 158_700, "test": 155_057}  # Step 1 record
T1 = 1_628_643_414_042
T2 = 1_658_002_729_837
# [lower, upper) in ms. A row exactly on a cutoff is counted separately below.
BOUNDS = {"train": (None, T1), "valid": (T1, T2), "test": (T2, None)}
KEY_COLS = ["user_id", "parent_asin", "rating", "timestamp"]


def main():
    root = Path(__file__).resolve().parents[1]
    p = argparse.ArgumentParser()
    p.add_argument("--category", default="Electronics")
    p.add_argument("--data-dir", type=Path, default=root / "data")
    p.add_argument("--out-dir", type=Path, default=root / "results" / "eda")
    a = p.parse_args()

    prefix = a.data_dir / "processed" / f"{a.category}_sample"
    frames = {s: pl.scan_parquet(f"{prefix}_{s}.parquet") for s in SPLITS}
    items = pl.scan_parquet(f"{prefix}_items_typed.parquet")
    checks = {}

    rows = {s: lf.select(pl.len()).collect().item() for s, lf in frames.items()}
    checks["row_counts"] = {"passed": rows == EXPECTED_ROWS, "found": rows, "expected": EXPECTED_ROWS}

    # Null count per key column; for string-like IDs, blank values count too.
    def missing(lf, cols, id_cols):
        exprs = [
            (
                pl.col(c).is_null() | (pl.col(c).cast(pl.String).str.strip_chars() == "")
                if c in id_cols
                else pl.col(c).is_null()
            )
            .sum()
            .alias(c)
            for c in cols
        ]
        return lf.select(exprs).collect().row(0, named=True)

    nulls = {s: missing(lf, KEY_COLS, ["user_id", "parent_asin"]) for s, lf in frames.items()}
    nulls["items"] = missing(items, ["parent_asin"], ["parent_asin"])
    checks["null_or_blank_keys"] = {
        "passed": all(n == 0 for per_file in nulls.values() for n in per_file.values()),
        "found": nulls,
    }

    # Extra rows beyond the first for each (user, item) pair.
    def extra_rows(lf):
        total, unique = pl.collect_all(
            [lf.select(pl.len()), lf.select("user_id", "parent_asin").unique().select(pl.len())]
        )
        return total.item() - unique.item()

    dups = {s: extra_rows(lf) for s, lf in frames.items()}
    dups["across_all_splits"] = extra_rows(pl.concat(list(frames.values())))
    checks["duplicate_user_item_pairs"] = {"passed": all(n == 0 for n in dups.values()), "found": dups}

    cutoffs = {}
    for s, lf in frames.items():
        low, high = BOUNDS[s]
        ts = pl.col("timestamp")
        outside = pl.lit(False)
        if low is not None:
            outside = outside | (ts < low)
        if high is not None:
            outside = outside | (ts >= high)
        cutoffs[s] = lf.select(
            ts.min().alias("min_ms"),
            ts.max().alias("max_ms"),
            pl.col("datetime").min().dt.to_string().alias("min_utc"),
            pl.col("datetime").max().dt.to_string().alias("max_utc"),
            outside.sum().alias("rows_outside_window"),
            ts.is_in([T1, T2]).sum().alias("rows_exactly_on_a_cutoff"),
        ).collect().row(0, named=True)
    ordered = (
        cutoffs["train"]["max_ms"] < cutoffs["valid"]["min_ms"]
        and cutoffs["valid"]["max_ms"] < cutoffs["test"]["min_ms"]
    )
    checks["time_cutoffs"] = {
        "passed": ordered and all(c["rows_outside_window"] == 0 for c in cutoffs.values()),
        "t1_ms": T1,
        "t2_ms": T2,
        "splits_do_not_overlap": ordered,
        "found": cutoffs,
    }

    report = {"all_passed": all(c["passed"] for c in checks.values()), "checks": checks}
    a.out_dir.mkdir(parents=True, exist_ok=True)
    out = a.out_dir / f"{a.category}_01_integrity.json"
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"report written to {out}")
    sys.exit(0 if report["all_passed"] else 1)


if __name__ == "__main__":
    main()
