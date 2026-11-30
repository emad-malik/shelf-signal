#!/usr/bin/env python3
"""Step 3, A3 (items): group rare categories and one-hot encode them.

Reads the A1 table for one history window. Category groups are learned from
items with history in that window, then applied to every item. Each window is
fitted on its own. Numeric features are left for A4 (scaling).

Writes, under data/processed/features/<history>/:
    <category>_items_encoded.parquet   one row per item with its two groups
    <category>_items_categories.npz    sparse one-hot matrix, same row order
and a JSON note with the column names, the value-to-group mapping and checks.

    python scripts/09_item_encode.py --history train
    python scripts/09_item_encode.py --history train_valid
"""
import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl
from scipy import sparse

WINDOWS = ["train", "train_valid"]
MIN_GROUP_ITEMS = 100
OTHER = "(other)"


def fit_groups(fit_items, min_items):
    """Learn {raw value: group} for both levels from the fitting items only."""
    sizes = fit_items.group_by("cat_l2", "cat_l3").len()

    l2_sizes = sizes.group_by("cat_l2").agg(pl.col("len").sum())
    kept_l2 = set(l2_sizes.filter(pl.col("len") >= min_items)["cat_l2"])
    l2_map = {v: v for v in kept_l2}

    # A level-3 path is never larger than its level 2, so a kept path always
    # has a kept parent.
    l3_map, rare_by_parent = {}, {}
    for l2, l3, n in sizes.iter_rows():
        if n >= min_items:
            l3_map[l3] = l3
        elif l2 in kept_l2:
            rare_by_parent.setdefault(l2, []).append((l3, n))
    parent_other = set()
    for l2, paths in rare_by_parent.items():
        if sum(n for _, n in paths) >= min_items:
            parent_other.add(l2)
            l3_map.update({l3: f"{l2} > {OTHER}" for l3, _ in paths})
    return {"l2": l2_map, "l3": l3_map, "l3_parent_other": sorted(parent_other)}


def apply_groups(table, groups):
    """Values not in the mapping (rare, or unseen while fitting) go to the
    parent's other bucket if it has one, else to the global one."""
    l3_fallback = (
        pl.when(pl.col("cat_l2").is_in(groups["l3_parent_other"]))
        .then(pl.col("cat_l2") + pl.lit(f" > {OTHER}"))
        .otherwise(pl.lit(OTHER))
    )
    return table.with_columns(
        group_l2=pl.col("cat_l2").replace_strict(groups["l2"], default=OTHER, return_dtype=pl.String),
        group_l3=pl.coalesce(
            pl.col("cat_l3").replace_strict(groups["l3"], default=None, return_dtype=pl.String),
            l3_fallback,
        ),
    )


def one_hot(table, fit_items):
    """Columns come from the groups present in the fitting items, plus the
    global other bucket at each level, so every item can be encoded."""
    blocks, names = [], []
    for level in ["l2", "l3"]:
        column = f"group_{level}"
        vocab = sorted(set(fit_items[column]) | {OTHER})
        codes = table[column].replace_strict(
            {v: i for i, v in enumerate(vocab)}, return_dtype=pl.Int32
        ).to_numpy()
        rows = np.arange(table.height)
        blocks.append(
            sparse.csr_matrix(
                (np.ones(table.height, dtype=np.float32), (rows, codes)),
                shape=(table.height, len(vocab)),
            )
        )
        names += [f"{level}={v}" for v in vocab]
    return sparse.hstack(blocks, format="csr"), names


def check(matrix, names, table, min_items):
    assert matrix.shape == (table.height, len(names)), "matrix shape mismatch"
    for level in ["l2", "l3"]:
        block = matrix[:, [i for i, n in enumerate(names) if n.startswith(f"{level}=")]]
        assert (np.asarray(block.sum(axis=1)).ravel() == 1).all(), f"{level}: not exactly one group per item"
    assert np.isfinite(matrix.data).all(), "non-finite values"
    fitted = np.asarray(matrix[np.flatnonzero(table["in_history"].to_numpy())].sum(axis=0)).ravel()
    small = [n for n, c in zip(names, fitted) if c < min_items and not n.endswith(f"={OTHER}")]
    assert not small, f"groups below {min_items} history items: {small}"
    return {n: int(c) for n, c in zip(names, fitted)}


def level_report(table, names, level):
    column = f"group_{level}"
    in_history = table.filter("in_history")
    is_other = pl.col(column).str.ends_with(OTHER)
    return {
        "columns": sum(n.startswith(f"{level}=") for n in names),
        "parent_other_columns": sum(
            n.startswith(f"{level}=") and n.endswith(f" > {OTHER}") for n in names
        ),
        "history_items_in_global_other": in_history.filter(pl.col(column) == OTHER).height,
        "history_items_in_any_other_share": in_history.select(is_other.mean()).item(),
        "all_items_in_global_other": table.filter(pl.col(column) == OTHER).height,
    }


def main():
    root = Path(__file__).resolve().parents[1]
    p = argparse.ArgumentParser()
    p.add_argument("--history", choices=WINDOWS, required=True)
    p.add_argument("--category", default="Electronics")
    p.add_argument("--data-dir", type=Path, default=root / "data")
    p.add_argument("--out-dir", type=Path, default=root / "results" / "preprocessing")
    p.add_argument("--min-group-items", type=int, default=MIN_GROUP_ITEMS)
    a = p.parse_args()
    if a.min_group_items < 1:
        p.error("--min-group-items must be at least 1")

    feature_dir = a.data_dir / "processed" / "features" / a.history
    table = pl.read_parquet(feature_dir / f"{a.category}_items_raw.parquet")

    groups = fit_groups(table.filter("in_history"), a.min_group_items)
    table = apply_groups(table, groups)
    fit_items = table.filter("in_history")
    matrix, names = one_hot(table, fit_items)
    column_counts = check(matrix, names, table, a.min_group_items)

    table.select("parent_asin", "in_history", "group_l2", "group_l3").write_parquet(
        feature_dir / f"{a.category}_items_encoded.parquet"
    )
    sparse.save_npz(feature_dir / f"{a.category}_items_categories.npz", matrix)

    # Identical columns are redundant (the same group at both levels).
    dense_cols = matrix.tocsc()
    seen, duplicates = {}, []
    for i, name in enumerate(names):
        key = dense_cols[:, i].indices.tobytes()
        if not key:
            continue
        if key in seen:
            duplicates.append([seen[key], name])
        else:
            seen[key] = name

    report = {
        "history": a.history,
        "checks_passed": True,
        "min_group_items": a.min_group_items,
        "fitted_on_items": fit_items.height,
        "encoded_items": table.height,
        "matrix_shape": list(matrix.shape),
        "levels": {level: level_report(table, names, level) for level in ["l2", "l3"]},
        "identical_column_pairs": duplicates,
        "history_items_per_column": column_counts,
        "mapping": {
            "l2": dict(sorted(groups["l2"].items())),
            "l3": dict(sorted(groups["l3"].items())),
            "l3_parent_other": groups["l3_parent_other"],
        },
    }
    a.out_dir.mkdir(parents=True, exist_ok=True)
    report_path = a.out_dir / f"{a.category}_09_item_encoding_{a.history}.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    shown = {k: v for k, v in report.items() if k not in ("mapping", "history_items_per_column")}
    print(json.dumps(shown, indent=2))
    print("global other, history items:", {n: c for n, c in column_counts.items() if n.endswith(f"={OTHER}")})
    print(f"report written to {report_path}")


if __name__ == "__main__":
    main()
