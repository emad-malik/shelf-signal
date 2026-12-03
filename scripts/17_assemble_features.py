#!/usr/bin/env python3
"""Step 3, A6: assemble the final item and user feature files for one window.

Joins what A1 to A5 saved, without recomputing anything:
  raw columns for inspection (A1/A2), the category groups (A3, items), the
  standardized numeric values with a z_ prefix (A4), and the first --components
  PCA scores (A5). The unreduced matrices stay in their own files (*_scaled.npz).

Writes, under data/processed/features/<history>/:
    <category>_items_features.parquet
    <category>_users_features.parquet
and a JSON note recording the settings and fitted values behind them.

    python scripts/17_assemble_features.py --history train
    python scripts/17_assemble_features.py --history train_valid
"""
import argparse
import json
from pathlib import Path

import polars as pl

WINDOWS = ["train", "train_valid"]
DEFAULT_COMPONENTS = 20


def read_note(out_dir, name):
    return json.loads((out_dir / name).read_text(encoding="utf-8"))


def pcs(frame, n):
    cols = [c for c in frame.columns if c.startswith("pc")]
    assert len(cols) >= n, f"only {len(cols)} saved components"
    return frame.select(cols[:n])


def assemble_items(d, cat, n):
    raw = pl.read_parquet(d / f"{cat}_items_raw.parquet").drop("title")
    groups = pl.read_parquet(d / f"{cat}_items_encoded.parquet").select("group_l2", "group_l3")
    ids = raw["parent_asin"].cast(pl.String)
    scaled = pl.read_parquet(d / f"{cat}_items_numeric_scaled.parquet")
    scores = pl.read_parquet(d / f"{cat}_items_pca.parquet")
    for name, frame in {"encoded": pl.read_parquet(d / f"{cat}_items_encoded.parquet"), "scaled": scaled, "pca": scores}.items():
        assert frame["parent_asin"].cast(pl.String).equals(ids), f"row order differs in {name}"
    z = scaled.drop("parent_asin", "in_history").rename(lambda c: f"z_{c}")
    table = raw.hstack(groups).hstack(z).hstack(pcs(scores, n))
    return table.with_columns(pl.col("parent_asin").cast(pl.String)), "parent_asin"


def assemble_users(d, cat, n):
    raw = pl.read_parquet(d / f"{cat}_users_raw.parquet")
    scaled = pl.read_parquet(d / f"{cat}_users_numeric_scaled.parquet")
    scores = pl.read_parquet(d / f"{cat}_users_pca.parquet")
    for name, frame in {"scaled": scaled, "pca": scores}.items():
        assert frame["user_id"].equals(raw["user_id"]), f"row order differs in {name}"
    assert scaled["low_activity"].equals(raw["low_activity"]) and scaled["single_review"].equals(raw["single_review"])
    z = scaled.drop("user_id", "single_review", "low_activity").rename(lambda c: f"z_{c}")
    return raw.hstack(z).hstack(pcs(scores, n)), "user_id"


def main():
    root = Path(__file__).resolve().parents[1]
    p = argparse.ArgumentParser()
    p.add_argument("--history", choices=WINDOWS, required=True)
    p.add_argument("--category", default="Electronics")
    p.add_argument("--data-dir", type=Path, default=root / "data")
    p.add_argument("--out-dir", type=Path, default=root / "results" / "preprocessing")
    p.add_argument("--components", type=int, default=DEFAULT_COMPONENTS)
    a = p.parse_args()
    h, cat = a.history, a.category
    d = a.data_dir / "processed" / "features" / h

    notes = {
        "item_features": read_note(a.out_dir, f"{cat}_08_item_features_{h}.json"),
        "item_encoding": read_note(a.out_dir, f"{cat}_09_item_encoding_{h}.json"),
        "item_scaling": read_note(a.out_dir, f"{cat}_10_item_scaling_{h}.json"),
        "item_pca": read_note(a.out_dir, f"{cat}_11_item_pca_{h}.json"),
        "user_features": read_note(a.out_dir, f"{cat}_12_user_features_{h}.json"),
        "user_scaling": read_note(a.out_dir, f"{cat}_13_user_scaling_{h}.json"),
        "user_pca": read_note(a.out_dir, f"{cat}_14_user_pca_{h}.json"),
    }
    assert notes["user_scaling"]["profile"] == "plain" and notes["user_pca"]["profile"] == "plain"

    report = {"history": h, "components": a.components, "files": {}}
    for entity, build in [("items", assemble_items), ("users", assemble_users)]:
        table, key = build(d, cat, a.components)
        z_cols = [c for c in table.columns if c.startswith("z_") or c.startswith("pc")]
        assert sum(table.select(z_cols).null_count().row(0)) == 0, f"nulls in {entity} scaled or reduced columns"
        assert table[key].n_unique() == table.height, f"duplicate {entity}"
        path = d / f"{cat}_{entity}_features.parquet"
        table.write_parquet(path)
        report["files"][entity] = {"path": str(path.relative_to(a.data_dir.parent)), "rows": table.height, "columns": table.columns}

    report["settings"] = {
        "history_window": h,
        "min_group_items": notes["item_encoding"]["min_group_items"],
        "item_rating_strength": notes["item_features"]["rating_strength"],
        "user_rating_strength": notes["user_features"]["rating_strength"],
        "low_activity_max_reviews": notes["user_features"]["low_activity_max_reviews"],
        "item_category_share": notes["item_scaling"]["category_share"],
        "item_category_weight": notes["item_scaling"]["category_weight"],
        "user_profile": notes["user_scaling"]["profile"],
        "user_category_share": notes["user_scaling"]["category_share"],
        "user_category_weight": notes["user_scaling"]["category_weight"],
        "user_breadth_in_matrix": notes["user_scaling"]["breadth_in_matrix"],
    }
    report["fitted_values"] = {
        "item_global_mean_rating": notes["item_features"]["global_mean_rating"],
        "item_numeric_scaling": notes["item_scaling"]["numeric_params"],
        "user_global_mean_rating": notes["user_features"]["global_mean_rating"],
        "user_numeric_scaling": notes["user_scaling"]["numeric_params"],
        "category_mapping": f"{cat}_09_item_encoding_{h}.json (mapping)",
    }
    report["variance_kept_by_components"] = {
        "items": notes["item_pca"]["cumulative_variance_by_components"].get(str(a.components)),
        "users": notes["user_pca"]["cumulative_variance_by_components"].get(str(a.components)),
    }
    report["unreduced_matrices"] = [
        f"{cat}_items_scaled.npz", f"{cat}_users_scaled.npz",
        f"{cat}_items_categories.npz", f"{cat}_users_categories.npz",
    ]
    report["pca_models"] = [f"{cat}_items_pca_model.npz", f"{cat}_users_pca_model.npz"]
    out = a.out_dir / f"{cat}_17_final_features_{h}.json"
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "files"}, indent=2))
    for entity, f in report["files"].items():
        print(f"{entity}: {f['rows']:,} rows x {len(f['columns'])} columns -> {f['path']}")
    print(f"note written to {out}")


if __name__ == "__main__":
    main()
