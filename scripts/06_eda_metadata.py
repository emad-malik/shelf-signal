#!/usr/bin/env python3
"""Step 2, EDA task 4: item metadata.

main_category and price distributions, price coverage and missingness, counted
per item and weighted by reviews. Read-only on the data; writes a JSON report
and two charts.

    python scripts/06_eda_metadata.py
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from matplotlib.ticker import FuncFormatter, PercentFormatter

SPLITS = ["train", "valid", "test"]
QUANTILES = [0.01, 0.10, 0.25, 0.50, 0.75, 0.90, 0.99]
BLUE, SURFACE, INK, MUTED, GRID = "#2a78d6", "#fcfcfb", "#0b0b0b", "#52514e", "#e5e4e0"
NO_CATEGORY = "(missing)"


def coverage(df):
    """df: one row per item, or one row per review joined to its item."""
    n = df.height
    status = dict(df.group_by(pl.col("price_status").cast(pl.String)).len().iter_rows())
    return {
        "rows": n,
        "price_status": {
            k: {"count": status.get(k, 0), "share": status.get(k, 0) / n}
            for k in ["parsed", "missing", "unparseable"]
        },
        "main_category_missing_share": (df["main_category"] == NO_CATEGORY).sum() / n,
        "categories_empty_share": (df["categories"].list.len().fill_null(0) == 0).sum() / n,
        "both_price_and_main_category_share": (
            df["price"].is_not_null() & (df["main_category"] != NO_CATEGORY)
        ).sum()
        / n,
    }


def price_stats(prices):
    prices = prices.drop_nulls()
    return {
        "count": len(prices),
        "min": prices.min(),
        "max": prices.max(),
        "mean": prices.mean(),
        "quantiles": {str(q): prices.quantile(q, interpolation="linear") for q in QUANTILES},
        "under_1_count": (prices < 1).sum(),
        "over_1000_count": (prices > 1000).sum(),
    }


def by_category(items, train_reviews):
    per_cat = items.group_by("main_category").agg(
        items=pl.len(),
        price_coverage=pl.col("price").is_not_null().mean(),
        median_price=pl.col("price").median(),
    )
    reviews = train_reviews.group_by("main_category").agg(train_reviews=pl.len())
    return (
        per_cat.join(reviews, on="main_category", how="left")
        .with_columns(
            pl.col("train_reviews").fill_null(0),
            item_share=pl.col("items") / items.height,
        )
        .with_columns(train_review_share=pl.col("train_reviews") / train_reviews.height)
        .sort("items", "main_category", descending=[True, False])
    )


def coverage_by_popularity(items, train):
    counts = train.group_by("parent_asin").len(name="n")
    bucket = (
        pl.when(pl.col("n") == 0).then(pl.lit("0"))
        .when(pl.col("n") == 1).then(pl.lit("1"))
        .when(pl.col("n") <= 4).then(pl.lit("2-4"))
        .when(pl.col("n") <= 19).then(pl.lit("5-19"))
        .otherwise(pl.lit("20+"))
    )
    table = (
        items.join(counts, on="parent_asin", how="left")
        .with_columns(pl.col("n").fill_null(0))
        .group_by(bucket.alias("train_reviews"))
        .agg(items=pl.len(), price_coverage=pl.col("price").is_not_null().mean())
    )
    rows = {r["train_reviews"]: r for r in table.to_dicts()}
    return [rows[k] for k in ["0", "1", "2-4", "5-19", "20+"] if k in rows]


def category_paths(items):
    """The `categories` list is a hierarchy: how deep, and how many values per level."""
    depth = items["categories"].list.len().fill_null(0)
    levels = {}
    for i in range(min(4, depth.max())):
        values = items["categories"].list.get(i, null_on_oob=True)
        levels[str(i + 1)] = {
            "items_with_level": values.len() - values.null_count(),
            "distinct_values": values.drop_nulls().n_unique(),
            "top_5": dict(values.drop_nulls().value_counts(sort=True).head(5).iter_rows()),
        }
    return {
        "depth_counts": {str(k): v for k, v in sorted(depth.value_counts().iter_rows())},
        "median_depth": depth.median(),
        "levels": levels,
    }


def style(ax, title, grid_axis):
    ax.set_title(title, loc="left", color=INK, fontsize=11)
    ax.set_facecolor(SURFACE)
    ax.tick_params(colors=MUTED, labelsize=9, length=0)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side, spine in ax.spines.items():
        spine.set_visible(side == ("left" if grid_axis == "x" else "bottom"))
        spine.set_color(GRID)


def save(fig, path):
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)
    print(f"chart written to {path}")


def plot_categories(table, path, top=12):
    """Largest categories by item count; the rest are folded into 'All others'."""
    head, rest = table.head(top), table.slice(top)
    names = head["main_category"].to_list() + [f"All others ({rest.height})"]
    panels = [
        ("Share of items", head["item_share"].to_list() + [rest["item_share"].sum()]),
        ("Share of train reviews", head["train_review_share"].to_list() + [rest["train_review_share"].sum()]),
    ]
    limit = max(max(v) for _, v in panels) * 1.18
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.2), sharey=True, layout="constrained")
    for ax, (title, values) in zip(axes, panels):
        bars = ax.barh(range(len(names)), values, height=0.65, color=BLUE)
        ax.bar_label(bars, labels=[f"{v:.1%}" for v in values], color=INK, fontsize=9, padding=3)
        style(ax, title, "x")
        ax.set_xlim(0, limit)
        ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    axes[0].set_yticks(range(len(names)), names)
    axes[0].invert_yaxis()
    fig.suptitle(f"main_category: top {top} by number of items", color=INK)
    save(fig, path)


def plot_prices(prices, n_items, path):
    values = prices.drop_nulls().to_numpy()
    edges = np.logspace(np.log10(values.min()), np.log10(values.max()), 61)
    fig, ax = plt.subplots(figsize=(8, 4.2), layout="constrained")
    ax.hist(values, bins=edges, color=BLUE, edgecolor=SURFACE, linewidth=0.8)
    ax.set_xscale("log")
    style(ax, f"Item prices: {len(values):,} of {n_items:,} items have one", "y")
    median = float(np.median(values))
    ax.axvline(median, color=INK, linewidth=1, linestyle="--")
    ax.annotate(f"median {median:,.2f}", (median, ax.get_ylim()[1]), xytext=(5, -4),
                textcoords="offset points", color=INK, fontsize=9, va="top")
    ax.set_xlabel("Price as listed in the metadata (log scale)", color=MUTED)
    ax.set_ylabel("Items", color=MUTED)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,g}"))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    save(fig, path)


def main():
    root = Path(__file__).resolve().parents[1]
    p = argparse.ArgumentParser()
    p.add_argument("--category", default="Electronics")
    p.add_argument("--data-dir", type=Path, default=root / "data")
    p.add_argument("--out-dir", type=Path, default=root / "results" / "eda")
    a = p.parse_args()

    prefix = a.data_dir / "processed" / f"{a.category}_sample"
    items = pl.read_parquet(f"{prefix}_items_typed.parquet").with_columns(
        # blank strings count as missing too
        main_category=pl.col("main_category").cast(pl.String).str.strip_chars().replace("", None).fill_null(NO_CATEGORY)
    )
    frames = {s: pl.read_parquet(f"{prefix}_{s}.parquet", columns=["parent_asin"]) for s in SPLITS}
    reviews = {s: df.join(items, on="parent_asin", how="left", validate="m:1") for s, df in frames.items()}
    for s, df in reviews.items():
        unmatched = df["price_status"].null_count()
        if unmatched:
            raise ValueError(f"{unmatched:,} {s} reviews have no item metadata row")

    train_items = items.join(frames["train"].unique(), on="parent_asin", how="semi")
    table = by_category(items, reviews["train"])

    report = {
        "coverage": {
            "all_items": coverage(items),
            "items_in_train": coverage(train_items),
            **{f"{s}_reviews": coverage(df) for s, df in reviews.items()},
        },
        "price": {
            "per_item": price_stats(items["price"]),
            "per_train_review": price_stats(reviews["train"]["price"]),
        },
        "price_coverage_by_item_train_reviews": coverage_by_popularity(items, frames["train"]),
        "main_category": {
            "distinct_excluding_missing": table.filter(pl.col("main_category") != NO_CATEGORY).height,
            "table": table.to_dicts(),
        },
        "categories_hierarchy": category_paths(items),
    }

    a.out_dir.mkdir(parents=True, exist_ok=True)
    stem = a.out_dir / f"{a.category}_04"
    out = Path(f"{stem}_metadata.json")
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "main_category"}, indent=1))
    with pl.Config(tbl_rows=50, tbl_cols=10, fmt_str_lengths=40):
        print(table)
    print(f"report written to {out}")
    plot_categories(table, f"{stem}_main_category.png")
    plot_prices(items["price"], items.height, f"{stem}_price.png")


if __name__ == "__main__":
    main()
