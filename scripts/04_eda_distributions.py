#!/usr/bin/env python3
"""Step 2, EDA task 2: distributions.

Rating skew, interactions per user and per item (long tail), and the share of
users with a single train review. Read-only on the data; writes a JSON report
and three charts.

    python scripts/04_eda_distributions.py
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import polars as pl
from matplotlib.ticker import FuncFormatter, PercentFormatter

SPLITS = ["train", "valid", "test"]
QUANTILES = [0.10, 0.25, 0.50, 0.75, 0.90, 0.99]
# Chart colors: one series, so one hue; text and grid stay neutral.
BLUE, SURFACE, INK, MUTED, GRID = "#2a78d6", "#fcfcfb", "#0b0b0b", "#52514e", "#e5e4e0"
COUNT = FuncFormatter(lambda v, _: f"{v:,.0f}")


def rating_stats(df):
    counts = dict(df.group_by("rating").len().iter_rows())
    n = df.height
    return {
        "rows": n,
        "counts": {str(r): counts.get(r, 0) for r in range(1, 6)},
        "share": {str(r): counts.get(r, 0) / n for r in range(1, 6)},
        "share_5_star": counts.get(5, 0) / n,
        "share_4_or_5": (counts.get(4, 0) + counts.get(5, 0)) / n,
        "mean": df["rating"].mean(),
    }


def activity_stats(counts):
    """counts: one value per user (or item) = its number of interactions."""
    ordered = counts.sort(descending=True)
    n, total = len(ordered), ordered.sum()
    return {
        "entities": n,
        "interactions": total,
        "mean": counts.mean(),
        "max": counts.max(),
        "quantiles": {str(q): counts.quantile(q, interpolation="linear") for q in QUANTILES},
        "share_of_entities_with": {
            "exactly_1": (counts == 1).sum() / n,
            "2_or_fewer": (counts <= 2).sum() / n,
            "5_or_more": (counts >= 5).sum() / n,
            "10_or_more": (counts >= 10).sum() / n,
        },
        "share_of_interactions_held_by_top": {
            f"{pct}%": ordered.head(max(1, round(n * pct / 100))).sum() / total for pct in [1, 10, 20]
        },
    }


def style(ax, title):
    ax.set_title(title, loc="left", color=INK, fontsize=11)
    ax.set_facecolor(SURFACE)
    ax.tick_params(colors=MUTED, labelsize=9, length=0)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side, spine in ax.spines.items():
        spine.set_visible(side == "bottom")
        spine.set_color(GRID)


def save(fig, path):
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)
    print(f"chart written to {path}")


def plot_ratings(ratings, path):
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), sharey=True, layout="constrained")
    for ax, s in zip(axes, SPLITS):
        shares = [ratings[s]["share"][str(r)] for r in range(1, 6)]
        bars = ax.bar(range(1, 6), shares, width=0.7, color=BLUE)
        ax.bar_label(bars, labels=[f"{v:.1%}" for v in shares], color=INK, fontsize=9, padding=2)
        style(ax, f"{s} ({ratings[s]['rows']:,} reviews)")
        ax.set_xlabel("Star rating", color=MUTED)
        ax.set_ylim(0, 0.75)
        ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    axes[0].set_ylabel("Share of reviews in the split", color=MUTED)
    fig.suptitle("Ratings are heavily skewed to 5 stars in every split", color=INK)
    save(fig, path)


def plot_long_tail(counts, entity, path):
    """Log-log CCDF: share of entities with at least k train reviews."""
    freq = counts.value_counts().sort(counts.name)
    k = freq[counts.name].to_list()
    at_least = (freq["count"].reverse().cum_sum().reverse() / len(counts)).to_list()
    fig, ax = plt.subplots(figsize=(7, 4.4), layout="constrained")
    ax.step(k, at_least, where="pre", color=BLUE, linewidth=2)
    ax.set_xscale("log")
    ax.set_yscale("log")
    style(ax, f"Train reviews per {entity}: long tail ({len(counts):,} {entity}s)")
    ax.set_xlabel("k = number of train reviews (log scale)", color=MUTED)
    ax.set_ylabel(f"Share of {entity}s with at least k (log scale)", color=MUTED)
    ax.xaxis.set_major_formatter(COUNT)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v * 100:g}%"))
    save(fig, path)


def main():
    root = Path(__file__).resolve().parents[1]
    p = argparse.ArgumentParser()
    p.add_argument("--category", default="Electronics")
    p.add_argument("--data-dir", type=Path, default=root / "data")
    p.add_argument("--out-dir", type=Path, default=root / "results" / "eda")
    a = p.parse_args()

    prefix = a.data_dir / "processed" / f"{a.category}_sample"
    frames = {s: pl.read_parquet(f"{prefix}_{s}.parquet", columns=["user_id", "parent_asin", "rating"]) for s in SPLITS}
    everything = pl.concat(list(frames.values()))
    train = frames["train"]

    ratings = {s: rating_stats(df) for s, df in frames.items()}
    ratings["all"] = rating_stats(everything)

    per = {}
    for name, col in [("user", "user_id"), ("item", "parent_asin")]:
        for scope, df in [("train", train), ("all_splits", everything)]:
            per[name, scope] = df.group_by(col).len(name="reviews")["reviews"]

    items_total = everything["parent_asin"].n_unique()
    items_in_train = train["parent_asin"].n_unique()
    users_total = everything["user_id"].n_unique()
    users_in_train = train["user_id"].n_unique()

    report = {
        "ratings": ratings,
        "per_user": {s: activity_stats(per["user", s]) for s in ["train", "all_splits"]},
        "per_item": {s: activity_stats(per["item", s]) for s in ["train", "all_splits"]},
        "coverage": {
            "users_total": users_total,
            "users_without_train_reviews": users_total - users_in_train,
            "items_total": items_total,
            "items_without_train_reviews": items_total - items_in_train,
        },
        "single_train_review_user_share": (per["user", "train"] == 1).sum() / users_in_train,
        "train_interactions_on_items_with_2plus_train_reviews": per["item", "train"].filter(per["item", "train"] >= 2).sum()
        / train.height,
    }

    a.out_dir.mkdir(parents=True, exist_ok=True)
    stem = a.out_dir / f"{a.category}_02"
    out = Path(f"{stem}_distributions.json")
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"report written to {out}")

    plot_ratings(ratings, f"{stem}_ratings_by_split.png")
    for name in ["user", "item"]:
        plot_long_tail(per[name, "train"], name, f"{stem}_reviews_per_{name}.png")


if __name__ == "__main__":
    main()
