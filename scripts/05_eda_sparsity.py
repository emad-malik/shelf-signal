#!/usr/bin/env python3
"""Step 2, EDA task 3: sparsity.

User-item matrix density, the item popularity curve, and how much users (and
items) overlap in train. Read-only on the data; writes a JSON report and one
chart.

    python scripts/05_eda_sparsity.py
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import polars as pl
from matplotlib.ticker import PercentFormatter

SPLITS = ["train", "valid", "test"]
BLUE, SURFACE, INK, MUTED, GRID = "#2a78d6", "#fcfcfb", "#0b0b0b", "#52514e", "#e5e4e0"


def density(df):
    users, items = df["user_id"].n_unique(), df["parent_asin"].n_unique()
    value = df.height / (users * items)
    return {
        "users": users,
        "items": items,
        "interactions": df.height,
        "density": value,
        "density_percent": value * 100,
        "sparsity_percent": (1 - value) * 100,
    }


def popularity(item_counts):
    """item_counts: reviews per item. Returns the report and the curve points."""
    ordered = item_counts.sort(descending=True)
    n = len(ordered)
    cum = ordered.cum_sum() / ordered.sum()
    report = {
        "items": n,
        "share_of_interactions_held_by_top": {
            f"{p}%": cum[max(1, round(n * p / 100)) - 1] for p in [1, 5, 10, 20, 50]
        },
        "items_needed_to_cover": {},
    }
    for target in [0.25, 0.5, 0.8]:
        k = int((cum < target).sum()) + 1
        report["items_needed_to_cover"][f"{target:.0%}"] = {"items": k, "share_of_items": k / n}
    x = [0.0] + [(i + 1) / n for i in range(n)]
    return report, x, [0.0] + cum.to_list()


def overlap(train, entity, via):
    """Two entities are neighbors if they share at least m `via` values
    (users sharing items, or items sharing users). Entities with no neighbor
    count as zero."""
    ids = train.select(
        e=pl.col(entity).rank("dense"),
        v=pl.col(via).rank("dense"),
    )
    total = ids["e"].n_unique()
    pairs = (
        ids.lazy()
        .join(ids.lazy(), on="v", suffix="_other")
        .filter(pl.col("e") < pl.col("e_other"))
        .group_by("e", "e_other")
        .agg(shared=pl.len())
        .collect(engine="streaming")
    )
    out = {"entities": total, "possible_pairs": total * (total - 1) // 2, "by_min_shared": {}}
    for m in [1, 2, 3, 5]:
        kept = pairs.filter(pl.col("shared") >= m)
        degree = pl.concat([kept["e"], kept["e_other"].alias("e")]).value_counts()["count"]
        full = pl.concat([degree, pl.zeros(total - len(degree), dtype=degree.dtype, eager=True)])
        out["by_min_shared"][str(m)] = {
            "pairs": kept.height,
            "share_of_possible_pairs": kept.height / out["possible_pairs"],
            "share_with_at_least_1_neighbor": len(degree) / total,
            "share_with_at_least_10_neighbors": (full >= 10).sum() / total,
            "median_neighbors": full.median(),
        }
    return out


def users_on_shared_items(train):
    """Per user: train reviews on items that some other user also reviewed."""
    per_user = train.with_columns(shared=pl.len().over("parent_asin") >= 2).group_by("user_id").agg(
        pl.col("shared").sum()
    )["shared"]
    return {
        "median": per_user.median(),
        "share_of_users_with": {
            "0": (per_user == 0).sum() / len(per_user),
            **{f"{k}_or_more": (per_user >= k).sum() / len(per_user) for k in [1, 2, 3, 5]},
        },
    }


def plot_popularity(x, y, report, n_items, path):
    fig, ax = plt.subplots(figsize=(7, 4.6), layout="constrained")
    ax.plot(x, y, color=BLUE, linewidth=2)
    for p in [1, 10, 20]:
        share = report["share_of_interactions_held_by_top"][f"{p}%"]
        ax.plot(p / 100, share, "o", color=BLUE, markersize=8, markeredgecolor=SURFACE, markeredgewidth=2)
        ax.annotate(
            f"top {p}% of items: {share:.0%} of reviews",
            (p / 100, share), xytext=(10, -4), textcoords="offset points", color=INK, fontsize=9, va="top",
        )
    ax.set_title(f"Item popularity in train ({n_items:,} items)", loc="left", color=INK, fontsize=11)
    ax.set_xlabel("Share of items, most reviewed first", color=MUTED)
    ax.set_ylabel("Cumulative share of train reviews", color=MUTED)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    for axis in [ax.xaxis, ax.yaxis]:
        axis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set_facecolor(SURFACE)
    ax.tick_params(colors=MUTED, labelsize=9, length=0)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side, spine in ax.spines.items():
        spine.set_visible(side == "bottom")
        spine.set_color(GRID)
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)
    print(f"chart written to {path}")


def main():
    root = Path(__file__).resolve().parents[1]
    p = argparse.ArgumentParser()
    p.add_argument("--category", default="Electronics")
    p.add_argument("--data-dir", type=Path, default=root / "data")
    p.add_argument("--out-dir", type=Path, default=root / "results" / "eda")
    a = p.parse_args()

    prefix = a.data_dir / "processed" / f"{a.category}_sample"
    frames = {s: pl.read_parquet(f"{prefix}_{s}.parquet", columns=["user_id", "parent_asin"]) for s in SPLITS}
    train = frames["train"]

    pop, x, y = popularity(train.group_by("parent_asin").len()["len"])
    report = {
        "density": {"train": density(train), "all_splits": density(pl.concat(list(frames.values())))},
        "item_popularity_train": pop,
        "user_reviews_on_shared_items_train": users_on_shared_items(train),
        "user_overlap_train": overlap(train, "user_id", "parent_asin"),
        "item_overlap_train": overlap(train, "parent_asin", "user_id"),
    }

    a.out_dir.mkdir(parents=True, exist_ok=True)
    stem = a.out_dir / f"{a.category}_03"
    out = Path(f"{stem}_sparsity.json")
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"report written to {out}")
    plot_popularity(x, y, pop, pop["items"], f"{stem}_item_popularity.png")


if __name__ == "__main__":
    main()
