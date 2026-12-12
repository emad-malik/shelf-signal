#!/usr/bin/env python3
"""Draw clear GMM-only views from existing train results; never refits a model.

Example: py -3.12 scripts/30_gmm_cluster_view.py --config gmm_k10_diag --seed 0
Writes only to results/clustering/train/gmm_analysis/figures/.
All figures use concise, readable labels; retain essential population, measure,
and colour definitions. Do not place internal file references in figure text.
"""
import argparse
import csv
import importlib.util
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import clustercommon as C

ROOT = Path(__file__).resolve().parents[1]
COMPARE = ROOT / "results/clustering/train/comparison"
OUT = ROOT / "results/clustering/train/gmm_analysis/figures"
BLUE, GREY = "#257de0", "#d9d9d9"
PROFILE = [
    ("n_reviews_median", "Median\nreviews", "{:.0f}"),
    ("rating_mean_shrunk", "Shrunk\nrating", "{:.2f}"),
    ("positive_share", "Positive\nreviews", "{:.0%}"),
    ("l2_distinct", "Categories\nreviewed", "{:.1f}"),
    ("low_history_share", "At most\n2 reviews", "{:.0%}"),
]


def title(config, seed):
    _, k, covariance = config.split("_")
    cov = {"diag": "diagonal", "full": "full"}[covariance]
    return f"GMM: {k[1:]} components, {cov} covariance (seed {seed})"


def category_label(name):
    aliases = {
        "Computers & Accessories": "Computers & accessories",
        "Headphones, Earbuds & Accessories": "Headphones & earbuds",
        "Portable Audio & Video": "Portable audio & video",
        "Car & Vehicle Electronics": "Vehicle electronics",
        "Accessories & Supplies": "Accessories & supplies",
        "main:Amazon Devices": "Amazon Devices*",
        "main:All Electronics": "All Electronics*",
    }
    return aliases.get(name, name.replace("main:", "") + ("*" if name.startswith("main:") else ""))


def projection(ctx, labels, heading, path):
    n = len(labels)
    idx = np.random.default_rng(0).choice(n, min(20_000, n), replace=False)
    xy, sampled = ctx["X"][idx, :2], labels[idx]
    lo, hi = np.percentile(xy, (0.5, 99.5), axis=0)
    groups = np.unique(labels)
    fig, axes = plt.subplots(math.ceil(len(groups) / 5), min(5, len(groups)),
                             figsize=(13, 2.7 * math.ceil(len(groups) / 5)),
                             sharex=True, sharey=True, squeeze=False)
    for ax, g in zip(axes.flat, groups):
        ax.scatter(xy[:, 0], xy[:, 1], s=1, c=GREY, linewidths=0, rasterized=True)
        points = xy[sampled == g]
        ax.scatter(points[:, 0], points[:, 1], s=2, c=BLUE, linewidths=0, rasterized=True)
        ax.set_title(f"Component {g}  |  {(labels == g).mean():.1%}", fontsize=9)
        ax.set_xlim(lo[0], hi[0])
        ax.set_ylim(lo[1], hi[1])
    for ax in list(axes.flat)[len(groups):]:
        ax.axis("off")
    fig.suptitle(heading + "\nBlue: component   Grey: all users   Sample: 20,000", fontsize=11)
    fig.supxlabel("Principal component 1")
    fig.supylabel("Principal component 2")
    fig.tight_layout(rect=(0.02, 0.02, 1, .90))
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def profile(rows, heading, path):
    # Neutral background avoids implying unlike units can be compared by colour.
    values = [[fmt.format(row[key]) for key, _, fmt in PROFILE] for row in rows]
    fig, ax = plt.subplots(figsize=(9, max(3.8, .45 * len(rows) + 1.8)))
    ax.axis("off")
    table = ax.table(cellText=values, rowLabels=[f"Component {r['label']} ({r['share']:.1%})" for r in rows],
                     colLabels=[label for _, label, _ in PROFILE], cellLoc="center", loc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.6)
    fig.suptitle(heading + "\nReview history by component", fontsize=11)
    fig.text(.02, .02, "Rating is shrunk; category count is the mean per user.", fontsize=9)
    fig.tight_layout(rect=(.12, .08, 1, .88))
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def categories(rows, catrows, heading, path):
    groups = [r["label"] for r in rows]
    names = list(dict.fromkeys(r["category"] for r in catrows))
    lookup = {(int(r["group"]), r["category"]): r for r in catrows}
    # Top three by share per component, ordered by the population's share.
    chosen = set()
    for g in groups:
        chosen.update(sorted(names, key=lambda c: float(lookup[g, c]["share"]), reverse=True)[:3])
    chosen = sorted(chosen, key=lambda c: -float(lookup[groups[0], c]["population_share"]))[:12]
    shares = np.array([[float(lookup[g, c]["share"]) for c in chosen] for g in groups])
    fig, ax = plt.subplots(figsize=(max(9, 1.2 * len(chosen) + 2), max(4, .45 * len(groups) + 2.8)))
    heat = ax.imshow(shares, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    for i in range(len(groups)):
        for j in range(len(chosen)):
            ax.text(j, i, f"{shares[i, j]:.0%}", ha="center", va="center", fontsize=8,
                    color="white" if shares[i, j] > .55 else "#222222")
    ax.set_xticks(range(len(chosen)), [category_label(c) for c in chosen], rotation=35, ha="right", fontsize=8)
    ax.set_yticks(range(len(groups)), [f"Component {g}" for g in groups], fontsize=9)
    ax.set_title(heading + "\nAverage share of each user's reviews", fontsize=11, pad=12)
    fig.colorbar(heat, ax=ax, label="Review share", fraction=.025, pad=.02)
    if any(c.startswith("main:") for c in chosen):
        fig.text(.02, .01, "* Main-category label used when detailed taxonomy is unavailable.", fontsize=8)
    fig.tight_layout(rect=(0, .04, 1, 1))
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", choices=[f"gmm_k{k}_{cov}" for k in (5, 10) for cov in ("diag", "full")],
                   default="gmm_k10_diag")
    p.add_argument("--seed", type=int, choices=(0, 1, 2), default=0)
    args = p.parse_args()
    name = f"{args.config}__s{args.seed}"
    report = json.loads((COMPARE / "comparison.json").read_text(encoding="utf-8"))
    rows = sorted(report["profiles"][name], key=lambda r: r["label"])
    with (COMPARE / "category_shares_l2.csv").open(encoding="utf-8", newline="") as f:
        catrows = [r for r in csv.DictReader(f) if r["set"] == name]
    if not catrows:
        raise ValueError(f"No saved category shares for {name}")
    spec = importlib.util.spec_from_file_location("cluster_comparison", ROOT / "scripts/29_cluster_comparison.py")
    comparison = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(comparison)
    ctx = comparison.load_context("train")
    labels = C.load_labels(C.label_dir("train") / f"{name}.parquet", ctx["n"])
    if len(rows) != len(np.unique(labels)):
        raise ValueError("Saved profiles and labels have different component counts")
    OUT.mkdir(parents=True, exist_ok=True)
    heading = title(args.config, args.seed)
    projection(ctx, labels, heading, OUT / f"{name}_projection.png")
    profile(rows, heading, OUT / f"{name}_profile.png")
    categories(rows, catrows, heading, OUT / f"{name}_categories.png")
    print(f"GMM figures saved to {OUT}")


if __name__ == "__main__":
    main()
