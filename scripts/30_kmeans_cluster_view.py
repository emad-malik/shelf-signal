#!/usr/bin/env python3
"""Plot saved train K-Means labels in the first two user PCA components.

Run: py -3.12 scripts/30_kmeans_cluster_view.py
Reads existing assignments; writes to results/clustering/train/comparison/figures/.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import clustercommon as C


def main():
    x, _, _ = C.load_user_pcs("train")
    labels = C.load_labels(C.label_dir("train") / "kmeans_k5__s0.parquet", len(x))
    groups = np.unique(labels)
    assert len(groups) == 5 and (groups >= 0).all()
    rng = np.random.default_rng(0)
    idx = rng.choice(len(x), min(20000, len(x)), replace=False)
    rng.shuffle(idx)
    colours = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#D55E00"]
    fig, ax = plt.subplots(figsize=(10, 7))
    for group, colour in zip(groups, colours):
        mask = idx[labels[idx] == group]
        size = int((labels == group).sum())
        ax.scatter(x[mask, 0], x[mask, 1], s=7, alpha=0.3, c=colour,
                   linewidths=0, rasterized=True,
                   label=f"Cluster {group}: {size:,} ({size / len(x):.1%})")
        center = x[labels == group, :2].mean(axis=0)
        ax.scatter(*center, marker="X", s=200, c=colour, edgecolors="black", linewidths=1.1, zorder=5)
        ax.annotate(str(group), center, xytext=(7, 6), textcoords="offset points",
                    weight="bold", fontsize=10, zorder=6)
    ax.set(title="K-Means: five groups of reviewers", xlabel="PC1: mainly activity and category breadth",
           ylabel="PC2: mainly shrunk rating")
    ax.grid(alpha=0.15)
    ax.legend(title="Cluster size in full sample", loc="upper left", frameon=True, markerscale=2)
    fig.text(0.1, 0.02, "Dots: 20,000 sampled users  |  X: full-group mean  |  Two-dimensional view of a 20-component model",
             fontsize=9)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    out = C.diag_dir("train") / "comparison" / "figures" / "kmeans_k5_cluster_view.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
