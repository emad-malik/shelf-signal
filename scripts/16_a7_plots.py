#!/usr/bin/env python3
"""Step 3, A7: plots of the K-Means smoke test (needs 15_a7_checks.py first).

For items or users (window = train) and selected variants at K = 10:
  <entity>_<variant>_clusters.png   cluster sizes, category mix and numeric
                                    profile, one row per cluster
  <entity>_<variant>_map.png        t-SNE map of a sample, one panel per cluster
                                    (the cluster in blue, the rest in grey)
and for the entity:
  <entity>_stability.png            seed and window agreement for every variant

Writes to results/preprocessing/a7_plots/.

    python scripts/16_a7_plots.py --entity items
    python scripts/16_a7_plots.py --entity users
"""
import argparse
import importlib.util
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from sklearn.manifold import TSNE

K = 10
PLOT_VARIANTS = {"items": ["base", "share85"], "users": ["base", "sqrt"]}
TSNE_SAMPLE = 6000
TOP_CATEGORIES = 10

INK, MUTED, GRID, SURFACE = "#191919", "#666666", "#d9d9d9", "#ffffff"
BLUE, ORANGE, GREY = "#257de0", "#f47230", "#cfcfcf"
SEQ = LinearSegmentedColormap.from_list("seq", ["#eef5fd", BLUE, "#0f3d7a"])
DIV = LinearSegmentedColormap.from_list("div", [ORANGE, "#f2f2f2", BLUE])

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "xtick.color": MUTED,
    "ytick.color": MUTED, "text.color": INK, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "axes.spines.top": False, "axes.spines.right": False,
})


def load_module(path):
    spec = importlib.util.spec_from_file_location("a7", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def short(name, n=24):
    name = name.replace("l2=", "")
    return name if len(name) <= n else name[: n - 1] + "…"


def annotate(ax, values, cmap, vmin, vmax, fmt):
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            v = values[i, j]
            t = (v - vmin) / (vmax - vmin) if vmax > vmin else 0
            dark_cell = t > 0.62 if cmap is SEQ else abs(t - 0.5) > 0.32
            ax.text(j, i, format(v, fmt), ha="center", va="center", fontsize=7,
                    color="white" if dark_cell else INK)


def cluster_figure(path, entity, variant, data, labels, numeric_z, numeric_names, m):
    fit = data["fit"]
    idx = np.flatnonzero(fit)
    lab = labels[idx]
    sizes = np.bincount(lab, minlength=K) / len(idx)
    order = np.argsort(-sizes)
    names = data["names"]
    l2 = [i for i, c in enumerate(names) if c.startswith("l2=")]
    cats = data["cats"][idx]
    overall = np.asarray(cats[:, l2].mean(axis=0)).ravel()
    top = [l2[i] for i in np.argsort(-overall)[:TOP_CATEGORIES]]
    mix = np.zeros((K, len(top)))
    num = np.zeros((K, len(numeric_names)))
    for c in range(K):
        members = lab == c
        mix[c] = np.asarray(cats[members][:, top].mean(axis=0)).ravel()
        num[c] = numeric_z[idx][members].mean(axis=0)
    mix, num = mix[order], num[order]
    rows = [f"cluster {c}  ({sizes[c] * 100:.1f}%)" for c in order]

    fig, axes = plt.subplots(1, 3, figsize=(15, 5.2), gridspec_kw={"width_ratios": [1.0, 3.2, 1.7], "wspace": 0.08})
    ax = axes[0]
    ax.barh(range(K), sizes[order] * 100, color=BLUE, height=0.7)
    ax.set_yticks(range(K), rows)
    ax.invert_yaxis()
    ax.set_xlabel("share of fitted rows (%)")
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.set_title("Size", loc="left", color=INK, fontsize=10)

    ax = axes[1]
    ax.imshow(mix, cmap=SEQ, vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(top)), [short(names[i]) for i in top], rotation=40, ha="right")
    ax.set_yticks([])
    annotate(ax, mix, SEQ, 0, 1, ".2f")
    ax.set_title("Share in each level-2 category (10 largest overall)", loc="left", color=INK, fontsize=10)
    for s in ax.spines.values():
        s.set_visible(False)

    ax = axes[2]
    lim = 2.0
    ax.imshow(np.clip(num, -lim, lim), cmap=DIV, vmin=-lim, vmax=lim, aspect="auto")
    ax.set_xticks(range(len(numeric_names)), numeric_names, rotation=40, ha="right")
    ax.set_yticks([])
    annotate(ax, np.clip(num, -lim, lim), DIV, -lim, lim, "+.1f")
    ax.set_title("Mean standardized value", loc="left", color=INK, fontsize=10)
    for s in ax.spines.values():
        s.set_visible(False)

    fig.suptitle(f"{entity.capitalize()} clusters, {variant} variant, K = {K}, train window",
                 x=0.01, ha="left", fontsize=12, color=INK)
    fig.text(0.01, -0.3, "Right panel values are capped at ±2 for colour; blue = above average, orange = below.",
             fontsize=8, color=MUTED)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def map_figure(path, entity, variant, scores, labels, fit, seed=0):
    rng = np.random.default_rng(seed)
    pick = rng.choice(np.flatnonzero(fit), size=min(TSNE_SAMPLE, int(fit.sum())), replace=False)
    xy = TSNE(n_components=2, perplexity=30, init="pca", random_state=seed).fit_transform(scores[pick])
    lab = labels[pick]
    sizes = np.bincount(labels[fit], minlength=K) / fit.sum()
    order = np.argsort(-sizes)
    fig, axes = plt.subplots(2, 5, figsize=(15, 6.6), sharex=True, sharey=True)
    for ax, c in zip(axes.ravel(), order):
        inside = lab == c
        ax.scatter(xy[~inside, 0], xy[~inside, 1], s=2, color=GREY, linewidths=0, alpha=0.6)
        ax.scatter(xy[inside, 0], xy[inside, 1], s=4, color=BLUE, linewidths=0)
        ax.set_title(f"cluster {c}  ({sizes[c] * 100:.1f}%)", fontsize=9, loc="left", color=INK)
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
    fig.suptitle(f"{entity.capitalize()} map, {variant} variant: t-SNE of {len(pick):,} random rows, one cluster per panel",
                 x=0.01, ha="left", fontsize=12, color=INK)
    fig.text(0.01, -0.02, "Distances between far-apart groups on a t-SNE map are not meaningful; look for whether a cluster forms compact regions.",
             fontsize=8, color=MUTED)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def stability_figure(path, entity, report):
    variants = list(report["variants"])
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), sharey=True)
    x = np.arange(len(variants))
    for ax, k in zip(axes, [5, 10, 20]):
        seed = [report["variants"][v]["k"][str(k)]["seed_agreement_ari"] for v in variants]
        window = [report["variants"][v]["k"][str(k)]["window_agreement_ari"] for v in variants]
        ax.bar(x - 0.2, seed, width=0.38, color=BLUE, label="between random seeds")
        ax.bar(x + 0.2, window, width=0.38, color=ORANGE, label="between train and train + valid")
        ax.set_xticks(x, variants, rotation=40, ha="right")
        ax.set_title(f"K = {k}", loc="left", color=INK, fontsize=10)
        ax.set_ylim(0, 1)
        ax.grid(axis="y", color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("adjusted Rand index (1 = identical grouping)")
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, frameon=False, loc="upper right", ncol=2, fontsize=9, bbox_to_anchor=(0.99, 1.03))
    fig.suptitle(f"{entity.capitalize()}: how stable the clusters are", x=0.01, ha="left", fontsize=12, color=INK)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    root = Path(__file__).resolve().parents[1]
    p = argparse.ArgumentParser()
    p.add_argument("--entity", choices=["items", "users"], required=True)
    p.add_argument("--category", default="Electronics")
    p.add_argument("--data-dir", type=Path, default=root / "data")
    p.add_argument("--out-dir", type=Path, default=root / "results" / "preprocessing")
    p.add_argument("--skip-map", action="store_true", help="skip the slow t-SNE maps")
    a = p.parse_args()
    m = load_module(Path(__file__).with_name("15_a7_checks.py"))
    entity, history = a.entity, "train"

    report = json.loads((a.out_dir / f"{a.category}_15_a7_{entity}_{history}.json").read_text(encoding="utf-8"))
    labels = np.load(a.out_dir / f"{a.category}_15_a7_{entity}_{history}_labels.npz")
    data = m.load(entity, history, a)
    plots = a.out_dir / "a7_plots"
    plots.mkdir(parents=True, exist_ok=True)

    stability_figure(plots / f"{entity}_stability.png", entity, report)
    for variant in PLOT_VARIANTS[entity]:
        settings = {**m.DEFAULTS, **m.VARIANTS[entity][variant]}
        lab = labels[f"{variant}|{K}"]
        numeric_names = [c for c in m.NUMERIC_ORDER[entity] if c not in settings["drop"]]
        numeric_z = np.column_stack([data["numeric"][c] for c in numeric_names])
        cluster_figure(plots / f"{entity}_{variant}_clusters.png", entity, variant, data, lab, numeric_z, numeric_names, m)
        if not a.skip_map:
            x, _, _ = m.build_matrix(entity, data, settings)
            scores, _ = m.pca_scores(x, data["fit"], settings["n_comp"])
            map_figure(plots / f"{entity}_{variant}_map.png", entity, variant, scores, lab, data["fit"])
        print(f"{entity} {variant}: figures written", flush=True)
    print(f"plots in {plots}")


if __name__ == "__main__":
    main()
