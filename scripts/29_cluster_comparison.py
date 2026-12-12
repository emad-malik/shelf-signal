#!/usr/bin/env python3
"""Clustering-only comparison, first iteration (no recommendation runs, no recommendation
claims). Reads the label sets saved by scripts 26 and 27 and organises them into:

  1. Quality and coverage   silhouette, Davies-Bouldin, Calinski-Harabasz, cluster sizes,
                            HDBSCAN noise. Every label set is scored on ONE fixed random
                            sample of users (silhouette) and on all users it assigns
                            (Davies-Bouldin, Calinski-Harabasz), all in the shared 20-PC
                            space. The population scored is stated on every row: HDBSCAN
                            scores cover assigned (non-noise) users only and are descriptive,
                            not directly comparable with all-user scores.
  2. Robustness             seed stability (pairwise ARI between seeds of one config) and
                            convergence, kept separate from temporal agreement (same config
                            and seed refitted on the train_valid window, ARI on the same
                            users; computed only if those label sets exist) and from HDBSCAN
                            parameter sensitivity (ARI between its six settings).
  3. Interpretability       per cluster (HDBSCAN noise profiled as its own group): size,
                            activity, ratings, breadth, low-history share (<= 2 reviews),
                            single-review share, and actual category preferences from the
                            Step 12 profiles: mean level-2 / level-3 shares, lift over all
                            users, and how many members share the cluster's top category.
  4. Figures                common-space projection (PC1/PC2 of the shared 20-PC space,
                            one panel per cluster against all users), profile and category
                            heatmaps per label set, and an overview of all configurations.

Descriptive flags use thresholds fixed here before any run (FLAG_*); they point at groups
to inspect, they do not decide which clustering is "best".

    py -3.12 scripts/29_cluster_comparison.py
    py -3.12 scripts/29_cluster_comparison.py --figure-sets kmeans_k5__s0 dec_k5__s0
    py -3.12 scripts/29_cluster_comparison.py --no-figures

Writes under results/clustering/<history>/comparison/: comparison.json, quality.csv,
robustness.csv, temporal.csv, hdbscan_parameter_agreement.csv, profiles.csv,
category_shares_l2.csv, summary.md and figures/*.png. Never reads targets.
"""
import argparse
import json
import math
import re
from itertools import combinations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from matplotlib.colors import LinearSegmentedColormap
from scipy import sparse
from sklearn.metrics import adjusted_rand_score, calinski_harabasz_score, davies_bouldin_score, silhouette_samples

import clustercommon as C

SAMPLE = 10_000          # users in the common silhouette sample
SAMPLE_SEED = 0
PLOT_SAMPLE = 20_000     # users drawn in projection panels
TOP_L2, TOP_L3, L3_MIN_SHARE = 3, 3, 0.02
HEATMAP_MAX_CATEGORIES = 12
FLAG_SMALL = 0.02        # cluster holds < 2% of users
FLAG_LARGEST = 0.50      # one cluster holds > 50% of users
FLAG_NOISE = 0.30        # HDBSCAN leaves > 30% of users unassigned
FLAG_LOW_HISTORY = 0.50  # >= half the members have <= 2 reviews
FLAG_SEED_ARI = 0.80     # mean pairwise seed ARI below this
NOISE = -1
FAMILY_ORDER = ["kmeans", "gmm", "hdbscan", "aekm", "dec"]

# colours: reference palette (dataviz skill), light surface
INK, INK2, GRID, CONTEXT, HIGHLIGHT = "#191919", "#666666", "#e5e5e5", "#d9d9d9", "#257de0"
DIVERGING = LinearSegmentedColormap.from_list(
    "blue_gray_red", ["#1757ac", "#84b9f3", "#efefef", "#f4a1a1", "#c93a3b"])

PROFILE_SHOW = [  # (column with the group value shown, z-scored user-level variable, label, format)
    ("n_reviews_median", "log_reviews", "Median reviews", "{:.0f}"),
    ("rating_mean_shrunk", "rating_mean_shrunk", "Mean rating\n(shrunk)", "{:.2f}"),
    ("positive_share", "positive_share", "Positive-review\nshare", "{:.0%}"),
    ("l2_distinct", "l2_distinct", "Distinct L2\ncategories", "{:.1f}"),
    ("l2_entropy", "l2_entropy", "L2 entropy", "{:.2f}"),
    ("low_history_share", "low_activity", "Low-history\nshare (<=2)", "{:.0%}"),
]


def jdump(obj):
    return json.dumps(obj, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)) + "\n"


# ------------------------------------------------------------------ data

def load_context(history):
    X, profile, settings = C.load_user_pcs(history)
    proc = C.ROOT / "data" / "processed"
    feat = proc / "features" / history
    ureg = pl.read_parquet(proc / "recommendation" / "user_registry.parquet")
    n = ureg.height
    flags = (pl.read_parquet(feat / f"{C.CATEGORY}_users_features.parquet", columns=["user_id", "single_review", "low_activity"])
             .with_columns(pl.col("user_id").cast(pl.String)).join(ureg, on="user_id", how="left").sort("user_idx"))
    assert flags["user_idx"].to_list() == list(range(n))
    profile = profile.with_columns(flags["single_review"], flags["low_activity"],
                                   pl.col("n_reviews").log1p().alias("log_reviews"))

    # Step 12 category profiles: rows in users_raw.parquet order, columns as in the Step 9 note
    raw = (pl.read_parquet(feat / f"{C.CATEGORY}_users_raw.parquet", columns=["user_id"])
           .with_columns(pl.col("user_id").cast(pl.String)).join(ureg, on="user_id", how="left"))
    assert raw["user_idx"].null_count() == 0 and raw.height == n, "category rows do not match the registry"
    cat = sparse.load_npz(feat / f"{C.CATEGORY}_users_categories.npz").tocsr()
    assert cat.shape[0] == n
    cat = cat[np.argsort(raw["user_idx"].to_numpy())]   # row u = user_idx u
    note = json.loads((C.ROOT / "results" / "preprocessing" / f"{C.CATEGORY}_09_item_encoding_{history}.json").read_text(encoding="utf-8"))
    names = list(note["history_items_per_column"])
    assert len(names) == cat.shape[1], "category column names do not match the profile matrix"
    i2 = [i for i, c in enumerate(names) if c.startswith("l2=")]
    i3 = [i for i, c in enumerate(names) if c.startswith("l3=")]
    L2, L3 = cat[:, i2].tocsr(), cat[:, i3].tocsr()
    assert np.allclose(np.asarray(L2.sum(axis=1)).ravel(), 1) and np.allclose(np.asarray(L3.sum(axis=1)).ravel(), 1)
    return {"X": X, "profile": profile, "settings": settings, "n": n, "L2": L2, "L3": L3,
            "l2_names": [names[i][3:] for i in i2], "l3_names": [names[i][3:] for i in i3]}


def load_sets(history, n):
    out = {}
    for config, seed, path in C.list_label_sets(history):
        out[C.set_name(config, seed)] = {"config": config, "seed": seed, "family": C.family_of(config),
                                         "labels": C.load_labels(path, n), "diag": C.read_diag(history, config, seed)}
    return out


def sort_key(config):
    fam = C.family_of(config)
    return (FAMILY_ORDER.index(fam) if fam in FAMILY_ORDER else 99, config)


# ------------------------------------------------------------------ 1. quality and coverage

def quality(X, lab, sidx):
    n = len(lab)
    assigned = lab != NOISE
    groups, counts = np.unique(lab[assigned], return_counts=True)
    q = {"population_scored": "all users" if assigned.all() else "assigned (non-noise) users only - descriptive",
         "users": n, "users_assigned": int(assigned.sum()), "coverage": float(assigned.mean()),
         "noise_share": float(1 - assigned.mean()), "n_clusters": int(len(groups)),
         "sizes": {int(g): int(c) for g, c in zip(groups, counts)},
         "largest_cluster_share": float(counts.max() / n) if len(groups) else None,
         "smallest_cluster_share": float(counts.min() / n) if len(groups) else None,
         "clusters_below_small_threshold": int((counts / n < FLAG_SMALL).sum())}
    s = sidx[assigned[sidx]]
    q["silhouette_sample_users"] = int(len(s))
    if len(groups) >= 2 and len(np.unique(lab[s])) >= 2:
        ss = silhouette_samples(X[s], lab[s])
        q["silhouette"] = float(ss.mean())
        q["silhouette_by_cluster"] = {int(g): float(ss[lab[s] == g].mean()) for g in groups if (lab[s] == g).any()}
        q["davies_bouldin"] = float(davies_bouldin_score(X[assigned], lab[assigned]))
        q["calinski_harabasz"] = float(calinski_harabasz_score(X[assigned], lab[assigned]))
    else:
        q["silhouette"] = q["davies_bouldin"] = q["calinski_harabasz"] = None
        q["silhouette_by_cluster"] = {}
    return q


# ------------------------------------------------------------------ 2. robustness

def convergence(entry):
    d = entry["diag"] or {}
    fi = d.get("fit_info") or {}
    fam = entry["family"]
    if fam == "kmeans":
        return {"n_iter": fi.get("n_iter"), "note": "best of n_init runs; sklearn max_iter 300"}
    if fam == "gmm":
        return {"converged": fi.get("converged"), "n_iter": fi.get("n_iter"), "max_iter": fi.get("max_iter"),
                "mean_max_posterior": fi.get("mean_max_posterior"),
                "share_max_posterior_below_0.5": fi.get("share_max_posterior_below_0.5")}
    if fam == "dec":
        pi = d.get("pretrain_info") or {}
        return {"converged": fi.get("converged"), "target_updates": fi.get("target_updates"),
                "max_updates": fi.get("max_updates"), "ari_with_aekm_init": fi.get("label_agreement_with_init_ari"),
                "pretrain_best_epoch": pi.get("best_epoch"), "pretrain_epochs_run": pi.get("epochs_run")}
    if fam == "aekm":
        return {"note": "K-Means (n_init=20) on the pretrained autoencoder embedding"}
    if fam == "hdbscan":
        return {"note": "deterministic; no seed repetitions"}
    return {}


def seed_stability(sets):
    out = {}
    for config in sorted({e["config"] for e in sets.values()}, key=sort_key):
        names = sorted(k for k, e in sets.items() if e["config"] == config)
        pairs = [(a, b, adjusted_rand_score(sets[a]["labels"], sets[b]["labels"])) for a, b in combinations(names, 2)]
        aris = [p[2] for p in pairs]
        out[config] = {"family": C.family_of(config), "seeds": [sets[k]["seed"] for k in names],
                       "pairwise_ari": {f"{a}|{b}": float(v) for a, b, v in pairs},
                       "ari_mean": float(np.mean(aris)) if aris else None,
                       "ari_min": float(np.min(aris)) if aris else None,
                       "ari_max": float(np.max(aris)) if aris else None,
                       "applicable": C.family_of(config) != "hdbscan"}
    return out


def temporal_agreement(sets, later_history, n):
    """Same config and seed refitted on the later window: agreement on the same users.
    Cluster ids are arbitrary, ARI is invariant to them. The two windows have their own
    scaling and PCA, so this measures whether the partition survives more history."""
    later = {C.set_name(c, s): p for c, s, p in C.list_label_sets(later_history)} if C.label_dir(later_history).exists() else {}
    out = {}
    for name, e in sets.items():
        if name not in later:
            continue
        b = C.load_labels(later[name], n)
        a = e["labels"]
        both = (a != NOISE) & (b != NOISE)
        out[name] = {"config": e["config"], "seed": e["seed"], "later_window": later_history,
                     "ari_all_users": float(adjusted_rand_score(a, b)),
                     "ari_assigned_in_both": float(adjusted_rand_score(a[both], b[both])) if both.any() else None,
                     "users_assigned_in_both": int(both.sum()),
                     "note": "noise counted as its own label in ari_all_users" if (a == NOISE).any() or (b == NOISE).any() else ""}
    return out


def hdbscan_parameter_agreement(sets):
    names = sorted(k for k, e in sets.items() if e["family"] == "hdbscan")
    return {f"{a}|{b}": float(adjusted_rand_score(sets[a]["labels"], sets[b]["labels"])) for a, b in combinations(names, 2)}


# ------------------------------------------------------------------ 3. interpretability

def group_matrix(lab):
    groups = np.unique(lab)
    G = sparse.csr_matrix((np.ones(len(lab)), (np.searchsorted(groups, lab), np.arange(len(lab)))),
                          shape=(len(groups), len(lab)))
    return groups, G, np.asarray(G.sum(axis=1)).ravel()


def profiles(ctx, lab, q):
    n = ctx["n"]
    groups, G, cnt = group_matrix(lab)
    l2s = np.asarray((G @ ctx["L2"]).todense()) / cnt[:, None]
    l3s = np.asarray((G @ ctx["L3"]).todense()) / cnt[:, None]
    pop2, pop3 = np.asarray(ctx["L2"].mean(axis=0)).ravel(), np.asarray(ctx["L3"].mean(axis=0)).ravel()
    lift2 = np.divide(l2s, pop2, out=np.full_like(l2s, np.nan), where=pop2 > 0)
    lift3 = np.divide(l3s, pop3, out=np.full_like(l3s, np.nan), where=pop3 > 0)
    user_top = np.asarray(ctx["L2"].argmax(axis=1)).ravel()
    agg = (ctx["profile"].with_columns(pl.Series("g", lab)).group_by("g").agg(
        pl.len().alias("users"),
        pl.col("n_reviews").median().alias("n_reviews_median"),
        pl.col("n_reviews").mean().alias("n_reviews_mean"),
        pl.col("rating_mean_shrunk").mean(), pl.col("positive_share").mean(),
        pl.col("l2_distinct").mean(), pl.col("l2_entropy").mean(),
        pl.col("low_activity").mean().alias("low_history_share"),
        pl.col("single_review").mean().alias("single_review_share"),
    ).sort("g"))
    assert agg["g"].to_list() == groups.tolist()
    sil = q.get("silhouette_by_cluster") or {}
    rows = []
    for j, g in enumerate(groups):
        r = agg.row(j, named=True)
        r.pop("g")
        t2 = np.argsort(-l2s[j])[:TOP_L2]
        ok3 = np.flatnonzero(l3s[j] >= L3_MIN_SHARE)
        t3 = ok3[np.argsort(-lift3[j, ok3])][:TOP_L3]
        dom = int(np.argmax(l2s[j]))
        share = r["users"] / n
        flags = []
        if g == NOISE:
            flags.append("noise group")
        else:
            if share < FLAG_SMALL:
                flags.append(f"small (<{FLAG_SMALL:.0%})")
            if share > FLAG_LARGEST:
                flags.append(f"dominant (>{FLAG_LARGEST:.0%})")
            if sil.get(int(g)) is not None and sil[int(g)] < 0:
                flags.append("negative mean silhouette")
        if r["low_history_share"] >= FLAG_LOW_HISTORY:
            flags.append("low-history dominated")
        rows.append({"group": "noise" if g == NOISE else int(g), "label": int(g), "share": share} | r | {
            "silhouette": sil.get(int(g)),
            "top_l2": [{"category": ctx["l2_names"][i], "share": float(l2s[j, i]), "lift": float(lift2[j, i])} for i in t2],
            "top_l3_by_lift": [{"category": ctx["l3_names"][i], "share": float(l3s[j, i]), "lift": float(lift3[j, i])} for i in t3],
            "top_l2_category": ctx["l2_names"][dom],
            "members_whose_top_l2_matches": float((user_top[lab == g] == dom).mean()),
            "flags": flags,
        })
    return rows, {"groups": groups, "l2_shares": l2s, "l2_lift": lift2, "population_l2": pop2}


# ------------------------------------------------------------------ 4. figures

def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=7, length=0)


def group_title(g):
    return "Noise" if g == NOISE else f"Cluster {g}"


def figure_title(name):
    """Readable model name for presentation; file names retain their identifiers."""
    config = name.split("__s", 1)[0]
    if config.startswith("kmeans_k"):
        return f"K-Means (K={config.removeprefix('kmeans_k')})"
    if config.startswith("hdbscan_mcs"):
        match = re.fullmatch(r"hdbscan_mcs(\d+)_ms(\d+)", config)
        if match:
            return f"HDBSCAN (minimum cluster size {match[1]}, minimum samples {match[2]})"
    return config.replace("_", " ").upper()


def fig_projection(ctx, lab, name, path):
    n = ctx["n"]
    idx = np.random.default_rng(SAMPLE_SEED).choice(n, min(PLOT_SAMPLE, n), replace=False)
    xy, lb = ctx["X"][idx, :2], lab[idx]
    lo, hi = np.percentile(xy, 0.5, axis=0), np.percentile(xy, 99.5, axis=0)
    groups = [g for g in np.unique(lab) if g != NOISE] + ([NOISE] if (lab == NOISE).any() else [])
    ncol = min(5, len(groups))
    nrow = math.ceil(len(groups) / ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(2.5 * ncol, 2.5 * nrow + 0.6), sharex=True, sharey=True, squeeze=False)
    for ax, g in zip(axes.flat, groups):
        ax.scatter(xy[:, 0], xy[:, 1], s=1, c=CONTEXT, linewidths=0, rasterized=True)
        m = lb == g
        ax.scatter(xy[m, 0], xy[m, 1], s=2, c=HIGHLIGHT if name.startswith("hdbscan_") else (INK2 if g == NOISE else HIGHLIGHT), linewidths=0, rasterized=True)
        ax.set_title(f"{group_title(g)}  {(lab == g).mean():.1%}", fontsize=8, color=INK, loc="left")
        ax.set_xlim(lo[0], hi[0])
        ax.set_ylim(lo[1], hi[1])
        style(ax)
    for ax in list(axes.flat)[len(groups):]:
        ax.axis("off")
    fig.supxlabel("Principal component 1", fontsize=8, color=INK2)
    fig.supylabel("Principal component 2", fontsize=8, color=INK2)
    highlight = "highlighted group" if name.startswith("hdbscan_") else "cluster"
    fig.suptitle(f"{figure_title(name)}: cluster locations\n"
                 f"Blue: {highlight}  |  Grey: all users  |  Sample: {len(idx):,}  |  Shares: all users",
                 fontsize=9, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def heatmap(ax, Z, text, rows, cols, vmax):
    ax.imshow(np.clip(Z, -vmax, vmax), cmap=DIVERGING, vmin=-vmax, vmax=vmax, aspect="auto")
    for i in range(Z.shape[0]):
        for j in range(Z.shape[1]):
            dark = abs(Z[i, j]) > 0.6 * vmax
            ax.text(j, i, text[i][j], ha="center", va="center", fontsize=7, color="#ffffff" if dark else INK)
    ax.set_xticks(range(len(cols)), cols, fontsize=7, color=INK2)
    ax.set_yticks(range(len(rows)), rows, fontsize=7, color=INK2)
    ax.set_xticks(np.arange(-0.5, len(cols)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(rows)), minor=True)
    ax.grid(which="minor", color="#ffffff", linewidth=2)
    ax.tick_params(which="both", length=0)
    for s in ax.spines.values():
        s.set_visible(False)


def fig_profile(ctx, lab, rows, name, path):
    P = ctx["profile"]
    groups = [r["label"] for r in rows]
    Z, T = np.zeros((len(rows), len(PROFILE_SHOW))), []
    for i, g in enumerate(groups):
        m = lab == g
        T.append([])
        for j, (shown, var, _, fmt) in enumerate(PROFILE_SHOW):
            x = P[var].cast(pl.Float64).to_numpy()
            Z[i, j] = (x[m].mean() - x.mean()) / x.std() if x.std() > 0 else 0.0
            T[-1].append(fmt.format(rows[i][shown]))
    labels = [f"{group_title(g)}  ({r['share']:.1%})" for g, r in zip(groups, rows)]
    fig, ax = plt.subplots(figsize=(1.15 * len(PROFILE_SHOW) + 1.8, 0.38 * len(rows) + 1.3))
    heatmap(ax, Z, T, labels, [c for _, _, c, _ in PROFILE_SHOW], vmax=1.5)
    ax.xaxis.tick_top()
    ax.set_title(f"{figure_title(name)}: cluster profiles\n"
                 "Blue: below average  |  Red: above average",
                 fontsize=8, color=INK, loc="left", pad=34)
    fig.text(0.01, 0.01, "Colours compare group means with all users; review count uses a log scale.",
             fontsize=7, color=INK2, ha="left")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig_categories(cat, rows, name, l2_names, path):
    pop = cat["population_l2"]
    chosen = sorted({i for j in range(len(rows)) for i in np.argsort(-cat["l2_shares"][j])[:TOP_L2]}, key=lambda i: -pop[i])
    chosen = chosen[:HEATMAP_MAX_CATEGORIES]
    S, L = cat["l2_shares"][:, chosen], cat["l2_lift"][:, chosen]
    Z = np.log2(np.clip(L, 1e-3, None))
    T = [[f"{v:.0%}" for v in row] for row in S]
    rlabels = [f"{group_title(r['label'])}  ({r['share']:.1%})" for r in rows]
    clabels = [f"{l2_names[i]}\n(all users {pop[i]:.0%})" for i in chosen]
    fig, ax = plt.subplots(figsize=(0.95 * len(chosen) + 2.0, 0.38 * len(rows) + 1.8))
    heatmap(ax, Z, T, rlabels, clabels, vmax=2.0)
    ax.xaxis.tick_top()
    plt.setp(ax.get_xticklabels(), rotation=40, ha="left", rotation_mode="anchor")
    ax.set_title(f"{figure_title(name)}: review engagement by category\n"
                 "Blue: below average  |  Red: above average",
                 fontsize=8, color=INK, loc="left", pad=70)
    fig.text(0.01, 0.01, "Cells show the average share of each user's reviews in the category.",
             fontsize=7, color=INK2, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig_overview(qual_rows, stab, path):
    configs = sorted({r["config"] for r in qual_rows}, key=sort_key)
    metrics = [("silhouette", "Silhouette (higher = tighter)"), ("davies_bouldin", "Davies-Bouldin (lower = better)"),
               ("largest_cluster_share", "Largest cluster share"), ("noise_share", "Noise share (HDBSCAN)"),
               ("seed_ari", "Seed ARI (min-mean-max)")]
    fig, axes = plt.subplots(1, len(metrics), figsize=(2.6 * len(metrics), 0.28 * len(configs) + 1.4), sharey=True)
    ypos = {c: i for i, c in enumerate(configs)}
    for ax, (key, title) in zip(axes, metrics):
        for c in configs:
            if key == "seed_ari":
                s = stab.get(c, {})
                vals = [] if s.get("ari_mean") is None else [s["ari_min"], s["ari_mean"], s["ari_max"]]
                if vals:
                    ax.plot([vals[0], vals[2]], [ypos[c]] * 2, color=HIGHLIGHT, linewidth=2, solid_capstyle="round")
                    ax.plot(vals[1], ypos[c], "o", color=HIGHLIGHT, markersize=5, markeredgecolor="#ffffff", markeredgewidth=1.5)
                else:
                    ax.text(0.0, ypos[c], "n/a", fontsize=6, color=INK2, va="center", transform=ax.get_yaxis_transform())
                continue
            vals = [r[key] for r in qual_rows if r["config"] == c and r[key] is not None]
            if not vals:
                continue
            if len(vals) > 1:
                ax.plot([min(vals), max(vals)], [ypos[c]] * 2, color=HIGHLIGHT, linewidth=2, solid_capstyle="round")
            ax.plot(np.mean(vals), ypos[c], "o", color=HIGHLIGHT, markersize=5, markeredgecolor="#ffffff", markeredgewidth=1.5)
        ax.set_title(title, fontsize=8, color=INK, loc="left")
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        style(ax)
    if any(r["population_scored"] != "all users" for r in qual_rows):
        fig.text(0.01, 0.0, "HDBSCAN silhouette and Davies-Bouldin cover assigned (non-noise) users only; "
                 "seed ARI is n/a for deterministic HDBSCAN", fontsize=7, color=INK2, ha="left", va="top")
    labels = [figure_title(c) if c.startswith("hdbscan_") else c for c in configs]
    axes[0].set_yticks(range(len(configs)), labels, fontsize=7, color=INK2)
    axes[0].invert_yaxis()
    fig.suptitle("All configurations: dot = mean over seeds, line = range over seeds (one dot where a single fit exists)",
                 fontsize=9, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------ summary

def fmt(x, nd=3):
    return "n/a" if x is None else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))


def write_summary(path, history, n, qual_rows, stab, temporal, hparam, prof, figure_sets, later):
    L = [f"# User clustering comparison: {history} window (clustering only)", "",
         f"{n:,} users; shared 20-PC space; silhouette on one fixed random sample of {SAMPLE:,} users "
         f"(non-noise members only for HDBSCAN), Davies-Bouldin and Calinski-Harabasz on every user each method assigns.",
         "This report makes no claim about recommendation quality.", "",
         "## 1. Quality and coverage", "",
         "| set | population scored | clusters | coverage | largest | smallest | silhouette | Davies-Bouldin | Calinski-Harabasz |",
         "|---|---|---|---|---|---|---|---|---|"]
    for r in qual_rows:
        L.append(f"| {r['set']} | {r['population_scored']} ({r['users_assigned']:,}) | {r['n_clusters']} | {r['coverage']:.1%} | "
                 f"{fmt(r['largest_cluster_share'])} | {fmt(r['smallest_cluster_share'])} | {fmt(r['silhouette'])} | "
                 f"{fmt(r['davies_bouldin'])} | {fmt(r['calinski_harabasz'], 0)} |")
    L += ["", "## 2. Robustness", "", "### Seed stability (pairwise ARI between seeds of one configuration)", "",
          "| config | seeds | mean ARI | min ARI | flag |", "|---|---|---|---|---|"]
    for c, s in stab.items():
        flag = "" if not s["applicable"] else ("below threshold" if s["ari_mean"] is not None and s["ari_mean"] < FLAG_SEED_ARI else "")
        L.append(f"| {c} | {s['seeds']} | {fmt(s['ari_mean']) if s['applicable'] else 'n/a (deterministic)'} | "
                 f"{fmt(s['ari_min']) if s['applicable'] else ''} | {flag} |")
    L += ["", "### Convergence", "", "| set | details |", "|---|---|"]
    for r in qual_rows:
        L.append(f"| {r['set']} | " + ", ".join(f"{k}={fmt(v) if isinstance(v, float) else v}" for k, v in r["convergence"].items()) + " |")
    L += ["", f"### Temporal agreement (train vs {later} refit; separate from seed stability)", ""]
    if temporal:
        L += ["| set | ARI all users | ARI assigned in both | note |", "|---|---|---|---|"]
        L += [f"| {k} | {fmt(v['ari_all_users'])} | {fmt(v['ari_assigned_in_both'])} | {v['note']} |" for k, v in temporal.items()]
    else:
        L.append(f"Not computed: no label sets found for the {later} window. Refit with "
                 f"`26_user_clusters.py --history {later}` / `27_dec_clusters.py --history {later}` to add it.")
    if hparam:
        L += ["", "### HDBSCAN parameter sensitivity (ARI between settings, noise as its own label)", "",
              "| pair | ARI |", "|---|---|"] + [f"| {k} | {fmt(v)} |" for k, v in hparam.items()]
    L += ["", "## 3. Interpretability", "",
          f"Flags use fixed thresholds: small < {FLAG_SMALL:.0%}, dominant > {FLAG_LARGEST:.0%}, "
          f"low-history dominated when >= {FLAG_LOW_HISTORY:.0%} of members have <= 2 reviews. "
          "Lift = group share of a category / all-user share."]
    for name in figure_sets:
        L += ["", f"### {name}", "",
              "| group | share | median reviews | mean rating | breadth (L2 distinct) | low-history | top L2 categories (share, lift) | top-L2 agreement | flags |",
              "|---|---|---|---|---|---|---|---|---|"]
        for r in prof[name]:
            cats = "; ".join(f"{c['category']} {c['share']:.0%} x{c['lift']:.1f}" for c in r["top_l2"])
            L.append(f"| {r['group']} | {r['share']:.1%} | {r['n_reviews_median']:.0f} | {r['rating_mean_shrunk']:.2f} | "
                     f"{r['l2_distinct']:.1f} | {r['low_history_share']:.0%} | {cats} | {r['members_whose_top_l2_matches']:.0%} | "
                     f"{', '.join(r['flags'])} |")
        L.append(f"\nFigures: `figures/{name}_projection.png`, `figures/{name}_profile.png`, `figures/{name}_categories.png`")
    L += ["", "## 4. Conclusions", "",
          "_To be written after reading the tables and figures above: which groups are meaningful, how stable they are, "
          "and the limitations. Do not infer recommendation gains from these results._", ""]
    path.write_text("\n".join(L), encoding="utf-8")


# ------------------------------------------------------------------ main

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--history", choices=["train", "train_valid"], default="train")
    p.add_argument("--later-history", default="train_valid", help="window used for temporal agreement, if fitted")
    p.add_argument("--figure-sets", nargs="*", help="label sets to profile in detail and plot (default: every seed-0 set)")
    p.add_argument("--no-figures", action="store_true")
    a = p.parse_args()

    ctx = load_context(a.history)
    n = ctx["n"]
    sets = load_sets(a.history, n)
    assert sets, "no label sets found; run scripts 26 / 27 first"
    names = sorted(sets, key=lambda k: (sort_key(sets[k]["config"]), sets[k]["seed"]))
    figure_sets = a.figure_sets or [k for k in names if sets[k]["seed"] == 0]
    unknown = set(figure_sets) - set(sets)
    assert not unknown, f"unknown label sets {unknown}"
    out = C.diag_dir(a.history) / "comparison"
    figdir = out / "figures"
    figdir.mkdir(parents=True, exist_ok=True)
    sidx = np.sort(np.random.default_rng(SAMPLE_SEED).choice(n, min(SAMPLE, n), replace=False))
    print(f"{len(sets)} label sets, {n:,} users; common silhouette sample {len(sidx):,}")

    qual, qual_rows, prof, cats = {}, [], {}, {}
    for name in names:
        e = sets[name]
        q = quality(ctx["X"], e["labels"], sidx)
        qual[name] = q
        qual_rows.append({"set": name, "config": e["config"], "seed": e["seed"], "family": e["family"]}
                         | {k: v for k, v in q.items() if k not in ("sizes", "silhouette_by_cluster")}
                         | {"fit_seconds": (e["diag"] or {}).get("fit_seconds"), "convergence": convergence(e)})
        prof[name], cats[name] = profiles(ctx, e["labels"], q)
        print(f"  {name:28s} clusters {q['n_clusters']:3d}  coverage {q['coverage']:.3f}  "
              f"sil {fmt(q['silhouette'])}  DB {fmt(q['davies_bouldin'])}")

    stab = seed_stability(sets)
    temporal = temporal_agreement(sets, a.later_history, n) if a.later_history != a.history else {}
    hparam = hdbscan_parameter_agreement(sets)

    if not a.no_figures:
        for name in figure_sets:
            lab = sets[name]["labels"]
            fig_projection(ctx, lab, name, figdir / f"{name}_projection.png")
            fig_profile(ctx, lab, prof[name], name, figdir / f"{name}_profile.png")
            fig_categories(cats[name], prof[name], name, ctx["l2_names"], figdir / f"{name}_categories.png")
        fig_overview(qual_rows, stab, figdir / "overview_all_configs.png")

    # tables
    pl.DataFrame([{k: v for k, v in r.items() if k != "convergence"} | {"convergence": json.dumps(r["convergence"])}
                  for r in qual_rows]).write_csv(out / "quality.csv")
    pl.DataFrame([{"config": c, "family": s["family"], "seeds": str(s["seeds"]), "applicable": s["applicable"],
                   "ari_mean": s["ari_mean"], "ari_min": s["ari_min"], "ari_max": s["ari_max"]}
                  for c, s in stab.items()]).write_csv(out / "robustness.csv")
    pl.DataFrame([{"set": k} | v for k, v in temporal.items()] or [{"set": None}]).write_csv(out / "temporal.csv")
    pl.DataFrame([{"pair": k, "ari": v} for k, v in hparam.items()] or [{"pair": None}]).write_csv(out / "hdbscan_parameter_agreement.csv")
    prow = []
    for name in names:
        for r in prof[name]:
            prow.append({"set": name} | {k: v for k, v in r.items() if k not in ("top_l2", "top_l3_by_lift", "flags")}
                        | {"group": str(r["group"]), "top_l2": "; ".join(f"{c['category']} ({c['share']:.3f}, x{c['lift']:.2f})" for c in r["top_l2"]),
                           "top_l3_by_lift": "; ".join(f"{c['category']} ({c['share']:.3f}, x{c['lift']:.2f})" for c in r["top_l3_by_lift"]),
                           "flags": "; ".join(r["flags"])})
    pl.DataFrame(prow).write_csv(out / "profiles.csv")
    crow = []
    for name in names:
        c = cats[name]
        for j, g in enumerate(c["groups"]):
            for i, cname in enumerate(ctx["l2_names"]):
                crow.append({"set": name, "group": int(g), "category": cname, "share": float(c["l2_shares"][j, i]),
                             "population_share": float(c["population_l2"][i]), "lift": float(c["l2_lift"][j, i])})
    pl.DataFrame(crow).write_csv(out / "category_shares_l2.csv")

    report = {"history_window": a.history, "users": n, "representation": ctx["settings"],
              "silhouette_sample": {"users": int(len(sidx)), "seed": SAMPLE_SEED},
              "thresholds": {"small": FLAG_SMALL, "largest": FLAG_LARGEST, "noise": FLAG_NOISE,
                             "low_history": FLAG_LOW_HISTORY, "seed_ari": FLAG_SEED_ARI},
              "quality": {r["set"]: r | {"sizes": qual[r["set"]]["sizes"],
                                         "silhouette_by_cluster": qual[r["set"]]["silhouette_by_cluster"]} for r in qual_rows},
              "seed_stability": stab, "temporal_agreement": temporal or f"not computed: no {a.later_history} label sets",
              "hdbscan_parameter_agreement": hparam, "profiles": prof, "figure_sets": figure_sets,
              "note": "clustering only; no recommendation runs and no recommendation claims"}
    (out / "comparison.json").write_text(jdump(report), encoding="utf-8")
    write_summary(out / "summary.md", a.history, n, qual_rows, stab, temporal, hparam, prof, figure_sets, a.later_history)
    print(f"written to {out}")


if __name__ == "__main__":
    main()
