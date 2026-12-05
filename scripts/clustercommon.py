#!/usr/bin/env python3
"""Shared helpers for the user-clustering comparison (clustering_comparison_plan.md, section 1-2, 4).

Frozen representation for every algorithm: plain user profiles, 50% category share,
rating shrinkage strength 5, the 20 PCA components from Step 3 (checked against the
Step 17 settings). Users are ordered by user_idx so a label array indexes directly.

Label sets:   data/processed/recommendation/<history>/user_clusters/<config>__s<seed>.parquet
Diagnostics:  results/clustering/<history>/<config>__s<seed>.json
All clustering scores are computed in the shared 20-PC space. HDBSCAN scores use
assigned (non-noise) users only and are descriptive, not comparable to all-user scores.
"""
import json
import re
from pathlib import Path

import numpy as np
import polars as pl
from sklearn.metrics import davies_bouldin_score, silhouette_score

ROOT = Path(__file__).resolve().parents[1]
CATEGORY = "Electronics"
N_COMP = 20
PC_COLS = [f"pc{i}" for i in range(1, N_COMP + 1)]
PROFILE_COLS = ["n_reviews", "rating_mean_shrunk", "positive_share", "l2_distinct", "l2_entropy"]
SILHOUETTE_SAMPLE = 10_000
SILHOUETTE_SEED = 0
NAME_RE = re.compile(r"^(?P<config>[a-z0-9_]+)__s(?P<seed>\d+)$")


def family_of(config):
    return config.split("_")[0]


def check_settings(history):
    path = ROOT / "results" / "preprocessing" / f"{CATEGORY}_17_final_features_{history}.json"
    rep = json.loads(path.read_text(encoding="utf-8"))
    s = rep["settings"]
    assert rep["components"] == N_COMP, rep["components"]
    assert s["user_profile"] == "plain" and s["user_category_share"] == 0.5 and s["user_rating_strength"] == 5.0, s
    return s


def load_user_pcs(history):
    """X: float64 [n_users, 20] in user_idx order; profile: interpretable columns, same order."""
    settings = check_settings(history)
    proc = ROOT / "data" / "processed"
    ureg = pl.read_parquet(proc / "recommendation" / "user_registry.parquet")
    f = pl.read_parquet(proc / "features" / history / f"{CATEGORY}_users_features.parquet",
                        columns=["user_id"] + PROFILE_COLS + PC_COLS)
    f = f.with_columns(pl.col("user_id").cast(pl.String)).join(ureg, on="user_id", how="left")
    assert f["user_idx"].null_count() == 0, "feature user missing from registry"
    f = f.sort("user_idx")
    assert f["user_idx"].to_list() == list(range(ureg.height)), "features must cover every registry user once"
    X = f.select(PC_COLS).to_numpy().astype(np.float64)
    assert np.isfinite(X).all()
    return X, f.select(["user_idx"] + PROFILE_COLS), settings


def label_dir(history):
    return ROOT / "data" / "processed" / "recommendation" / history / "user_clusters"


def diag_dir(history):
    return ROOT / "results" / "clustering" / history


def set_name(config, seed):
    return f"{config}__s{seed}"


def save_labels(history, config, seed, labels, extra=None):
    d = label_dir(history)
    d.mkdir(parents=True, exist_ok=True)
    cols = {"user_idx": np.arange(len(labels), dtype=np.int64), "label": labels.astype(np.int32)}
    for k, v in (extra or {}).items():
        cols[k] = np.asarray(v)
    path = d / f"{set_name(config, seed)}.parquet"
    pl.DataFrame(cols).write_parquet(path)
    return path


def load_labels(path, n_users):
    f = pl.read_parquet(path, columns=["user_idx", "label"])
    assert f.height == n_users and f["user_idx"].to_list() == list(range(n_users)), f"{path}: incomplete labels"
    return f["label"].to_numpy().astype(np.int64)


def list_label_sets(history):
    out = []
    for p in sorted(label_dir(history).glob("*.parquet")):
        m = NAME_RE.match(p.stem)
        if m:
            out.append((m["config"], int(m["seed"]), p))
    return out


def diagnostics(X, labels, profile):
    """Sizes, noise share, sampled silhouette and Davies-Bouldin (assigned users only),
    and per-cluster means of interpretable profile columns."""
    labels = np.asarray(labels)
    assigned = labels >= 0
    ids, sizes = np.unique(labels[assigned], return_counts=True)
    d = {
        "users": int(len(labels)),
        "n_clusters": int(len(ids)),
        "noise_users": int((~assigned).sum()),
        "noise_share": float((~assigned).mean()),
        "sizes": {int(c): int(n) for c, n in zip(ids, sizes)},
        "largest_cluster_share": float(sizes.max() / len(labels)) if len(ids) else None,
        "scores_on": "all users" if assigned.all() else "assigned (non-noise) users only; descriptive",
    }
    if len(ids) >= 2:
        Xa, la = X[assigned], labels[assigned]
        d["silhouette_sampled"] = float(silhouette_score(Xa, la, sample_size=min(SILHOUETTE_SAMPLE, len(la)),
                                                         random_state=SILHOUETTE_SEED))
        d["silhouette_sample_size"] = int(min(SILHOUETTE_SAMPLE, len(la)))
        d["davies_bouldin"] = float(davies_bouldin_score(Xa, la))
    else:
        d["silhouette_sampled"] = d["davies_bouldin"] = None
    prof = (profile.with_columns(pl.Series("label", labels.astype(np.int64)))
            .group_by("label").agg([pl.len().alias("users")] + [pl.col(c).mean() for c in PROFILE_COLS])
            .sort("label"))
    d["profiles"] = prof.to_dicts()
    return d


def write_diag(history, config, seed, payload):
    d = diag_dir(history)
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"{set_name(config, seed)}.json"
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


def read_diag(history, config, seed):
    path = diag_dir(history) / f"{set_name(config, seed)}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
