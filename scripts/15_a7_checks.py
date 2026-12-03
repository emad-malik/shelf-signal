#!/usr/bin/env python3
"""Step 3, A7: readiness checks and a K-Means smoke test for items or users.

Part 1, integrity: every saved A1-A5 file for the window lines up (same rows in
the same order, no nulls or infinities, flags preserved, profiles sum to 1).

Part 2, smoke test: variants of the settings, changed one at a time from the
default. For each, the matrix is rebuilt from the saved unweighted pieces, PCA
is refitted, and K-Means is run for several K and seeds. Reported per run:
  - cluster sizes (any below 0.5% or above 40%?)
  - stability: agreement (adjusted Rand index) between seeds, and between this
    window and the other window on the entities both fitted on
  - silhouette on a sample (a weak guide in many dimensions)
  - how much of the between-cluster spread is in numeric features rather than
    categories
  - where the awkward groups land: items without history, users with 2 or
    fewer reviews
  - for K = 10, a profile of each cluster
This is a smoke test, not the modeling step. Nothing here changes saved files
except the new outputs.

    python scripts/15_a7_checks.py --entity items
    python scripts/15_a7_checks.py --entity users
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import polars as pl
from scipy import sparse
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score

WINDOWS = ["train", "train_valid"]
K_VALUES = [5, 10, 20]
PROFILE_K = 10
SEEDS = [0, 1, 2]
TINY_SHARE, BIG_SHARE = 0.005, 0.40
SILHOUETTE_SAMPLE = 10_000
LOW_ACTIVITY_MAX = 2

VARIANTS = {
    "items": {
        "base": {},
        "share70": {"share": 0.7},
        "share85": {"share": 0.85},
        "k30": {"n_comp": 30},
        "cap5": {"cap": 5.0},
        "no_price": {"drop": ["log_price", "price_missing"]},
        "no_reviews_rating": {"drop": ["log_reviews", "rating_mean_shrunk"]},
    },
    "users": {
        "base": {},
        "sqrt": {"profile": "sqrt"},
        "share70": {"share": 0.7},
        "share85": {"share": 0.85},
        "k30": {"n_comp": 30},
        "cap5": {"cap": 5.0},
        "no_breadth": {"drop": ["l2_entropy"]},
    },
}
DEFAULTS = {"share": 0.5, "n_comp": 20, "cap": None, "drop": [], "profile": "plain"}
STANDARDIZED = {
    "items": ["log_reviews", "rating_mean_shrunk", "log_price"],
    "users": ["log_reviews", "rating_mean_shrunk", "l2_entropy"],
}
NUMERIC_ORDER = {
    "items": ["log_reviews", "rating_mean_shrunk", "log_price", "price_missing"],
    "users": ["log_reviews", "rating_mean_shrunk", "l2_entropy"],
}


# ---------------------------------------------------------------- loading
def encoding_columns(out_dir, category, history):
    note = json.loads((out_dir / f"{category}_09_item_encoding_{history}.json").read_text(encoding="utf-8"))
    return list(note["history_items_per_column"])


def load(entity, history, a):
    d = a.data_dir / "processed" / "features" / history
    cat = a.category
    names = encoding_columns(a.out_dir, cat, history)
    if entity == "items":
        ns = pl.read_parquet(d / f"{cat}_items_numeric_scaled.parquet")
        raw = pl.read_parquet(d / f"{cat}_items_raw.parquet", columns=["parent_asin", "history_reviews", "rating_mean_raw"])
        cats = sparse.load_npz(d / f"{cat}_items_categories.npz").tocsr().astype(np.float64)
        ids = ns["parent_asin"].cast(pl.String).to_numpy()
        fit = ns["in_history"].to_numpy()
        info = {
            "mean_history_reviews": raw["history_reviews"].to_numpy().astype(float),
            "mean_rating_raw": raw["rating_mean_raw"].to_numpy().astype(float),  # nan without history
            "share_price_missing": ns["price_missing"].to_numpy().astype(float),
        }
        special = ~fit
    else:
        ns = pl.read_parquet(d / f"{cat}_users_numeric_scaled.parquet")
        raw = pl.read_parquet(d / f"{cat}_users_raw.parquet", columns=["user_id", "n_reviews", "rating_mean_raw"])
        cats = sparse.load_npz(d / f"{cat}_users_categories.npz").tocsr().astype(np.float64)
        ids = ns["user_id"].to_numpy()
        fit = np.ones(len(ids), dtype=bool)
        info = {
            "mean_reviews": raw["n_reviews"].to_numpy().astype(float),
            "mean_rating_raw": raw["rating_mean_raw"].to_numpy().astype(float),
            "share_low_activity": ns["low_activity"].to_numpy().astype(float),
        }
        special = ns["low_activity"].to_numpy()
    assert cats.shape[1] == len(names) and cats.shape[0] == len(ids)
    numeric = {c: ns[c].to_numpy().astype(np.float64) for c in NUMERIC_ORDER[entity]}
    return {
        "ids": ids, "fit": fit, "special": special, "numeric": numeric, "cats": cats,
        "names": names, "info": info, "dir": d,
    }


# -------------------------------------------------------------- integrity
def integrity(entity, history, a):
    d = a.data_dir / "processed" / "features" / history
    cat = a.category
    checks, notes = {}, {}
    idcol = "parent_asin" if entity == "items" else "user_id"
    suffixes = [""] if entity == "items" else ["", "_sqrt"]
    frames = {
        "raw": pl.read_parquet(d / f"{cat}_{entity}_raw.parquet"),
        "numeric_scaled": pl.read_parquet(d / f"{cat}_{entity}_numeric_scaled.parquet"),
    }
    for s in suffixes:
        frames[f"pca{s}"] = pl.read_parquet(d / f"{cat}_{entity}_pca{s}.parquet")
        if entity == "users" and s:
            frames[f"numeric_scaled{s}"] = pl.read_parquet(d / f"{cat}_{entity}_numeric_scaled{s}.parquet")
    ids = frames["raw"][idcol].cast(pl.String)
    checks["row_order_matches_across_files"] = all(f[idcol].cast(pl.String).equals(ids) for f in frames.values())
    checks["no_nulls_in_numeric_or_scores"] = all(
        sum(f.drop(idcol).null_count().row(0)) == 0 for k, f in frames.items() if k != "raw"
    )
    mats = {"categories": sparse.load_npz(d / f"{cat}_{entity}_categories.npz").tocsr()}
    for s in suffixes:
        mats[f"scaled{s}"] = sparse.load_npz(d / f"{cat}_{entity}_scaled{s}.npz").tocsr()
    checks["matrices_finite"] = all(np.isfinite(m.data).all() for m in mats.values())
    checks["matrix_rows_match_table"] = all(m.shape[0] == frames["raw"].height for m in mats.values())
    names = encoding_columns(a.out_dir, cat, history)
    l2 = [i for i, c in enumerate(names) if c.startswith("l2=")]
    l3 = [i for i, c in enumerate(names) if c.startswith("l3=")]
    cm = mats["categories"]
    if entity == "items":
        checks["each_item_in_one_group_per_level"] = bool(
            np.all(np.asarray(cm[:, l2].sum(axis=1)) == 1) and np.all(np.asarray(cm[:, l3].sum(axis=1)) == 1)
        )
        checks["price_missing_flag_preserved"] = bool(
            (frames["numeric_scaled"]["price_missing"].cast(pl.Boolean) == frames["raw"]["price_missing"]).all()
        )
    else:
        checks["profiles_sum_to_one_per_level"] = bool(
            np.allclose(cm[:, l2].sum(axis=1), 1) and np.allclose(cm[:, l3].sum(axis=1), 1)
        )
        n = frames["raw"]["n_reviews"]
        checks["flags_preserved"] = bool(
            (frames["raw"]["single_review"] == (n == 1)).all()
            and (frames["raw"]["low_activity"] == (n <= LOW_ACTIVITY_MAX)).all()
            and (frames["numeric_scaled"]["low_activity"] == frames["raw"]["low_activity"]).all()
        )
    z = frames["numeric_scaled"]
    notes["standardized_columns"] = {
        c: {
            "max_abs": float(np.abs(z[c]).max()),
            "share_beyond_3": float((np.abs(z[c]) > 3).mean()),
            "share_beyond_5": float((np.abs(z[c]) > 5).mean()),
        }
        for c in STANDARDIZED[entity]
    }
    return {"passed": all(checks.values()), "checks": checks, "notes": notes}


# ---------------------------------------------------------------- features
def total_variance(m):
    if sparse.issparse(m):
        mean = np.asarray(m.mean(axis=0)).ravel()
        mean_sq = np.asarray(m.multiply(m).mean(axis=0)).ravel()
        return float((mean_sq - mean**2).sum())
    return float(m.var(axis=0).sum())


def build_matrix(entity, data, settings):
    names = [c for c in NUMERIC_ORDER[entity] if c not in settings["drop"]]
    cols = []
    for c in names:
        x = data["numeric"][c]
        if settings["cap"] and c in STANDARDIZED[entity]:
            x = np.clip(x, -settings["cap"], settings["cap"])
        cols.append(x)
    numeric = np.column_stack(cols)
    cats = data["cats"]
    if settings["profile"] == "sqrt":
        cats = cats.copy()
        cats.data = np.sqrt(cats.data)
    fit = data["fit"]
    share = settings["share"]
    weight = np.sqrt(share / (1 - share) * total_variance(numeric[fit]) / total_variance(cats[np.flatnonzero(fit)]))
    x = np.hstack([numeric, (cats * weight).toarray()])
    return x, len(names), float(weight)


def pca_scores(x, fit, k):
    mean = x[fit].mean(axis=0)
    xc = x - mean
    cov = xc[fit].T @ xc[fit] / (fit.sum() - 1)
    values, vectors = np.linalg.eigh(cov)
    order = np.argsort(values)[::-1]
    values, vectors = values[order], vectors[:, order]
    return xc @ vectors[:, :k], float(values[:k].sum() / values.sum())


def check_against_saved(entity, data, scores, settings):
    """The default variant must reproduce the PCA saved in A5."""
    suffix = "_sqrt" if settings["profile"] == "sqrt" else ""
    frame = pl.read_parquet(data["dir"] / f"Electronics_{entity}_pca{suffix}.parquet")
    saved = frame.select(c for c in frame.columns if c.startswith("pc")).to_numpy()
    fit = data["fit"]
    corr = [abs(np.corrcoef(scores[fit, i], saved[fit, i])[0, 1]) for i in range(5)]
    return float(min(corr))


# ---------------------------------------------------------------- clustering
def run_kmeans(scores, fit, k, seed):
    model = KMeans(n_clusters=k, n_init=1, random_state=seed).fit(scores[fit])
    return model.predict(scores).astype(np.int16), float(model.inertia_)


def size_report(labels, fit, k):
    share = np.bincount(labels[fit], minlength=k) / fit.sum()
    return {
        "smallest_share": float(share.min()),
        "largest_share": float(share.max()),
        "clusters_below_0.5pct": int((share < TINY_SHARE).sum()),
        "clusters_above_40pct": int((share > BIG_SHARE).sum()),
    }


def separation(x, labels, fit, n_numeric):
    xf, lf = x[fit], labels[fit]
    k = int(labels.max()) + 1
    onehot = sparse.csr_matrix((np.ones(len(lf)), (np.arange(len(lf)), lf)), shape=(len(lf), k))
    counts = np.asarray(onehot.sum(axis=0)).ravel()
    counts = np.maximum(counts, 1)
    means = (onehot.T @ xf) / counts[:, None]
    grand = xf.mean(axis=0)
    between = (counts[:, None] * (means - grand) ** 2).sum(axis=0)
    total = ((xf - grand) ** 2).sum(axis=0)
    return {
        "numeric_share_of_between_cluster_spread": float(between[:n_numeric].sum() / between.sum()),
        "numeric_share_of_total_spread": float(total[:n_numeric].sum() / total.sum()),
        "between_cluster_share_of_total_spread": float(between.sum() / total.sum()),
    }


def special_report(labels, fit, special, k):
    if special.sum() == 0:
        return None
    counts = np.bincount(labels[special], minlength=k)
    top = int(counts.argmax())
    cluster_share_in_fit = float((labels[fit] == top).mean())
    return {
        "group_size": int(special.sum()),
        "top_cluster": top,
        "share_in_top_cluster": float(counts[top] / counts.sum()),
        "that_cluster_share_of_fitted_rows": cluster_share_in_fit,
    }


def profile_report(entity, data, labels, k):
    fit = data["fit"]
    idx = np.flatnonzero(fit)
    lf = labels[idx]
    onehot = sparse.csr_matrix((np.ones(len(lf)), (np.arange(len(lf)), lf)), shape=(len(lf), k))
    counts = np.maximum(np.asarray(onehot.sum(axis=0)).ravel(), 1)
    means = np.asarray((onehot.T @ data["cats"][idx]).todense()) / counts[:, None]
    l2 = [i for i, c in enumerate(data["names"]) if c.startswith("l2=")]
    out = []
    for c in range(k):
        order = sorted(l2, key=lambda i: -means[c, i])[:3]
        row = {
            "cluster": c,
            "share": float(counts[c] / len(idx)),
            "top_level2": {data["names"][i][3:]: round(float(means[c, i]), 3) for i in order},
        }
        for name, values in data["info"].items():
            v = values[idx][lf == c]
            row[name] = float(np.nanmean(v)) if np.isfinite(v).any() else None
        out.append(row)
    return out


# ---------------------------------------------------------------- main loop
def process(entity, data, name, settings, seeds, full):
    x, n_numeric, weight = build_matrix(entity, data, settings)
    scores, variance_kept = pca_scores(x, data["fit"], settings["n_comp"])
    result = {
        "settings": {k: v for k, v in settings.items()},
        "category_weight": weight,
        "pca_variance_kept": variance_kept,
        "k": {},
    }
    if name == "base" or settings["profile"] == "sqrt" and settings["share"] == DEFAULTS["share"] and not settings["drop"] and not settings["cap"] and settings["n_comp"] == DEFAULTS["n_comp"]:
        if settings["n_comp"] >= 5:
            result["matches_saved_pca_min_abs_correlation"] = check_against_saved(entity, data, scores, settings)
    labels = {}
    fit = data["fit"]
    for k in K_VALUES:
        runs = {s: run_kmeans(scores, fit, k, s) for s in seeds}
        labels[k] = runs[seeds[0]][0]
        entry = {}
        if full:
            pairs = [(a, b) for i, a in enumerate(seeds) for b in seeds[i + 1:]]
            entry = {
                **size_report(labels[k], fit, k),
                "seed_agreement_ari": float(np.mean([adjusted_rand_score(runs[a][0][fit], runs[b][0][fit]) for a, b in pairs])),
                "seed_agreement_ari_min": float(np.min([adjusted_rand_score(runs[a][0][fit], runs[b][0][fit]) for a, b in pairs])),
                "inertia_seed0": runs[seeds[0]][1],
                **separation(x, labels[k], fit, n_numeric),
                "special_group": special_report(labels[k], fit, data["special"], k),
            }
            rng = np.random.default_rng(0)
            sample = rng.choice(np.flatnonzero(fit), size=min(SILHOUETTE_SAMPLE, int(fit.sum())), replace=False)
            entry["silhouette_sample"] = float(silhouette_score(scores[sample], labels[k][sample]))
            if k == PROFILE_K:
                entry["clusters"] = profile_report(entity, data, labels[k], k)
        result["k"][str(k)] = entry
    return result, labels, scores


def main():
    root = Path(__file__).resolve().parents[1]
    p = argparse.ArgumentParser()
    p.add_argument("--entity", choices=["items", "users"], required=True)
    p.add_argument("--history", choices=WINDOWS, default="train", help="window the checks are reported for")
    p.add_argument("--category", default="Electronics")
    p.add_argument("--data-dir", type=Path, default=root / "data")
    p.add_argument("--out-dir", type=Path, default=root / "results" / "preprocessing")
    p.add_argument("--share", type=float, help="category share used as the default (the final items use 0.85)")
    p.add_argument("--variants", help="comma-separated subset of variants to run")
    p.add_argument("--tag", default="", help="suffix for the output files, so a sensitivity run does not overwrite the main one")
    a = p.parse_args()
    if a.share is not None:
        DEFAULTS["share"] = a.share
    other = [w for w in WINDOWS if w != a.history][0]
    entity = a.entity
    start = time.time()

    report = {
        "entity": entity, "history": a.history, "compared_with_window": other,
        "k_values": K_VALUES, "seeds": SEEDS, "profile_k": PROFILE_K,
        "integrity": {w: integrity(entity, w, a) for w in WINDOWS},
        "variants": {},
    }
    for w, r in report["integrity"].items():
        print(f"integrity {w}: {'passed' if r['passed'] else 'FAILED'} {r['checks']}", flush=True)

    primary, secondary = load(entity, a.history, a), load(entity, other, a)
    assert np.array_equal(primary["ids"], secondary["ids"]), "row order differs between windows"
    shared = primary["fit"] & secondary["fit"]
    labels_out = {}
    for name, overrides in VARIANTS[entity].items():
        if a.variants and name not in a.variants.split(","):
            continue
        settings = {**DEFAULTS, **overrides}
        result, lab_a, _ = process(entity, primary, name, settings, SEEDS, full=True)
        _, lab_b, _ = process(entity, secondary, name, settings, SEEDS[:1], full=False)
        for k in K_VALUES:
            result["k"][str(k)]["window_agreement_ari"] = float(
                adjusted_rand_score(lab_a[k][shared], lab_b[k][shared])
            )
            result["k"][str(k)]["window_agreement_entities"] = int(shared.sum())
            labels_out[f"{name}|{k}"] = lab_a[k]
        report["variants"][name] = result
        print(f"[{time.time() - start:5.0f}s] {name} done", flush=True)

    # Compact comparison table.
    rows = []
    for name, r in report["variants"].items():
        for k, e in r["k"].items():
            s = e["special_group"] or {}
            rows.append({
                "variant": name, "k": int(k),
                "smallest": round(e["smallest_share"], 4), "largest": round(e["largest_share"], 3),
                "tiny": e["clusters_below_0.5pct"], "big": e["clusters_above_40pct"],
                "seed_ari": round(e["seed_agreement_ari"], 3), "window_ari": round(e["window_agreement_ari"], 3),
                "silhouette": round(e["silhouette_sample"], 3),
                "numeric_share_of_between": round(e["numeric_share_of_between_cluster_spread"], 3),
                "special_top_share": round(s.get("share_in_top_cluster", float("nan")), 3),
                "special_cluster_overall_share": round(s.get("that_cluster_share_of_fitted_rows", float("nan")), 3),
            })
    report["comparison"] = rows

    a.out_dir.mkdir(parents=True, exist_ok=True)
    out = a.out_dir / f"{a.category}_15_a7_{entity}_{a.history}{a.tag}.json"
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    np.savez_compressed(a.out_dir / f"{a.category}_15_a7_{entity}_{a.history}{a.tag}_labels.npz", **labels_out)
    print(pl.DataFrame(rows))
    print(f"report written to {out}  ({time.time() - start:.0f}s)")


if __name__ == "__main__":
    pl.Config.set_tbl_rows(100)
    pl.Config.set_tbl_cols(20)
    main()
