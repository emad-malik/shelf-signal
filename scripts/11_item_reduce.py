#!/usr/bin/env python3
"""Step 3, A5 (items): PCA on the scaled item matrix.

Fitted on items with history in one window, then applied to every item. Each
window is fitted on its own. Components are nested, so the first k columns of
the saved projection are the k-component PCA; the component count is chosen
later by slicing, not by refitting. The data is centred, not whitened.

Writes, under data/processed/features/<history>/:
    <category>_items_pca.parquet          first --save-components scores per item
    <category>_items_pca_model.npz        mean, components and variances (full fit)
and a JSON note comparing how much variance each component count keeps.

    python scripts/11_item_reduce.py --history train
    python scripts/11_item_reduce.py --history train_valid
"""
import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl
from scipy import sparse
from sklearn.decomposition import PCA

WINDOWS = ["train", "train_valid"]
COUNTS = [2, 3, 5, 8, 10, 15, 20, 30, 40, 50, 75, 100]
TARGETS = [0.5, 0.7, 0.8, 0.9, 0.95, 0.99]
SEED = 42


def loading_summary(components, columns, n_numeric, top=4, n_components=6):
    """For the first components: top loadings, and the share of squared
    loading held by the numeric columns."""
    out = []
    for i in range(n_components):
        w = components[i]
        order = np.argsort(-np.abs(w))[:top]
        out.append(
            {
                "component": i + 1,
                "numeric_share_of_loading": float((w[:n_numeric] ** 2).sum()),
                "top_loadings": {columns[j]: round(float(w[j]), 3) for j in order},
            }
        )
    return out


def main():
    root = Path(__file__).resolve().parents[1]
    p = argparse.ArgumentParser()
    p.add_argument("--history", choices=WINDOWS, required=True)
    p.add_argument("--category", default="Electronics")
    p.add_argument("--data-dir", type=Path, default=root / "data")
    p.add_argument("--out-dir", type=Path, default=root / "results" / "preprocessing")
    p.add_argument("--save-components", type=int, default=50)
    a = p.parse_args()

    feature_dir = a.data_dir / "processed" / "features" / a.history
    prefix = f"{a.category}_items"
    scaling_note = json.loads(
        (a.out_dir / f"{a.category}_10_item_scaling_{a.history}.json").read_text(encoding="utf-8")
    )
    columns = scaling_note["columns"]
    n_numeric = 4  # log_reviews, rating_mean_shrunk, log_price, price_missing
    assert columns[:n_numeric] == ["log_reviews", "rating_mean_shrunk", "log_price", "price_missing"]

    ids = pl.read_parquet(feature_dir / f"{prefix}_numeric_scaled.parquet", columns=["parent_asin", "in_history"])
    matrix = sparse.load_npz(feature_dir / f"{prefix}_scaled.npz")
    assert matrix.shape == (ids.height, len(columns)), "scaled matrix does not match its note"
    x = matrix.toarray()
    mask = ids["in_history"].to_numpy()
    assert np.isfinite(x).all(), "non-finite values in the scaled matrix"

    pca = PCA(svd_solver="full", random_state=SEED).fit(x[mask])
    ratio = pca.explained_variance_ratio_
    cumulative = np.cumsum(ratio)
    total_variance = float(pca.explained_variance_.sum())

    k = min(a.save_components, len(ratio))
    scores = pca.transform(x)[:, :k]
    assert np.isfinite(scores).all(), "non-finite scores"
    assert np.allclose(scores[mask].mean(axis=0), 0, atol=1e-8), "history scores are not centred"
    assert np.allclose(scores[mask].var(axis=0, ddof=1), pca.explained_variance_[:k]), "score variance mismatch"

    frame = ids.hstack(pl.DataFrame({f"pc{i + 1}": scores[:, i] for i in range(k)}))
    frame.write_parquet(feature_dir / f"{prefix}_pca.parquet")
    np.savez(
        feature_dir / f"{prefix}_pca_model.npz",
        mean=pca.mean_,
        components=pca.components_,
        explained_variance=pca.explained_variance_,
    )

    # Reconstruction error of the held-out-by-fit items (all items, same fit).
    def reconstruction_error(n):
        z = (x - pca.mean_) @ pca.components_[:n].T
        r = z @ pca.components_[:n] + pca.mean_
        return {
            "history_items": float(((x[mask] - r[mask]) ** 2).sum(axis=1).mean()),
            "items_without_history": float(((x[~mask] - r[~mask]) ** 2).sum(axis=1).mean()) if (~mask).any() else None,
        }

    report = {
        "history": a.history,
        "checks_passed": True,
        "fitted_on_items": int(mask.sum()),
        "projected_items": int(ids.height),
        "input_columns": len(columns),
        "saved_components": k,
        "total_variance": total_variance,
        "numeric_block_share_of_variance": float(x[mask][:, :n_numeric].var(axis=0).sum() / total_variance),
        "cumulative_variance_by_components": {
            str(n): float(cumulative[n - 1]) for n in COUNTS if n <= len(ratio)
        },
        "components_needed_for_variance": {
            f"{t:.0%}": int(np.searchsorted(cumulative, t) + 1) for t in TARGETS
        },
        "first_10_components_variance_ratio": [float(r) for r in ratio[:10]],
        "mean_squared_reconstruction_error": {
            str(n): reconstruction_error(n) for n in [5, 10, 20, 50] if n <= len(ratio)
        },
        "loadings": loading_summary(pca.components_, columns, n_numeric),
    }
    report_path = a.out_dir / f"{a.category}_11_item_pca_{a.history}.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"report written to {report_path}")


if __name__ == "__main__":
    main()
