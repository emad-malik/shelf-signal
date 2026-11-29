#!/usr/bin/env python3
"""Step 1: data collection (Amazon Reviews 2023, one category).

Downloads the authors' 5-core timestamp splits (train/valid/test), prints
dataset stats, draws a ~100k-interaction user sample, and pulls item metadata
for the sampled items only. Cleaning, feature engineering and re-splitting
are NOT done here.

Run order (from ~/aml-esp on the server, inside tmux):
    python scripts/01_collect_data.py --stats-only     # look at the data first
    python scripts/01_collect_data.py                  # full run
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

REPO = "McAuley-Lab/Amazon-Reviews-2023"
COLS = ["user_id", "parent_asin", "rating", "timestamp"]
SPLITS = ["train", "valid", "test"]
META_KEEP = ["parent_asin", "title", "main_category", "categories", "price"]


def download(filename, raw_dir):
    from huggingface_hub import hf_hub_download

    return hf_hub_download(REPO, filename, repo_type="dataset", local_dir=raw_dir)


def load_splits(category, raw_dir):
    frames = []
    for s in SPLITS:
        path = download(f"benchmark/5core/timestamp/{category}.{s}.csv", raw_dir)
        df = pd.read_csv(
            path,
            usecols=COLS,
            dtype={"user_id": str, "parent_asin": str, "rating": "float32", "timestamp": "int64"},
        )
        df["split"] = s
        print(f"loaded {s}: {len(df):,} rows")
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    df["split"] = df["split"].astype("category")
    return df


def describe(df):
    users = {s: set(df.loc[df["split"] == s, "user_id"]) for s in SPLITS}
    train_n = df[df["split"] == "train"].groupby("user_id").size()
    later = users["valid"] | users["test"]
    stats = {
        "rows": {s: int((df["split"] == s).sum()) for s in SPLITS},
        "users": {s: len(users[s]) for s in SPLITS},
        "users_total": int(df["user_id"].nunique()),
        "items_total": int(df["parent_asin"].nunique()),
        "users_in_train_and_later": len(users["train"] & later),
        "users_only_after_cutoff": len(later - users["train"]),
        "duplicate_user_item_pairs": int(df.duplicated(["user_id", "parent_asin"]).sum()),
        "train_reviews_per_user_quantiles": {
            str(q): float(train_n.quantile(q)) for q in [0.1, 0.25, 0.5, 0.75, 0.9, 0.99]
        },
        "rating_counts": {str(k): int(v) for k, v in df["rating"].value_counts().sort_index().items()},
        "time_range": {
            s: [
                str(pd.to_datetime(df.loc[df["split"] == s, "timestamp"].min(), unit="ms")),
                str(pd.to_datetime(df.loc[df["split"] == s, "timestamp"].max(), unit="ms")),
            ]
            for s in SPLITS
        },
    }
    print(json.dumps(stats, indent=2))
    return stats


def sample_users(df, target, n_strata, seed):
    """Users with train history AND a later review, stratified by train activity.
    Each stratum gets an equal share of the interaction budget."""
    rng = np.random.default_rng(seed)
    train_n = df[df["split"] == "train"].groupby("user_id").size()
    later = pd.Index(df.loc[df["split"] != "train", "user_id"].unique())
    elig = train_n[train_n.index.isin(later)]
    total_n = df.groupby("user_id").size().reindex(elig.index)
    strata = pd.qcut(elig.rank(method="first"), n_strata, labels=False)
    budget = target / n_strata
    chosen = []
    for k in range(n_strata):
        mask = (strata == k).to_numpy()
        users = elig.index[mask].to_numpy()
        print(
            f"stratum {k}: {len(users):,} eligible users, "
            f"train reviews {elig[mask].min()} to {elig[mask].max()}"
        )
        rng.shuffle(users)
        counts = total_n.loc[users].to_numpy()
        used = 0
        for u, c in zip(users, counts):
            if used + c <= budget:
                chosen.append(u)
                used += c
                if used >= 0.99 * budget:
                    break
        print(f"  picked users so far: {len(chosen):,} ({used:,} interactions in this stratum)")
    return chosen, strata


def collect_meta(category, item_ids, raw_dir):
    path = download(f"raw/meta_categories/meta_{category}.jsonl", raw_dir)
    need = set(item_ids)
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            if d.get("parent_asin") in need:
                row = {k: d.get(k) for k in META_KEEP}
                row["price"] = None if row["price"] is None else str(row["price"])
                rows.append(row)
                if len(rows) == len(need):
                    break
    print(f"metadata found for {len(rows):,} of {len(need):,} items")
    return pd.DataFrame(rows)


def main():
    root = Path(__file__).resolve().parents[1]
    p = argparse.ArgumentParser()
    p.add_argument("--category", default="Electronics")
    p.add_argument("--target-interactions", type=int, default=100_000)
    p.add_argument("--n-strata", type=int, default=3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--data-dir", type=Path, default=root / "data")
    p.add_argument("--stats-only", action="store_true")
    p.add_argument("--skip-meta", action="store_true")
    a = p.parse_args()

    raw_dir = a.data_dir / "raw"
    out_dir = a.data_dir / "processed"
    raw_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = load_splits(a.category, raw_dir)
    stats = describe(df)
    (out_dir / f"{a.category}_full_stats.json").write_text(json.dumps(stats, indent=2))
    if a.stats_only:
        return

    chosen, _ = sample_users(df, a.target_interactions, a.n_strata, a.seed)
    sample = df[df["user_id"].isin(set(chosen))].reset_index(drop=True)
    sample.to_parquet(out_dir / f"{a.category}_sample_interactions.parquet", index=False)

    summary = {
        "category": a.category,
        "seed": a.seed,
        "target_interactions": a.target_interactions,
        "n_strata": a.n_strata,
        "users": len(chosen),
        "items": int(sample["parent_asin"].nunique()),
        "rows_per_split": {s: int((sample["split"] == s).sum()) for s in SPLITS},
    }
    if not a.skip_meta:
        meta = collect_meta(a.category, sample["parent_asin"].unique(), raw_dir)
        meta.to_parquet(out_dir / f"{a.category}_sample_items.parquet", index=False)
        summary["items_with_metadata"] = len(meta)
    (out_dir / f"{a.category}_sample_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
