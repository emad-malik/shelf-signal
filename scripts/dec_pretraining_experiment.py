#!/usr/bin/env python3
"""Isolated DEC pretraining-factor experiment; see dec_pretraining_experiment.md.

Run only at the user's discretion. Never writes to existing model or comparison paths.
"""
import argparse
import copy
import csv
import hashlib
import importlib.util
import itertools
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
import sklearn
import torch
from sklearn.metrics import adjusted_rand_score
from threadpoolctl import threadpool_limits

import clustercommon as C

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "results" / "clustering" / "train" / "dec_pretraining_experiment"
DEC_PATH = ROOT / "scripts" / "27_dec_clusters.py"
spec = importlib.util.spec_from_file_location("dec_reference", DEC_PATH)
D = importlib.util.module_from_spec(spec)
spec.loader.exec_module(D)

# 2x2 factorial on split 0; split sensitivity at fixed init/order (0,0).
DESIGN = [(s, i, o) for s in (0,) for i in (0, 1) for o in (0, 1)] + [
    (1, 0, 0), (2, 0, 0)]
KM_DEC_SEED = 0
K_VALUES = (5, 10)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def train(X, split_seed, init_seed, order_seed, epochs):
    perm = np.random.default_rng(split_seed).permutation(len(X))
    n_val = int(round(D.PRE_VAL_SHARE * len(X)))
    va = torch.from_numpy(perm[:n_val])
    tr = torch.from_numpy(perm[n_val:])
    assert len(va) > 0 and len(tr) > 0 and len(set(va.tolist()) & set(tr.tolist())) == 0
    torch.manual_seed(init_seed)
    model = D.AE()
    opt = torch.optim.Adam(model.parameters(), lr=D.PRE_LR)
    loss_fn = torch.nn.MSELoss()
    g = torch.Generator().manual_seed(order_seed)
    best, best_state, best_epoch, wait = float("inf"), None, 0, 0
    hist = []
    for ep in range(epochs):
        model.train()
        order = tr[torch.randperm(len(tr), generator=g)]
        total = 0.0
        for start in range(0, len(order), D.BATCH):
            xb = X[order[start:start + D.BATCH]]
            opt.zero_grad()
            loss = loss_fn(model(xb), xb)
            loss.backward()
            opt.step()
            total += loss.item() * len(xb)
        model.eval()
        with torch.no_grad():
            val = loss_fn(model(X[va]), X[va]).item()
        if not np.isfinite(val):
            raise ValueError(f"Non-finite validation loss at epoch {ep + 1}")
        hist.append({"epoch": ep + 1, "train_mse": total / len(tr), "val_mse": val})
        if val < best * (1 - D.PRE_MIN_REL_IMPROVEMENT):
            best, best_state, best_epoch, wait = val, copy.deepcopy(model.state_dict()), ep + 1, 0
        else:
            wait += 1
            if wait >= D.PRE_PATIENCE:
                break
    model.load_state_dict(best_state)
    return model, {"best_epoch": best_epoch, "epochs_run": len(hist), "best_val_mse": best,
                   "stopped_early": len(hist) < epochs, "history": hist}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-id", required=True, help="new simple name; existing directories are refused")
    p.add_argument("--smoke", action="store_true", help="2,000 users, 2 epochs and 2 DEC updates; not scientific results")
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--epochs", type=int, choices=(100, 200), default=100,
                   help="pretraining epoch cap; default 100, use 200 for the bounded longer-budget comparison")
    a = p.parse_args()
    if not a.run_id.isascii() or not a.run_id.replace("-", "").replace("_", "").isalnum():
        p.error("run-id must contain only ASCII letters, numbers, hyphens or underscores")
    if a.threads < 1:
        p.error("threads must be positive")
    torch.set_num_threads(a.threads)
    Xn, profile, settings = C.load_user_pcs("train")
    if len(Xn) != 115051:
        raise ValueError(f"Expected 115051 train users, got {len(Xn)}")
    user_idx = profile["user_idx"].to_numpy()
    if a.smoke:
        idx = np.sort(np.random.default_rng(123).choice(len(Xn), 2000, replace=False))
        Xn, user_idx = Xn[idx], user_idx[idx]
    X = torch.from_numpy(Xn.astype(np.float32))
    out = BASE / a.run_id
    # Exclusive creation protects past runs and all shared results.
    out.mkdir(parents=True, exist_ok=False)
    D.DEC_MAX_UPDATES = 2 if a.smoke else 100
    epochs = 2 if a.smoke else a.epochs
    inputs = [Path(__file__), DEC_PATH, ROOT / "scripts/clustercommon.py",
              ROOT / "data/processed/features/train/Electronics_users_features.parquet",
              ROOT / "data/processed/recommendation/user_registry.parquet",
              ROOT / "results/preprocessing/Electronics_17_final_features_train.json"]
    manifest = {"status": "running", "mode": "smoke" if a.smoke else "full", "users": len(X),
                "design": [{"split": s, "initialisation": i, "minibatch_order": o} for s, i, o in DESIGN],
                "epochs_cap": epochs, "dec_updates_cap": D.DEC_MAX_UPDATES,
                "km_and_dec_seed": KM_DEC_SEED, "k_values": list(K_VALUES), "settings": settings,
                "python": sys.version, "platform": platform.platform(), "torch": torch.__version__,
                "numpy": np.__version__, "polars": pl.__version__, "sklearn": sklearn.__version__,
                "threads": a.threads, "inputs_sha256": {str(x.relative_to(ROOT)): digest(x) for x in inputs}}
    baseline = None
    if not a.smoke and epochs == 200:
        baseline = BASE / "full_01"
        old = json.loads((baseline / "manifest.json").read_text(encoding="utf-8"))
        if old["status"] != "complete" or old["mode"] != "full" or old["epochs_cap"] != 100:
            raise ValueError("full_01 must be a complete 100-epoch baseline")
        for key in ("users", "design", "dec_updates_cap", "km_and_dec_seed", "k_values", "settings", "python", "torch", "numpy", "polars", "sklearn", "threads"):
            if old[key] != manifest[key]:
                raise ValueError(f"baseline differs in {key}: {old[key]} vs {manifest[key]}")
        for path in inputs[1:]:
            key = str(path.relative_to(ROOT))
            if old["inputs_sha256"].get(key) != manifest["inputs_sha256"][key]:
                raise ValueError(f"baseline input hash differs: {key}")
        for split, init, order in DESIGN:
            name = f"split{split}_init{init}_order{order}"
            if not (baseline / f"{name}_labels.parquet").is_file():
                raise FileNotFoundError(f"baseline labels missing: {name}")
        if not (baseline / "runs.csv").is_file():
            raise FileNotFoundError("baseline runs.csv missing")
        manifest["baseline"] = str(baseline.relative_to(ROOT))
        manifest["baseline_manifest_sha256"] = digest(baseline / "manifest.json")
    write_json(out / "manifest.json", manifest)
    all_labels, rows = {}, []
    started = time.time()
    with threadpool_limits(limits=a.threads):
        for split, init, order in DESIGN:
            name = f"split{split}_init{init}_order{order}"
            print(f"Training {name}", flush=True)
            t = time.time()
            model, info = train(X, split, init, order, epochs)
            torch.save({"state": model.state_dict(), "factors": [split, init, order], "pretrain_info": info},
                       out / f"{name}_ae.pt")
            write_json(out / f"{name}_training.json", info)
            train_seconds = time.time() - t
            columns = {"user_idx": user_idx}
            for k in K_VALUES:
                t = time.time()
                labels, maxq, z, z0, initial, fit = D.dec_refine(model, X, k, KM_DEC_SEED)
                if len(np.unique(initial)) != k or len(np.unique(labels)) != k:
                    raise ValueError(f"{name} K={k}: empty cluster; inspect partial output")
                assert len(labels) == len(user_idx) and np.isfinite(maxq).all()
                columns[f"aekm_k{k}"] = initial
                columns[f"dec_k{k}"] = labels
                columns[f"dec_k{k}_max_q"] = maxq
                all_labels[(name, k, "aekm")] = initial
                all_labels[(name, k, "dec")] = labels
                sizes = np.bincount(labels, minlength=k)
                rows.append({"run": name, "split_seed": split, "init_seed": init, "order_seed": order,
                             "k": k, "best_epoch": info["best_epoch"], "epochs_run": info["epochs_run"],
                             "best_val_mse": info["best_val_mse"], "pretrain_seconds": train_seconds,
                             "refinement_seconds": time.time()-t, "converged": fit["converged"],
                             "target_updates": fit["target_updates"],
                             "last_checked_label_change": fit["label_change_history"][-1],
                             "aekm_dec_ari": float(adjusted_rand_score(initial, labels)),
                             "dec_min_share": float(sizes.min()/len(X)),
                             "dec_max_share": float(sizes.max()/len(X))})
                write_json(out / f"{name}_k{k}_dec.json", fit)
                print(f"  K={k}: updates={fit['target_updates']} converged={fit['converged']}", flush=True)
            pl.DataFrame(columns).write_parquet(out / f"{name}_labels.parquet")
    pairs = []
    for (sa, ia, oa), (sb, ib, ob) in itertools.combinations(DESIGN, 2):
        changed = [label for label, x, y in (("split", sa, sb), ("initialisation", ia, ib), ("order", oa, ob)) if x != y]
        if len(changed) != 1:
            continue
        na, nb = f"split{sa}_init{ia}_order{oa}", f"split{sb}_init{ib}_order{ob}"
        for k in K_VALUES:
            for method in ("aekm", "dec"):
                pairs.append({"factor_changed": changed[0], "run_a": na, "run_b": nb,
                              "k": k, "method": method,
                              "ari": float(adjusted_rand_score(all_labels[(na, k, method)], all_labels[(nb, k, method)]))})
    write_csv(out / "runs.csv", rows)
    write_csv(out / "one_factor_pairs.csv", pairs)
    if baseline is not None:
        with (baseline / "runs.csv").open(newline="", encoding="utf-8") as f:
            old_rows = {(r["run"], int(r["k"])): r for r in csv.DictReader(f)}
        comparison = []
        for row in rows:
            name, k = row["run"], row["k"]
            previous = old_rows[(name, k)]
            old_labels = pl.read_parquet(baseline / f"{name}_labels.parquet")
            if not np.array_equal(old_labels["user_idx"].to_numpy(), user_idx):
                raise ValueError(f"baseline user alignment differs: {name}")
            for method in ("aekm", "dec"):
                comparison.append({"run": name, "k": k, "method": method,
                                   "ari_100_vs_200": float(adjusted_rand_score(
                                       old_labels[f"{method}_k{k}"].to_numpy(), all_labels[(name, k, method)])),
                                   "best_val_mse_100": float(previous["best_val_mse"]),
                                   "best_val_mse_200": row["best_val_mse"],
                                   "best_epoch_100": int(previous["best_epoch"]),
                                   "best_epoch_200": row["best_epoch"],
                                   "epochs_run_200": row["epochs_run"],
                                   "dec_converged_100": previous["converged"],
                                   "dec_converged_200": row["converged"]})
        write_csv(out / "budget_comparison.csv", comparison)
    manifest["status"] = "complete"
    manifest["elapsed_seconds"] = time.time() - started
    write_json(out / "manifest.json", manifest)
    print(f"Complete: {out}", flush=True)


if __name__ == "__main__":
    main()
