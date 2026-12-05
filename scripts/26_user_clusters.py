#!/usr/bin/env python3
"""Clustering comparison, plan step 2: fit the bounded K-Means, GMM and HDBSCAN candidates
on the frozen 20-PC user representation (all history users of the window).

Model budget (12 of the plan's 14 configurations; DEC is script 27):
    kmeans_k{5,10}                       n_init=10
    gmm_k{5,10}_{diag,full}              reg_covar=1e-4, k-means init, n_init=3, max_iter=500;
                                         labels = highest posterior probability; convergence recorded
    hdbscan_mcs{500,1000,2000}_ms{5,15}  Euclidean, excess-of-mass extraction, noise kept as -1
HDBSCAN is deterministic, so it is fitted once (seed 0) and never repeated across seeds.

    py -3.12 scripts/26_user_clusters.py --sample 10000               # timing run, saves nothing
    py -3.12 scripts/26_user_clusters.py                              # initial screen, seed 0
    py -3.12 scripts/26_user_clusters.py --family hdbscan
    py -3.12 scripts/26_user_clusters.py --configs kmeans_k5 --seeds 1 2   # seed repeats of a selected config

Writes label sets and diagnostics (see clustercommon.py). Never reads targets.
"""
import argparse
import time

import numpy as np
import polars as pl
import sklearn
from sklearn.cluster import HDBSCAN, KMeans
from sklearn.mixture import GaussianMixture

import clustercommon as C

CONFIGS = {}
for k in (5, 10):
    CONFIGS[f"kmeans_k{k}"] = ("kmeans", {"k": k})
for k in (5, 10):
    for cov in ("diag", "full"):
        CONFIGS[f"gmm_k{k}_{cov}"] = ("gmm", {"k": k, "cov": cov})
for mcs in (500, 1000, 2000):
    for ms in (5, 15):
        CONFIGS[f"hdbscan_mcs{mcs}_ms{ms}"] = ("hdbscan", {"min_cluster_size": mcs, "min_samples": ms})

KMEANS_N_INIT = 10
GMM_REG_COVAR = 1e-4
GMM_N_INIT = 3
GMM_MAX_ITER = 500


def fit(kind, prm, X, seed, n_jobs):
    if kind == "kmeans":
        m = KMeans(n_clusters=prm["k"], n_init=KMEANS_N_INIT, random_state=seed).fit(X)
        return m.labels_, {}, {"inertia": float(m.inertia_), "n_iter": int(m.n_iter_), "n_init": KMEANS_N_INIT}
    if kind == "gmm":
        m = GaussianMixture(n_components=prm["k"], covariance_type=prm["cov"], reg_covar=GMM_REG_COVAR,
                            n_init=GMM_N_INIT, max_iter=GMM_MAX_ITER, init_params="kmeans", random_state=seed).fit(X)
        proba = m.predict_proba(X)
        maxp = proba.max(axis=1)
        info = {"converged": bool(m.converged_), "n_iter": int(m.n_iter_), "lower_bound": float(m.lower_bound_),
                "bic": float(m.bic(X)), "reg_covar": GMM_REG_COVAR, "n_init": GMM_N_INIT, "max_iter": GMM_MAX_ITER,
                "mean_max_posterior": float(maxp.mean()), "share_max_posterior_below_0.5": float((maxp < 0.5).mean()),
                "weights": [float(x) for x in m.weights_]}
        if not m.converged_:
            print(f"    WARNING: GMM did not converge in {GMM_MAX_ITER} iterations")
        return proba.argmax(axis=1), {"max_posterior": maxp.astype(np.float32)}, info
    if kind == "hdbscan":
        m = HDBSCAN(min_cluster_size=prm["min_cluster_size"], min_samples=prm["min_samples"], metric="euclidean",
                    cluster_selection_method="eom", n_jobs=n_jobs).fit(X)
        return m.labels_, {"membership_probability": m.probabilities_.astype(np.float32)}, {
            "metric": "euclidean", "cluster_selection_method": "eom"} | prm
    raise ValueError(kind)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--history", choices=["train", "train_valid"], default="train")
    p.add_argument("--family", choices=["kmeans", "gmm", "hdbscan", "all"], default="all")
    p.add_argument("--configs", nargs="*", help="subset of config names")
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--sample", type=int, default=0, help="fit on a random subset to time each config; saves nothing")
    p.add_argument("--n-jobs", type=int, default=-1)
    a = p.parse_args()

    X, profile, settings = C.load_user_pcs(a.history)
    if a.sample:
        idx = np.sort(np.random.default_rng(0).choice(len(X), a.sample, replace=False))
        X, profile = X[idx], profile.select(pl.all().gather(idx))
    print(f"users: {len(X)}  dims: {X.shape[1]}  history: {a.history}" + ("  (SAMPLE RUN, nothing saved)" if a.sample else ""))

    names = [n for n, (kind, _) in CONFIGS.items() if a.family in ("all", kind)]
    if a.configs:
        unknown = set(a.configs) - set(CONFIGS)
        assert not unknown, f"unknown configs {unknown}"
        names = [n for n in names if n in a.configs]
    timings = {}
    for name in names:
        kind, prm = CONFIGS[name]
        for seed in a.seeds:
            if kind == "hdbscan" and seed != 0:
                print(f"{name}: deterministic, skipping seed {seed}")
                continue
            t0 = time.time()
            labels, extra, info = fit(kind, prm, X, seed, a.n_jobs)
            fit_s = time.time() - t0
            diag = C.diagnostics(X, labels, profile)
            timings[C.set_name(name, seed)] = fit_s
            fmt = lambda x, nd: "n/a" if x is None else f"{x:.{nd}f}"
            print(f"{C.set_name(name, seed):28s} fit {fit_s:7.1f}s  clusters {diag['n_clusters']:3d}  "
                  f"noise {diag['noise_share']:.3f}  largest {fmt(diag['largest_cluster_share'], 3)}  "
                  f"sil {fmt(diag['silhouette_sampled'], 4)}  DB {fmt(diag['davies_bouldin'], 3)}")
            if a.sample:
                continue
            C.save_labels(a.history, name, seed, labels, extra)
            C.write_diag(a.history, name, seed, {
                "config": name, "family": kind, "seed": seed, "history_window": a.history, "params": prm,
                "fit_seconds": fit_s, "fit_info": info, "space": "shared 20-PC user space",
                "representation": settings, "sklearn": sklearn.__version__, "clustering": diag})
    if a.sample:
        print("\nsample timings (s):", {k: round(v, 1) for k, v in timings.items()})


if __name__ == "__main__":
    main()
