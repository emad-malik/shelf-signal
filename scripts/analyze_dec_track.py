#!/usr/bin/env python3
"""Read-only DEC audit; writes only results/clustering/train/dec_analysis/.

Run: py -3.12 scripts/analyze_dec_track.py
Add --fixed-embedding-control to rerun K-Means seeds 0/1/2 on each saved AE.
No DEC retraining, target reads, recommendation evaluation or shared-file edits.
"""
import argparse
import hashlib
import importlib.util
import json
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score
from threadpoolctl import threadpool_limits

import clustercommon as C

OUT = C.ROOT / "results/clustering/train/dec_analysis"


def module(name, filename):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(filename))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def matched(a, b, k):
    tab = np.bincount(a * k + b, minlength=k * k).reshape(k, k)
    ia, ib = linear_sum_assignment(-tab)
    union = tab.sum(1)[:, None] + tab.sum(0)[None, :] - tab
    return tab, ia, ib, tab / union


def write_csv(name, rows):
    pl.DataFrame(rows).write_csv(OUT / name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixed-embedding-control", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    comp = module("dec_comparison_helpers", "29_cluster_comparison.py")
    ctx = comp.load_context("train")
    assert ctx["n"] == 115051
    report = json.loads((C.diag_dir("train") / "comparison/comparison.json").read_text())
    assert report["users"] == ctx["n"]
    labels, profiles, categories, metrics, confidence = {}, {}, {}, [], []
    inputs = [C.diag_dir("train") / "comparison/comparison.json",
              Path(__file__), Path(__file__).with_name("27_dec_clusters.py"),
              Path(__file__).with_name("29_cluster_comparison.py"),
              Path(__file__).with_name("clustercommon.py")]
    for family in ("aekm", "dec"):
        for k in (5, 10):
            for seed in range(3):
                config = f"{family}_k{k}"
                name = C.set_name(config, seed)
                lp = C.label_dir("train") / f"{name}.parquet"
                lab = C.load_labels(lp, ctx["n"])
                assert np.array_equal(np.unique(lab), np.arange(k))
                labels[name] = lab
                diag = C.read_diag("train", config, seed)
                quality = report["quality"][name]
                pr, cat = comp.profiles(ctx, lab, quality)
                # Reaggregate every profile from source matrices; saved tables must agree.
                for fresh, saved in zip(pr, report["profiles"][name]):
                    for field in ("share", "n_reviews_median", "rating_mean_shrunk", "l2_distinct", "low_history_share"):
                        assert np.isclose(fresh[field], saved[field]), (name, field)
                profiles[name], categories[name] = pr, cat
                pi, fi = diag["pretrain_info"], diag["fit_info"]
                row = dict(set=name, family=family, k=k, seed=seed,
                           shared20_silhouette=quality["silhouette"],
                           native10_silhouette=diag["native_embedding_silhouette_sampled"],
                           shared20_db=quality["davies_bouldin"],
                           shared20_ch=quality["calinski_harabasz"],
                           largest_share=quality["largest_cluster_share"],
                           smallest_share=quality["smallest_cluster_share"],
                           pretrain_best_epoch=pi["best_epoch"], pretrain_val_mse=pi["best_val_mse"],
                           pretrain_input_variance_sum=pi["input_variance"],
                           converged=fi.get("converged"), target_updates=fi.get("target_updates"),
                           last_checked_label_change=(fi.get("label_change_history") or [None])[-1],
                           ari_with_init=fi.get("label_agreement_with_init_ari"))
                metrics.append(row)
                if family == "dec":
                    q = pl.read_parquet(lp)["max_q"].to_numpy()
                    confidence.append(dict(set=name, mean_max_q=float(q.mean()),
                                           q10=float(np.quantile(q, .1)), median=float(np.median(q)),
                                           share_ge_08=float((q >= .8).mean())))
                inputs.extend([lp, C.diag_dir("train") / f"{name}.json"])
    write_csv("run_metrics.csv", metrics)
    write_csv("confidence.csv", confidence)
    pairs, groups = [], []
    for family in ("aekm", "dec"):
        for k in (5, 10):
            for sa, sb in combinations(range(3), 2):
                na, nb = (f"{family}_k{k}__s{s}" for s in (sa, sb))
                a, b = labels[na], labels[nb]
                tab, ia, ib, jac = matched(a, b, k)
                ari = adjusted_rand_score(a, b)
                assert np.isclose(ari, report["seed_stability"][f"{family}_k{k}"]["pairwise_ari"][f"{na}|{nb}"])
                pairs.append(dict(family=family, k=k, seed_a=sa, seed_b=sb, ari=ari,
                                  maximum_matched_user_fraction=float(tab[ia, ib].sum() / ctx["n"]),
                                  matched_jaccard_mean=float(jac[ia, ib].mean())))
                for i, j in zip(ia, ib):
                    pa, pb = categories[na]["l2_shares"][i], categories[nb]["l2_shares"][j]
                    groups.append(dict(family=family, k=k, seed_a=sa, seed_b=sb,
                                       group_a=int(i), group_b=int(j), users_a=int(tab[i].sum()),
                                       users_b=int(tab[:, j].sum()), intersection=int(tab[i, j]),
                                       jaccard=float(jac[i, j]), category_total_variation=float(abs(pa-pb).sum()/2)))
    write_csv("seed_pairs.csv", pairs)
    write_csv("matched_groups.csv", groups)
    refinement = []
    for k in (5, 10):
        for seed in range(3):
            na, nb = (f"{f}_k{k}__s{seed}" for f in ("aekm", "dec"))
            a, b = labels[na], labels[nb]
            tab, ia, ib, jac = matched(a, b, k)
            ari = adjusted_rand_score(a, b)
            assert np.isclose(ari, next(r for r in metrics if r["set"] == nb)["ari_with_init"])
            refinement.append(dict(k=k, seed=seed, ari=ari,
                                   raw_same_id_fraction=float((a == b).mean()),
                                   maximum_matched_user_fraction=float(tab[ia, ib].sum()/ctx["n"]),
                                   matched_jaccard_mean=float(jac[ia, ib].mean())))
    write_csv("refinement_change.csv", refinement)
    # Post-hoc semantic recurrence: independently choose the highest-share group
    # for each category in each seed. This does not imply the same users recur.
    anchors, anchor_pairs = [], []
    for family in ("aekm", "dec"):
        for k in (5, 10):
            for ci, category in enumerate(ctx["l2_names"]):
                chosen = []
                for seed in range(3):
                    name = f"{family}_k{k}__s{seed}"
                    cat = categories[name]
                    g = int(np.argmax(cat["l2_shares"][:, ci]))
                    p = profiles[name][g]
                    share, lift = float(cat["l2_shares"][g, ci]), float(cat["l2_lift"][g, ci])
                    row = dict(family=family, k=k, category=category, seed=seed, group=g,
                               group_users=p["users"], group_population_share=p["share"],
                               category_share=share, population_category_share=float(cat["population_l2"][ci]),
                               lift=lift, median_reviews=p["n_reviews_median"], low_history_share=p["low_history_share"],
                               breadth=p["l2_distinct"], passes_descriptive_rule=share >= .15 and lift >= 1.5 and p["share"] >= .02)
                    anchors.append(row)
                    chosen.append((name, g))
                for sa, sb in combinations(range(3), 2):
                    na, ga = chosen[sa]; nb, gb = chosen[sb]
                    a, b = labels[na] == ga, labels[nb] == gb
                    anchor_pairs.append(dict(family=family, k=k, category=category, seed_a=sa, seed_b=sb,
                                             group_a=ga, group_b=gb,
                                             jaccard=float((a & b).sum()/(a | b).sum())))
    write_csv("category_anchors.csv", anchors)
    write_csv("category_anchor_overlap.csv", anchor_pairs)
    write_csv("profiles.csv", [dict(set=name, **{key: val for key, val in row.items()
                                               if key not in ("top_l2", "top_l3_by_lift", "flags")})
                               for name, rows in profiles.items() for row in rows])

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    colors = {"aekm": "#777777", "dec": "#1763a6"}
    for family in ("aekm", "dec"):
        for k in (5, 10):
            rows = [r for r in metrics if r["family"] == family and r["k"] == k]
            for ax, key in zip(axes, ("shared20_silhouette", "native10_silhouette")):
                vals = [r[key] for r in rows]
                x = k + (-.25 if family == "aekm" else .25)
                ax.plot([x, x], [min(vals), max(vals)], color=colors[family], lw=3)
                ax.scatter([x]*3, vals, c=colors[family], s=35,
                           label=family.upper() if k == 5 else None)
    for ax, title in zip(axes, ("Fixed shared 20-PC space", "Each run's own learned 10-D space")):
        ax.set(title=title, xlabel="K", ylabel="Silhouette (saved 10,000-user sample)", xticks=[5, 10])
        ax.set_ylim(-.05, 1.0); ax.grid(axis="y", alpha=.2); ax.legend(frameon=False)
    fig.suptitle("Clustering silhouettes in common and learned spaces\nNative values use different embeddings and are not a common-space ranking", fontsize=11)
    fig.tight_layout(); fig.savefig(OUT / "geometry.png", dpi=170); plt.close(fig)

    if args.fixed_embedding_control:
        import torch
        from sklearn.cluster import KMeans
        dec = module("dec_training", "27_dec_clusters.py")
        torch.set_num_threads(2)
        X = torch.from_numpy(ctx["X"].astype(np.float32))
        control, recon, distance = [], [], []
        embeddings = {}
        for seed in range(3):
            ck = C.ROOT / f"models/dec/train/ae_s{seed}.pt"
            inputs.append(ck)
            saved = torch.load(ck, weights_only=False, map_location="cpu")
            assert saved["meta"] == {"arch": dec.ARCH, "users": len(X), "seed": seed, "history": "train"}
            model = dec.AE(); model.load_state_dict(saved["state"]); model.eval()
            Z = dec.embed(model.encoder, X).numpy(); embeddings[seed] = Z
            perm = np.random.default_rng(seed).permutation(len(X))
            va = perm[:int(round(.1*len(X)))]; tr = perm[len(va):]
            with torch.no_grad():
                mse = ((model(X[va])-X[va])**2).mean().item()
            assert np.isclose(mse, saved["info"]["best_val_mse"], rtol=1e-5)
            mean_mse = ((X[va].numpy()-X[tr].numpy().mean(0))**2).mean()
            # PCs were centred and ordered by variance; first 10 are rank-10 projection.
            pca10_mse = (X[va, 10:]**2).sum(1).mean().item()/20
            recon.append(dict(ae_seed=seed, best_epoch=saved["info"]["best_epoch"],
                              heldout_mse=mse, train_mean_predictor_mse=float(mean_mse),
                              retained_pc10_reconstruction_mse=pca10_mse,
                              mse_ratio_to_mean=float(mse/mean_mse)))
            for k in (5, 10):
                labs = {}
                for kmseed in range(3):
                    with threadpool_limits(limits=2):
                        km = KMeans(n_clusters=k, n_init=20, random_state=kmseed).fit(Z)
                    labs[kmseed] = km.labels_
                    saved_ari = adjusted_rand_score(labels[f"aekm_k{k}__s{seed}"], km.labels_)
                    control.append(dict(ae_seed=seed, k=k, km_seed=kmseed, inertia=float(km.inertia_),
                                        ari_to_saved_same_ae=float(saved_ari), pair_other_km_seed=None, pair_ari=None))
                    print(f"fixed AE {seed}, K={k}, KM seed {kmseed}: ARI saved={saved_ari:.6f}", flush=True)
                for sa, sb in combinations(range(3), 2):
                    control.append(dict(ae_seed=seed, k=k, km_seed=sa, inertia=None, ari_to_saved_same_ae=None,
                                        pair_other_km_seed=sb, pair_ari=float(adjusted_rand_score(labs[sa], labs[sb]))))
        rng = np.random.default_rng(123)
        ia, ib = rng.integers(len(X), size=(2, 20000))
        from scipy.stats import spearmanr
        dist = {f"ae_s{s}": ((z[ia]-z[ib])**2).sum(1) for s, z in embeddings.items()}
        dist["shared20"] = ((ctx["X"][ia]-ctx["X"][ib])**2).sum(1)
        for a, b in combinations(dist, 2):
            distance.append(dict(space_a=a, space_b=b, pairs=20000,
                                 squared_distance_spearman=float(spearmanr(dist[a], dist[b]).statistic)))
        write_csv("fixed_embedding_control.csv", control)
        write_csv("pretraining_reconstruction.csv", recon)
        write_csv("pretrained_distance_agreement.csv", distance)
    manifest = {str(p.relative_to(C.ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs}
    for p in [C.ROOT / "data/processed/features/train/Electronics_users_features.parquet",
              C.ROOT / "data/processed/features/train/Electronics_users_raw.parquet",
              C.ROOT / "data/processed/features/train/Electronics_users_categories.npz",
              C.ROOT / "data/processed/recommendation/user_registry.parquet",
              C.ROOT / "results/preprocessing/Electronics_09_item_encoding_train.json",
              C.ROOT / "results/preprocessing/Electronics_17_final_features_train.json"]:
        manifest[str(p.relative_to(C.ROOT))] = hashlib.sha256(p.read_bytes()).hexdigest()
    (OUT / "input_sha256.json").write_text(json.dumps(manifest, indent=2)+"\n", encoding="utf-8")
    print(f"Written DEC-only audit to {OUT}", flush=True)


if __name__ == "__main__":
    main()
